"""Train the two neural moment controls with the encoder design of SDN-Full.

SDN_Moment predicts the arithmetic and logarithmic moments and integrates
two equally weighted frequencies. SDN_Moment_SpecAux also reconstructs
the spectrum during training. Both select checkpoints by the validation
free-energy and entropy errors. See Note S3 for the comparison to SDN-Full.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import platform
import time
import warnings

warnings.filterwarnings("ignore")

import ase
import lightgbm as lgb
import numpy as np
import pandas as pd
import scipy
import sklearn
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.preprocessing import StandardScaler


def load_mod(path: str, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TwoPointBoseEinsteinLayer(nn.Module):
    """Exact differentiable 2-point harmonic thermodynamic evaluator matching m04.BoseEinsteinLayer."""

    def __init__(self, m04, temps=(298.15, 300.0, 500.0, 800.0)):
        super().__init__()
        self.hc_kb = float(m04.HC_KB_CM_K)
        self.r_gas = float(m04.R_GAS)
        self.j_per_mev = float(m04.J_PER_MEV)
        self.register_buffer("temps", torch.tensor(temps, dtype=torch.float32))

    def _eval_single(self, w_cm1: torch.Tensor):
        # w_cm1: [N] -> returns F_mev, S_j, Cv_j each [N, T]
        x = (self.hc_kb * w_cm1.unsqueeze(-1)) / self.temps.unsqueeze(0)
        ex = torch.exp(-x)
        om = torch.clamp(1.0 - ex, min=1e-7)
        log1m = torch.log(om)
        occ = ex / om
        T = self.temps.unsqueeze(0)
        F_mev = 3.0 * self.r_gas * T * (0.5 * x + log1m) / self.j_per_mev
        S_j = 3.0 * self.r_gas * (x * occ - log1m)
        Cv_j = 3.0 * self.r_gas * (x * x * ex / (om * om))
        return F_mev, S_j, Cv_j

    def forward(self, w_minus: torch.Tensor, w_plus: torch.Tensor):
        Fm, Sm, Cvm = self._eval_single(w_minus)
        Fp, Sp, Cvp = self._eval_single(w_plus)
        return 0.5 * (Fm + Fp), 0.5 * (Sm + Sp), 0.5 * (Cvm + Cvp)


class NeuralMomentControlNet(nn.Module):
    """Same multimodal encoder as UpgradedSpectroDeltaNet with constrained 2-moment head (+ optional aux spectrum)."""

    def __init__(self, m04, m06, cue_dim: int = 37, with_spec_aux: bool = False):
        super().__init__()
        self.core = m06.UpgradedSpectroDeltaNet(
            m04,
            hid=128,
            n_layers=4,
            cue_dim=cue_dim,
            use_warp=True,
            use_log_resid=bool(with_spec_aux),
            use_3d_graph=True,
            use_stab_upgrade=True,
        )
        self.with_spec_aux = bool(with_spec_aux)
        self.dw = float(self.core.dw)
        self.register_buffer("w_bins", torch.tensor(m04.BIN_CENTERS, dtype=torch.float32))
        self.be_2pt = TwoPointBoseEinsteinLayer(m04, temps=(298.15, 300.0, 500.0, 800.0))

        fused_dim = self.core.warp_head[0].in_features
        self.moment_head = nn.Sequential(
            nn.Linear(fused_dim, 128),
            nn.SiLU(),
            nn.Linear(128, 2),
        )
        nn.init.zeros_(self.moment_head[-1].weight)
        nn.init.zeros_(self.moment_head[-1].bias)

    def moments_from_spectrum(self, g: torch.Tensor):
        p = torch.clamp(g, min=0.0) * self.dw
        p = p / torch.clamp(torch.sum(p, dim=-1, keepdim=True), min=1e-8)
        mu = torch.sum(p * self.w_bins.unsqueeze(0), dim=-1).clamp(min=1e-6)
        log_ratio = torch.log(self.w_bins.unsqueeze(0) / mu.unsqueeze(-1))
        L = torch.sum(p * log_ratio, dim=-1)
        return mu, L

    def forward(self, batch):
        c = self.core
        g_emb = c.encoder(
            batch["z"], batch["x"], batch["edge_index"], batch["edge_dist"],
            batch["edge_den"], batch["edge_inv_sqrt_mu"], batch["batch_idx"], batch["n_graphs"],
        )
        g_prior = batch["u_phdos"]
        sp_emb = c.spec_cnn(torch.log1p(g_prior * 1000.0).unsqueeze(1))
        c_emb = c.cue_mlp(batch["full_feat"])
        fused = torch.cat([g_emb, sp_emb, c_emb], dim=-1)

        mu_raw, L_raw = self.moments_from_spectrum(g_prior)
        raw_out = self.moment_head(fused)

        # Strictly positive mu > 0 and negative L < 0, exact identity at zero-initialized head
        delta_ln_mu = 1.2 * torch.tanh(raw_out[:, 0])
        mu_pred = mu_raw * torch.exp(delta_ln_mu)
        log_negL = torch.log(torch.clamp(-L_raw, min=1e-5)) + 2.0 * torch.tanh(raw_out[:, 1])
        L_pred = -torch.clamp(torch.exp(log_negL), min=1e-6, max=5.0)

        rad = torch.sqrt(torch.clamp(1.0 - torch.exp(2.0 * L_pred), min=1e-8))
        w_minus_unclamped = mu_pred * (1.0 - rad)
        w_minus = torch.clamp(w_minus_unclamped, min=1.0)
        w_plus = mu_pred * (1.0 + rad)

        F_2pt, S_2pt, Cv_2pt = self.be_2pt(w_minus, w_plus)

        low_dos = torch.log1p(g_prior[:, :16] * 1000.0)
        sm_emb = c.soft_mlp(torch.cat([low_dos, batch["soft_feat"]], dim=-1))
        stab_logits = c.stab_head(torch.cat([fused, sm_emb], dim=-1))

        g_aux = F_aux = S_aux = Cv_aux = None
        if self.with_spec_aux:
            g_base = c.warp_phdos(g_prior, c.warp_head(fused))
            base_log = torch.log(g_base * c.dw + 1e-6)
            ctx_delta = c.ctx_to_bins(fused)
            conv_in = torch.stack([base_log / 10.0, ctx_delta], dim=1)
            delta_eta = c.refine_conv(conv_in).squeeze(1) + 0.3 * ctx_delta
            g_aux = F.softmax(base_log + delta_eta, dim=-1) / c.dw
            F_aux, S_aux, Cv_aux, _ = c.be(g_aux)

        return {
            "mu_pred": mu_pred,
            "L_pred": L_pred,
            "w_minus": w_minus,
            "w_plus": w_plus,
            "w_minus_clamped": (w_minus_unclamped < 1.0),
            "F_2pt": F_2pt,
            "S_2pt": S_2pt,
            "Cv_2pt": Cv_2pt,
            "stab_logits": stab_logits,
            "g_aux": g_aux,
            "F_aux": F_aux,
            "S_aux": S_aux,
            "Cv_aux": Cv_aux,
        }


def run_preflight_selftest(m04, m06, device) -> None:
    print("[Self-Test] Verifying NeuralMomentControlNet identity init, analytic moments, bounds, and gradients...")
    dummy_g = torch.zeros(2, m04.N_BINS, device=device)
    dummy_g[:, 8:50] = 1.0
    dummy_g = dummy_g / (torch.sum(dummy_g, dim=-1, keepdim=True) * m04.DW_CM1)
    dummy_batch = {
        "z": torch.tensor([12, 8, 14, 14], dtype=torch.long, device=device),
        "x": torch.randn(4, 5, device=device),
        "edge_index": torch.tensor([[0, 1, 2, 3], [1, 0, 3, 2]], dtype=torch.long, device=device),
        "edge_dist": torch.tensor([2.1, 2.1, 2.35, 2.35], dtype=torch.float32, device=device),
        "edge_den": torch.tensor([2.1, 2.1, 0.0, 0.0], dtype=torch.float32, device=device),
        "edge_inv_sqrt_mu": torch.tensor([0.3, 0.3, 0.26, 0.26], dtype=torch.float32, device=device),
        "batch_idx": torch.tensor([0, 0, 1, 1], dtype=torch.long, device=device),
        "n_graphs": 2,
        "full_feat": torch.randn(2, 37, device=device),
        "soft_feat": torch.randn(2, 8, device=device),
        "u_phdos": dummy_g,
    }
    for with_aux in (False, True):
        m = NeuralMomentControlNet(m04, m06, cue_dim=37, with_spec_aux=with_aux).to(device)
        m.eval()
        with torch.no_grad():
            mu_raw, L_raw = m.moments_from_spectrum(dummy_g)
            out = m(dummy_batch)
            assert torch.allclose(out["mu_pred"], mu_raw, atol=1e-4), "Init mu_pred != mu_raw"
            assert torch.allclose(out["L_pred"], L_raw, atol=1e-5), "Init L_pred != L_raw"
            assert torch.allclose(0.5 * (out["w_minus"] + out["w_plus"]), out["mu_pred"], atol=1e-3)
            w_geo = torch.sqrt(out["w_minus"] * out["w_plus"])
            assert torch.allclose(w_geo, out["mu_pred"] * torch.exp(out["L_pred"]), atol=1e-3)
            assert torch.all(torch.isfinite(out["F_2pt"])) and torch.all(torch.isfinite(out["S_2pt"]))

        m.train()
        out_tr = m(dummy_batch)
        loss = torch.mean(out_tr["F_2pt"]) + torch.mean(out_tr["mu_pred"]) + torch.mean(out_tr["L_pred"]) + torch.mean(out_tr["stab_logits"])
        if with_aux:
            loss = loss + torch.mean(out_tr["F_aux"])
        loss.backward()
        for mod_name, mod in [
            ("moment_head", m.moment_head),
            ("encoder", m.core.encoder),
            ("spec_cnn", m.core.spec_cnn),
            ("cue_mlp", m.core.cue_mlp),
        ]:
            gn = sum(float(p.grad.abs().sum()) for p in mod.parameters() if p.grad is not None)
            assert math.isfinite(gn) and gn > 0.0, f"Invalid gradient norm for {mod_name}: {gn}"
    print("[Self-Test] PASS: exact init moments, analytic 2-pt identities, finite grads on all encoder branches.")


def train_moment_model(
    m04,
    m06,
    with_spec_aux: bool,
    tr_idx: np.ndarray,
    te_idx: np.ndarray,
    all_mp_ids: list,
    graphs: dict,
    struct_X: np.ndarray,
    full_X: np.ndarray,
    soft_X: np.ndarray,
    u_phdos: np.ndarray,
    y_phdos: np.ndarray,
    y_stab: np.ndarray,
    device,
    epochs: int = 120,
    batch_size: int = 64,
    lr: float = 1.4e-3,
    seed: int = 42,
):
    t0 = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    m04.set_seed(seed)
    rng = np.random.RandomState(seed)
    perm = rng.permutation(tr_idx)
    n_val = max(40, int(0.12 * len(perm)))
    val_idx = perm[:n_val]
    fit_idx = perm[n_val:]

    sc_s = StandardScaler().fit(struct_X[fit_idx])
    sc_f = StandardScaler().fit(full_X[fit_idx])
    s_scaled = sc_s.transform(struct_X).astype(np.float32)
    f_scaled = sc_f.transform(full_X).astype(np.float32)

    counts = np.bincount(y_stab[fit_idx], minlength=len(m04.STAB_CLASSES)).astype(np.float32)
    cw = np.sqrt(np.max(counts) / np.maximum(counts, 1.0))
    cw = cw / np.mean(cw)
    cw_t = torch.tensor(cw, dtype=torch.float32, device=device)

    model = NeuralMomentControlNet(m04, m06, cue_dim=full_X.shape[1], with_spec_aux=with_spec_aux).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    be_ref = m04.BoseEinsteinLayer().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.03)

    best_score = float("inf")
    best_state = None
    best_epoch = -1
    patience = 24
    bad = 0

    def _make_batch(idxs):
        b = m04.collate_graphs(idxs, all_mp_ids, graphs, s_scaled, f_scaled, u_phdos, y_phdos, y_stab, device)
        b["soft_feat"] = torch.tensor(soft_X[idxs], dtype=torch.float32, device=device)
        return b

    for ep in range(epochs):
        model.train()
        order = rng.permutation(fit_idx)
        for st in range(0, len(order), batch_size):
            b = _make_batch(order[st : st + batch_size])
            out = model(b)
            g_true = b["y_phdos"]
            mu_true, L_true = model.moments_from_spectrum(g_true)
            F_t, S_t, Cv_t, _ = be_ref(g_true)

            loss_mom = (
                10.0 * F.smooth_l1_loss(torch.log(out["mu_pred"]), torch.log(mu_true), beta=0.05)
                + 10.0 * F.smooth_l1_loss(out["L_pred"], L_true, beta=0.02)
            )
            loss_th_2pt = (
                F.smooth_l1_loss(out["F_2pt"], F_t, beta=5.0) / 10.0
                + F.smooth_l1_loss(out["S_2pt"], S_t, beta=1.0) / 5.0
                + F.smooth_l1_loss(out["Cv_2pt"], Cv_t, beta=0.5) / 5.0
            )
            loss_stab = m06.focal_cross_entropy(out["stab_logits"], b["y_stab"], class_weights=cw_t, gamma=1.5)
            loss = 1.0 * loss_mom + 0.65 * loss_th_2pt + 0.55 * loss_stab

            if with_spec_aux:
                g_aux = out["g_aux"]
                cdf_p = torch.cumsum(g_aux * m04.DW_CM1, dim=-1)
                cdf_t = torch.cumsum(g_true * m04.DW_CM1, dim=-1)
                loss_wd1 = torch.mean(torch.sum(torch.abs(cdf_p - cdf_t), dim=-1) * m04.DW_CM1) / 100.0
                loss_l1 = torch.mean(torch.sum(torch.abs(g_aux - g_true), dim=-1) * m04.DW_CM1)
                loss_th_aux = (
                    F.smooth_l1_loss(out["F_aux"], F_t, beta=5.0) / 10.0
                    + F.smooth_l1_loss(out["S_aux"], S_t, beta=1.0) / 5.0
                    + F.smooth_l1_loss(out["Cv_aux"], Cv_t, beta=0.5) / 5.0
                )
                loss = loss + (1.5 * loss_wd1 + 1.0 * loss_l1 + 0.65 * loss_th_aux)

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        # Validation selection strictly on 2-pt moment-head accuracy
        model.eval()
        with torch.no_grad():
            vb = _make_batch(val_idx)
            vout = model(vb)
            Ft, St, _, _ = be_ref(vb["y_phdos"])
            v_f300 = float(torch.mean(torch.abs(vout["F_2pt"][:, 1] - Ft[:, 1])))
            v_s300 = float(torch.mean(torch.abs(vout["S_2pt"][:, 1] - St[:, 1])))
            score = v_f300 + 4.0 * v_s300
            if score < best_score:
                best_score = score
                best_epoch = ep + 1
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                bad = 0
            else:
                bad += 1
                if bad >= patience:
                    break

    model.load_state_dict(best_state)
    model.eval()

    keys = ["mu_pred", "L_pred", "w_minus", "w_plus", "w_minus_clamped", "F_2pt", "S_2pt", "Cv_2pt"]
    buf = {k: [] for k in keys}
    buf["stab_prob"] = []
    if with_spec_aux:
        buf["aux_g_pred"] = []

    with torch.no_grad():
        for st in range(0, len(te_idx), 128):
            b = _make_batch(te_idx[st : st + 128])
            out = model(b)
            for k in keys:
                buf[k].append(out[k].cpu().numpy())
            buf["stab_prob"].append(F.softmax(out["stab_logits"], dim=-1).cpu().numpy())
            if with_spec_aux:
                buf["aux_g_pred"].append(out["g_aux"].cpu().numpy())

    wall_sec = float(time.perf_counter() - t0)
    peak_vram_mb = float(torch.cuda.max_memory_allocated(device) / (1024 ** 2)) if device.type == "cuda" else 0.0
    res = {k: np.concatenate(v, axis=0) for k, v in buf.items()}
    res.update(
        {
            "best_state": best_state,
            "best_epoch": int(best_epoch),
            "best_val_score": float(best_score),
            "fit_idx": fit_idx.astype(np.int64),
            "val_idx": val_idx.astype(np.int64),
            "te_idx": te_idx.astype(np.int64),
            "n_params": int(n_params),
            "wall_sec": wall_sec,
            "peak_vram_mb": peak_vram_mb,
        }
    )
    return res


def env_metadata(device):
    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda if torch.cuda.is_available() else None,
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "pandas": pd.__version__,
        "sklearn": sklearn.__version__,
        "lightgbm": lgb.__version__,
        "ase": ase.__version__,
    }


def run_backbone(args, m04, m06, bb: str, device) -> None:
    os.makedirs(args.out_dir, exist_ok=True)
    ckpt_dir = os.path.join(args.out_dir, "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)

    t_load0 = time.perf_counter()
    d = m06.load_common_data(m04, args.data_dir, args.priors_dir, bb)
    load_sec = float(time.perf_counter() - t_load0)
    print(f"[{bb}] Loaded common data (N={len(d['all_mp_ids'])}) in {load_sec:.2f}s", flush=True)

    df_all, all_mp_ids, id_to_idx = d["df_all"], d["all_mp_ids"], d["id_to_idx"]
    y_phdos, u_phdos, y_stab = d["y_phdos"], d["u_phdos"], d["y_stab"]
    graphs, struct_X, full_X, soft_X = d["graphs"], d["struct_X"], d["full_X"], d["soft_X"]
    splits = d["splits"]

    meta = {"backbone": bb, "load_sec": load_sec, "env": env_metadata(device), "chemsys_5fold": [], "janaf": []}
    variants = [("SDN_Moment", False), ("SDN_Moment_SpecAux", True)]

    # 1. protocol_chemsys_5fold
    cs_order = []
    oof = {v: {} for v, _ in variants}
    for fi in range(5):
        fname = f"fold_{fi}"
        tr_idx = np.array([id_to_idx[m] for m in splits["protocol_chemsys_5fold"][fname]["train"] if m in id_to_idx], dtype=int)
        te_idx = np.array([id_to_idx[m] for m in splits["protocol_chemsys_5fold"][fname]["test"] if m in id_to_idx], dtype=int)
        cs_order.extend(te_idx.tolist())
        rf_te = np.array([df_all.iloc[idx]["phonon_stability_class"] == "real_frequencies" for idx in te_idx])
        th_true_te = m04.bose_einstein_np(y_phdos[te_idx])

        for vname, with_aux in variants:
            res = train_moment_model(
                m04, m06, with_aux,
                tr_idx, te_idx, all_mp_ids, graphs, struct_X, full_X, soft_X,
                u_phdos, y_phdos, y_stab, device, epochs=args.epochs, seed=42,
            )
            ckpt_p = os.path.join(ckpt_dir, f"{bb}_chemsys_{vname}_{fname}.pt")
            torch.save(
                {
                    "state_dict": res["best_state"],
                    "fit_idx": res["fit_idx"],
                    "val_idx": res["val_idx"],
                    "te_idx": res["te_idx"],
                    "best_epoch": res["best_epoch"],
                    "best_val_score": res["best_val_score"],
                },
                ckpt_p,
            )
            for k, idx in enumerate(te_idx):
                item = {
                    "mu": res["mu_pred"][k],
                    "L": res["L_pred"][k],
                    "w_minus": res["w_minus"][k],
                    "w_plus": res["w_plus"][k],
                    "clamped": res["w_minus_clamped"][k],
                    "F_2pt": res["F_2pt"][k],
                    "S_2pt": res["S_2pt"][k],
                    "Cv_2pt": res["Cv_2pt"][k],
                    "stab": res["stab_prob"][k],
                }
                if with_aux:
                    item["aux_g"] = res["aux_g_pred"][k]
                oof[vname][int(idx)] = item

            f300_rf = float(np.mean(np.abs(res["F_2pt"][rf_te, 1] - th_true_te["F_300"][rf_te] / m04.J_PER_MEV)))
            s300_rf = float(np.mean(np.abs(res["S_2pt"][rf_te, 1] - th_true_te["S_300"][rf_te])))
            n_clamp = int(np.sum(res["w_minus_clamped"]))
            meta["chemsys_5fold"].append(
                {
                    "fold": fname,
                    "model": vname,
                    "seed": 42,
                    "n_train": int(len(tr_idx)),
                    "n_test": int(len(te_idx)),
                    "n_params": res["n_params"],
                    "best_epoch": res["best_epoch"],
                    "wall_sec": round(res["wall_sec"], 2),
                    "peak_vram_mb": round(res["peak_vram_mb"], 1),
                    "f300_2pt_rf": f300_rf,
                    "s300_2pt_rf": s300_rf,
                    "w_minus_clamped": n_clamp,
                    "ckpt": os.path.relpath(ckpt_p, args.out_dir),
                }
            )
            print(
                f"  [{bb}] {fname} {vname:18s}: F300={f300_rf:.3f} S300={s300_rf:.3f} clamp={n_clamp} ep={res['best_epoch']:3d} ({res['wall_sec']:.1f}s)",
                flush=True,
            )

    cs_sorted = sorted(cs_order)
    fold_of_idx = {}
    for fi in range(5):
        fn = f"fold_{fi}"
        for m in splits["protocol_chemsys_5fold"][fn]["test"]:
            if m in id_to_idx:
                fold_of_idx[id_to_idx[m]] = fn

    cs_npz = {
        "mp_ids": np.array([all_mp_ids[i] for i in cs_sorted]),
        "chemsys": np.array([df_all.iloc[i]["chemsys"] for i in cs_sorted]),
        "folds": np.array([fold_of_idx[i] for i in cs_sorted]),
        "temps": np.array([298.15, 300.0, 500.0, 800.0], dtype=np.float32),
    }
    for vname, with_aux in variants:
        cs_npz[f"mu_{vname}"] = np.array([oof[vname][i]["mu"] for i in cs_sorted], dtype=np.float32)
        cs_npz[f"L_{vname}"] = np.array([oof[vname][i]["L"] for i in cs_sorted], dtype=np.float32)
        cs_npz[f"w_minus_{vname}"] = np.array([oof[vname][i]["w_minus"] for i in cs_sorted], dtype=np.float32)
        cs_npz[f"w_plus_{vname}"] = np.array([oof[vname][i]["w_plus"] for i in cs_sorted], dtype=np.float32)
        cs_npz[f"w_minus_clamped_{vname}"] = np.array([oof[vname][i]["clamped"] for i in cs_sorted], dtype=bool)
        cs_npz[f"F_2pt_{vname}"] = np.stack([oof[vname][i]["F_2pt"] for i in cs_sorted], axis=0).astype(np.float32)
        cs_npz[f"S_2pt_{vname}"] = np.stack([oof[vname][i]["S_2pt"] for i in cs_sorted], axis=0).astype(np.float32)
        cs_npz[f"Cv_2pt_{vname}"] = np.stack([oof[vname][i]["Cv_2pt"] for i in cs_sorted], axis=0).astype(np.float32)
        cs_npz[f"stab_prob_{vname}"] = np.stack([oof[vname][i]["stab"] for i in cs_sorted], axis=0).astype(np.float32)
        if with_aux:
            cs_npz[f"aux_g_{vname}"] = np.stack([oof[vname][i]["aux_g"] for i in cs_sorted], axis=0).astype(np.float32)
    np.savez_compressed(os.path.join(args.out_dir, f"neural_moment_chemsys_{bb}.npz"), **cs_npz)

    # 2. tr_no_janaf (N_train=1,711 dedicated JANAF leave-chemsys-out)
    split_path = os.path.join(args.data_dir, "janaf_split.csv")
    if not os.path.isfile(split_path):
        split_path = os.path.join(args.data_dir, "nist_janaf_matched.csv")
    df_janaf = pd.read_csv(split_path, usecols=["mp_id", "chemsys"])
    janaf_cs = set(df_janaf["chemsys"])
    janaf_ids = [m for m in df_janaf["mp_id"] if m in id_to_idx]
    tr_nj = np.array([i for i, cs in enumerate(df_all["chemsys"]) if (cs not in janaf_cs) and (not df_all.iloc[i]["is_high_id_ood"])], dtype=int)
    te_j = np.array([id_to_idx[m] for m in janaf_ids], dtype=int)
    assert len(set(df_all.iloc[tr_nj]["chemsys"]) & set(df_all.iloc[te_j]["chemsys"])) == 0, "JANAF chemsys leak!"

    janaf_npz = {
        "mp_ids": np.array([all_mp_ids[i] for i in te_j]),
        "chemsys": np.array([df_all.iloc[i]["chemsys"] for i in te_j]),
        "temps": np.array([298.15, 300.0, 500.0, 800.0], dtype=np.float32),
    }
    for vname, with_aux in variants:
        res = train_moment_model(
            m04, m06, with_aux,
            tr_nj, te_j, all_mp_ids, graphs, struct_X, full_X, soft_X,
            u_phdos, y_phdos, y_stab, device, epochs=args.epochs, seed=42,
        )
        ckpt_p = os.path.join(ckpt_dir, f"{bb}_janaf_{vname}.pt")
        torch.save(
            {
                "state_dict": res["best_state"],
                "fit_idx": res["fit_idx"],
                "val_idx": res["val_idx"],
                "te_idx": res["te_idx"],
                "best_epoch": res["best_epoch"],
                "best_val_score": res["best_val_score"],
            },
            ckpt_p,
        )
        janaf_npz[f"mu_{vname}"] = res["mu_pred"].astype(np.float32)
        janaf_npz[f"L_{vname}"] = res["L_pred"].astype(np.float32)
        janaf_npz[f"w_minus_{vname}"] = res["w_minus"].astype(np.float32)
        janaf_npz[f"w_plus_{vname}"] = res["w_plus"].astype(np.float32)
        janaf_npz[f"w_minus_clamped_{vname}"] = res["w_minus_clamped"].astype(bool)
        janaf_npz[f"F_2pt_{vname}"] = res["F_2pt"].astype(np.float32)
        janaf_npz[f"S_2pt_{vname}"] = res["S_2pt"].astype(np.float32)
        janaf_npz[f"Cv_2pt_{vname}"] = res["Cv_2pt"].astype(np.float32)
        if with_aux:
            janaf_npz[f"aux_g_{vname}"] = res["aux_g_pred"].astype(np.float32)
        meta["janaf"].append(
            {
                "model": vname,
                "seed": 42,
                "n_train": int(len(tr_nj)),
                "n_test": int(len(te_j)),
                "n_params": res["n_params"],
                "best_epoch": res["best_epoch"],
                "wall_sec": round(res["wall_sec"], 2),
                "peak_vram_mb": round(res["peak_vram_mb"], 1),
                "w_minus_clamped": int(np.sum(res["w_minus_clamped"])),
                "ckpt": os.path.relpath(ckpt_p, args.out_dir),
            }
        )
        print(f"  [{bb}] JANAF {vname:18s}: ep={res['best_epoch']:3d} clamp={int(np.sum(res['w_minus_clamped']))} ({res['wall_sec']:.1f}s)", flush=True)

    np.savez_compressed(os.path.join(args.out_dir, f"neural_moment_janaf_{bb}.npz"), **janaf_npz)
    with open(os.path.join(args.out_dir, f"train_meta_moment_{bb}.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"COMPLETED TASK: {bb}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=["selftest", "chgnet", "mace_mp0", "mace_mpa0"])
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--probe-dir", required=True)
    ap.add_argument("--priors-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--epochs", type=int, default=120)
    args = ap.parse_args()

    scripts_dir = os.path.dirname(os.path.abspath(__file__))
    m04 = load_mod(os.path.join(scripts_dir, "04_stage1_fast_probe.py"), "m04")
    m06 = load_mod(os.path.join(scripts_dir, "06_stage2_full_benchmark.py"), "m06")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Neural Direct-Moment Control Task={args.task} device={device} ===", flush=True)

    run_preflight_selftest(m04, m06, device)
    if args.task != "selftest":
        run_backbone(args, m04, m06, args.task, device)


if __name__ == "__main__":
    main()
