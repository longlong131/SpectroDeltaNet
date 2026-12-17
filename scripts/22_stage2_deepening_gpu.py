"""Spectral calibration experiments for three frozen potentials.
Saves complete 160-bin predicted PhDOS spectra, warp parameters (alpha, beta),
checkpoints, fold indices, timings, and environment metadata to results/stage2_deepening/
without altering any frozen Stage-2 closure files or models.

Models per backbone (chgnet, mace_mp0, mace_mpa0):
  - protocol_chemsys_5fold: LinearScale (CPU), LGBM (CPU, exact m04), SDN_Scale, SDN_Scale_Wide, SDN_Warp, SDN_Full
  - tr_no_janaf (N_train=1,711, zero JANAF chemsys overlap): LinearScale, LGBM, SDN_Scale, SDN_Warp, SDN_Full
  - plus Direct3D_Wide (hid=156) on tr_no_janaf under --task mace_mpa0 (total = 70 GPU models).
"""

import argparse
import importlib.util
import json
import math
import os
import platform
import sys
import time
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import sklearn
import lightgbm as lgb
import ase
import scipy
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import minimize_scalar
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler


def load_mod(path: str, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class DeepeningSpectroDeltaNet(nn.Module):
    """Wraps exact m06.UpgradedSpectroDeltaNet with optional scale-only & wide-alpha controls."""

    def __init__(
        self,
        m04,
        m06,
        cue_dim: int = 37,
        use_log_resid: bool = True,
        scale_only: bool = False,
        wide_scale: bool = False,
    ):
        super().__init__()
        self.core = m06.UpgradedSpectroDeltaNet(
            m04,
            hid=128,
            n_layers=4,
            cue_dim=cue_dim,
            use_warp=True,
            use_log_resid=use_log_resid,
            use_3d_graph=True,
            use_stab_upgrade=True,
        )
        self.scale_only = bool(scale_only)
        self.wide_scale = bool(wide_scale)
        self.log_wide_max = math.log(2.20)
        self.dw = self.core.dw
        self.n_bins = self.core.n_bins

    def compute_alpha_beta(self, warp_raw: torch.Tensor):
        if self.scale_only:
            if self.wide_scale:
                # alpha in [1/2.20, 2.20] = [0.4545, 2.2000], exact alpha(0) = 1.0
                alpha = torch.exp(self.log_wide_max * torch.tanh(warp_raw[:, 0:1]))
            else:
                alpha = 1.0 + 0.35 * torch.tanh(warp_raw[:, 0:1])
            beta = torch.zeros_like(alpha)
        else:
            alpha = 1.0 + 0.35 * torch.tanh(warp_raw[:, 0:1])
            beta = 0.18 * torch.tanh(warp_raw[:, 1:2])
        return alpha, beta

    def apply_warp(self, g_prior: torch.Tensor, alpha: torch.Tensor, beta: torch.Tensor) -> torch.Tensor:
        u = self.core.grid_u.unsqueeze(0)
        u_src = u / alpha + beta * (u ** 2)
        x_grid = 2.0 * u_src - 1.0
        y_grid = torch.zeros_like(x_grid)
        grid = torch.stack([x_grid, y_grid], dim=-1).unsqueeze(1)
        inp = g_prior.unsqueeze(1).unsqueeze(2)
        warped = F.grid_sample(inp, grid, mode="bilinear", padding_mode="zeros", align_corners=True)
        warped = torch.clamp(warped.squeeze(1).squeeze(1), min=0.0)
        area = torch.sum(warped, dim=-1, keepdim=True) * self.dw
        return warped / torch.clamp(area, min=1e-8)

    def forward(self, batch, return_warp: bool = False):
        c = self.core
        g_emb = c.encoder(
            batch["z"], batch["x"], batch["edge_index"], batch["edge_dist"],
            batch["edge_den"], batch["edge_inv_sqrt_mu"], batch["batch_idx"], batch["n_graphs"],
        )
        g_prior = batch["u_phdos"]
        sp_emb = c.spec_cnn(torch.log1p(g_prior * 1000.0).unsqueeze(1))
        c_emb = c.cue_mlp(batch["full_feat"])
        fused = torch.cat([g_emb, sp_emb, c_emb], dim=-1)

        warp_raw = c.warp_head(fused)
        alpha, beta = self.compute_alpha_beta(warp_raw)
        g_base = self.apply_warp(g_prior, alpha, beta)

        if c.use_log_resid:
            base_log = torch.log(g_base * c.dw + 1e-6)
            ctx_delta = c.ctx_to_bins(fused)
            conv_in = torch.stack([base_log / 10.0, ctx_delta], dim=1)
            delta_eta = c.refine_conv(conv_in).squeeze(1) + 0.3 * ctx_delta
            g_pred = F.softmax(base_log + delta_eta, dim=-1) / c.dw
        else:
            g_pred = g_base

        F_mev, S_j, Cv_j, w1 = c.be(g_pred)
        low_dos = torch.log1p(g_prior[:, :16] * 1000.0)
        sm_emb = c.soft_mlp(torch.cat([low_dos, batch["soft_feat"]], dim=-1))
        stab_logits = c.stab_head(torch.cat([fused, sm_emb], dim=-1))

        if return_warp:
            return g_pred, F_mev, S_j, Cv_j, w1, stab_logits, alpha.squeeze(-1), beta.squeeze(-1)
        return g_pred, F_mev, S_j, Cv_j, w1, stab_logits


def verify_forward_pass(m04, m06, device):
    """Numerical sanity check on scale_only & wide_scale bounds, normalization, and gradients."""
    print("[Self-Test] Verifying DeepeningSpectroDeltaNet initialization, bounds, area, and grads...")
    dummy_g = torch.zeros(2, m04.N_BINS, device=device)
    dummy_g[:, 10:40] = 1.0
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
    for wide in (False, True):
        m = DeepeningSpectroDeltaNet(m04, m06, cue_dim=37, use_log_resid=False, scale_only=True, wide_scale=wide).to(device)
        m.eval()
        with torch.no_grad():
            gp, _, _, _, _, _, a, b = m(dummy_batch, return_warp=True)
        assert torch.allclose(a, torch.ones_like(a), atol=1e-6), f"Init alpha != 1.0: {a}"
        assert torch.allclose(b, torch.zeros_like(b), atol=1e-7), f"Init beta != 0.0: {b}"
        assert torch.all(torch.abs(torch.sum(gp, dim=-1) * m04.DW_CM1 - 1.0) < 1e-5)

        # Extreme logits check
        ext_raw = torch.tensor([[-10.0, 10.0], [10.0, -10.0], [0.0, 0.0]], dtype=torch.float32, device=device)
        ax, bx = m.compute_alpha_beta(ext_raw)
        assert torch.all(ax > 0.0) and torch.all(torch.isfinite(ax)) and torch.allclose(bx, torch.zeros_like(bx))
        gx = m.apply_warp(dummy_g[[0, 1, 0]], ax, bx)
        assert torch.all(gx >= 0.0) and torch.all(torch.isfinite(gx))
        assert torch.all(torch.abs(torch.sum(gx, dim=-1) * m04.DW_CM1 - 1.0) < 1e-5)

        # Gradient flow check
        m.train()
        gp, Fp, _, _, _, sl = m(dummy_batch)
        loss = torch.mean(gp) + torch.mean(Fp) + torch.mean(sl)
        loss.backward()
        grad_norm = sum(float(p.grad.abs().sum()) for p in m.core.warp_head.parameters() if p.grad is not None)
        assert math.isfinite(grad_norm) and grad_norm > 0.0, f"Zero/NaN gradient in warp_head: {grad_norm}"
    print("[Self-Test] PASS: alpha(0)=1, beta=0, positive wide bounds [0.4545, 2.2000], area conservation, finite grads.")


def train_deepening_model(
    m04,
    m06,
    model_builder,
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
    is_deepening_net: bool = True,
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

    model = model_builder().to(device)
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
            g_pred, F_p, S_p, Cv_p, _, stab_logits = model(b)
            g_true = b["y_phdos"]
            F_t, S_t, Cv_t, _ = be_ref(g_true)

            cdf_p = torch.cumsum(g_pred * m04.DW_CM1, dim=-1)
            cdf_t = torch.cumsum(g_true * m04.DW_CM1, dim=-1)
            loss_wd1 = torch.mean(torch.sum(torch.abs(cdf_p - cdf_t), dim=-1) * m04.DW_CM1) / 100.0
            loss_l1 = torch.mean(torch.sum(torch.abs(g_pred - g_true), dim=-1) * m04.DW_CM1)
            loss_th = (
                F.smooth_l1_loss(F_p, F_t, beta=5.0) / 10.0
                + F.smooth_l1_loss(S_p, S_t, beta=1.0) / 5.0
                + F.smooth_l1_loss(Cv_p, Cv_t, beta=0.5) / 5.0
            )
            loss_stab = m06.focal_cross_entropy(stab_logits, b["y_stab"], class_weights=cw_t, gamma=1.5)
            loss = 1.5 * loss_wd1 + 1.0 * loss_l1 + 0.65 * loss_th + 0.55 * loss_stab

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            vb = _make_batch(val_idx)
            gp, _, Sp, _, _, sl = model(vb)
            gt = vb["y_phdos"]
            _, St, _, _ = be_ref(gt)
            v_wd1 = float(torch.mean(torch.sum(torch.abs(torch.cumsum(gp * m04.DW_CM1, dim=-1) - torch.cumsum(gt * m04.DW_CM1, dim=-1)), dim=-1) * m04.DW_CM1))
            v_s300 = float(torch.mean(torch.abs(Sp[:, 1] - St[:, 1])))
            probs = F.softmax(sl, dim=-1).cpu().numpy()
            y_bin = (y_stab[val_idx] == 0).astype(int)
            v_auc = float(roc_auc_score(y_bin, probs[:, 0])) if len(np.unique(y_bin)) > 1 else 0.75
            score = v_wd1 + 4.0 * v_s300 - 10.0 * v_auc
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

    pg, ps, pa, pb = [], [], [], []
    with torch.no_grad():
        for st in range(0, len(te_idx), 128):
            b = _make_batch(te_idx[st : st + 128])
            if is_deepening_net:
                gp, _, _, _, _, sl, al, bt = model(b, return_warp=True)
                pa.append(al.cpu().numpy())
                pb.append(bt.cpu().numpy())
            else:
                gp, _, _, _, _, sl = model(b)
                pa.append(np.full(len(gp), np.nan, dtype=np.float32))
                pb.append(np.full(len(gp), np.nan, dtype=np.float32))
            pg.append(gp.cpu().numpy())
            ps.append(F.softmax(sl, dim=-1).cpu().numpy())

    wall_sec = float(time.perf_counter() - t0)
    peak_vram_mb = float(torch.cuda.max_memory_allocated(device) / (1024 ** 2)) if device.type == "cuda" else 0.0
    return {
        "g_te": np.concatenate(pg, axis=0).astype(np.float32),
        "stab_te": np.concatenate(ps, axis=0).astype(np.float32),
        "alpha_te": np.concatenate(pa, axis=0).astype(np.float32),
        "beta_te": np.concatenate(pb, axis=0).astype(np.float32),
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


def fit_linear_scale_and_predict(m04, u_phdos, y_phdos, tr_idx, te_idx):
    cdf_tr = np.cumsum(y_phdos[tr_idx] * m04.DW_CM1, axis=1)
    opt_a = minimize_scalar(
        lambda a: float(np.mean(np.sum(np.abs(np.cumsum(m04.scale_phdos_np(u_phdos[tr_idx], a) * m04.DW_CM1, axis=1) - cdf_tr), axis=1) * m04.DW_CM1)),
        bounds=(0.85, 1.28),
        method="bounded",
    )
    alpha = float(opt_a.x)
    g_te = m04.scale_phdos_np(u_phdos[te_idx], alpha)
    return g_te, np.full(len(te_idx), alpha, dtype=np.float32)


def fit_lgbm_and_predict(m04, full_X, u_phdos, y_phdos, df_all, tr_idx, te_idx, seed=42):
    g_lgb, sp_lgb, preds = m04.run_delta_lgbm(tr_idx, te_idx, full_X, u_phdos, y_phdos, df_all, seed=seed)
    alpha_lgb = np.clip(preds["reg_alpha"].predict(full_X[te_idx]), 0.7, 1.4).astype(np.float32)
    return g_lgb.astype(np.float32), sp_lgb.astype(np.float32), alpha_lgb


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


def run_pilot(args, m04, m06, device):
    t_load0 = time.perf_counter()
    d = m06.load_common_data(m04, args.data_dir, args.priors_dir, "chgnet")
    load_sec = float(time.perf_counter() - t_load0)
    print(f"[Pilot] Loaded chgnet common data (N={len(d['all_mp_ids'])}) in {load_sec:.2f}s")

    splits = d["splits"]
    id_to_idx = d["id_to_idx"]
    tr_idx = np.array([id_to_idx[m] for m in splits["protocol_chemsys_5fold"]["fold_0"]["train"] if m in id_to_idx], dtype=int)
    te_idx = np.array([id_to_idx[m] for m in splits["protocol_chemsys_5fold"]["fold_0"]["test"] if m in id_to_idx], dtype=int)
    df_te = d["df_all"].iloc[te_idx].reset_index(drop=True)

    run_specs = [
        ("SDN_Scale", dict(use_log_resid=False, scale_only=True, wide_scale=False)),
        ("SDN_Scale_Wide", dict(use_log_resid=False, scale_only=True, wide_scale=True)),
        ("SDN_Full", dict(use_log_resid=True, scale_only=False, wide_scale=False)),
    ]

    pilot_stats = {"load_sec": load_sec, "env": env_metadata(device), "runs": []}
    for mname, kw in run_specs:
        res = train_deepening_model(
            m04, m06,
            lambda kw_=kw: DeepeningSpectroDeltaNet(m04, m06, cue_dim=d["full_X"].shape[1], **kw_),
            tr_idx, te_idx, d["all_mp_ids"], d["graphs"], d["struct_X"], d["full_X"], d["soft_X"],
            d["u_phdos"], d["y_phdos"], d["y_stab"], device, epochs=args.epochs, seed=42, is_deepening_net=True,
        )
        met, _, _ = m04.phdos_metrics(res["g_te"], d["y_phdos"][te_idx], df_te)
        met.update(m04.stability_metrics(res["stab_te"], d["y_stab"][te_idx]))
        al = res["alpha_te"]
        sat_hi = int(np.sum(al >= (2.195 if kw["wide_scale"] else 1.345)))
        sat_lo = int(np.sum(al <= (0.456 if kw["wide_scale"] else 0.655)))
        info = {
            "model": mname, "best_epoch": res["best_epoch"], "wall_sec": round(res["wall_sec"], 2),
            "peak_vram_mb": round(res["peak_vram_mb"], 1),
            "wd1": round(met["phdos_wd1_cm1"], 3), "f300_rf": round(met["F300_rf_mae_mev"], 3),
            "s300_rf": round(met["S300_rf_mae"], 3), "auroc": round(met["stab_bin_auroc"], 3),
            "alpha_min": round(float(al.min()), 4), "alpha_med": round(float(np.median(al)), 4),
            "alpha_max": round(float(al.max()), 4), "sat_lo": sat_lo, "sat_hi": sat_hi,
        }
        pilot_stats["runs"].append(info)
        print(f"  [Pilot fold_0] {mname:15s}: time={info['wall_sec']:5.1f}s VRAM={info['peak_vram_mb']:5.1f}MB ep={info['best_epoch']:3d} | WD1={info['wd1']:.2f} F300={info['f300_rf']:.2f} S300={info['s300_rf']:.3f} | alpha=[{info['alpha_min']:.3f}, med={info['alpha_med']:.3f}, {info['alpha_max']:.3f}] sat_hi={sat_hi}/{len(al)}")

    # Compare SDN_Full fold_0 vs frozen results_5fold_chgnet.csv if present
    frozen_csv = os.path.join(os.path.dirname(args.priors_dir), "results_5fold_chgnet.csv")
    if os.path.exists(frozen_csv):
        fc = pd.read_csv(frozen_csv)
        row = fc[(fc["protocol"] == "protocol_chemsys_5fold") & (fc["fold"] == "fold_0") & (fc["model"] == "Ours_SpectroDeltaNetV1_chgnet")]
        if len(row):
            r0 = row.iloc[0]
            pilot_stats["frozen_fold0_ref"] = {
                "wd1": float(r0["phdos_wd1_cm1"]), "f300_rf": float(r0["F300_rf_mae_mev"]), "s300_rf": float(r0["S300_rf_mae"]),
            }
            print(f"  [Frozen Reference fold_0] SDN_Full: WD1={r0['phdos_wd1_cm1']:.2f} F300={r0['F300_rf_mae_mev']:.2f} S300={r0['S300_rf_mae']:.3f}")

    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, "pilot_smoke_summary.json"), "w", encoding="utf-8") as f:
        json.dump(pilot_stats, f, indent=2)
    print("COMPLETED TASK: pilot")


def run_backbone_production(args, m04, m06, bb: str, device):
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

    # ------------------------------------------------------------------
    # PART 1: protocol_chemsys_5fold (1,884 dev crystals)
    # ------------------------------------------------------------------
    cs_models = [
        ("SDN_Scale", dict(use_log_resid=False, scale_only=True, wide_scale=False)),
        ("SDN_Scale_Wide", dict(use_log_resid=False, scale_only=True, wide_scale=True)),
        ("SDN_Warp", dict(use_log_resid=False, scale_only=False, wide_scale=False)),
        ("SDN_Full", dict(use_log_resid=True, scale_only=False, wide_scale=False)),
    ]
    cs_order = []
    oof_lin, oof_a_lin = {}, {}
    oof_lgb, oof_a_lgb, oof_sp_lgb = {}, {}, {}
    oof_nn = {m: {} for m, _ in cs_models}

    for fi in range(5):
        fname = f"fold_{fi}"
        tr_idx = np.array([id_to_idx[m] for m in splits["protocol_chemsys_5fold"][fname]["train"] if m in id_to_idx], dtype=int)
        te_idx = np.array([id_to_idx[m] for m in splits["protocol_chemsys_5fold"][fname]["test"] if m in id_to_idx], dtype=int)
        cs_order.extend(te_idx.tolist())
        df_te = df_all.iloc[te_idx].reset_index(drop=True)

        g_lin, a_lin = fit_linear_scale_and_predict(m04, u_phdos, y_phdos, tr_idx, te_idx)
        g_lgb, sp_lgb, a_lgb = fit_lgbm_and_predict(m04, full_X, u_phdos, y_phdos, df_all, tr_idx, te_idx, seed=42)
        for k, idx in enumerate(te_idx):
            oof_lin[int(idx)] = g_lin[k]
            oof_a_lin[int(idx)] = a_lin[k]
            oof_lgb[int(idx)] = g_lgb[k]
            oof_a_lgb[int(idx)] = a_lgb[k]
            oof_sp_lgb[int(idx)] = sp_lgb[k]

        m_lgb, _, _ = m04.phdos_metrics(g_lgb, y_phdos[te_idx], df_te)
        meta["chemsys_5fold"].append({
            "fold": fname, "model": "LightGBM", "n_train": int(len(tr_idx)), "n_test": int(len(te_idx)),
            "wd1": float(m_lgb["phdos_wd1_cm1"]), "f300_rf": float(m_lgb["F300_rf_mae_mev"]), "s300_rf": float(m_lgb["S300_rf_mae"]),
        })

        for mname, kw in cs_models:
            res = train_deepening_model(
                m04, m06,
                lambda kw_=kw: DeepeningSpectroDeltaNet(m04, m06, cue_dim=full_X.shape[1], **kw_),
                tr_idx, te_idx, all_mp_ids, graphs, struct_X, full_X, soft_X,
                u_phdos, y_phdos, y_stab, device, epochs=args.epochs, seed=42, is_deepening_net=True,
            )
            ckpt_p = os.path.join(ckpt_dir, f"{bb}_chemsys_{mname}_{fname}.pt")
            torch.save({
                "state_dict": res["best_state"], "fit_idx": res["fit_idx"], "val_idx": res["val_idx"],
                "te_idx": res["te_idx"], "best_epoch": res["best_epoch"], "best_val_score": res["best_val_score"],
            }, ckpt_p)
            for k, idx in enumerate(te_idx):
                oof_nn[mname][int(idx)] = (res["g_te"][k], res["alpha_te"][k], res["beta_te"][k], res["stab_te"][k])
            met, _, _ = m04.phdos_metrics(res["g_te"], y_phdos[te_idx], df_te)
            met.update(m04.stability_metrics(res["stab_te"], y_stab[te_idx]))
            meta["chemsys_5fold"].append({
                "fold": fname, "model": mname, "seed": 42, "n_train": int(len(tr_idx)), "n_test": int(len(te_idx)),
                "best_epoch": res["best_epoch"], "wall_sec": round(res["wall_sec"], 2), "peak_vram_mb": round(res["peak_vram_mb"], 1),
                "wd1": float(met["phdos_wd1_cm1"]), "f300_rf": float(met["F300_rf_mae_mev"]), "s300_rf": float(met["S300_rf_mae"]),
                "auroc": float(met["stab_bin_auroc"]), "ckpt": os.path.relpath(ckpt_p, args.out_dir),
            })
            print(f"  [{bb}] {fname} {mname:15s}: WD1={met['phdos_wd1_cm1']:.2f} F300={met['F300_rf_mae_mev']:.2f} S300={met['S300_rf_mae']:.3f} ep={res['best_epoch']:3d} ({res['wall_sec']:.1f}s)", flush=True)

    cs_sorted = sorted(cs_order)
    fold_of_idx = {}
    for fi in range(5):
        fn = f"fold_{fi}"
        for m in splits["protocol_chemsys_5fold"][fn]["test"]:
            if m in id_to_idx:
                fold_of_idx[id_to_idx[m]] = fn

    cs_npz = {
        "real_frequencies": df_all.iloc[cs_sorted]["phonon_stability_class"].to_numpy() == "real_frequencies",
        "mp_ids": np.array([all_mp_ids[i] for i in cs_sorted]),
        "chemsys": np.array([df_all.iloc[i]["chemsys"] for i in cs_sorted]),
        "folds": np.array([fold_of_idx[i] for i in cs_sorted]),
        "bin_centers_cm1": m04.BIN_CENTERS.astype(np.float64),
        "g_dft": np.stack([y_phdos[i] for i in cs_sorted], axis=0).astype(np.float32),
        "g_raw": np.stack([u_phdos[i] for i in cs_sorted], axis=0).astype(np.float32),
        "g_lin": np.stack([oof_lin[i] for i in cs_sorted], axis=0).astype(np.float32),
        "alpha_lin": np.array([oof_a_lin[i] for i in cs_sorted], dtype=np.float32),
        "g_lgbm": np.stack([oof_lgb[i] for i in cs_sorted], axis=0).astype(np.float32),
        "alpha_lgbm": np.array([oof_a_lgb[i] for i in cs_sorted], dtype=np.float32),
        "stab_prob_lgbm": np.stack([oof_sp_lgb[i] for i in cs_sorted], axis=0).astype(np.float32),
    }
    for mname, _ in cs_models:
        cs_npz[f"g_{mname}"] = np.stack([oof_nn[mname][i][0] for i in cs_sorted], axis=0).astype(np.float32)
        cs_npz[f"alpha_{mname}"] = np.array([oof_nn[mname][i][1] for i in cs_sorted], dtype=np.float32)
        cs_npz[f"beta_{mname}"] = np.array([oof_nn[mname][i][2] for i in cs_sorted], dtype=np.float32)
        cs_npz[f"stab_prob_{mname}"] = np.stack([oof_nn[mname][i][3] for i in cs_sorted], axis=0).astype(np.float32)
    np.savez_compressed(os.path.join(args.out_dir, f"deepening_chemsys_{bb}.npz"), **cs_npz)

    # ------------------------------------------------------------------
    # PART 2: tr_no_janaf (N_train=1,711 dedicated JANAF leave-chemsys-out)
    # ------------------------------------------------------------------
    split_path = os.path.join(args.data_dir, "janaf_split.csv")
    if not os.path.isfile(split_path):
        split_path = os.path.join(args.data_dir, "nist_janaf_matched.csv")
    df_janaf = pd.read_csv(split_path, usecols=["mp_id", "chemsys"])
    janaf_cs = set(df_janaf["chemsys"])
    janaf_ids = [m for m in df_janaf["mp_id"] if m in id_to_idx]
    tr_nj = np.array([i for i, cs in enumerate(df_all["chemsys"]) if (cs not in janaf_cs) and (not df_all.iloc[i]["is_high_id_ood"])], dtype=int)
    te_j = np.array([id_to_idx[m] for m in janaf_ids], dtype=int)
    assert len(set(df_all.iloc[tr_nj]["chemsys"]) & set(df_all.iloc[te_j]["chemsys"])) == 0, "JANAF chemsys leak!"

    g_j_lin, a_j_lin = fit_linear_scale_and_predict(m04, u_phdos, y_phdos, tr_nj, te_j)
    g_j_lgb, _, a_j_lgb = fit_lgbm_and_predict(m04, full_X, u_phdos, y_phdos, df_all, tr_nj, te_j, seed=42)

    janaf_npz = {
        "mp_ids": np.array([all_mp_ids[i] for i in te_j]),
        "chemsys": np.array([df_all.iloc[i]["chemsys"] for i in te_j]),
        "tr_no_janaf_mp_ids": np.array([all_mp_ids[i] for i in tr_nj]),
        "bin_centers_cm1": m04.BIN_CENTERS.astype(np.float64),
        "g_dft": y_phdos[te_j].astype(np.float32),
        "g_raw": u_phdos[te_j].astype(np.float32),
        "g_lin": g_j_lin.astype(np.float32),
        "alpha_lin": a_j_lin,
        "g_lgbm": g_j_lgb.astype(np.float32),
        "alpha_lgbm": a_j_lgb,
    }

    j_models = [
        ("SDN_Scale", dict(use_log_resid=False, scale_only=True, wide_scale=False)),
        ("SDN_Scale_Wide", dict(use_log_resid=False, scale_only=True, wide_scale=True)),
        ("SDN_Warp", dict(use_log_resid=False, scale_only=False, wide_scale=False)),
        ("SDN_Full", dict(use_log_resid=True, scale_only=False, wide_scale=False)),
    ]
    for mname, kw in j_models:
        res = train_deepening_model(
            m04, m06,
            lambda kw_=kw: DeepeningSpectroDeltaNet(m04, m06, cue_dim=full_X.shape[1], **kw_),
            tr_nj, te_j, all_mp_ids, graphs, struct_X, full_X, soft_X,
            u_phdos, y_phdos, y_stab, device, epochs=args.epochs, seed=42, is_deepening_net=True,
        )
        ckpt_p = os.path.join(ckpt_dir, f"{bb}_janaf_{mname}.pt")
        torch.save({
            "state_dict": res["best_state"], "fit_idx": res["fit_idx"], "val_idx": res["val_idx"],
            "te_idx": res["te_idx"], "best_epoch": res["best_epoch"], "best_val_score": res["best_val_score"],
        }, ckpt_p)
        janaf_npz[f"g_{mname}"] = res["g_te"]
        janaf_npz[f"alpha_{mname}"] = res["alpha_te"]
        janaf_npz[f"beta_{mname}"] = res["beta_te"]
        meta["janaf"].append({
            "model": mname, "seed": 42, "n_train": int(len(tr_nj)), "n_test": int(len(te_j)),
            "best_epoch": res["best_epoch"], "wall_sec": round(res["wall_sec"], 2), "peak_vram_mb": round(res["peak_vram_mb"], 1),
            "ckpt": os.path.relpath(ckpt_p, args.out_dir),
        })
        print(f"  [{bb}] JANAF tr_no_janaf {mname:15s}: ep={res['best_epoch']:3d} ({res['wall_sec']:.1f}s)", flush=True)

    np.savez_compressed(os.path.join(args.out_dir, f"deepening_janaf_{bb}.npz"), **janaf_npz)

    # Also train Direct3D_Wide (hid=156) under mace_mpa0 task (1 model -> 23+23+24 = 70 models)
    if bb == "mace_mpa0":
        res_d3 = train_deepening_model(
            m04, m06,
            lambda: m06.Direct3DGNNControl(m04, hid=156, n_layers=4, tab_struct_dim=struct_X.shape[1]),
            tr_nj, te_j, all_mp_ids, graphs, struct_X, full_X, soft_X,
            u_phdos, y_phdos, y_stab, device, epochs=args.epochs, seed=42, is_deepening_net=False,
        )
        ckpt_d3 = os.path.join(ckpt_dir, "direct3d_wide_janaf.pt")
        torch.save({
            "state_dict": res_d3["best_state"], "fit_idx": res_d3["fit_idx"], "val_idx": res_d3["val_idx"],
            "te_idx": res_d3["te_idx"], "best_epoch": res_d3["best_epoch"], "best_val_score": res_d3["best_val_score"],
        }, ckpt_d3)
        np.savez_compressed(
            os.path.join(args.out_dir, "deepening_janaf_direct_wide.npz"),
            mp_ids=np.array([all_mp_ids[i] for i in te_j]),
            chemsys=np.array([df_all.iloc[i]["chemsys"] for i in te_j]),
            bin_centers_cm1=m04.BIN_CENTERS.astype(np.float64),
            g_direct_wide=res_d3["g_te"],
        )
        meta["janaf"].append({
            "model": "Direct3D_Wide", "seed": 42, "n_train": int(len(tr_nj)), "n_test": int(len(te_j)),
            "best_epoch": res_d3["best_epoch"], "wall_sec": round(res_d3["wall_sec"], 2), "peak_vram_mb": round(res_d3["peak_vram_mb"], 1),
            "n_params": res_d3["n_params"], "ckpt": os.path.relpath(ckpt_d3, args.out_dir),
        })
        print(f"  [Direct3D_Wide] JANAF tr_no_janaf: params={res_d3['n_params']:,} ep={res_d3['best_epoch']:3d} ({res_d3['wall_sec']:.1f}s)", flush=True)

    with open(os.path.join(args.out_dir, f"train_meta_{bb}.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"COMPLETED TASK: {bb}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=["pilot", "chgnet", "mace_mp0", "mace_mpa0"])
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
    print(f"=== Stage-2 Deepening Task={args.task} device={device} ===")

    verify_forward_pass(m04, m06, device)
    if args.task == "pilot":
        run_pilot(args, m04, m06, device)
    else:
        run_backbone_production(args, m04, m06, args.task, device)


if __name__ == "__main__":
    main()
