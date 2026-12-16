"""Stage-2 Journal-Grade Experimental Closure Benchmark:
  - Upgraded SpectroDeltaNet-v1 (multi-scale 1D conv spectral encoder + smooth frequency warp +
    dilated residual conv + density-conserving softmax + differentiable Bose-Einstein layer +
    low-frequency acoustic + non-linear soft-mode skip-fusion dynamic stability head with class-balanced Focal loss)
  - Supports 5 parallel GPU tasks under identical common denominator (N_common >= 2,040):
      * mp0_full         : MACE-MP-0 5-fold (random/chemsys/unseen_el) + high_id_ood + OOF Petretto and external force sets +
                           NIST-JANAF + 3-seed stability + 6 component ablations + RTX 4090 profiling
      * mpa0_full        : MACE-MPA-0 5-fold + high_id_ood + OOF Petretto and external force sets + NIST-JANAF + 3-seed +
                           no_virial_stress ablation + parameter count
      * chgnet_full      : CHGNet-0.3.0 5-fold + high_id_ood + OOF Petretto and external force sets + NIST-JANAF + 3-seed
      * direct_gnn_parity: Canonical Direct-3D-GNN (hid=128) + Parameter-Parity Direct-3D-GNN-Wide
                           (matched trainable params within +-3% of SpectroDeltaNet-v1)
      * tab_baselines    : B0 (Bartel-SISSO), B1 (Raw 3 uMLIPs), B2 (LinearScale 3 uMLIPs),
                           B4 (Physics-Delta-LGBM 3 uMLIPs, 1-seed + 3-seed) across all protocols & OOF external sets.
"""

import argparse
import gzip
import importlib.util
import json
import os
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import minimize_scalar
from scipy.stats import spearmanr
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.preprocessing import StandardScaler


def load_mod04(scripts_dir: str):
    spec = importlib.util.spec_from_file_location("m04", os.path.join(scripts_dir, "04_stage1_fast_probe.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class UpgradedSpectroDeltaNet(nn.Module):
    """SpectroDeltaNet-v1 with multi-scale spectral refinement, optional ablations, and
    soft-mode skip-fusion dynamic stability branch."""

    def __init__(
        self,
        m04,
        hid: int = 128,
        n_layers: int = 4,
        cue_dim: int = 37,
        use_warp: bool = True,
        use_log_resid: bool = True,
        use_3d_graph: bool = True,
        use_stab_upgrade: bool = True,
    ):
        super().__init__()
        self.m04 = m04
        self.use_warp = use_warp
        self.use_log_resid = use_log_resid
        self.use_3d_graph = use_3d_graph
        self.use_stab_upgrade = use_stab_upgrade
        self.dw = m04.DW_CM1
        self.n_bins = m04.N_BINS

        if use_3d_graph:
            self.encoder = m04.CrystalGraphEncoder(hid=hid, n_layers=n_layers)
            graph_dim = 2 * hid
        else:
            self.encoder = None
            graph_dim = 0

        # Multi-scale 1D spectral encoder
        self.spec_cnn = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=7, padding=3), nn.SiLU(),
            nn.Conv1d(32, 64, kernel_size=5, stride=2, padding=2), nn.SiLU(),
            nn.Conv1d(64, 96, kernel_size=5, stride=2, padding=2), nn.SiLU(),
            nn.AdaptiveAvgPool1d(8),
            nn.Flatten(),
            nn.Linear(96 * 8, hid), nn.SiLU(), nn.LayerNorm(hid),
        )
        self.cue_mlp = nn.Sequential(
            nn.Linear(cue_dim, hid), nn.SiLU(), nn.LayerNorm(hid),
        )
        fused_dim = graph_dim + hid + hid

        # Smooth frequency warp head
        self.warp_head = nn.Sequential(
            nn.Linear(fused_dim, 128), nn.SiLU(),
            nn.Linear(128, 2),
        )
        nn.init.zeros_(self.warp_head[-1].weight)
        nn.init.zeros_(self.warp_head[-1].bias)

        # Multi-scale dilated residual decoder
        self.ctx_to_bins = nn.Sequential(
            nn.Linear(fused_dim, 256), nn.SiLU(), nn.Dropout(0.1),
            nn.Linear(256, self.n_bins),
        )
        self.refine_conv = nn.Sequential(
            nn.Conv1d(2, 40, kernel_size=9, padding=4), nn.SiLU(),
            nn.Conv1d(40, 40, kernel_size=5, padding=4, dilation=2), nn.SiLU(),
            nn.Conv1d(40, 1, kernel_size=5, padding=2),
        )
        nn.init.zeros_(self.refine_conv[-1].weight)
        nn.init.zeros_(self.refine_conv[-1].bias)

        # Dynamic stability branch
        if use_stab_upgrade:
            # 16 low-freq PhDOS bins [0..200 cm^-1] + 8 soft-mode mechanical cues -> 64
            self.soft_mlp = nn.Sequential(
                nn.Linear(16 + 8, 64), nn.SiLU(), nn.LayerNorm(64),
                nn.Linear(64, 64), nn.SiLU(),
            )
            self.stab_head = nn.Sequential(
                nn.Linear(fused_dim + 64, 160), nn.SiLU(), nn.Dropout(0.15),
                nn.Linear(160, 96), nn.SiLU(),
                nn.Linear(96, len(m04.STAB_CLASSES)),
            )
        else:
            self.stab_head = nn.Sequential(
                nn.Linear(fused_dim, 128), nn.SiLU(), nn.Dropout(0.1),
                nn.Linear(128, len(m04.STAB_CLASSES)),
            )

        self.be = m04.BoseEinsteinLayer()
        self.register_buffer("grid_u", torch.linspace(0.0, 1.0, self.n_bins))

    def warp_phdos(self, g_prior: torch.Tensor, warp_raw: torch.Tensor) -> torch.Tensor:
        alpha = 1.0 + 0.35 * torch.tanh(warp_raw[:, 0:1])
        beta = 0.18 * torch.tanh(warp_raw[:, 1:2])
        u = self.grid_u.unsqueeze(0)
        u_src = u / alpha + beta * (u ** 2)
        x_grid = 2.0 * u_src - 1.0
        y_grid = torch.zeros_like(x_grid)
        grid = torch.stack([x_grid, y_grid], dim=-1).unsqueeze(1)
        inp = g_prior.unsqueeze(1).unsqueeze(2)
        warped = F.grid_sample(inp, grid, mode="bilinear", padding_mode="zeros", align_corners=True)
        warped = torch.clamp(warped.squeeze(1).squeeze(1), min=0.0)
        area = torch.sum(warped, dim=-1, keepdim=True) * self.dw
        return warped / torch.clamp(area, min=1e-8)

    def forward(self, batch):
        parts = []
        if self.use_3d_graph:
            g_emb = self.encoder(
                batch["z"], batch["x"], batch["edge_index"], batch["edge_dist"],
                batch["edge_den"], batch["edge_inv_sqrt_mu"], batch["batch_idx"], batch["n_graphs"],
            )
            parts.append(g_emb)
        g_prior = batch["u_phdos"]
        sp_emb = self.spec_cnn(torch.log1p(g_prior * 1000.0).unsqueeze(1))
        c_emb = self.cue_mlp(batch["full_feat"])
        parts.extend([sp_emb, c_emb])
        fused = torch.cat(parts, dim=-1)

        g_base = self.warp_phdos(g_prior, self.warp_head(fused)) if self.use_warp else g_prior

        if self.use_log_resid:
            base_log = torch.log(g_base * self.dw + 1e-6)
            ctx_delta = self.ctx_to_bins(fused)
            conv_in = torch.stack([base_log / 10.0, ctx_delta], dim=1)
            delta_eta = self.refine_conv(conv_in).squeeze(1) + 0.3 * ctx_delta
            g_pred = F.softmax(base_log + delta_eta, dim=-1) / self.dw
        else:
            # Pure frequency warp preserves exact non-negativity and normalization
            g_pred = g_base

        F_mev, S_j, Cv_j, w1 = self.be(g_pred)

        if self.use_stab_upgrade:
            low_dos = torch.log1p(g_prior[:, :16] * 1000.0)
            sm_in = torch.cat([low_dos, batch["soft_feat"]], dim=-1)
            sm_emb = self.soft_mlp(sm_in)
            stab_logits = self.stab_head(torch.cat([fused, sm_emb], dim=-1))
        else:
            stab_logits = self.stab_head(fused)

        return g_pred, F_mev, S_j, Cv_j, w1, stab_logits


class Direct3DGNNControl(nn.Module):
    """Canonical and Parameter-Parity Wide Direct 3D-GNN without uMLIP prior."""

    def __init__(self, m04, hid: int = 128, n_layers: int = 4, tab_struct_dim: int = 22):
        super().__init__()
        self.dw = m04.DW_CM1
        self.encoder = m04.CrystalGraphEncoder(hid=hid, n_layers=n_layers)
        self.struct_mlp = nn.Sequential(nn.Linear(tab_struct_dim, hid), nn.SiLU(), nn.LayerNorm(hid))
        in_dim = 3 * hid
        self.dos_head = nn.Sequential(
            nn.Linear(in_dim, 2 * hid), nn.SiLU(), nn.Dropout(0.1),
            nn.Linear(2 * hid, 2 * hid), nn.SiLU(),
            nn.Linear(2 * hid, m04.N_BINS),
        )
        self.stab_head = nn.Sequential(
            nn.Linear(in_dim, hid), nn.SiLU(), nn.Dropout(0.1),
            nn.Linear(hid, len(m04.STAB_CLASSES)),
        )
        self.be = m04.BoseEinsteinLayer()

    def forward(self, batch):
        g_emb = self.encoder(
            batch["z"], batch["x"], batch["edge_index"], batch["edge_dist"],
            batch["edge_den"], batch["edge_inv_sqrt_mu"], batch["batch_idx"], batch["n_graphs"],
        )
        s_emb = self.struct_mlp(batch["struct_feat"])
        feat = torch.cat([g_emb, s_emb], dim=-1)
        g_pred = F.softmax(self.dos_head(feat), dim=-1) / self.dw
        F_mev, S_j, Cv_j, w1 = self.be(g_pred)
        stab_logits = self.stab_head(feat)
        return g_pred, F_mev, S_j, Cv_j, w1, stab_logits


def focal_cross_entropy(logits: torch.Tensor, targets: torch.Tensor, class_weights: torch.Tensor = None, gamma: float = 1.5):
    ce = F.cross_entropy(logits, targets, weight=class_weights, reduction="none")
    pt = torch.exp(-F.cross_entropy(logits, targets, reduction="none"))
    return torch.mean(((1.0 - pt) ** gamma) * ce)


def build_soft_features(df_tab: pd.DataFrame) -> np.ndarray:
    """8 non-linear soft-mode mechanical cues from pre-DFT + uMLIP output."""
    u_min = df_tab["u_min_freq_thz"].to_numpy(dtype=np.float32)
    neg_mag = np.log1p(np.maximum(0.0, -u_min)).astype(np.float32)
    ind_01 = (u_min < -0.1).astype(np.float32)
    ind_05 = (u_min < -0.5).astype(np.float32)
    im_frac = df_tab["u_imag_dos_frac"].to_numpy(dtype=np.float32)
    p_gpa = (df_tab["u_pressure_gpa"].to_numpy(dtype=np.float32) / 10.0)
    aniso = (df_tab["u_stress_aniso_gpa"].to_numpy(dtype=np.float32) / 10.0)
    fmax = np.log1p(df_tab["u_fmax_unpert"].to_numpy(dtype=np.float32))
    return np.stack([np.clip(u_min, -10.0, 5.0), neg_mag, ind_01, ind_05, im_frac, p_gpa, aniso, fmax], axis=1)


def train_and_eval_model(
    m04,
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
    use_thermo_loss: bool = True,
    use_focal_stab: bool = True,
    stab_loss_w: float = 0.55,
    extra_eval_indices: list = None,
):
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

    # Inverse-sqrt class weights computed on fit_idx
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
            if use_thermo_loss:
                loss_th = (
                    F.smooth_l1_loss(F_p, F_t, beta=5.0) / 10.0
                    + F.smooth_l1_loss(S_p, S_t, beta=1.0) / 5.0
                    + F.smooth_l1_loss(Cv_p, Cv_t, beta=0.5) / 5.0
                )
            else:
                loss_th = 0.0

            if use_focal_stab:
                loss_stab = focal_cross_entropy(stab_logits, b["y_stab"], class_weights=cw_t, gamma=1.5)
            else:
                loss_stab = F.cross_entropy(stab_logits, b["y_stab"])

            loss = 1.5 * loss_wd1 + 1.0 * loss_l1 + 0.65 * loss_th + stab_loss_w * loss_stab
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
            score = v_wd1 + 4.0 * v_s300 - (10.0 * v_auc if use_focal_stab else 0.0)
            if score < best_score:
                best_score = score
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                bad = 0
            else:
                bad += 1
                if bad >= patience:
                    break

    model.load_state_dict(best_state)
    model.eval()

    def _predict(idxs):
        pg, ps = [], []
        with torch.no_grad():
            for st in range(0, len(idxs), 128):
                b = _make_batch(idxs[st : st + 128])
                gp, _, _, _, _, sl = model(b)
                pg.append(gp.cpu().numpy())
                ps.append(F.softmax(sl, dim=-1).cpu().numpy())
        return np.concatenate(pg, axis=0), np.concatenate(ps, axis=0)

    g_te, stab_te = _predict(te_idx)
    extra_preds = {}
    if extra_eval_indices:
        for name, e_idx in extra_eval_indices:
            if len(e_idx) > 0:
                extra_preds[name] = _predict(e_idx)
    return g_te, stab_te, extra_preds, n_params, model, _make_batch


def eval_record(m04, protocol, fold_name, seed, model_name, g_pred, stab_prob, te_idx, df_all, y_phdos, y_stab, n_params=0, extra_meta=None):
    df_te = df_all.iloc[te_idx].reset_index(drop=True)
    m, _, _ = m04.phdos_metrics(g_pred, y_phdos[te_idx], df_te)
    if stab_prob is not None:
        m.update(m04.stability_metrics(stab_prob, y_stab[te_idx]))
    rec = {
        "protocol": protocol,
        "fold": fold_name,
        "seed": seed,
        "model": model_name,
        "n_params": int(n_params),
        **m,
    }
    if extra_meta:
        rec.update(extra_meta)
    return rec


def load_common_data(m04, data_dir: str, priors_dir: str, backbone: str):
    df_mp = pd.read_csv(os.path.join(data_dir, "mp_v12_meta.csv"))
    mp_npz = np.load(os.path.join(data_dir, "mp_v12_2102.npz"), allow_pickle=True)
    mp_dos_map = {str(m): mp_npz["phdos"][i] for i, m in enumerate(mp_npz["mp_ids"])}
    with gzip.open(os.path.join(data_dir, "mp_v12_poscars.json.gz"), "rt", encoding="utf-8") as f:
        poscars = json.load(f)["poscars"]
    with open(os.path.join(data_dir, "splits_frozen_v1.json"), "r", encoding="utf-8") as f:
        splits = json.load(f)

    df_u = pd.read_csv(os.path.join(priors_dir, f"umlip_{backbone}_full.csv"))
    uz = np.load(os.path.join(priors_dir, f"umlip_{backbone}_full_phdos.npz"), allow_pickle=True)
    u_dos_map = {str(m): uz["phdos"][i] for i, m in enumerate(uz["mp_ids"])}

    # Align to common intersection
    with open(os.path.join(priors_dir, "common_mp_ids.json"), "r", encoding="utf-8") as f:
        common_ids = set(json.load(f))

    df_all = df_mp[df_mp["mp_id"].isin(common_ids)].merge(df_u, on="mp_id", suffixes=("", "_dup")).sort_values("mp_id").reset_index(drop=True)
    all_mp_ids = df_all["mp_id"].tolist()
    id_to_idx = {m: i for i, m in enumerate(all_mp_ids)}
    y_phdos = np.stack([mp_dos_map[m] for m in all_mp_ids], axis=0)
    u_phdos = np.stack([u_dos_map[m] for m in all_mp_ids], axis=0)
    y_stab = np.array([m04.STAB_TO_IDX[c] for c in df_all["phonon_stability_class"]], dtype=np.int64)

    graphs, df_tab = m04.build_crystal_graphs_and_tab_features(df_all, poscars)
    struct_cols = [
        "nelements", "nsites", "v_atom", "density", "m_avg", "m_min", "m_max", "m_ratio",
        "en_mean", "en_std", "en_max_diff", "en_mean_bond", "en_max_bond", "ionicity_mean",
        "rad_mean", "min_bond_dist", "mean_bond_dist", "std_bond_dist", "mean_inv_sqrt_m",
        "harm_proxy", "sg_number", "has_mag_el",
    ]
    umlip_cols = [
        "u_pressure_gpa", "u_stress_aniso_gpa", "u_fmax_unpert", "u_energy_per_atom",
        "u_min_freq_thz", "u_max_freq_cm1", "u_imag_dos_frac", "u_w1_cm1", "u_w2_cm1",
        "u_w99_cm1", "u_F_300", "u_S_300", "u_Cv_300", "u_F_800", "u_S_800",
    ]
    full_cols = struct_cols + umlip_cols
    struct_X = np.nan_to_num(df_tab[struct_cols].to_numpy(dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    full_X = np.nan_to_num(df_tab[full_cols].to_numpy(dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    soft_X = build_soft_features(df_tab)
    stress_col_indices = [full_cols.index(c) for c in ("u_pressure_gpa", "u_stress_aniso_gpa", "u_fmax_unpert")]

    return {
        "df_all": df_all, "all_mp_ids": all_mp_ids, "id_to_idx": id_to_idx,
        "y_phdos": y_phdos, "u_phdos": u_phdos, "y_stab": y_stab,
        "graphs": graphs, "struct_X": struct_X, "full_X": full_X, "soft_X": soft_X,
        "stress_col_indices": stress_col_indices, "splits": splits,
    }


def eval_external_sets(m04, data_dir, probe_dir, all_mp_ids, id_to_idx, oof_chemsys_preds: dict, janaf_preds: dict, model_tag: str):
    """Evaluate full OOF Petretto DFPT, full OOF Han and Cheng force-set benchmark, and full leave-chemsys-out NIST-JANAF."""
    rows = []
    dw = m04.DW_CM1

    # 1. Full OOF Petretto & Loew
    df_pet = pd.read_csv(os.path.join(data_dir, "petretto_meta.csv")).set_index("mp_id")
    pet_npz = np.load(os.path.join(data_dir, "petretto_1521.npz"), allow_pickle=True)
    pet_dos = {str(m): pet_npz["phdos"][i] for i, m in enumerate(pet_npz["mp_ids"])}

    df_loew = pd.read_csv(os.path.join(probe_dir, "loew_pbe_computed.csv")).set_index("mp_id")
    lz = np.load(os.path.join(probe_dir, "loew_pbe_phdos.npz"), allow_pickle=True)
    loew_dos = {str(m): lz["phdos"][i] for i, m in enumerate(lz["mp_ids"])}

    oof_idxs = sorted(oof_chemsys_preds.keys())
    oof_g = np.stack([oof_chemsys_preds[i] for i in oof_idxs], axis=0)
    for ext_name, ext_df, ext_dos in [
        ("External_Petretto_ABINIT_DFPT_OOF", df_pet, pet_dos),
        ("External_Loew_VASP_PBE_OOF", df_loew, loew_dos),
    ]:
        pos, mids = [], []
        for k, idx in enumerate(oof_idxs):
            mid = all_mp_ids[idx]
            if mid in ext_dos and mid in ext_df.index and np.isfinite(ext_df.loc[mid, "S_300"]):
                pos.append(k)
                mids.append(mid)
        g_pred = oof_g[pos]
        g_true = np.stack([ext_dos[m] for m in mids], axis=0)
        s_true = np.array([ext_df.loc[m, "S_300"] for m in mids], dtype=np.float64)
        f_true = np.array([ext_df.loc[m, "F_300"] for m in mids], dtype=np.float64)
        th = m04.bose_einstein_np(g_pred)
        wd = float(np.mean(np.sum(np.abs(np.cumsum(g_pred * dw, axis=1) - np.cumsum(g_true * dw, axis=1)), axis=1) * dw))
        rows.append({
            "benchmark": ext_name, "model": model_tag, "N": len(mids), "phdos_wd1_cm1": wd,
            "F300_mae_mev": float(np.mean(np.abs(th["F_300"] - f_true)) / m04.J_PER_MEV),
            "S300_mae": float(np.mean(np.abs(th["S_300"] - s_true))),
            "S300_bias": float(np.mean(th["S_300"] - s_true)),
            "S300_spearman": float(spearmanr(th["S_300"], s_true).statistic),
        })

    # 2. NIST-JANAF Leave-Chemsys-Out
    df_janaf = pd.read_csv(os.path.join(data_dir, "nist_janaf_matched.csv"))
    j_ids = [m for m in df_janaf["mp_id"] if m in janaf_preds]
    j_sub = df_janaf.set_index("mp_id").loc[j_ids].reset_index()
    g_j = np.stack([janaf_preds[m] for m in j_ids], axis=0)
    for btag, mask in [
        ("NIST_JANAF_all_valid", np.isfinite(j_sub["S_exp_300"].to_numpy())),
        ("NIST_JANAF_nonmag_realfreq", np.isfinite(j_sub["S_exp_300"].to_numpy()) & (~j_sub["is_mag_or_hub"].to_numpy(dtype=bool)) & (j_sub["phonon_stability_class"].to_numpy() == "real_frequencies")),
    ]:
        th = m04.bose_einstein_np(g_j[mask])
        se = j_sub["S_exp_300"].to_numpy()[mask]
        g3 = j_sub["Gd_exp_300"].to_numpy()[mask] / m04.J_PER_MEV
        g5 = j_sub["Gd_exp_500"].to_numpy()[mask] / m04.J_PER_MEV
        g8 = j_sub["Gd_exp_800"].to_numpy()[mask] / m04.J_PER_MEV
        v5, v8 = np.isfinite(g5), np.isfinite(g8)
        rows.append({
            "benchmark": btag, "model": model_tag, "N": int(mask.sum()),
            "S300_mae": float(np.mean(np.abs(th["S_300"] - se))),
            "S300_bias": float(np.mean(th["S_300"] - se)),
            "S300_spearman": float(spearmanr(th["S_300"], se).statistic),
            "Gd300_mae_mev": float(np.mean(np.abs(th["Gd_300"] / m04.J_PER_MEV - g3))),
            "Gd500_mae_mev": float(np.mean(np.abs(th["Gd_500"][v5] / m04.J_PER_MEV - g5[v5]))),
            "Gd800_mae_mev": float(np.mean(np.abs(th["Gd_800"][v8] / m04.J_PER_MEV - g8[v8]))),
        })
    return rows


def run_nn_backbone(args, m04, backbone: str, device):
    d = load_common_data(m04, args.data_dir, args.priors_dir, backbone)
    df_all, all_mp_ids, id_to_idx = d["df_all"], d["all_mp_ids"], d["id_to_idx"]
    y_phdos, u_phdos, y_stab = d["y_phdos"], d["u_phdos"], d["y_stab"]
    graphs, struct_X, full_X, soft_X = d["graphs"], d["struct_X"], d["full_X"], d["soft_X"]
    splits = d["splits"]

    df_janaf = pd.read_csv(os.path.join(args.data_dir, "nist_janaf_matched.csv"))
    janaf_cs = set(df_janaf["chemsys"])
    janaf_ids = [m for m in df_janaf["mp_id"] if m in id_to_idx]
    tr_no_janaf = np.array([i for i, cs in enumerate(df_all["chemsys"]) if (cs not in janaf_cs) and (not df_all.iloc[i]["is_high_id_ood"])], dtype=int)
    te_janaf = np.array([id_to_idx[m] for m in janaf_ids], dtype=int)

    model_label = f"Ours_SpectroDeltaNetV1_{backbone}"
    main_rows, seed_rows, abl_rows, ext_rows = [], [], [], []
    oof_chemsys = {}
    oof_preds_df = []

    def _builder():
        return UpgradedSpectroDeltaNet(m04, hid=128, n_layers=4, cue_dim=full_X.shape[1])

    # 1. Full 5-fold (seed=42) across random, chemsys, unseen_element + high_id_ood
    for pname in ["protocol_random_5fold", "protocol_chemsys_5fold", "protocol_unseen_element_5fold"]:
        for fi in range(5):
            fname = f"fold_{fi}"
            tr_idx = np.array([id_to_idx[m] for m in splits[pname][fname]["train"] if m in id_to_idx], dtype=int)
            te_idx = np.array([id_to_idx[m] for m in splits[pname][fname]["test"] if m in id_to_idx], dtype=int)
            g_te, sp_te, _, n_params, model_obj, batch_fn = train_and_eval_model(
                m04, _builder, tr_idx, te_idx, all_mp_ids, graphs, struct_X, full_X, soft_X,
                u_phdos, y_phdos, y_stab, device, epochs=args.epochs, seed=42,
            )
            rec = eval_record(m04, pname, fname, 42, model_label, g_te, sp_te, te_idx, df_all, y_phdos, y_stab, n_params)
            main_rows.append(rec)
            print(f"  [{backbone}] {pname} {fname}: WD1={rec['phdos_wd1_cm1']:.2f} F300={rec['F300_rf_mae_mev']:.2f} S300={rec['S300_rf_mae']:.3f} StabAUC={rec['stab_bin_auroc']:.3f} 4clsF1={rec['stab_4cls_macro_f1']:.3f}", flush=True)
            if pname == "protocol_chemsys_5fold":
                for k, idx in enumerate(te_idx):
                    oof_chemsys[int(idx)] = g_te[k]
                th_o = m04.bose_einstein_np(g_te)
                th_r = m04.bose_einstein_np(u_phdos[te_idx])
                cdf_o = np.cumsum(g_te * m04.DW_CM1, axis=1)
                cdf_r = np.cumsum(u_phdos[te_idx] * m04.DW_CM1, axis=1)
                cdf_t = np.cumsum(y_phdos[te_idx] * m04.DW_CM1, axis=1)
                df_sub = df_all.iloc[te_idx].reset_index(drop=True)
                oof_preds_df.append(pd.DataFrame({
                    "mp_id": df_sub["mp_id"], "chemsys": df_sub["chemsys"], "fold": fname,
                    "stability_true": df_sub["phonon_stability_class"],
                    "stability_pred": [m04.STAB_CLASSES[c] for c in np.argmax(sp_te, axis=1)],
                    "prob_real_freq": sp_te[:, 0],
                    "has_nac": df_sub["has_nac"], "is_hubbard": df_sub["is_hubbard"],
                    "u_pressure_gpa": df_sub["u_pressure_gpa"],
                    "w1_true": th_o["w1"] * 0 + m04.bose_einstein_np(y_phdos[te_idx])["w1"],
                    "w1_raw": th_r["w1"], "w1_pred": th_o["w1"],
                    "S300_true": df_sub["S_300"], "S300_raw": th_r["S_300"], "S300_pred": th_o["S_300"],
                    "F300_true_mev": df_sub["F_300"] / m04.J_PER_MEV,
                    "F300_raw_mev": th_r["F_300"] / m04.J_PER_MEV,
                    "F300_pred_mev": th_o["F_300"] / m04.J_PER_MEV,
                    "wd1_raw": np.sum(np.abs(cdf_r - cdf_t), axis=1) * m04.DW_CM1,
                    "wd1_pred": np.sum(np.abs(cdf_o - cdf_t), axis=1) * m04.DW_CM1,
                }))

            # Hardware profiling on chemsys fold_0 for mp0_full
            if backbone == "mace_mp0" and pname == "protocol_chemsys_5fold" and fi == 0:
                prof = profile_inference(model_obj, batch_fn, te_idx, device, n_params, model_label)
                with open(os.path.join(args.out_dir, "hardware_profile_mp0.json"), "w", encoding="utf-8") as f:
                    json.dump(prof, f, indent=2)

    # High-ID OOD
    tr_hi = np.array([id_to_idx[m] for m in splits["protocol_high_id_ood"]["train"] if m in id_to_idx], dtype=int)
    te_hi = np.array([id_to_idx[m] for m in splits["protocol_high_id_ood"]["test"] if m in id_to_idx], dtype=int)
    g_hi, sp_hi, _, n_params, _, _ = train_and_eval_model(
        m04, _builder, tr_hi, te_hi, all_mp_ids, graphs, struct_X, full_X, soft_X,
        u_phdos, y_phdos, y_stab, device, epochs=args.epochs, seed=42,
    )
    main_rows.append(eval_record(m04, "protocol_high_id_ood", "holdout", 42, model_label, g_hi, sp_hi, te_hi, df_all, y_phdos, y_stab, n_params))

    # NIST-JANAF Leave-Chemsys-Out (seed=42)
    g_j42, _, _, _, _, _ = train_and_eval_model(
        m04, _builder, tr_no_janaf, te_janaf, all_mp_ids, graphs, struct_X, full_X, soft_X,
        u_phdos, y_phdos, y_stab, device, epochs=args.epochs, seed=42,
    )
    janaf_preds_42 = {all_mp_ids[idx]: g_j42[k] for k, idx in enumerate(te_janaf)}
    ext_rows.extend(eval_external_sets(m04, args.data_dir, args.probe_dir, all_mp_ids, id_to_idx, oof_chemsys, janaf_preds_42, model_label))

    # 2. Multi-seed stability (42, 123, 2025) on chemsys fold_0, unseen_element fold_0, high_id_ood
    for pname, fkey in [
        ("protocol_chemsys_5fold", "fold_0"),
        ("protocol_unseen_element_5fold", "fold_0"),
        ("protocol_high_id_ood", "holdout"),
    ]:
        if fkey == "holdout":
            tr_idx, te_idx = tr_hi, te_hi
        else:
            tr_idx = np.array([id_to_idx[m] for m in splits[pname][fkey]["train"] if m in id_to_idx], dtype=int)
            te_idx = np.array([id_to_idx[m] for m in splits[pname][fkey]["test"] if m in id_to_idx], dtype=int)
        ens_g, ens_sp = [], []
        for sd in [42, 123, 2025]:
            gs, sps, _, np_, _, _ = train_and_eval_model(
                m04, _builder, tr_idx, te_idx, all_mp_ids, graphs, struct_X, full_X, soft_X,
                u_phdos, y_phdos, y_stab, device, epochs=args.epochs, seed=sd,
            )
            ens_g.append(gs)
            ens_sp.append(sps)
            seed_rows.append(eval_record(m04, pname, fkey, sd, model_label, gs, sps, te_idx, df_all, y_phdos, y_stab, np_))
        # Separate 3-seed ensemble row (never mixed with single-seed rows!)
        g_ens = np.mean(ens_g, axis=0)
        g_ens = g_ens / (np.sum(g_ens, axis=1, keepdims=True) * m04.DW_CM1)
        sp_ens = np.mean(ens_sp, axis=0)
        seed_rows.append(eval_record(m04, pname, fkey, "ens_3seed", f"{model_label}_3SeedEns", g_ens, sp_ens, te_idx, df_all, y_phdos, y_stab, n_params))

    # 3. Component Ablations (5-fold chemsys + unseen_element for mp0_full; no_virial_stress for mpa0_full)
    abl_configs = []
    if backbone == "mace_mp0":
        abl_configs = [
            ("abl_no_warp", {"use_warp": False}, True, True, False),
            ("abl_no_log_resid", {"use_log_resid": False}, True, True, False),
            ("abl_no_virial_stress", {}, True, True, True),
            ("abl_no_be_thermo_loss", {}, False, True, False),
            ("abl_no_3d_graph", {"use_3d_graph": False}, True, True, False),
            ("abl_no_stab_upgrade", {"use_stab_upgrade": False}, True, False, False),
        ]
    elif backbone == "mace_mpa0":
        abl_configs = [("abl_no_virial_stress", {}, True, True, True)]

    for aname, m_kw, u_th, u_foc, zero_stress in abl_configs:
        fX = full_X.copy()
        sX = soft_X.copy()
        if zero_stress:
            fX[:, d["stress_col_indices"]] = 0.0
            sX[:, 5:] = 0.0
        def _ab_builder(kw=m_kw):
            return UpgradedSpectroDeltaNet(m04, hid=128, n_layers=4, cue_dim=full_X.shape[1], **kw)
        for pname in ["protocol_chemsys_5fold", "protocol_unseen_element_5fold"]:
            for fi in range(5):
                fname = f"fold_{fi}"
                tr_idx = np.array([id_to_idx[m] for m in splits[pname][fname]["train"] if m in id_to_idx], dtype=int)
                te_idx = np.array([id_to_idx[m] for m in splits[pname][fname]["test"] if m in id_to_idx], dtype=int)
                ga, spa, _, npa, _, _ = train_and_eval_model(
                    m04, _ab_builder, tr_idx, te_idx, all_mp_ids, graphs, struct_X, fX, sX,
                    u_phdos, y_phdos, y_stab, device, epochs=args.epochs, seed=42,
                    use_thermo_loss=u_th, use_focal_stab=u_foc,
                    stab_loss_w=(0.15 if not u_foc else 0.55),
                )
                abl_rows.append(eval_record(m04, pname, fname, 42, f"{backbone}_{aname}", ga, spa, te_idx, df_all, y_phdos, y_stab, npa))
                print(f"  [{backbone} {aname}] {pname} {fname}: WD1={abl_rows[-1]['phdos_wd1_cm1']:.2f} F300={abl_rows[-1]['F300_rf_mae_mev']:.2f} StabAUC={abl_rows[-1]['stab_bin_auroc']:.3f}", flush=True)

    pd.DataFrame(main_rows).to_csv(os.path.join(args.out_dir, f"results_5fold_{backbone}.csv"), index=False)
    pd.DataFrame(seed_rows).to_csv(os.path.join(args.out_dir, f"results_3seed_{backbone}.csv"), index=False)
    pd.DataFrame(ext_rows).to_csv(os.path.join(args.out_dir, f"results_external_{backbone}.csv"), index=False)
    if abl_rows:
        pd.DataFrame(abl_rows).to_csv(os.path.join(args.out_dir, f"results_ablation_{backbone}.csv"), index=False)
    if oof_preds_df:
        pd.concat(oof_preds_df, ignore_index=True).to_csv(os.path.join(args.out_dir, f"oof_chemsys_preds_{backbone}.csv"), index=False)


def profile_inference(model, batch_fn, te_idx, device, n_params, model_name):
    model.eval()
    torch.cuda.reset_peak_memory_stats(device)
    b64 = batch_fn(te_idx[:64])
    b1 = batch_fn(te_idx[:1])
    with torch.no_grad():
        for _ in range(10):
            _ = model(b64)
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        for _ in range(50):
            _ = model(b64)
        torch.cuda.synchronize(device)
        dt64 = (time.perf_counter() - t0) / 50.0

        for _ in range(10):
            _ = model(b1)
        torch.cuda.synchronize(device)
        t1 = time.perf_counter()
        for _ in range(50):
            _ = model(b1)
        torch.cuda.synchronize(device)
        dt1 = (time.perf_counter() - t1) / 50.0

    peak_mb = float(torch.cuda.max_memory_allocated(device) / (1024 ** 2))
    return {
        "model": model_name,
        "trainable_params": int(n_params),
        "batch64_ms_per_batch": dt64 * 1000.0,
        "batch64_ms_per_crystal": (dt64 * 1000.0) / 64.0,
        "batch64_crystals_per_sec": 64.0 / dt64,
        "batch1_latency_ms": dt1 * 1000.0,
        "peak_vram_mb": peak_mb,
        "gpu_name": torch.cuda.get_device_name(device),
    }


def run_direct_gnn_parity(args, m04, device):
    d = load_common_data(m04, args.data_dir, args.priors_dir, "mace_mp0")
    df_all, all_mp_ids, id_to_idx = d["df_all"], d["all_mp_ids"], d["id_to_idx"]
    y_phdos, u_phdos, y_stab = d["y_phdos"], d["u_phdos"], d["y_stab"]
    graphs, struct_X, full_X, soft_X = d["graphs"], d["struct_X"], d["full_X"], d["soft_X"]
    splits = d["splits"]

    # Determine target param count of SpectroDeltaNet-v1
    ref_model = UpgradedSpectroDeltaNet(m04, hid=128, n_layers=4, cue_dim=full_X.shape[1])
    target_params = sum(p.numel() for p in ref_model.parameters() if p.requires_grad)

    # Search hidden width for parameter-parity Direct-3D-GNN
    best_hid, best_diff = 128, 10**9
    for cand_h in range(128, 280, 4):
        cm = Direct3DGNNControl(m04, hid=cand_h, n_layers=4, tab_struct_dim=struct_X.shape[1])
        cp = sum(p.numel() for p in cm.parameters() if p.requires_grad)
        if abs(cp - target_params) < best_diff:
            best_diff = abs(cp - target_params)
            best_hid = cand_h
    wide_params = sum(p.numel() for p in Direct3DGNNControl(m04, hid=best_hid, n_layers=4, tab_struct_dim=struct_X.shape[1]).parameters() if p.requires_grad)
    print(f"[Parameter Parity] Target SpectroDeltaNet-v1={target_params:,} vs Direct3D-GNN-Wide (hid={best_hid})={wide_params:,} (diff={100*(wide_params-target_params)/target_params:+.2f}%)")

    df_janaf = pd.read_csv(os.path.join(args.data_dir, "nist_janaf_matched.csv"))
    janaf_cs = set(df_janaf["chemsys"])
    janaf_ids = [m for m in df_janaf["mp_id"] if m in id_to_idx]
    tr_no_janaf = np.array([i for i, cs in enumerate(df_all["chemsys"]) if (cs not in janaf_cs) and (not df_all.iloc[i]["is_high_id_ood"])], dtype=int)
    te_janaf = np.array([id_to_idx[m] for m in janaf_ids], dtype=int)

    main_rows, seed_rows, ext_rows = [], [], []
    for label, hid_w in [("B3_Direct3D_PhDOS_GNN", 128), ("B3_Direct3D_PhDOS_GNN_WideParity", best_hid)]:
        def _b(hw=hid_w):
            return Direct3DGNNControl(m04, hid=hw, n_layers=4, tab_struct_dim=struct_X.shape[1])
        oof_cs = {}
        for pname in ["protocol_random_5fold", "protocol_chemsys_5fold", "protocol_unseen_element_5fold"]:
            for fi in range(5):
                fname = f"fold_{fi}"
                tr_idx = np.array([id_to_idx[m] for m in splits[pname][fname]["train"] if m in id_to_idx], dtype=int)
                te_idx = np.array([id_to_idx[m] for m in splits[pname][fname]["test"] if m in id_to_idx], dtype=int)
                g_te, sp_te, _, np_, _, _ = train_and_eval_model(
                    m04, _b, tr_idx, te_idx, all_mp_ids, graphs, struct_X, full_X, soft_X,
                    u_phdos, y_phdos, y_stab, device, epochs=args.epochs, seed=42,
                )
                main_rows.append(eval_record(m04, pname, fname, 42, label, g_te, sp_te, te_idx, df_all, y_phdos, y_stab, np_))
                if pname == "protocol_chemsys_5fold":
                    for k, idx in enumerate(te_idx):
                        oof_cs[int(idx)] = g_te[k]

        tr_hi = np.array([id_to_idx[m] for m in splits["protocol_high_id_ood"]["train"] if m in id_to_idx], dtype=int)
        te_hi = np.array([id_to_idx[m] for m in splits["protocol_high_id_ood"]["test"] if m in id_to_idx], dtype=int)
        g_hi, sp_hi, _, np_, _, _ = train_and_eval_model(
            m04, _b, tr_hi, te_hi, all_mp_ids, graphs, struct_X, full_X, soft_X,
            u_phdos, y_phdos, y_stab, device, epochs=args.epochs, seed=42,
        )
        main_rows.append(eval_record(m04, "protocol_high_id_ood", "holdout", 42, label, g_hi, sp_hi, te_hi, df_all, y_phdos, y_stab, np_))

        g_j, _, _, _, _, _ = train_and_eval_model(
            m04, _b, tr_no_janaf, te_janaf, all_mp_ids, graphs, struct_X, full_X, soft_X,
            u_phdos, y_phdos, y_stab, device, epochs=args.epochs, seed=42,
        )
        ext_rows.extend(eval_external_sets(m04, args.data_dir, args.probe_dir, all_mp_ids, id_to_idx, oof_cs, {all_mp_ids[idx]: g_j[k] for k, idx in enumerate(te_janaf)}, label))

        for pname, fkey in [("protocol_chemsys_5fold", "fold_0"), ("protocol_unseen_element_5fold", "fold_0"), ("protocol_high_id_ood", "holdout")]:
            tr_idx, te_idx = (tr_hi, te_hi) if fkey == "holdout" else (
                np.array([id_to_idx[m] for m in splits[pname][fkey]["train"] if m in id_to_idx], dtype=int),
                np.array([id_to_idx[m] for m in splits[pname][fkey]["test"] if m in id_to_idx], dtype=int),
            )
            for sd in [42, 123, 2025]:
                gs, sps, _, np_, _, _ = train_and_eval_model(
                    m04, _b, tr_idx, te_idx, all_mp_ids, graphs, struct_X, full_X, soft_X,
                    u_phdos, y_phdos, y_stab, device, epochs=args.epochs, seed=sd,
                )
                seed_rows.append(eval_record(m04, pname, fkey, sd, label, gs, sps, te_idx, df_all, y_phdos, y_stab, np_))

    pd.DataFrame(main_rows).to_csv(os.path.join(args.out_dir, "results_5fold_direct_gnn.csv"), index=False)
    pd.DataFrame(seed_rows).to_csv(os.path.join(args.out_dir, "results_3seed_direct_gnn.csv"), index=False)
    pd.DataFrame(ext_rows).to_csv(os.path.join(args.out_dir, "results_external_direct_gnn.csv"), index=False)


def run_tab_baselines(args, m04):
    main_rows, seed_rows, ext_rows = [], [], []
    df_janaf = pd.read_csv(os.path.join(args.data_dir, "nist_janaf_matched.csv"))
    janaf_cs = set(df_janaf["chemsys"])

    for backbone in ["mace_mp0", "mace_mpa0", "chgnet"]:
        d = load_common_data(m04, args.data_dir, args.priors_dir, backbone)
        df_all, all_mp_ids, id_to_idx = d["df_all"], d["all_mp_ids"], d["id_to_idx"]
        y_phdos, u_phdos, y_stab = d["y_phdos"], d["u_phdos"], d["y_stab"]
        full_X, splits = d["full_X"], d["splits"]

        janaf_ids = [m for m in df_janaf["mp_id"] if m in id_to_idx]
        tr_no_janaf = np.array([i for i, cs in enumerate(df_all["chemsys"]) if (cs not in janaf_cs) and (not df_all.iloc[i]["is_high_id_ood"])], dtype=int)
        te_janaf = np.array([id_to_idx[m] for m in janaf_ids], dtype=int)
        tr_hi = np.array([id_to_idx[m] for m in splits["protocol_high_id_ood"]["train"] if m in id_to_idx], dtype=int)
        te_hi = np.array([id_to_idx[m] for m in splits["protocol_high_id_ood"]["test"] if m in id_to_idx], dtype=int)

        oof_raw, oof_lin, oof_lgb = {}, {}, {}

        for pname in ["protocol_random_5fold", "protocol_chemsys_5fold", "protocol_unseen_element_5fold", "protocol_high_id_ood"]:
            fkeys = ["holdout"] if pname == "protocol_high_id_ood" else [f"fold_{i}" for i in range(5)]
            for fname in fkeys:
                if fname == "holdout":
                    tr_idx, te_idx = tr_hi, te_hi
                else:
                    tr_idx = np.array([id_to_idx[m] for m in splits[pname][fname]["train"] if m in id_to_idx], dtype=int)
                    te_idx = np.array([id_to_idx[m] for m in splits[pname][fname]["test"] if m in id_to_idx], dtype=int)

                # B1: Raw uMLIP
                df_te = df_all.iloc[te_idx].reset_index(drop=True)
                y_bin = (y_stab[te_idx] == 0).astype(int)
                raw_bin = (~df_te["u_has_imag"].to_numpy()).astype(int)
                rec_raw = eval_record(m04, pname, fname, 42, f"B1_Raw_{backbone}", u_phdos[te_idx], None, te_idx, df_all, y_phdos, y_stab, 0, {
                    "stab_bin_macro_f1": float(f1_score(y_bin, raw_bin, average="macro", zero_division=0)),
                    "stab_bin_auroc": float(roc_auc_score(y_bin, df_te["u_min_freq_thz"].to_numpy())) if len(np.unique(y_bin)) > 1 else np.nan,
                    "stab_4cls_macro_f1": np.nan,
                })
                main_rows.append(rec_raw)

                # B2: LinearScale
                def _obj(a):
                    gs = m04.scale_phdos_np(u_phdos[tr_idx], a)
                    return float(np.mean(np.sum(np.abs(np.cumsum(gs * m04.DW_CM1, axis=1) - np.cumsum(y_phdos[tr_idx] * m04.DW_CM1, axis=1)), axis=1) * m04.DW_CM1))
                opt_a = minimize_scalar(_obj, bounds=(0.85, 1.28), method="bounded")
                g_lin = m04.scale_phdos_np(u_phdos[te_idx], float(opt_a.x))
                main_rows.append(eval_record(m04, pname, fname, 42, f"B2_LinearScale_{backbone}", g_lin, None, te_idx, df_all, y_phdos, y_stab, 1, {"alpha_fit": float(opt_a.x)}))

                # B4: PhysicsDelta LGBM
                g_lgb, sp_lgb, _ = m04.run_delta_lgbm(tr_idx, te_idx, full_X, u_phdos, y_phdos, df_all, seed=42)
                main_rows.append(eval_record(m04, pname, fname, 42, f"B4_PhysicsDelta_LGBM_{backbone}", g_lgb, sp_lgb, te_idx, df_all, y_phdos, y_stab, 0))

                if pname == "protocol_chemsys_5fold":
                    for k, idx in enumerate(te_idx):
                        oof_raw[int(idx)] = u_phdos[idx]
                        oof_lin[int(idx)] = g_lin[k]
                        oof_lgb[int(idx)] = g_lgb[k]

        # 3-seed LGBM on fold_0 / holdout
        for pname, fkey in [("protocol_chemsys_5fold", "fold_0"), ("protocol_unseen_element_5fold", "fold_0"), ("protocol_high_id_ood", "holdout")]:
            tr_idx, te_idx = (tr_hi, te_hi) if fkey == "holdout" else (
                np.array([id_to_idx[m] for m in splits[pname][fkey]["train"] if m in id_to_idx], dtype=int),
                np.array([id_to_idx[m] for m in splits[pname][fkey]["test"] if m in id_to_idx], dtype=int),
            )
            for sd in [42, 123, 2025]:
                gs, sps, _ = m04.run_delta_lgbm(tr_idx, te_idx, full_X, u_phdos, y_phdos, df_all, seed=sd)
                seed_rows.append(eval_record(m04, pname, fkey, sd, f"B4_PhysicsDelta_LGBM_{backbone}", gs, sps, te_idx, df_all, y_phdos, y_stab, 0))

        # External JANAF + OOF Petretto and external force sets
        opt_aj = minimize_scalar(
            lambda a: float(np.mean(np.sum(np.abs(np.cumsum(m04.scale_phdos_np(u_phdos[tr_no_janaf], a) * m04.DW_CM1, axis=1) - np.cumsum(y_phdos[tr_no_janaf] * m04.DW_CM1, axis=1)), axis=1) * m04.DW_CM1)),
            bounds=(0.85, 1.28), method="bounded",
        )
        g_j_lin = m04.scale_phdos_np(u_phdos[te_janaf], float(opt_aj.x))
        g_j_lgb, _, _ = m04.run_delta_lgbm(tr_no_janaf, te_janaf, full_X, u_phdos, y_phdos, df_all, seed=42)

        ext_rows.extend(eval_external_sets(m04, args.data_dir, args.probe_dir, all_mp_ids, id_to_idx, oof_raw, {all_mp_ids[idx]: u_phdos[idx] for idx in te_janaf}, f"B1_Raw_{backbone}"))
        ext_rows.extend(eval_external_sets(m04, args.data_dir, args.probe_dir, all_mp_ids, id_to_idx, oof_lin, {all_mp_ids[idx]: g_j_lin[k] for k, idx in enumerate(te_janaf)}, f"B2_LinearScale_{backbone}"))
        ext_rows.extend(eval_external_sets(m04, args.data_dir, args.probe_dir, all_mp_ids, id_to_idx, oof_lgb, {all_mp_ids[idx]: g_j_lgb[k] for k, idx in enumerate(te_janaf)}, f"B4_PhysicsDelta_LGBM_{backbone}"))

    pd.DataFrame(main_rows).to_csv(os.path.join(args.out_dir, "results_5fold_tab_baselines.csv"), index=False)
    pd.DataFrame(seed_rows).to_csv(os.path.join(args.out_dir, "results_3seed_tab_baselines.csv"), index=False)
    pd.DataFrame(ext_rows).to_csv(os.path.join(args.out_dir, "results_external_tab_baselines.csv"), index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=["mp0_full", "mpa0_full", "chgnet_full", "direct_gnn_parity", "tab_baselines"])
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--probe-dir", required=True)
    ap.add_argument("--priors-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--epochs", type=int, default=120)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    m04 = load_mod04(os.path.dirname(os.path.abspath(__file__)))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Stage-2 Task={args.task} device={device} ===")

    if args.task == "mp0_full":
        run_nn_backbone(args, m04, "mace_mp0", device)
    elif args.task == "mpa0_full":
        run_nn_backbone(args, m04, "mace_mpa0", device)
    elif args.task == "chgnet_full":
        run_nn_backbone(args, m04, "chgnet", device)
    elif args.task == "direct_gnn_parity":
        run_direct_gnn_parity(args, m04, device)
    elif args.task == "tab_baselines":
        run_tab_baselines(args, m04)
    print(f"COMPLETED TASK: {args.task}")


if __name__ == "__main__":
    main()
