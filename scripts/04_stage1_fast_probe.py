"""Stage-1 leak-free 1-fold fast probe comparing:
  B0: Bartel-2018-SISSO analytical G_delta(T)
  B1: Raw Foundation uMLIP (MACE-MP-0, plus MACE-MPA-0 & CHGNet-0.3.0 on eval union)
  B2: Linear-Scale-uMLIP (1-parameter omega -> alpha*omega fitted on train)
  B3: Direct-3D-PhDOS-GNN (3D crystal graph direct PhDOS + differentiable Bose-Einstein thermo)
  B4: Physics-Delta-LightGBM (composition + 3D structure + uMLIP prior + Virial pressure)
  Ours: SpectroDeltaNet-v0 (3D crystal graph + uMLIP spectral-mechanical prior + learnable
        differentiable frequency warp + density-conserving log-residual + exact Bose-Einstein
        thermo layer + 4-class dynamic stability head).

Evaluates across:
  - protocol_random_5fold (Fold-0)
  - protocol_chemsys_5fold (Fold-0)
  - protocol_unseen_element_5fold (Fold-0)
  - protocol_high_id_ood (N=195)
  - External zero-shot: Petretto ABINIT-DFPT, Han and Cheng force-set benchmark, NIST-JANAF Experimental.
"""

import argparse
import glob
import gzip
import io
import json
import math
import os
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from ase.data import atomic_masses, atomic_numbers, covalent_radii
from ase.io import read as ase_read
from ase.neighborlist import neighbor_list
from scipy.optimize import minimize_scalar
from scipy.stats import spearmanr
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

# Physical constants
HC_KB_CM_K = 1.4387768775039337
R_GAS = 8.31446261815324
J_PER_EV = 96485.33212331001
J_PER_MEV = 96.48533212331001

N_BINS = 160
F_MAX_CM1 = 2000.0
DW_CM1 = F_MAX_CM1 / N_BINS
BIN_CENTERS = np.linspace(DW_CM1 * 0.5, F_MAX_CM1 - DW_CM1 * 0.5, N_BINS, dtype=np.float32)

STAB_CLASSES = [
    "real_frequencies",
    "imag_optical",
    "gamma_artifact",
    "imag_acoustic_away_from_gamma",
]
STAB_TO_IDX = {c: i for i, c in enumerate(STAB_CLASSES)}

# Pauling electronegativities for elements 1..95
PAULING_EN = {
    1: 2.20, 2: 0.0, 3: 0.98, 4: 1.57, 5: 2.04, 6: 2.55, 7: 3.04, 8: 3.44, 9: 3.98, 10: 0.0,
    11: 0.93, 12: 1.31, 13: 1.61, 14: 1.90, 15: 2.19, 16: 2.58, 17: 3.16, 18: 0.0, 19: 0.82, 20: 1.00,
    21: 1.36, 22: 1.54, 23: 1.63, 24: 1.66, 25: 1.55, 26: 1.83, 27: 1.88, 28: 1.91, 29: 1.90, 30: 1.65,
    31: 1.81, 32: 2.01, 33: 2.18, 34: 2.55, 35: 2.96, 36: 3.00, 37: 0.82, 38: 0.95, 39: 1.22, 40: 1.33,
    41: 1.60, 42: 2.16, 43: 1.90, 44: 2.20, 45: 2.28, 46: 2.20, 47: 1.93, 48: 1.69, 49: 1.78, 50: 1.96,
    51: 2.05, 52: 2.10, 53: 2.66, 54: 2.60, 55: 0.79, 56: 0.89, 57: 1.10, 58: 1.12, 59: 1.13, 60: 1.14,
    61: 1.13, 62: 1.17, 63: 1.20, 64: 1.20, 65: 1.10, 66: 1.22, 67: 1.23, 68: 1.24, 69: 1.25, 70: 1.10,
    71: 1.27, 72: 1.30, 73: 1.50, 74: 2.36, 75: 1.90, 76: 2.20, 77: 2.20, 78: 2.28, 79: 2.54, 80: 2.00,
    81: 1.62, 82: 2.33, 83: 2.02, 84: 2.00, 85: 2.20, 86: 2.20, 87: 0.70, 88: 0.90, 89: 1.10, 90: 1.30,
    91: 1.50, 92: 1.38, 93: 1.36, 94: 1.28,
}


def set_seed(seed: int = 42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_merged_umlip(probe_dir: str, model_name: str, subset: str):
    csvs = sorted(glob.glob(os.path.join(probe_dir, f"umlip_{model_name}_{subset}_s*of*.csv")))
    csvs = [c for c in csvs if not c.endswith("_skipped.csv")]
    if not csvs:
        return None, None
    dfs = [pd.read_csv(c) for c in csvs]
    df = pd.concat(dfs, ignore_index=True).drop_duplicates(subset=["mp_id"]).sort_values("mp_id").reset_index(drop=True)
    dos_map = {}
    for c in csvs:
        npz_p = c.replace(".csv", "_phdos.npz")
        if os.path.exists(npz_p):
            z = np.load(npz_p, allow_pickle=True)
            for mid, g in zip(z["mp_ids"], z["phdos"]):
                dos_map[str(mid)] = g.astype(np.float32)
    phdos = np.stack([dos_map[m] for m in df["mp_id"]], axis=0)
    return df, phdos


def bose_einstein_np(phdos: np.ndarray, temps=(298.15, 300.0, 500.0, 800.0, 1000.0)):
    """Vectorized Bose-Einstein quadrature: phdos shape [N, 160], sum(phdos)*DW_CM1 == 1."""
    p = np.asarray(phdos, dtype=np.float64) * DW_CM1  # [N, B]
    w = BIN_CENTERS.astype(np.float64)[None, :]  # [1, B]
    res = {}
    for T in temps:
        x = (HC_KB_CM_K * w) / T
        ex = np.exp(-x)
        om = np.maximum(1.0 - ex, 1e-300)
        log1m = np.log(om)
        occ = ex / om
        tk = f"{T:g}"
        res[f"F_{tk}"] = 3.0 * R_GAS * T * np.sum(p * (0.5 * x + log1m), axis=1)
        res[f"U_{tk}"] = 3.0 * R_GAS * T * np.sum(p * (0.5 * x + x * occ), axis=1)
        res[f"S_{tk}"] = 3.0 * R_GAS * np.sum(p * (x * occ - log1m), axis=1)
        res[f"Cv_{tk}"] = 3.0 * R_GAS * np.sum(p * (x * x * ex / (om * om)), axis=1)
    u298 = res["U_298.15"]
    for T in (300.0, 500.0, 800.0, 1000.0):
        tk = f"{T:g}"
        res[f"Gd_{tk}"] = res[f"F_{tk}"] - u298
    res["w1"] = np.sum(p * w, axis=1)
    cdf = np.cumsum(p, axis=1)
    idx99 = np.argmax(cdf >= 0.99, axis=1)
    res["w99"] = BIN_CENTERS[idx99]
    return res


def scale_phdos_np(phdos: np.ndarray, alpha: float) -> np.ndarray:
    """Rescale frequency axis w -> alpha * w preserving unit integral."""
    w_src = BIN_CENTERS / max(alpha, 1e-4)
    out = np.zeros_like(phdos, dtype=np.float64)
    for i in range(len(phdos)):
        g_new = np.interp(w_src, BIN_CENTERS, phdos[i], left=0.0, right=0.0)
        area = np.sum(g_new) * DW_CM1
        if area > 1e-12:
            out[i] = g_new / area
        else:
            out[i] = phdos[i]
    return out.astype(np.float32)


def phdos_metrics(g_pred: np.ndarray, g_true: np.ndarray, df_meta: pd.DataFrame):
    """Compute exact spectral and Bose-Einstein thermodynamic metrics."""
    # Check conservation
    areas = np.sum(g_pred, axis=1) * DW_CM1
    max_cons_err = float(np.max(np.abs(areas - 1.0)))

    cdf_p = np.cumsum(g_pred * DW_CM1, axis=1)
    cdf_t = np.cumsum(g_true * DW_CM1, axis=1)
    wd1 = np.sum(np.abs(cdf_p - cdf_t), axis=1) * DW_CM1
    l1 = np.sum(np.abs(g_pred - g_true), axis=1) * DW_CM1

    th_p = bose_einstein_np(g_pred)
    th_t = bose_einstein_np(g_true)

    # Compare against exact MP Phonopy YAML thermo on real_frequencies where valid, AND BE-to-BE on all
    rf_mask = (df_meta["phonon_stability_class"].to_numpy() == "real_frequencies")
    f300_true = df_meta["F_300"].to_numpy()
    f800_true = df_meta["F_800"].to_numpy()
    s300_true = df_meta["S_300"].to_numpy()
    valid_th = rf_mask & np.isfinite(f300_true) & np.isfinite(s300_true)

    out = {
        "N": int(len(df_meta)),
        "N_real_freq": int(valid_th.sum()),
        "max_norm_err": max_cons_err,
        "phdos_wd1_cm1": float(np.mean(wd1)),
        "phdos_wd1_med_cm1": float(np.median(wd1)),
        "phdos_l1": float(np.mean(l1)),
        "w1_mae_cm1": float(np.mean(np.abs(th_p["w1"] - th_t["w1"]))),
        "w1_bias_cm1": float(np.mean(th_p["w1"] - th_t["w1"])),
        "w99_mae_cm1": float(np.mean(np.abs(th_p["w99"] - th_t["w99"]))),
        "F300_all_be_mae_mev": float(np.mean(np.abs(th_p["F_300"] - th_t["F_300"])) / J_PER_MEV),
        "S300_all_be_mae": float(np.mean(np.abs(th_p["S_300"] - th_t["S_300"]))),
    }
    if valid_th.sum() > 2:
        out["F300_rf_mae_mev"] = float(np.mean(np.abs(th_p["F_300"][valid_th] - f300_true[valid_th])) / J_PER_MEV)
        out["F800_rf_mae_mev"] = float(np.mean(np.abs(th_p["F_800"][valid_th] - f800_true[valid_th])) / J_PER_MEV)
        out["S300_rf_mae"] = float(np.mean(np.abs(th_p["S_300"][valid_th] - s300_true[valid_th])))
        out["S300_rf_bias"] = float(np.mean(th_p["S_300"][valid_th] - s300_true[valid_th]))
        out["S300_rf_spearman"] = float(spearmanr(th_p["S_300"][valid_th], s300_true[valid_th]).statistic)
    return out, th_p, wd1


def build_crystal_graphs_and_tab_features(df_all: pd.DataFrame, poscars: dict, r_cut: float = 5.5):
    """Build 3D periodic crystal graphs and rich pre-DFT structural + uMLIP tabular features."""
    graphs = {}
    tab_rows = []

    for _, r in df_all.iterrows():
        mid = r["mp_id"]
        atoms = ase_read(io.StringIO(poscars[mid]), format="vasp")
        zs = atoms.get_atomic_numbers()
        n_at = len(zs)
        masses = np.array([atomic_masses[z] for z in zs], dtype=np.float32)
        ens = np.array([PAULING_EN.get(int(z), 1.8) for z in zs], dtype=np.float32)
        rads = np.array([covalent_radii[z] if z < len(covalent_radii) else 1.5 for z in zs], dtype=np.float32)

        # 3D neighbor graph
        i_idx, j_idx, dists = neighbor_list("ijd", atoms, cutoff=r_cut)
        if len(i_idx) == 0:
            i_idx, j_idx, dists = neighbor_list("ijd", atoms, cutoff=8.0)
        # Keep top-16 nearest neighbors per atom for compact fast message passing
        keep_i, keep_j, keep_d = [], [], []
        if len(i_idx) > 0:
            order = np.argsort(dists)
            i_idx, j_idx, dists = i_idx[order], j_idx[order], dists[order]
            cnt = np.zeros(n_at, dtype=int)
            for ii, jj, dd in zip(i_idx, j_idx, dists):
                if dd > 1e-4 and cnt[ii] < 16:
                    keep_i.append(ii)
                    keep_j.append(jj)
                    keep_d.append(dd)
                    cnt[ii] += 1
        if not keep_i:
            keep_i = list(range(n_at))
            keep_j = list(range(n_at))
            keep_d = [2.5] * n_at

        ei = np.array(keep_i, dtype=np.int64)
        ej = np.array(keep_j, dtype=np.int64)
        ed = np.array(keep_d, dtype=np.float32)
        d_en = np.abs(ens[ei] - ens[ej])
        mu_ij = (masses[ei] * masses[ej]) / np.maximum(masses[ei] + masses[ej], 1e-3)
        inv_sqrt_mu = 1.0 / np.sqrt(np.maximum(mu_ij, 1.0))

        # Node feature vector: [Z/100, log(mass), en/4, rad/2.5, 1/sqrt(mass)]
        x_node = np.stack([
            zs.astype(np.float32) / 100.0,
            np.log(np.maximum(masses, 1.0)) / 5.0,
            ens / 4.0,
            rads / 2.5,
            1.0 / np.sqrt(np.maximum(masses, 1.0)),
        ], axis=1)

        graphs[mid] = {
            "z": zs.astype(np.int64),
            "x": x_node.astype(np.float32),
            "edge_index": np.stack([ei, ej], axis=0),
            "edge_dist": ed,
            "edge_den": d_en.astype(np.float32),
            "edge_inv_sqrt_mu": inv_sqrt_mu.astype(np.float32),
        }

        # Structural + chemical + uMLIP tabular descriptors (pre-DFT inputs)
        min_d = float(np.min(ed))
        mean_d = float(np.mean(ed))
        std_d = float(np.std(ed))
        en_max_diff = float(np.max(ens) - np.min(ens))
        en_mean_bond = float(np.mean(d_en))
        en_max_bond = float(np.max(d_en))
        # Pauling ionicity fraction: 1 - exp(-0.25 * dEN^2)
        ionicity_mean = float(np.mean(1.0 - np.exp(-0.25 * (d_en ** 2))))
        mean_inv_sqrt_m = float(np.mean(1.0 / np.sqrt(np.maximum(masses, 1.0))))
        harm_proxy = float(mean_inv_sqrt_m / (max(r["v_atom"], 1.0) ** (1.0 / 3.0)))

        tab_rows.append({
            "mp_id": mid,
            "nelements": r["nelements"],
            "nsites": r["nsites"],
            "v_atom": r["v_atom"],
            "density": r["density"],
            "m_avg": r["m_avg"],
            "m_min": float(np.min(masses)),
            "m_max": float(np.max(masses)),
            "m_ratio": float(np.max(masses) / max(np.min(masses), 1.0)),
            "en_mean": float(np.mean(ens)),
            "en_std": float(np.std(ens)),
            "en_max_diff": en_max_diff,
            "en_mean_bond": en_mean_bond,
            "en_max_bond": en_max_bond,
            "ionicity_mean": ionicity_mean,
            "rad_mean": float(np.mean(rads)),
            "min_bond_dist": min_d,
            "mean_bond_dist": mean_d,
            "std_bond_dist": std_d,
            "mean_inv_sqrt_m": mean_inv_sqrt_m,
            "harm_proxy": harm_proxy,
            "sg_number": r["sg_number"],
            "has_mag_el": float(r["has_mag_el"]),
            # uMLIP prior features
            "u_pressure_gpa": float(np.clip(r["u_pressure_gpa"], -50.0, 50.0)),
            "u_stress_aniso_gpa": float(np.clip(r["u_stress_aniso_gpa"], 0.0, 50.0)),
            "u_fmax_unpert": float(np.clip(r["u_fmax_unpert"], 0.0, 20.0)),
            "u_energy_per_atom": float(r["u_energy_per_atom"]),
            "u_min_freq_thz": float(r["u_min_freq_thz"]),
            "u_max_freq_cm1": float(r["u_max_freq_cm1"]),
            "u_imag_dos_frac": float(r["u_imag_dos_frac"]),
            "u_w1_cm1": float(r["u_w1_cm1"]),
            "u_w2_cm1": float(r["u_w2_cm1"]),
            "u_w99_cm1": float(r["u_w99_cm1"]),
            "u_F_300": float(r["u_F_300"]),
            "u_S_300": float(r["u_S_300"]),
            "u_Cv_300": float(r["u_Cv_300"]),
            "u_F_800": float(r["u_F_800"]),
            "u_S_800": float(r["u_S_800"]),
        })

    df_tab = pd.DataFrame(tab_rows)
    return graphs, df_tab


class BoseEinsteinLayer(nn.Module):
    """Exact differentiable Bose-Einstein statistical mechanics integrator."""

    def __init__(self, temps=(298.15, 300.0, 500.0, 800.0)):
        super().__init__()
        w = torch.tensor(BIN_CENTERS, dtype=torch.float32)  # [B]
        self.register_buffer("w", w)
        f_ker, u_ker, s_ker, cv_ker = [], [], [], []
        for T in temps:
            x = (HC_KB_CM_K * w) / T
            ex = torch.exp(-x)
            om = torch.clamp(1.0 - ex, min=1e-7)
            log1m = torch.log(om)
            occ = ex / om
            f_ker.append(3.0 * R_GAS * T * (0.5 * x + log1m) / J_PER_MEV)  # meV/atom
            u_ker.append(3.0 * R_GAS * T * (0.5 * x + x * occ) / J_PER_MEV)
            s_ker.append(3.0 * R_GAS * (x * occ - log1m))  # J/(K*mol-atom)
            cv_ker.append(3.0 * R_GAS * (x * x * ex / (om * om)))
        self.register_buffer("f_ker", torch.stack(f_ker, dim=0))   # [T, B]
        self.register_buffer("u_ker", torch.stack(u_ker, dim=0))   # [T, B]
        self.register_buffer("s_ker", torch.stack(s_ker, dim=0))   # [T, B]
        self.register_buffer("cv_ker", torch.stack(cv_ker, dim=0)) # [T, B]

    def forward(self, g_norm: torch.Tensor):
        # g_norm: [N, B] with sum(g_norm)*DW_CM1 == 1
        p = g_norm * DW_CM1  # [N, B]
        F_mev = torch.matmul(p, self.f_ker.T)   # [N, T]
        S_j = torch.matmul(p, self.s_ker.T)     # [N, T]
        Cv_j = torch.matmul(p, self.cv_ker.T)   # [N, T]
        w1 = torch.matmul(p, self.w)            # [N]
        return F_mev, S_j, Cv_j, w1


class EdgeGatedMPBlock(nn.Module):
    def __init__(self, hid: int, edge_dim: int):
        super().__init__()
        self.msg_mlp = nn.Sequential(
            nn.Linear(2 * hid + edge_dim, hid),
            nn.SiLU(),
            nn.Linear(hid, 2 * hid),
        )
        self.norm = nn.LayerNorm(hid)

    def forward(self, h, edge_index, e_attr):
        src, dst = edge_index[0], edge_index[1]
        m_in = torch.cat([h[src], h[dst], e_attr], dim=-1)
        m_raw = self.msg_mlp(m_in)
        gate, val = m_raw.chunk(2, dim=-1)
        msg = torch.sigmoid(gate) * F.silu(val)
        agg = torch.zeros_like(h)
        agg.index_add_(0, dst, msg)
        deg = torch.zeros(h.size(0), 1, device=h.device, dtype=h.dtype)
        deg.index_add_(0, dst, torch.ones(dst.size(0), 1, device=h.device, dtype=h.dtype))
        agg = agg / torch.clamp(deg, min=1.0)
        return self.norm(h + agg)


class CrystalGraphEncoder(nn.Module):
    def __init__(self, hid: int = 128, n_layers: int = 4, n_rbf: int = 32):
        super().__init__()
        self.z_emb = nn.Embedding(105, hid // 2)
        self.x_proj = nn.Linear(5, hid // 2)
        self.in_norm = nn.LayerNorm(hid)
        centers = torch.linspace(0.5, 5.5, n_rbf)
        self.register_buffer("rbf_centers", centers)
        self.rbf_gamma = 1.0 / (0.35 ** 2)
        edge_dim = n_rbf + 2
        self.blocks = nn.ModuleList([EdgeGatedMPBlock(hid, edge_dim) for _ in range(n_layers)])

    def forward(self, z, x, edge_index, edge_dist, edge_den, edge_inv_sqrt_mu, batch_idx, n_graphs: int):
        h = self.in_norm(torch.cat([self.z_emb(z), self.x_proj(x)], dim=-1))
        rbf = torch.exp(-self.rbf_gamma * (edge_dist.unsqueeze(-1) - self.rbf_centers.unsqueeze(0)) ** 2)
        e_attr = torch.cat([rbf, edge_den.unsqueeze(-1) / 3.0, edge_inv_sqrt_mu.unsqueeze(-1)], dim=-1)
        for blk in self.blocks:
            h = blk(h, edge_index, e_attr)
        # Mean + std pooling per crystal
        mean_h = torch.zeros(n_graphs, h.size(-1), device=h.device, dtype=h.dtype)
        cnt = torch.zeros(n_graphs, 1, device=h.device, dtype=h.dtype)
        mean_h.index_add_(0, batch_idx, h)
        cnt.index_add_(0, batch_idx, torch.ones(h.size(0), 1, device=h.device, dtype=h.dtype))
        mean_h = mean_h / torch.clamp(cnt, min=1.0)
        sq = torch.zeros_like(mean_h)
        sq.index_add_(0, batch_idx, (h - mean_h[batch_idx]) ** 2)
        std_h = torch.sqrt(sq / torch.clamp(cnt, min=1.0) + 1e-6)
        return torch.cat([mean_h, std_h], dim=-1)  # [N, 2*hid]


class Direct3DPhDOSGNN(nn.Module):
    """B3: Fair 3D crystal-graph direct PhDOS predictor without uMLIP prior."""

    def __init__(self, hid: int = 128, n_layers: int = 4, tab_struct_dim: int = 22):
        super().__init__()
        self.encoder = CrystalGraphEncoder(hid=hid, n_layers=n_layers)
        self.struct_mlp = nn.Sequential(nn.Linear(tab_struct_dim, hid), nn.SiLU(), nn.LayerNorm(hid))
        in_dim = 2 * hid + hid
        self.dos_head = nn.Sequential(
            nn.Linear(in_dim, 256), nn.SiLU(), nn.Dropout(0.1),
            nn.Linear(256, 256), nn.SiLU(),
            nn.Linear(256, N_BINS),
        )
        self.stab_head = nn.Sequential(
            nn.Linear(in_dim, 128), nn.SiLU(), nn.Dropout(0.1),
            nn.Linear(128, len(STAB_CLASSES)),
        )
        self.be = BoseEinsteinLayer()

    def forward(self, batch):
        g_emb = self.encoder(
            batch["z"], batch["x"], batch["edge_index"], batch["edge_dist"],
            batch["edge_den"], batch["edge_inv_sqrt_mu"], batch["batch_idx"], batch["n_graphs"],
        )
        s_emb = self.struct_mlp(batch["struct_feat"])
        feat = torch.cat([g_emb, s_emb], dim=-1)
        logits = self.dos_head(feat)
        g_pred = F.softmax(logits, dim=-1) / DW_CM1  # guarantees sum(g)*DW_CM1 == 1
        F_mev, S_j, Cv_j, w1 = self.be(g_pred)
        stab_logits = self.stab_head(feat)
        return g_pred, F_mev, S_j, Cv_j, w1, stab_logits


class SpectroDeltaNet(nn.Module):
    """Ours: 3D Crystal Graph + Multi-scale uMLIP Spectral/Mechanical Prior +
    Differentiable Frequency Warp + Density-Conserving Log-Density Residual +
    Exact Differentiable Bose-Einstein Statistical Mechanics Layer."""

    def __init__(self, hid: int = 128, n_layers: int = 4, cue_dim: int = 37):
        super().__init__()
        self.encoder = CrystalGraphEncoder(hid=hid, n_layers=n_layers)
        self.spec_cnn = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=7, padding=3), nn.SiLU(),
            nn.Conv1d(32, 64, kernel_size=5, stride=2, padding=2), nn.SiLU(),
            nn.Conv1d(64, 64, kernel_size=5, stride=2, padding=2), nn.SiLU(),
            nn.AdaptiveAvgPool1d(8),
            nn.Flatten(),
            nn.Linear(64 * 8, hid), nn.SiLU(), nn.LayerNorm(hid),
        )
        self.cue_mlp = nn.Sequential(
            nn.Linear(cue_dim, hid), nn.SiLU(), nn.LayerNorm(hid),
        )
        fused_dim = 2 * hid + hid + hid
        # Learnable crystal-specific smooth frequency warp: w_src = w / alpha + beta * (w/w0)^2
        self.warp_head = nn.Sequential(
            nn.Linear(fused_dim, 128), nn.SiLU(),
            nn.Linear(128, 2),
        )
        nn.init.zeros_(self.warp_head[-1].weight)
        nn.init.zeros_(self.warp_head[-1].bias)

        # Smooth spectral residual decoder (1D conv refinement over warped prior + global crystal context)
        self.ctx_to_bins = nn.Sequential(
            nn.Linear(fused_dim, 256), nn.SiLU(), nn.Dropout(0.1),
            nn.Linear(256, N_BINS),
        )
        self.refine_conv = nn.Sequential(
            nn.Conv1d(2, 32, kernel_size=9, padding=4), nn.SiLU(),
            nn.Conv1d(32, 32, kernel_size=5, padding=2), nn.SiLU(),
            nn.Conv1d(32, 1, kernel_size=5, padding=2),
        )
        nn.init.zeros_(self.refine_conv[-1].weight)
        nn.init.zeros_(self.refine_conv[-1].bias)

        self.stab_head = nn.Sequential(
            nn.Linear(fused_dim, 128), nn.SiLU(), nn.Dropout(0.1),
            nn.Linear(128, len(STAB_CLASSES)),
        )
        self.be = BoseEinsteinLayer()
        # Normalized grid coordinates in [-1, 1] for grid_sample
        self.register_buffer("grid_u", torch.linspace(0.0, 1.0, N_BINS))

    def warp_phdos(self, g_prior: torch.Tensor, warp_raw: torch.Tensor) -> torch.Tensor:
        """Differentiable 1D frequency warp preserving peak sharpness before residual."""
        # alpha in [0.75, 1.35] (centered at 1.0), beta in [-0.15, 0.15] (centered at 0.0)
        alpha = 1.0 + 0.30 * torch.tanh(warp_raw[:, 0:1])
        beta = 0.15 * torch.tanh(warp_raw[:, 1:2])
        u = self.grid_u.unsqueeze(0)  # [1, B]
        u_src = u / alpha + beta * (u ** 2)
        # grid_sample expects coordinates in [-1, 1]
        x_grid = 2.0 * u_src - 1.0
        y_grid = torch.zeros_like(x_grid)
        grid = torch.stack([x_grid, y_grid], dim=-1).unsqueeze(1)  # [N, 1, B, 2]
        inp = g_prior.unsqueeze(1).unsqueeze(2)  # [N, 1, 1, B]
        warped = F.grid_sample(inp, grid, mode="bilinear", padding_mode="zeros", align_corners=True)
        warped = torch.clamp(warped.squeeze(1).squeeze(1), min=0.0)
        area = torch.sum(warped, dim=-1, keepdim=True) * DW_CM1
        return warped / torch.clamp(area, min=1e-8)

    def forward(self, batch):
        g_emb = self.encoder(
            batch["z"], batch["x"], batch["edge_index"], batch["edge_dist"],
            batch["edge_den"], batch["edge_inv_sqrt_mu"], batch["batch_idx"], batch["n_graphs"],
        )
        g_prior = batch["u_phdos"]  # [N, B]
        sp_emb = self.spec_cnn(torch.log1p(g_prior * 1000.0).unsqueeze(1))
        c_emb = self.cue_mlp(batch["full_feat"])
        fused = torch.cat([g_emb, sp_emb, c_emb], dim=-1)

        warp_raw = self.warp_head(fused)
        g_warped = self.warp_phdos(g_prior, warp_raw)

        # Log-density residual with mathematical non-negativity + conservation guarantee
        base_log = torch.log(g_warped * DW_CM1 + 1e-6)
        ctx_delta = self.ctx_to_bins(fused)
        conv_in = torch.stack([base_log / 10.0, ctx_delta], dim=1)  # [N, 2, B]
        delta_eta = self.refine_conv(conv_in).squeeze(1) + 0.3 * ctx_delta
        g_pred = F.softmax(base_log + delta_eta, dim=-1) / DW_CM1

        F_mev, S_j, Cv_j, w1 = self.be(g_pred)
        stab_logits = self.stab_head(fused)
        return g_pred, F_mev, S_j, Cv_j, w1, stab_logits


def collate_graphs(indices, mp_ids, graphs, struct_feats, full_feats, u_phdos, y_phdos, y_stab, device):
    zs, xs, eis, edists, edens, emus, bidx = [], [], [], [], [], [], []
    offset = 0
    for bi, idx in enumerate(indices):
        g = graphs[mp_ids[idx]]
        n = len(g["z"])
        zs.append(g["z"])
        xs.append(g["x"])
        eis.append(g["edge_index"] + offset)
        edists.append(g["edge_dist"])
        edens.append(g["edge_den"])
        emus.append(g["edge_inv_sqrt_mu"])
        bidx.append(np.full(n, bi, dtype=np.int64))
        offset += n
    return {
        "z": torch.tensor(np.concatenate(zs), dtype=torch.long, device=device),
        "x": torch.tensor(np.concatenate(xs), dtype=torch.float32, device=device),
        "edge_index": torch.tensor(np.concatenate(eis, axis=1), dtype=torch.long, device=device),
        "edge_dist": torch.tensor(np.concatenate(edists), dtype=torch.float32, device=device),
        "edge_den": torch.tensor(np.concatenate(edens), dtype=torch.float32, device=device),
        "edge_inv_sqrt_mu": torch.tensor(np.concatenate(emus), dtype=torch.float32, device=device),
        "batch_idx": torch.tensor(np.concatenate(bidx), dtype=torch.long, device=device),
        "n_graphs": len(indices),
        "struct_feat": torch.tensor(struct_feats[indices], dtype=torch.float32, device=device),
        "full_feat": torch.tensor(full_feats[indices], dtype=torch.float32, device=device),
        "u_phdos": torch.tensor(u_phdos[indices], dtype=torch.float32, device=device),
        "y_phdos": torch.tensor(y_phdos[indices], dtype=torch.float32, device=device),
        "y_stab": torch.tensor(y_stab[indices], dtype=torch.long, device=device),
    }


def train_and_predict_nn(model_cls, model_kwargs, tr_idx, te_idx, all_mp_ids, graphs,
                         struct_X, full_X, u_phdos, y_phdos, y_stab, device,
                         epochs=110, batch_size=64, lr=1.5e-3, seed=42):
    set_seed(seed)
    # Carve 12% internal val split from tr_idx for early stopping (training fold only)
    rng = np.random.RandomState(seed)
    perm = rng.permutation(tr_idx)
    n_val = max(32, int(0.12 * len(perm)))
    val_idx = perm[:n_val]
    fit_idx = perm[n_val:]

    # Fit scalers ONLY on fit_idx
    sc_s = StandardScaler().fit(struct_X[fit_idx])
    sc_f = StandardScaler().fit(full_X[fit_idx])
    s_scaled = sc_s.transform(struct_X).astype(np.float32)
    f_scaled = sc_f.transform(full_X).astype(np.float32)

    model = model_cls(**model_kwargs).to(device)
    be_ref = BoseEinsteinLayer().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.03)

    best_val = float("inf")
    best_state = None
    patience = 22
    bad = 0

    for ep in range(epochs):
        model.train()
        order = rng.permutation(fit_idx)
        for st in range(0, len(order), batch_size):
            b_idx = order[st : st + batch_size]
            batch = collate_graphs(b_idx, all_mp_ids, graphs, s_scaled, f_scaled, u_phdos, y_phdos, y_stab, device)
            g_pred, F_p, S_p, Cv_p, w1_p, stab_logits = model(batch)
            g_true = batch["y_phdos"]
            F_t, S_t, Cv_t, w1_t = be_ref(g_true)

            cdf_p = torch.cumsum(g_pred * DW_CM1, dim=-1)
            cdf_t = torch.cumsum(g_true * DW_CM1, dim=-1)
            loss_wd1 = torch.mean(torch.sum(torch.abs(cdf_p - cdf_t), dim=-1) * DW_CM1) / 100.0
            loss_l1 = torch.mean(torch.sum(torch.abs(g_pred - g_true), dim=-1) * DW_CM1)
            loss_th = (
                F.smooth_l1_loss(F_p, F_t, beta=5.0) / 10.0
                + F.smooth_l1_loss(S_p, S_t, beta=1.0) / 5.0
                + F.smooth_l1_loss(Cv_p, Cv_t, beta=0.5) / 5.0
            )
            loss_stab = F.cross_entropy(stab_logits, batch["y_stab"])
            loss = 1.5 * loss_wd1 + 1.0 * loss_l1 + 0.6 * loss_th + 0.15 * loss_stab

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        # Validation
        model.eval()
        with torch.no_grad():
            vb = collate_graphs(val_idx, all_mp_ids, graphs, s_scaled, f_scaled, u_phdos, y_phdos, y_stab, device)
            gp, Fp, Sp, _, _, _ = model(vb)
            gt = vb["y_phdos"]
            Ft, St, _, _ = be_ref(gt)
            v_wd1 = float(torch.mean(torch.sum(torch.abs(torch.cumsum(gp * DW_CM1, dim=-1) - torch.cumsum(gt * DW_CM1, dim=-1)), dim=-1) * DW_CM1))
            v_s300 = float(torch.mean(torch.abs(Sp[:, 1] - St[:, 1])))
            score = v_wd1 + 5.0 * v_s300
            if score < best_val:
                best_val = score
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                bad = 0
            else:
                bad += 1
                if bad >= patience:
                    break

    model.load_state_dict(best_state)
    model.eval()
    # Predict on requested indices
    def predict_indices(idxs):
        preds_g, preds_stab = [], []
        with torch.no_grad():
            for st in range(0, len(idxs), 128):
                b = collate_graphs(idxs[st : st + 128], all_mp_ids, graphs, s_scaled, f_scaled, u_phdos, y_phdos, y_stab, device)
                gp, _, _, _, _, sl = model(b)
                preds_g.append(gp.cpu().numpy())
                preds_stab.append(F.softmax(sl, dim=-1).cpu().numpy())
        return np.concatenate(preds_g, axis=0), np.concatenate(preds_stab, axis=0)

    g_te, stab_te = predict_indices(te_idx)
    return g_te, stab_te, predict_indices, best_val


def run_delta_lgbm(tr_idx, te_idx, full_X, u_phdos, y_phdos, df_all, seed=42):
    """B4: Physics-Delta-LightGBM predicting per-crystal frequency scale + thermo residuals & stability."""
    # 1. Predict scalar thermodynamic residuals F_300, F_800, S_300 and w1 residual
    th_u = bose_einstein_np(u_phdos)
    th_y = bose_einstein_np(y_phdos)
    preds = {}
    for key in ["F_300", "F_800", "S_300", "w1", "Gd_300", "Gd_500", "Gd_800"]:
        dy = th_y[key] - th_u[key]
        reg = lgb.LGBMRegressor(
            n_estimators=400, learning_rate=0.04, num_leaves=31,
            subsample=0.8, colsample_bytree=0.8, min_child_samples=15,
            random_state=seed, verbosity=-1, n_jobs=4,
        )
        reg.fit(full_X[tr_idx], dy[tr_idx])
        preds[key] = th_u[key][te_idx] + reg.predict(full_X[te_idx])
        preds[f"model_{key}"] = reg

    # 2. Predict optimal per-crystal frequency warp alpha* = w1_true / w1_u for PhDOS comparison
    alpha_target = np.clip(th_y["w1"] / np.maximum(th_u["w1"], 10.0), 0.7, 1.4)
    reg_a = lgb.LGBMRegressor(
        n_estimators=400, learning_rate=0.04, num_leaves=31,
        subsample=0.8, colsample_bytree=0.8, min_child_samples=15,
        random_state=seed, verbosity=-1, n_jobs=4,
    )
    reg_a.fit(full_X[tr_idx], alpha_target[tr_idx])
    alpha_te = np.clip(reg_a.predict(full_X[te_idx]), 0.7, 1.4)
    g_te = np.zeros((len(te_idx), N_BINS), dtype=np.float32)
    for k, idx in enumerate(te_idx):
        g_te[k] = scale_phdos_np(u_phdos[idx : idx + 1], float(alpha_te[k]))[0]

    # 3. 4-class dynamic stability classifier
    y_stab = np.array([STAB_TO_IDX[c] for c in df_all["phonon_stability_class"]])
    clf = lgb.LGBMClassifier(
        n_estimators=300, learning_rate=0.05, num_leaves=31,
        subsample=0.8, colsample_bytree=0.8, min_child_samples=15,
        random_state=seed, verbosity=-1, n_jobs=4,
    )
    clf.fit(full_X[tr_idx], y_stab[tr_idx])
    stab_prob_te = clf.predict_proba(full_X[te_idx])
    preds["clf_stab"] = clf
    preds["reg_alpha"] = reg_a
    return g_te, stab_prob_te, preds


def stability_metrics(probs: np.ndarray, y_true_idx: np.ndarray):
    pred_idx = np.argmax(probs, axis=1)
    macro_f1_4 = float(f1_score(y_true_idx, pred_idx, average="macro", zero_division=0))
    y_bin = (y_true_idx == 0).astype(int)  # real_frequencies == 1
    p_bin = probs[:, 0]
    auroc_bin = float(roc_auc_score(y_bin, p_bin)) if len(np.unique(y_bin)) > 1 else np.nan
    f1_bin = float(f1_score(y_bin, (p_bin >= 0.5).astype(int), average="macro", zero_division=0))
    return {"stab_bin_auroc": auroc_bin, "stab_bin_macro_f1": f1_bin, "stab_4cls_macro_f1": macro_f1_4}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--probe-dir", required=True)
    ap.add_argument("--epochs", type=int, default=110)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Stage-1 1-Fold Fast Probe on device={device} ===")

    # 1. Load core MP v1.2 data & MACE-MP-0 merged prior
    df_mp = pd.read_csv(os.path.join(args.data_dir, "mp_v12_meta.csv"))
    mp_npz = np.load(os.path.join(args.data_dir, "mp_v12_2102.npz"), allow_pickle=True)
    mp_dos_map = {str(m): mp_npz["phdos"][i] for i, m in enumerate(mp_npz["mp_ids"])}
    with gzip.open(os.path.join(args.data_dir, "mp_v12_poscars.json.gz"), "rt", encoding="utf-8") as f:
        poscars = json.load(f)["poscars"]
    with open(os.path.join(args.data_dir, "splits_frozen_v1.json"), "r", encoding="utf-8") as f:
        splits = json.load(f)

    df_u0, u0_phdos = load_merged_umlip(args.probe_dir, "mace_mp0", "all_mp")
    assert df_u0 is not None and len(df_u0) > 500, "MACE-MP-0 merged outputs missing!"
    u0_dos_map = {m: u0_phdos[i] for i, m in enumerate(df_u0["mp_id"])}

    # Align on exact intersection of MP v1.2 and valid MACE-MP-0 runs
    df_all = df_mp.merge(df_u0, on="mp_id", suffixes=("", "_dup")).reset_index(drop=True)
    all_mp_ids = df_all["mp_id"].tolist()
    id_to_idx = {m: i for i, m in enumerate(all_mp_ids)}
    y_phdos = np.stack([mp_dos_map[m] for m in all_mp_ids], axis=0)
    u_phdos = np.stack([u0_dos_map[m] for m in all_mp_ids], axis=0)
    y_stab = np.array([STAB_TO_IDX[c] for c in df_all["phonon_stability_class"]], dtype=np.int64)

    print(f"Aligned MP v1.2 ∩ MACE-MP-0 coverage: {len(df_all)}/{len(df_mp)} ({100*len(df_all)/len(df_mp):.1f}%)")

    # Build graphs & tabular features once
    t0 = time.time()
    graphs, df_tab = build_crystal_graphs_and_tab_features(df_all, poscars)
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
    print(f"Built {len(graphs)} 3D crystal graphs + {len(full_cols)} tabular features in {time.time()-t0:.1f}s")

    # Load optional secondary uMLIPs (MACE-MPA-0, CHGNet) for multi-uMLIP softening benchmark
    sec_umlips = {}
    for mname in ["mace_mpa0", "chgnet"]:
        df_s, dos_s = load_merged_umlip(args.probe_dir, mname, "probe_eval_union")
        if df_s is not None and len(df_s) > 0:
            sec_umlips[mname] = (df_s.set_index("mp_id"), {m: dos_s[i] for i, m in enumerate(df_s["mp_id"])})
            print(f"Loaded secondary uMLIP {mname}: N={len(df_s)}")

    # 2. Evaluate across the 4 frozen protocols (Fold-0 for 5-fold splits + High-ID OOD)
    protocols = [
        ("random_fold0", splits["protocol_random_5fold"]["fold_0"]["train"], splits["protocol_random_5fold"]["fold_0"]["test"]),
        ("chemsys_fold0", splits["protocol_chemsys_5fold"]["fold_0"]["train"], splits["protocol_chemsys_5fold"]["fold_0"]["test"]),
        ("unseen_element_fold0", splits["protocol_unseen_element_5fold"]["fold_0"]["train"], splits["protocol_unseen_element_5fold"]["fold_0"]["test"]),
        ("high_id_ood", splits["protocol_high_id_ood"]["train"], splits["protocol_high_id_ood"]["test"]),
    ]

    summary_rows = []
    stratified_rows = []
    chemsys_predictor_cache = {}

    for pname, tr_ids_raw, te_ids_raw in protocols:
        tr_idx = np.array([id_to_idx[m] for m in tr_ids_raw if m in id_to_idx], dtype=int)
        te_idx = np.array([id_to_idx[m] for m in te_ids_raw if m in id_to_idx], dtype=int)
        df_te = df_all.iloc[te_idx].reset_index(drop=True)
        print(f"\n--- Protocol: {pname} (train={len(tr_idx)}, test={len(te_idx)}) ---")

        # B1: Raw MACE-MP-0
        m_raw, _, wd1_raw = phdos_metrics(u_phdos[te_idx], y_phdos[te_idx], df_te)
        # Raw stability binary prediction from u_has_imag
        raw_stab_bin = (~df_te["u_has_imag"].to_numpy()).astype(int)
        y_bin = (y_stab[te_idx] == 0).astype(int)
        m_raw["stab_bin_macro_f1"] = float(f1_score(y_bin, raw_stab_bin, average="macro", zero_division=0))
        m_raw["stab_bin_auroc"] = float(roc_auc_score(y_bin, df_te["u_min_freq_thz"].to_numpy())) if len(np.unique(y_bin)) > 1 else np.nan
        m_raw["stab_4cls_macro_f1"] = np.nan
        summary_rows.append({"protocol": pname, "model": "B1_Raw_MACE_MP0", **m_raw})

        # Secondary raw uMLIPs on overlapping test crystals
        for mname, (df_s_idx, dos_s_map) in sec_umlips.items():
            sub_idx = [idx for idx in te_idx if all_mp_ids[idx] in dos_s_map]
            if len(sub_idx) > 20:
                df_sub = df_all.iloc[sub_idx].reset_index(drop=True)
                g_sub = np.stack([dos_s_map[all_mp_ids[i]] for i in sub_idx], axis=0)
                m_sec, _, _ = phdos_metrics(g_sub, y_phdos[sub_idx], df_sub)
                summary_rows.append({"protocol": pname, "model": f"B1_Raw_{mname.upper()}", **m_sec})

        # B2: Linear-Scale-uMLIP (fit global alpha on tr_idx minimizing mean WD1)
        def _obj_alpha(a):
            g_tr_s = scale_phdos_np(u_phdos[tr_idx], a)
            c1 = np.cumsum(g_tr_s * DW_CM1, axis=1)
            c2 = np.cumsum(y_phdos[tr_idx] * DW_CM1, axis=1)
            return float(np.mean(np.sum(np.abs(c1 - c2), axis=1) * DW_CM1))
        opt_a = minimize_scalar(_obj_alpha, bounds=(0.85, 1.25), method="bounded")
        alpha_star = float(opt_a.x)
        g_lin_te = scale_phdos_np(u_phdos[te_idx], alpha_star)
        m_lin, _, _ = phdos_metrics(g_lin_te, y_phdos[te_idx], df_te)
        m_lin["alpha_fit"] = alpha_star
        summary_rows.append({"protocol": pname, "model": "B2_LinearScale_uMLIP", **m_lin})

        # B4: Physics-Delta-LightGBM
        g_lgb_te, stab_lgb_te, lgb_pack = run_delta_lgbm(tr_idx, te_idx, full_X, u_phdos, y_phdos, df_all, seed=args.seed)
        m_lgb, _, _ = phdos_metrics(g_lgb_te, y_phdos[te_idx], df_te)
        # Also record direct scalar-delta LightGBM MAE on F300 & S300 (real_freq)
        rf_m = (df_te["phonon_stability_class"].to_numpy() == "real_frequencies") & np.isfinite(df_te["S_300"].to_numpy())
        if rf_m.sum() > 2:
            m_lgb["F300_rf_direct_lgbm_mev"] = float(np.mean(np.abs(lgb_pack["F_300"][rf_m] - df_te["F_300"].to_numpy()[rf_m])) / J_PER_MEV)
            m_lgb["S300_rf_direct_lgbm"] = float(np.mean(np.abs(lgb_pack["S_300"][rf_m] - df_te["S_300"].to_numpy()[rf_m])))
        m_lgb.update(stability_metrics(stab_lgb_te, y_stab[te_idx]))
        summary_rows.append({"protocol": pname, "model": "B4_PhysicsDelta_LGBM", **m_lgb})

        # B3: Direct-3D-PhDOS-GNN (no uMLIP prior)
        g_dir_te, stab_dir_te, pred_dir_fn, _ = train_and_predict_nn(
            Direct3DPhDOSGNN, {"hid": 128, "n_layers": 4, "tab_struct_dim": struct_X.shape[1]},
            tr_idx, te_idx, all_mp_ids, graphs, struct_X, full_X, u_phdos, y_phdos, y_stab,
            device, epochs=args.epochs, seed=args.seed,
        )
        m_dir, _, _ = phdos_metrics(g_dir_te, y_phdos[te_idx], df_te)
        m_dir.update(stability_metrics(stab_dir_te, y_stab[te_idx]))
        summary_rows.append({"protocol": pname, "model": "B3_Direct3D_PhDOS_GNN", **m_dir})

        # Ours: SpectroDeltaNet-v0
        g_ours_te, stab_ours_te, pred_ours_fn, _ = train_and_predict_nn(
            SpectroDeltaNet, {"hid": 128, "n_layers": 4, "cue_dim": full_X.shape[1]},
            tr_idx, te_idx, all_mp_ids, graphs, struct_X, full_X, u_phdos, y_phdos, y_stab,
            device, epochs=args.epochs, seed=args.seed,
        )
        m_ours, _, wd1_ours = phdos_metrics(g_ours_te, y_phdos[te_idx], df_te)
        m_ours.update(stability_metrics(stab_ours_te, y_stab[te_idx]))
        summary_rows.append({"protocol": pname, "model": "Ours_SpectroDeltaNet_v0", **m_ours})

        print(f"  Raw MACE-MP-0      : WD1={m_raw['phdos_wd1_cm1']:5.2f} cm-1 | w1_bias={m_raw['w1_bias_cm1']:+6.2f} | F300={m_raw.get('F300_rf_mae_mev',np.nan):5.2f} meV/at | S300={m_raw.get('S300_rf_mae',np.nan):5.2f} | StabAUROC={m_raw['stab_bin_auroc']:.3f}")
        print(f"  LinearScale(a={alpha_star:.3f}): WD1={m_lin['phdos_wd1_cm1']:5.2f} cm-1 | w1_bias={m_lin['w1_bias_cm1']:+6.2f} | F300={m_lin.get('F300_rf_mae_mev',np.nan):5.2f} meV/at | S300={m_lin.get('S300_rf_mae',np.nan):5.2f}")
        print(f"  Direct3D-GNN (B3)  : WD1={m_dir['phdos_wd1_cm1']:5.2f} cm-1 | w1_bias={m_dir['w1_bias_cm1']:+6.2f} | F300={m_dir.get('F300_rf_mae_mev',np.nan):5.2f} meV/at | S300={m_dir.get('S300_rf_mae',np.nan):5.2f} | StabAUROC={m_dir['stab_bin_auroc']:.3f} (4clsF1={m_dir['stab_4cls_macro_f1']:.3f})")
        print(f"  Delta-LGBM (B4)    : WD1={m_lgb['phdos_wd1_cm1']:5.2f} cm-1 | w1_bias={m_lgb['w1_bias_cm1']:+6.2f} | F300={m_lgb.get('F300_rf_mae_mev',np.nan):5.2f} meV/at (dir={m_lgb.get('F300_rf_direct_lgbm_mev',np.nan):4.2f}) | S300={m_lgb.get('S300_rf_mae',np.nan):5.2f} | StabAUROC={m_lgb['stab_bin_auroc']:.3f}")
        print(f"  SpectroDeltaNet-v0 : WD1={m_ours['phdos_wd1_cm1']:5.2f} cm-1 | w1_bias={m_ours['w1_bias_cm1']:+6.2f} | F300={m_ours.get('F300_rf_mae_mev',np.nan):5.2f} meV/at | S300={m_ours.get('S300_rf_mae',np.nan):5.2f} | StabAUROC={m_ours['stab_bin_auroc']:.3f} (4clsF1={m_ours['stab_4cls_macro_f1']:.3f})")

        # Stratified softening physics breakdown on chemsys_fold0
        if pname == "chemsys_fold0":
            chemsys_predictor_cache = {
                "tr_idx": tr_idx, "te_idx": te_idx, "alpha_star": alpha_star,
                "pred_ours_fn": pred_ours_fn, "pred_dir_fn": pred_dir_fn, "lgb_pack": lgb_pack,
            }
            for strata_name, mask in [
                ("all_test", np.ones(len(df_te), dtype=bool)),
                ("has_nac_True", df_te["has_nac"].to_numpy(dtype=bool)),
                ("has_nac_False", ~df_te["has_nac"].to_numpy(dtype=bool)),
                ("is_hubbard_True", df_te["is_hubbard"].to_numpy(dtype=bool)),
                ("is_hubbard_False", ~df_te["is_hubbard"].to_numpy(dtype=bool)),
                ("has_mag_el_True", df_te["has_mag_el"].to_numpy(dtype=bool)),
                ("has_mag_el_False", ~df_te["has_mag_el"].to_numpy(dtype=bool)),
                ("high_pressure_absP>3GPa", np.abs(df_te["u_pressure_gpa"].to_numpy()) > 3.0),
                ("low_pressure_absP<=3GPa", np.abs(df_te["u_pressure_gpa"].to_numpy()) <= 3.0),
            ]:
                if mask.sum() < 5:
                    continue
                s_raw, _, _ = phdos_metrics(u_phdos[te_idx[mask]], y_phdos[te_idx[mask]], df_te[mask].reset_index(drop=True))
                s_lin, _, _ = phdos_metrics(g_lin_te[mask], y_phdos[te_idx[mask]], df_te[mask].reset_index(drop=True))
                s_ours, _, _ = phdos_metrics(g_ours_te[mask], y_phdos[te_idx[mask]], df_te[mask].reset_index(drop=True))
                stratified_rows.append({
                    "stratum": strata_name, "N": int(mask.sum()),
                    "raw_wd1": s_raw["phdos_wd1_cm1"], "raw_w1_bias": s_raw["w1_bias_cm1"], "raw_S300_mae": s_raw.get("S300_rf_mae", np.nan),
                    "lin_wd1": s_lin["phdos_wd1_cm1"], "lin_S300_mae": s_lin.get("S300_rf_mae", np.nan),
                    "ours_wd1": s_ours["phdos_wd1_cm1"], "ours_w1_bias": s_ours["w1_bias_cm1"], "ours_S300_mae": s_ours.get("S300_rf_mae", np.nan),
                })

            # Save per-sample predictions on chemsys_fold0 for deep residual diagnostics
            th_o = bose_einstein_np(g_ours_te)
            th_r = bose_einstein_np(u_phdos[te_idx])
            pd.DataFrame({
                "mp_id": df_te["mp_id"], "formula": df_te["formula_pretty"], "chemsys": df_te["chemsys"],
                "stability_true": df_te["phonon_stability_class"], "has_nac": df_te["has_nac"],
                "is_hubbard": df_te["is_hubbard"], "u_pressure_gpa": df_te["u_pressure_gpa"],
                "S300_true": df_te["S_300"], "S300_raw": th_r["S_300"], "S300_ours": th_o["S_300"],
                "F300_true_mev": df_te["F_300"] / J_PER_MEV, "F300_raw_mev": th_r["F_300"] / J_PER_MEV, "F300_ours_mev": th_o["F_300"] / J_PER_MEV,
                "wd1_raw": wd1_raw, "wd1_ours": wd1_ours,
            }).to_csv(os.path.join(args.probe_dir, "chemsys_fold0_predictions.csv"), index=False)

    # 3. External Zero-Shot Benchmarks (using crystals excluded from chemsys_fold0 training set!)
    print("\n=== External Zero-Shot Validation (held-out chemical systems relative to chemsys_fold0 train) ===")
    tr_chemsys = set(df_all.iloc[chemsys_predictor_cache["tr_idx"]]["chemsys"])
    ext_rows = []

    # 3a. NIST-JANAF Experimental Calorimetry (zero-shot unseen chemsys OR leave-chemsys-out)
    df_janaf = pd.read_csv(os.path.join(args.data_dir, "nist_janaf_matched.csv"))
    # Train a clean dedicated model holding out ALL NIST-JANAF chemsys so we evaluate on ALL matched NIST-JANAF crystals leak-free!
    janaf_chemsys = set(df_janaf["chemsys"])
    janaf_ids_in_all = [m for m in df_janaf["mp_id"] if m in id_to_idx]
    tr_no_janaf = np.array([i for i, cs in enumerate(df_all["chemsys"]) if (cs not in janaf_chemsys) and (not df_all.iloc[i]["is_high_id_ood"])], dtype=int)
    te_janaf = np.array([id_to_idx[m] for m in janaf_ids_in_all], dtype=int)
    print(f"  [NIST-JANAF Leak-Free Holdout]: train(no JANAF chemsys)={len(tr_no_janaf)}, test JANAF crystals={len(te_janaf)}")

    g_j_ours, _, _, _ = train_and_predict_nn(
        SpectroDeltaNet, {"hid": 128, "n_layers": 4, "cue_dim": full_X.shape[1]},
        tr_no_janaf, te_janaf, all_mp_ids, graphs, struct_X, full_X, u_phdos, y_phdos, y_stab,
        device, epochs=args.epochs, seed=args.seed,
    )
    g_j_dir, _, _, _ = train_and_predict_nn(
        Direct3DPhDOSGNN, {"hid": 128, "n_layers": 4, "tab_struct_dim": struct_X.shape[1]},
        tr_no_janaf, te_janaf, all_mp_ids, graphs, struct_X, full_X, u_phdos, y_phdos, y_stab,
        device, epochs=args.epochs, seed=args.seed,
    )
    opt_aj = minimize_scalar(
        lambda a: float(np.mean(np.sum(np.abs(np.cumsum(scale_phdos_np(u_phdos[tr_no_janaf], a) * DW_CM1, axis=1) - np.cumsum(y_phdos[tr_no_janaf] * DW_CM1, axis=1)), axis=1) * DW_CM1)),
        bounds=(0.85, 1.25), method="bounded",
    )
    g_j_lin = scale_phdos_np(u_phdos[te_janaf], float(opt_aj.x))
    g_j_lgb, _, lgb_j_pack = run_delta_lgbm(tr_no_janaf, te_janaf, full_X, u_phdos, y_phdos, df_all, seed=args.seed)

    j_map = df_janaf.set_index("mp_id")
    j_sub = j_map.loc[janaf_ids_in_all].reset_index()
    # Evaluate on non-magnetic real-frequency NIST-JANAF crystals AND all valid NIST-JANAF crystals
    for subset_tag, mask_j in [
        ("NIST_JANAF_all_valid", np.isfinite(j_sub["S_exp_300"].to_numpy())),
        ("NIST_JANAF_nonmag_realfreq", np.isfinite(j_sub["S_exp_300"].to_numpy()) & (~j_sub["is_mag_or_hub"].to_numpy(dtype=bool)) & (j_sub["phonon_stability_class"].to_numpy() == "real_frequencies")),
    ]:
        if mask_j.sum() < 5:
            continue
        s_exp300 = j_sub["S_exp_300"].to_numpy()[mask_j]
        gd_exp300 = j_sub["Gd_exp_300"].to_numpy()[mask_j] / J_PER_MEV
        gd_exp500 = j_sub["Gd_exp_500"].to_numpy()[mask_j] / J_PER_MEV
        gd_exp800 = j_sub["Gd_exp_800"].to_numpy()[mask_j] / J_PER_MEV
        v500 = np.isfinite(gd_exp500)
        v800 = np.isfinite(gd_exp800)

        # B0: Bartel-2018-SISSO
        sis300 = j_sub["Gd_sisso_300"].to_numpy()[mask_j] / J_PER_MEV
        sis500 = j_sub["Gd_sisso_500"].to_numpy()[mask_j] / J_PER_MEV
        sis800 = j_sub["Gd_sisso_800"].to_numpy()[mask_j] / J_PER_MEV
        ext_rows.append({
            "benchmark": subset_tag, "model": "B0_Bartel2018_SISSO", "N": int(mask_j.sum()),
            "S300_exp_mae": np.nan, "S300_exp_bias": np.nan, "S300_exp_spearman": np.nan,
            "Gd300_exp_mae_mev": float(np.nanmean(np.abs(sis300 - gd_exp300))),
            "Gd500_exp_mae_mev": float(np.nanmean(np.abs(sis500[v500] - gd_exp500[v500]))),
            "Gd800_exp_mae_mev": float(np.nanmean(np.abs(sis800[v800] - gd_exp800[v800]))) if v800.sum() > 0 else np.nan,
        })

        # Reference DFT MP v1.2
        ext_rows.append({
            "benchmark": subset_tag, "model": "DFT_Ref_MP_v12_PBEsol", "N": int(mask_j.sum()),
            "S300_exp_mae": float(np.nanmean(np.abs(j_sub["S_mp_300"].to_numpy()[mask_j] - s_exp300))),
            "S300_exp_bias": float(np.nanmean(j_sub["S_mp_300"].to_numpy()[mask_j] - s_exp300)),
            "S300_exp_spearman": float(spearmanr(j_sub["S_mp_300"].to_numpy()[mask_j], s_exp300).statistic),
            "Gd300_exp_mae_mev": float(np.nanmean(np.abs(j_sub["Gd_mp_300"].to_numpy()[mask_j] / J_PER_MEV - gd_exp300))),
            "Gd500_exp_mae_mev": float(np.nanmean(np.abs(j_sub["Gd_mp_500"].to_numpy()[mask_j][v500] / J_PER_MEV - gd_exp500[v500]))),
            "Gd800_exp_mae_mev": float(np.nanmean(np.abs(j_sub["Gd_mp_800"].to_numpy()[mask_j][v800] / J_PER_MEV - gd_exp800[v800]))) if v800.sum() > 0 else np.nan,
        })

        for mlabel, g_arr in [
            ("B1_Raw_MACE_MP0", u_phdos[te_janaf]),
            ("B2_LinearScale_uMLIP", g_j_lin),
            ("B3_Direct3D_PhDOS_GNN", g_j_dir),
            ("B4_PhysicsDelta_LGBM", g_j_lgb),
            ("Ours_SpectroDeltaNet_v0", g_j_ours),
        ]:
            th = bose_einstein_np(g_arr[mask_j])
            ext_rows.append({
                "benchmark": subset_tag, "model": mlabel, "N": int(mask_j.sum()),
                "S300_exp_mae": float(np.mean(np.abs(th["S_300"] - s_exp300))),
                "S300_exp_bias": float(np.mean(th["S_300"] - s_exp300)),
                "S300_exp_spearman": float(spearmanr(th["S_300"], s_exp300).statistic),
                "Gd300_exp_mae_mev": float(np.mean(np.abs(th["Gd_300"] / J_PER_MEV - gd_exp300))),
                "Gd500_exp_mae_mev": float(np.mean(np.abs(th["Gd_500"][v500] / J_PER_MEV - gd_exp500[v500]))),
                "Gd800_exp_mae_mev": float(np.mean(np.abs(th["Gd_800"][v800] / J_PER_MEV - gd_exp800[v800]))) if v800.sum() > 0 else np.nan,
            })

        # Secondary uMLIPs on JANAF subset
        for mname, (_, dos_s_map) in sec_umlips.items():
            sub_m = np.array([m in dos_s_map for m in janaf_ids_in_all]) & mask_j
            if sub_m.sum() > 5:
                g_s = np.stack([dos_s_map[janaf_ids_in_all[i]] for i in np.where(sub_m)[0]], axis=0)
                th = bose_einstein_np(g_s)
                se = j_sub["S_exp_300"].to_numpy()[sub_m]
                g3 = j_sub["Gd_exp_300"].to_numpy()[sub_m] / J_PER_MEV
                g5 = j_sub["Gd_exp_500"].to_numpy()[sub_m] / J_PER_MEV
                g8 = j_sub["Gd_exp_800"].to_numpy()[sub_m] / J_PER_MEV
                v5, v8 = np.isfinite(g5), np.isfinite(g8)
                ext_rows.append({
                    "benchmark": subset_tag, "model": f"B1_Raw_{mname.upper()}", "N": int(sub_m.sum()),
                    "S300_exp_mae": float(np.mean(np.abs(th["S_300"] - se))),
                    "S300_exp_bias": float(np.mean(th["S_300"] - se)),
                    "S300_exp_spearman": float(spearmanr(th["S_300"], se).statistic),
                    "Gd300_exp_mae_mev": float(np.mean(np.abs(th["Gd_300"] / J_PER_MEV - g3))),
                    "Gd500_exp_mae_mev": float(np.mean(np.abs(th["Gd_500"][v5] / J_PER_MEV - g5[v5]))),
                    "Gd800_exp_mae_mev": float(np.mean(np.abs(th["Gd_800"][v8] / J_PER_MEV - g8[v8]))) if v8.sum() > 0 else np.nan,
                })

    # 3b. Cross-code/cross-functional transfer on Petretto DFPT & Han and Cheng force-set benchmark (held-out chemical systems)
    df_pet = pd.read_csv(os.path.join(args.data_dir, "petretto_meta.csv")).set_index("mp_id")
    pet_npz = np.load(os.path.join(args.data_dir, "petretto_1521.npz"), allow_pickle=True)
    pet_dos_map = {str(m): pet_npz["phdos"][i] for i, m in enumerate(pet_npz["mp_ids"])}

    loew_csv = os.path.join(args.probe_dir, "loew_pbe_computed.csv")
    loew_npz_p = os.path.join(args.probe_dir, "loew_pbe_phdos.npz")
    df_loew_c = pd.read_csv(loew_csv).set_index("mp_id") if os.path.exists(loew_csv) else None
    loew_dos_map = {}
    if os.path.exists(loew_npz_p):
        lz = np.load(loew_npz_p, allow_pickle=True)
        loew_dos_map = {str(m): lz["phdos"][i] for i, m in enumerate(lz["mp_ids"])}

    te_cs = chemsys_predictor_cache["te_idx"]
    g_cs_ours, _ = chemsys_predictor_cache["pred_ours_fn"](te_cs)
    g_cs_dir, _ = chemsys_predictor_cache["pred_dir_fn"](te_cs)
    g_cs_lin = scale_phdos_np(u_phdos[te_cs], chemsys_predictor_cache["alpha_star"])

    for ext_name, ext_df, ext_dos_map, s_col in [
        ("External_Petretto_ABINIT_DFPT", df_pet, pet_dos_map, "S_300"),
        ("External_Loew_VASP_PBE", df_loew_c, loew_dos_map, "S_300"),
    ]:
        if ext_df is None:
            continue
        sub_pos = [k for k, idx in enumerate(te_cs) if (all_mp_ids[idx] in ext_dos_map) and (all_mp_ids[idx] in ext_df.index) and np.isfinite(ext_df.loc[all_mp_ids[idx], s_col])]
        if len(sub_pos) < 10:
            continue
        sub_ids = [all_mp_ids[te_cs[k]] for k in sub_pos]
        g_ext_true = np.stack([ext_dos_map[m] for m in sub_ids], axis=0)
        s_ext_true = np.array([ext_df.loc[m, s_col] for m in sub_ids], dtype=np.float64)
        for mlabel, g_arr in [
            ("B1_Raw_MACE_MP0", u_phdos[te_cs[sub_pos]]),
            ("B2_LinearScale_uMLIP", g_cs_lin[sub_pos]),
            ("B3_Direct3D_PhDOS_GNN", g_cs_dir[sub_pos]),
            ("Ours_SpectroDeltaNet_v0", g_cs_ours[sub_pos]),
        ]:
            th = bose_einstein_np(g_arr)
            wd = float(np.mean(np.sum(np.abs(np.cumsum(g_arr * DW_CM1, axis=1) - np.cumsum(g_ext_true * DW_CM1, axis=1)), axis=1) * DW_CM1))
            ext_rows.append({
                "benchmark": ext_name, "model": mlabel, "N": len(sub_ids),
                "phdos_wd1_ext_cm1": wd,
                "S300_exp_mae": float(np.mean(np.abs(th["S_300"] - s_ext_true))),
                "S300_exp_bias": float(np.mean(th["S_300"] - s_ext_true)),
                "S300_exp_spearman": float(spearmanr(th["S_300"], s_ext_true).statistic),
            })

    # Save all tables
    df_sum = pd.DataFrame(summary_rows)
    df_strat = pd.DataFrame(stratified_rows)
    df_ext = pd.DataFrame(ext_rows)
    df_sum.to_csv(os.path.join(args.probe_dir, "stage1_probe_internal_metrics.csv"), index=False)
    df_strat.to_csv(os.path.join(args.probe_dir, "stage1_probe_stratified_softening.csv"), index=False)
    df_ext.to_csv(os.path.join(args.probe_dir, "stage1_probe_external_metrics.csv"), index=False)

    print("\n=== EXTERNAL VALIDATION SUMMARY ===")
    print(df_ext.to_string(index=False))
    print("\n=== STRATIFIED SOFTENING BREAKDOWN (chemsys_fold0) ===")
    print(df_strat.to_string(index=False))
    print("\nSTAGE-1 FAST PROBE COMPLETE.")


if __name__ == "__main__":
    main()
