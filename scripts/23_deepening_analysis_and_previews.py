"""Pure-CPU Statistical Mechanics, Spectral Shape vs. Scale Decomposition,
Discretization Audit, and NIST-JANAF 70-Compound Verification.

Reads ONLY from:
  - results/stage2_deepening/{deepening_chemsys_*.npz, deepening_janaf_*.npz, train_meta_*.json}
  - results/stage2_closure/{results_5fold_*.csv, master_external_oof_summary.csv}
  - data/processed/{mp_v12_meta.csv, nist_janaf_matched.csv}
  - literature/si/Bartel_2018_SupplementaryData1_FactSage.csv

Writes ONLY into results/stage2_deepening/ and results/stage2_deepening/figures_preview/.
"""

import argparse
import importlib.util
import json
import math
import os
import re
import warnings

warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.stats import spearmanr

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJ, "data", "processed")
S2_DIR = os.path.join(PROJ, "results", "stage2_closure")
DEEP_DIR = os.path.join(PROJ, "results", "stage2_deepening")
PREV_DIR = os.path.join(DEEP_DIR, "figures_preview")
os.makedirs(PREV_DIR, exist_ok=True)

HC_KB_CM_K = 1.4387768775039337
R_GAS = 8.31446261815324
J_PER_MEV = 96.48533212331001
N_BINS = 160
F_MAX_CM1 = 2000.0
DW_CM1 = F_MAX_CM1 / N_BINS
BIN_CENTERS = np.linspace(DW_CM1 * 0.5, F_MAX_CM1 - DW_CM1 * 0.5, N_BINS, dtype=np.float64)

BACKBONES = ["chgnet", "mace_mp0", "mace_mpa0"]
BB_LABELS = {"chgnet": "CHGNet-0.3.0", "mace_mp0": "MACE-MP-0", "mace_mpa0": "MACE-MPA-0"}
MODELS_7 = ["Raw", "LinearScale", "LightGBM", "SDN_Scale", "SDN_Scale_Wide", "SDN_Warp", "SDN_Full"]
NPZ_KEYS = {
    "Raw": "g_raw",
    "LinearScale": "g_lin",
    "LightGBM": "g_lgbm",
    "SDN_Scale": "g_SDN_Scale",
    "SDN_Scale_Wide": "g_SDN_Scale_Wide",
    "SDN_Warp": "g_SDN_Warp",
    "SDN_Full": "g_SDN_Full",
}


def load_atomic_masses() -> dict:
    spec = importlib.util.spec_from_file_location("m01", os.path.join(PROJ, "scripts", "01_extract_and_align_four_dbs.py"))
    m01 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m01)
    return m01.ATOMIC_MASSES


# ==============================================================================
# Core Exact Physical Integrators & Scaling Operators
# ==============================================================================
def normalize_prob(g: np.ndarray) -> np.ndarray:
    p = np.asarray(g, dtype=np.float64) * DW_CM1
    return p / np.maximum(np.sum(p, axis=-1, keepdims=True), 1e-12)


def thermo_from_weights_and_freqs(p: np.ndarray, freqs: np.ndarray, temps=(300.0, 500.0, 800.0)) -> dict:
    """Compute exact ZPE, F_th(T), F_vib(T), S_vib(T), C_V(T), w1, and log-moment L."""
    p = p / np.maximum(np.sum(p, axis=1, keepdims=True), 1e-12)
    f = np.asarray(freqs, dtype=np.float64)
    w1 = np.sum(p * f, axis=1)
    # ZPE per atom (meV/atom): 1.5 * R * (hc/kB) * <w> / J_PER_MEV
    zpe_mev = (1.5 * R_GAS * HC_KB_CM_K * w1) / J_PER_MEV

    # Log-frequency moment L = <ln(w / <w>)> = ln(w_geo / w_arith)
    # Computed naturally over positive bin centers (>0, no arbitrary epsilon)
    log_ratio = np.log(f / np.maximum(w1[:, None], 1e-12))
    L_all = np.sum(p * log_ratio, axis=1)
    # Sensitivity excluding lowest bin b=0 (w >= 18.75 cm^-1) and lowest 2 bins b<2 (w >= 31.25 cm^-1)
    p_nob0 = p[:, 1:] / np.maximum(np.sum(p[:, 1:], axis=1, keepdims=True), 1e-12)
    w1_nob0 = np.sum(p_nob0 * f[:, 1:], axis=1)
    L_nob0 = np.sum(p_nob0 * np.log(f[:, 1:] / np.maximum(w1_nob0[:, None], 1e-12)), axis=1)

    p_nob01 = p[:, 2:] / np.maximum(np.sum(p[:, 2:], axis=1, keepdims=True), 1e-12)
    w1_nob01 = np.sum(p_nob01 * f[:, 2:], axis=1)
    L_nob01 = np.sum(p_nob01 * np.log(f[:, 2:] / np.maximum(w1_nob01[:, None], 1e-12)), axis=1)
    top_bin_mass = np.sum(p[:, -2:], axis=1)

    out = {"w1": w1, "zpe_mev": zpe_mev, "L": L_all, "L_nob0": L_nob0, "L_nob01": L_nob01, "top_bin_mass": top_bin_mass}
    for T in temps:
        x = (HC_KB_CM_K * f) / T
        ex = np.exp(-x)
        om = np.maximum(1.0 - ex, 1e-300)
        log1m = np.log(om)
        occ = ex / om
        tk = f"{T:g}"
        fth_mev = (3.0 * R_GAS * T * np.sum(p * log1m, axis=1)) / J_PER_MEV
        fvib_mev = zpe_mev + fth_mev
        s_j = 3.0 * R_GAS * np.sum(p * (x * occ - log1m), axis=1)
        cv_j = 3.0 * R_GAS * np.sum(p * (x * x * ex / (om * om)), axis=1)
        out[f"Fth_{tk}"] = fth_mev
        out[f"Fvib_{tk}"] = fvib_mev
        out[f"S_{tk}"] = s_j
        out[f"Cv_{tk}"] = cv_j
    return out


def signed_band_contributions(p_pred: np.ndarray, p_true: np.ndarray, temps=(300.0, 500.0, 800.0)) -> dict:
    """Signed frequency-band contributions to delta_F_vib(T) and delta_S_vib(T) (exact sum == total)."""
    dp = p_pred - p_true
    w = BIN_CENTERS[None, :]
    bands = {
        "low_0_200": BIN_CENTERS < 200.0,
        "mid_200_500": (BIN_CENTERS >= 200.0) & (BIN_CENTERS < 500.0),
        "high_500_2000": BIN_CENTERS >= 500.0,
    }
    res = {}
    for T in temps:
        tk = f"{T:g}"
        x = (HC_KB_CM_K * w) / T
        ex = np.exp(-x)
        om = np.maximum(1.0 - ex, 1e-300)
        log1m = np.log(om)
        occ = ex / om
        kern_F = (3.0 * R_GAS * (0.5 * HC_KB_CM_K * w + T * log1m)) / J_PER_MEV
        kern_Fth = (3.0 * R_GAS * T * log1m) / J_PER_MEV
        kern_S = 3.0 * R_GAS * (x * occ - log1m)
        for bname, mask in bands.items():
            res[f"dF_{tk}_{bname}"] = np.sum(dp[:, mask] * kern_F[:, mask], axis=1)
            res[f"dFth_{tk}_{bname}"] = np.sum(dp[:, mask] * kern_Fth[:, mask], axis=1)
            res[f"dS_{tk}_{bname}"] = np.sum(dp[:, mask] * kern_S[:, mask], axis=1)
    return res


def operator_grid_redistribute(p_weights: np.ndarray, alpha: np.ndarray):
    """Operator 2: Linear probability-mass redistribution of alpha*BIN_CENTERS onto fixed 160-bin grid."""
    N = p_weights.shape[0]
    freqs_scaled = BIN_CENTERS[None, :] * alpha[:, None]
    pos = freqs_scaled / DW_CM1 - 0.5
    i0 = np.floor(pos).astype(int)
    w1 = pos - i0
    w0 = 1.0 - w1
    i1 = i0 + 1
    p_out = np.zeros_like(p_weights)
    out_mass = np.zeros(N, dtype=np.float64)
    for k in range(N_BINS):
        pk = p_weights[:, k]
        j0 = i0[:, k]
        j1 = i1[:, k]
        m0 = (j0 >= 0) & (j0 < N_BINS)
        m1 = (j1 >= 0) & (j1 < N_BINS)
        out_mass += pk * (~m0) * w0[:, k] + pk * (~m1) * w1[:, k]
        r0 = np.where(m0)[0]
        if len(r0):
            np.add.at(p_out, (r0, j0[r0]), pk[r0] * w0[r0, k])
        r1 = np.where(m1)[0]
        if len(r1):
            np.add.at(p_out, (r1, j1[r1]), pk[r1] * w1[r1, k])
    tot = np.sum(p_out, axis=1, keepdims=True)
    p_out = np.where(tot > 1e-12, p_out / np.maximum(tot, 1e-12), p_weights)
    return p_out, out_mass


def operator_neural_warp(g_prior: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    """Operator 3: Exact NumPy replica of PyTorch warp_phdos (u in [0,1], align_corners=True, beta=0)."""
    # PyTorch align_corners=True maps x in [-1, 1] -> pixel index idx = u_src * (N_BINS - 1)
    # where u = linspace(0, 1, N_BINS) maps pixel center BIN_CENTERS[k] -> k/(N_BINS-1), giving +6.25*(1-1/alpha) shift
    u = np.linspace(0.0, 1.0, N_BINS, dtype=np.float64)
    idx_grid = np.arange(N_BINS, dtype=np.float64)
    out = np.zeros_like(g_prior, dtype=np.float64)
    for i in range(len(g_prior)):
        u_src = u / max(float(alpha[i]), 1e-4)
        idx_src = u_src * (N_BINS - 1)
        gn = np.interp(idx_src, idx_grid, g_prior[i], left=0.0, right=0.0)
        gn = np.maximum(gn, 0.0)
        area = np.sum(gn) * DW_CM1
        out[i] = gn / area if area > 1e-12 else g_prior[i]
    return out


def wd1_exact_discrete(p1: np.ndarray, x1: np.ndarray, p2: np.ndarray, x2: np.ndarray) -> float:
    p1 = p1 / max(p1.sum(), 1e-12)
    p2 = p2 / max(p2.sum(), 1e-12)
    all_x = np.unique(np.concatenate([x1, x2]))
    c1 = np.searchsorted(x1, all_x, side="right")
    c2 = np.searchsorted(x2, all_x, side="right")
    cdf1 = np.concatenate([[0.0], np.cumsum(p1)])[c1]
    cdf2 = np.concatenate([[0.0], np.cumsum(p2)])[c2]
    return float(np.sum(np.abs(cdf1[:-1] - cdf2[:-1]) * np.diff(all_x)))


def wd1_grid_batch(g1: np.ndarray, g2: np.ndarray) -> np.ndarray:
    return np.sum(np.abs(np.cumsum(g1 * DW_CM1, axis=1) - np.cumsum(g2 * DW_CM1, axis=1)), axis=1) * DW_CM1


def oracle_pure_continuous_wd1(p_u: np.ndarray, p_t: np.ndarray) -> tuple[float, float]:
    """Exact closed-form weighted-median minimizer for 1D W1:
    min_{alpha>0} WD1(p_u @ alpha*w, p_t @ w) = int_0^1 |alpha * Q_u(q) - Q_t(q)| dq.
    """
    mu = p_u > 0.0
    mt = p_t > 0.0
    pu = p_u[mu] / np.sum(p_u[mu])
    pt = p_t[mt] / np.sum(p_t[mt])
    xu = BIN_CENTERS[mu]
    xt = BIN_CENTERS[mt]

    cu = np.cumsum(pu)
    ct = np.cumsum(pt)
    cu[-1] = 1.0
    ct[-1] = 1.0

    q = np.unique(np.concatenate([[0.0], cu, ct, [1.0]]))
    dq = np.diff(q)
    keep = dq > 1e-15
    dq = dq[keep]
    qm = 0.5 * (q[:-1][keep] + q[1:][keep])

    iu = np.clip(np.searchsorted(cu, qm, side="left"), 0, len(xu) - 1)
    it = np.clip(np.searchsorted(ct, qm, side="left"), 0, len(xt) - 1)
    x_u = xu[iu]
    x_t = xt[it]

    ratios = x_t / x_u
    weights = dq * x_u
    order = np.argsort(ratios)
    r_sorted = ratios[order]
    w_sorted = weights[order]
    idx = int(np.searchsorted(np.cumsum(w_sorted), 0.5 * np.sum(w_sorted), side="left"))
    idx = min(max(idx, 0), len(r_sorted) - 1)
    alpha_star = float(r_sorted[idx])
    wd_star = wd1_exact_discrete(p_u, BIN_CENTERS * alpha_star, p_t, BIN_CENTERS)
    return float(wd_star), alpha_star


def oracle_fixed_grid_wd1(g_u: np.ndarray, g_t: np.ndarray) -> tuple[float, float]:
    """Oracle optimal single-parameter scaling under fixed-grid np.interp (04_stage1 scale_phdos_np)."""
    c_t = np.cumsum(g_t * DW_CM1)
    c_u = np.cumsum(g_u * DW_CM1)
    qs = np.linspace(0.10, 0.90, 9)
    q_u = np.interp(qs, c_u, BIN_CENTERS)
    q_t = np.interp(qs, c_t, BIN_CENTERS)
    cands = np.unique(np.clip(np.concatenate([q_t / np.maximum(q_u, 1e-3), [0.85, 1.0, 1.20]]), 0.45, 2.20))

    def _eval(a):
        w_src = BIN_CENTERS / max(a, 1e-4)
        gn = np.interp(w_src, BIN_CENTERS, g_u, left=0.0, right=0.0)
        area = np.sum(gn) * DW_CM1
        if area > 1e-12:
            gn = gn / area
        return float(np.sum(np.abs(np.cumsum(gn * DW_CM1) - c_t)) * DW_CM1)

    best_a, best_w = 1.0, 1e9
    for a in cands:
        w = _eval(float(a))
        if w < best_w:
            best_w, best_a = w, float(a)
    res = minimize_scalar(_eval, bounds=(max(0.45, best_a * 0.75), min(2.20, best_a * 1.25)), method="bounded")
    return (float(res.fun), float(res.x)) if res.fun < best_w else (best_w, best_a)


def chemsys_cluster_boot(cs_arr: np.ndarray, va: np.ndarray, vb: np.ndarray, n_boot: int = 10000, seed: int = 42):
    df_t = pd.DataFrame({"cs": cs_arr, "d": va - vb})
    grp = df_t.groupby("cs")["d"]
    sums = grp.sum().to_numpy()
    cnts = grp.count().to_numpy(dtype=float)
    n_cs = len(sums)
    obs = float(sums.sum() / cnts.sum())
    rng = np.random.default_rng(seed)
    diffs = np.empty(n_boot, dtype=np.float64)
    for st in range(0, n_boot, 5000):
        en = min(st + 5000, n_boot)
        idx = rng.integers(0, n_cs, size=(en - st, n_cs))
        diffs[st:en] = (sums[idx].sum(axis=1) / cnts[idx].sum(axis=1))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return obs, float(lo), float(hi), int(n_cs)


# ==============================================================================
# PART 1: REPRODUCTION PARITY AUDIT vs FROZEN stage2_closure
# ==============================================================================
def audit_reproduction_parity(df_meta: pd.DataFrame) -> pd.DataFrame:
    rows = []
    ext_frozen = pd.read_csv(os.path.join(S2_DIR, "master_external_oof_summary.csv"))
    janaf_df = pd.read_csv(os.path.join(DATA_DIR, "nist_janaf_matched.csv"))
    meta_map = df_meta.set_index("mp_id")["phonon_stability_class"].to_dict()

    for bb in BACKBONES:
        cs_z = np.load(os.path.join(DEEP_DIR, f"deepening_chemsys_{bb}.npz"), allow_pickle=True)
        mids = [str(m) for m in cs_z["mp_ids"]]
        folds = [str(f) for f in cs_z["folds"]]
        rf_mask = np.array([meta_map[m] == "real_frequencies" for m in mids])
        f_csv = pd.read_csv(os.path.join(S2_DIR, f"results_5fold_{bb}.csv"))

        for mlbl, g_arr, f_tag in [
            ("SDN_Full", cs_z["g_SDN_Full"], f"Ours_SpectroDeltaNetV1_{bb}"),
        ]:
            th_p = thermo_from_weights_and_freqs(normalize_prob(g_arr), np.broadcast_to(BIN_CENTERS, g_arr.shape))
            th_t = thermo_from_weights_and_freqs(normalize_prob(cs_z["g_dft"]), np.broadcast_to(BIN_CENTERS, g_arr.shape))
            wd = wd1_grid_batch(g_arr, cs_z["g_dft"])

            # 5-fold mean
            f_wd, f_f3, f_s3 = [], [], []
            for fi in range(5):
                fn = f"fold_{fi}"
                fm = np.array([f == fn for f in folds])
                fr = fm & rf_mask
                f_wd.append(np.mean(wd[fm]))
                f_f3.append(np.mean(np.abs(th_p["Fvib_300"][fr] - th_t["Fvib_300"][fr])))
                f_s3.append(np.mean(np.abs(th_p["S_300"][fr] - th_t["S_300"][fr])))

            sub_fr = f_csv[(f_csv["protocol"] == "protocol_chemsys_5fold") & (f_csv["model"] == f_tag)]
            rows.append({
                "scope": "chemsys_5fold_mean", "backbone": bb, "model": mlbl,
                "new_wd1": round(float(np.mean(f_wd)), 3), "frozen_wd1": round(float(sub_fr["phdos_wd1_cm1"].mean()), 3),
                "diff_wd1": round(float(np.mean(f_wd) - sub_fr["phdos_wd1_cm1"].mean()), 3),
                "new_f300": round(float(np.mean(f_f3)), 3), "frozen_f300": round(float(sub_fr["F300_rf_mae_mev"].mean()), 3),
                "diff_f300": round(float(np.mean(f_f3) - sub_fr["F300_rf_mae_mev"].mean()), 3),
                "new_s300": round(float(np.mean(f_s3)), 3), "frozen_s300": round(float(sub_fr["S300_rf_mae"].mean()), 3),
                "diff_s300": round(float(np.mean(f_s3) - sub_fr["S300_rf_mae"].mean()), 3),
            })

        # JANAF 87 parity
        jz = np.load(os.path.join(DEEP_DIR, f"deepening_janaf_{bb}.npz"), allow_pickle=True)
        jmids = [str(m) for m in jz["mp_ids"]]
        j_sub = janaf_df.set_index("mp_id").loc[jmids].reset_index()
        m87 = (np.isfinite(j_sub["S_exp_300"]) & (~j_sub["is_mag_or_hub"].astype(bool)) & (j_sub["phonon_stability_class"] == "real_frequencies")).to_numpy()
        g_j = jz["g_SDN_Full"][m87]
        th_j = thermo_from_weights_and_freqs(normalize_prob(g_j), np.broadcast_to(BIN_CENTERS, g_j.shape))
        u298 = (1.5 * R_GAS * HC_KB_CM_K * np.sum(normalize_prob(g_j) * BIN_CENTERS[None, :], axis=1) +
                3.0 * R_GAS * 298.15 * np.sum(normalize_prob(g_j) * (lambda x: x * np.exp(-x) / np.maximum(1.0 - np.exp(-x), 1e-300))((HC_KB_CM_K * BIN_CENTERS[None, :]) / 298.15), axis=1)) / J_PER_MEV
        s3_new = float(np.mean(np.abs(th_j["S_300"] - j_sub.loc[m87, "S_exp_300"].to_numpy())))
        gd3_new = float(np.mean(np.abs((th_j["Fvib_300"] - u298) - j_sub.loc[m87, "Gd_exp_300"].to_numpy() / J_PER_MEV)))
        gd8_v = m87 & np.isfinite(j_sub["Gd_exp_800"])
        g_j8 = jz["g_SDN_Full"][gd8_v]
        th_j8 = thermo_from_weights_and_freqs(normalize_prob(g_j8), np.broadcast_to(BIN_CENTERS, g_j8.shape))
        u298_8 = (1.5 * R_GAS * HC_KB_CM_K * np.sum(normalize_prob(g_j8) * BIN_CENTERS[None, :], axis=1) +
                  3.0 * R_GAS * 298.15 * np.sum(normalize_prob(g_j8) * (lambda x: x * np.exp(-x) / np.maximum(1.0 - np.exp(-x), 1e-300))((HC_KB_CM_K * BIN_CENTERS[None, :]) / 298.15), axis=1)) / J_PER_MEV
        gd8_new = float(np.mean(np.abs((th_j8["Fvib_800"] - u298_8) - j_sub.loc[gd8_v, "Gd_exp_800"].to_numpy() / J_PER_MEV)))

        fr_j = ext_frozen[(ext_frozen["benchmark"] == "NIST_JANAF_nonmag_realfreq") & (ext_frozen["model"] == f"Ours_SpectroDeltaNetV1_{bb}")].iloc[0]
        rows.append({
            "scope": "janaf_87_tr_no_janaf", "backbone": bb, "model": "SDN_Full",
            "new_s300": round(s3_new, 3), "frozen_s300": round(float(fr_j["S300_mae"]), 3), "diff_s300": round(s3_new - float(fr_j["S300_mae"]), 3),
            "new_gd300": round(gd3_new, 2), "frozen_gd300": round(float(fr_j["Gd300_mae_mev"]), 2), "diff_gd300": round(gd3_new - float(fr_j["Gd300_mae_mev"]), 2),
            "new_gd800": round(gd8_new, 2), "frozen_gd800": round(float(fr_j["Gd800_mae_mev"]), 2), "diff_gd800": round(gd8_new - float(fr_j["Gd800_mae_mev"]), 2),
        })
    df_rep = pd.DataFrame(rows)
    df_rep.to_csv(os.path.join(DEEP_DIR, "reproduction_parity_audit.csv"), index=False)
    return df_rep


# ==============================================================================
# PART 2-5: FULL CHEMSYS-5FOLD LADDER, KERNEL, LOG-MOMENT & DISCRETIZATION
# ==============================================================================
def run_main_deepening_analysis(df_meta: pd.DataFrame):
    meta_idx = df_meta.set_index("mp_id")
    ladder_rows, fold_rows, pair_rows, kernel_rows, band_rows = [], [], [], [], []
    logm_model_rows, logm_shape_rows, disc_rows, nac_rows = [], [], [], []
    cache_plot = {}

    for bb in BACKBONES:
        z = np.load(os.path.join(DEEP_DIR, f"deepening_chemsys_{bb}.npz"), allow_pickle=True)
        mids = [str(m) for m in z["mp_ids"]]
        cs_all = np.array([str(c) for c in z["chemsys"]])
        folds = np.array([str(f) for f in z["folds"]])
        m_sub = meta_idx.loc[mids]
        rf_mask = (m_sub["phonon_stability_class"].to_numpy() == "real_frequencies")
        has_nac = m_sub["has_nac"].to_numpy(dtype=bool)
        N = len(mids)

        g_dft = z["g_dft"].astype(np.float64)
        p_dft = normalize_prob(g_dft)
        th_dft = thermo_from_weights_and_freqs(p_dft, np.broadcast_to(BIN_CENTERS, p_dft.shape))

        # Original MP v1.2 Phonopy metadata check (dual thermodynamic reference on real_frequencies)
        zpe_col_nonnull = int(m_sub["zpe_j_mol_atom"].notna().sum()) if "zpe_j_mol_atom" in m_sub.columns else 0
        th_mp_meta = {
            "Fvib_300": m_sub["F_300"].to_numpy(dtype=np.float64) / J_PER_MEV,
            "S_300": m_sub["S_300"].to_numpy(dtype=np.float64),
            "Fvib_500": m_sub["F_500"].to_numpy(dtype=np.float64) / J_PER_MEV,
            "S_500": m_sub["S_500"].to_numpy(dtype=np.float64),
            "Fvib_800": m_sub["F_800"].to_numpy(dtype=np.float64) / J_PER_MEV,
            "S_800": m_sub["S_800"].to_numpy(dtype=np.float64),
        }

        # Precompute Oracle pure-continuous WD1 (exact weighted median) & fixed-grid Oracle WD1
        g_raw = z["g_raw"].astype(np.float64)
        p_raw = normalize_prob(g_raw)
        orac_cont = np.zeros(N, dtype=np.float64)
        orac_grid = np.zeros(N, dtype=np.float64)
        for i in range(N):
            orac_cont[i], _ = oracle_pure_continuous_wd1(p_raw[i], p_dft[i])
            orac_grid[i], _ = oracle_fixed_grid_wd1(g_raw[i], g_dft[i])

        per_model = {}
        for mname in MODELS_7:
            gm = z[NPZ_KEYS[mname]].astype(np.float64)
            pm = normalize_prob(gm)
            wd = wd1_grid_batch(gm, g_dft)
            th = thermo_from_weights_and_freqs(pm, np.broadcast_to(BIN_CENTERS, pm.shape))
            b_res = signed_band_contributions(pm, p_dft)
            alpha_arr = z[f"alpha_{mname}"].astype(np.float64) if f"alpha_{mname}" in z.files else (
                z["alpha_lin"].astype(np.float64) if mname == "LinearScale" else (z["alpha_lgbm"].astype(np.float64) if mname == "LightGBM" else np.ones(N))
            )
            sat_lo = int(np.sum(alpha_arr <= (0.456 if "Wide" in mname else 0.655))) if "SDN_Scale" in mname else 0
            sat_hi = int(np.sum(alpha_arr >= (2.195 if "Wide" in mname else 1.345))) if "SDN_Scale" in mname else 0

            # Fold-by-fold audit rows
            fold_wds = []
            for fi in range(5):
                fn = f"fold_{fi}"
                fm = folds == fn
                fr = fm & rf_mask
                wd_f = float(np.mean(wd[fm]))
                f3_f = float(np.mean(np.abs(th["Fvib_300"][fr] - th_dft["Fvib_300"][fr])))
                fth3_f = float(np.mean(np.abs(th["Fth_300"][fr] - th_dft["Fth_300"][fr])))
                s3_f = float(np.mean(np.abs(th["S_300"][fr] - th_dft["S_300"][fr])))
                l_f = float(np.mean(np.abs(th["L"][fr] - th_dft["L"][fr])))
                fold_wds.append(wd_f)
                fold_rows.append({
                    "backbone": bb, "model": mname, "fold": fn,
                    "n_all": int(fm.sum()), "n_rf": int(fr.sum()),
                    "wd1_mean": round(wd_f, 3), "F300_rf_mae": round(f3_f, 3),
                    "Fth300_rf_mae": round(fth3_f, 3), "S300_rf_mae": round(s3_f, 3),
                    "L_mae_rf": round(l_f, 4),
                })

            per_model[mname] = {"g": gm, "p": pm, "wd": wd, "th": th, "bands": b_res, "alpha": alpha_arr}
            ladder_rows.append({
                "backbone": bb, "model": mname, "N_all": N, "N_rf": int(rf_mask.sum()),
                "wd1_mean": round(float(np.mean(wd)), 3), "wd1_med": round(float(np.median(wd)), 3),
                "wd1_fold_sd": round(float(np.std(fold_wds, ddof=1)), 3),
                "w1_mae": round(float(np.mean(np.abs(th["w1"] - th_dft["w1"]))), 3),
                "w1_bias": round(float(np.mean(th["w1"] - th_dft["w1"])), 3),
                "L_mae": round(float(np.mean(np.abs(th["L"][rf_mask] - th_dft["L"][rf_mask]))), 4),
                "L_bias": round(float(np.mean(th["L"][rf_mask] - th_dft["L"][rf_mask])), 4),
                "F300_rf_mae": round(float(np.mean(np.abs(th["Fvib_300"][rf_mask] - th_dft["Fvib_300"][rf_mask]))), 3),
                "F300_rf_phonopy_mae": round(float(np.mean(np.abs(th["Fvib_300"][rf_mask] - th_mp_meta["Fvib_300"][rf_mask]))), 3),
                "S300_rf_mae": round(float(np.mean(np.abs(th["S_300"][rf_mask] - th_dft["S_300"][rf_mask]))), 3),
                "S300_rf_phonopy_mae": round(float(np.mean(np.abs(th["S_300"][rf_mask] - th_mp_meta["S_300"][rf_mask]))), 3),
                "F800_rf_mae": round(float(np.mean(np.abs(th["Fvib_800"][rf_mask] - th_dft["Fvib_800"][rf_mask]))), 3),
                "F800_rf_phonopy_mae": round(float(np.mean(np.abs(th["Fvib_800"][rf_mask] - th_mp_meta["Fvib_800"][rf_mask]))), 3),
                "alpha_p05": round(float(np.percentile(alpha_arr, 5)), 3),
                "alpha_med": round(float(np.median(alpha_arr)), 3),
                "alpha_p95": round(float(np.percentile(alpha_arr, 95)), 3),
                "sat_lo": sat_lo, "sat_hi": sat_hi,
                "zpe_col_nonnull_meta": zpe_col_nonnull,
            })

            # Kernel metrics at 300, 500, 800 K on N=1,309 real_frequencies
            for T in (300, 500, 800):
                tk = str(T)
                ez_p, ez_t = th["zpe_mev"][rf_mask], th_dft["zpe_mev"][rf_mask]
                ft_p, ft_t = th[f"Fth_{tk}"][rf_mask], th_dft[f"Fth_{tk}"][rf_mask]
                fv_p, fv_t = th[f"Fvib_{tk}"][rf_mask], th_dft[f"Fvib_{tk}"][rf_mask]
                sv_p, sv_t = th[f"S_{tk}"][rf_mask], th_dft[f"S_{tk}"][rf_mask]
                cv_p, cv_t = th[f"Cv_{tk}"][rf_mask], th_dft[f"Cv_{tk}"][rf_mask]
                kernel_rows.append({
                    "backbone": bb, "model": mname, "T_K": T, "N_rf": int(rf_mask.sum()),
                    "ZPE_mae": round(float(np.mean(np.abs(ez_p - ez_t))), 3),
                    "ZPE_bias": round(float(np.mean(ez_p - ez_t)), 3),
                    "Fth_mae": round(float(np.mean(np.abs(ft_p - ft_t))), 3),
                    "Fth_bias": round(float(np.mean(ft_p - ft_t)), 3),
                    "Fvib_mae": round(float(np.mean(np.abs(fv_p - fv_t))), 3),
                    "Fvib_bias": round(float(np.mean(fv_p - fv_t)), 3),
                    "Svib_mae": round(float(np.mean(np.abs(sv_p - sv_t))), 3),
                    "Svib_bias": round(float(np.mean(sv_p - sv_t)), 3),
                    "Cv_mae": round(float(np.mean(np.abs(cv_p - cv_t))), 3),
                    "Cv_bias": round(float(np.mean(cv_p - cv_t)), 3),
                })

                # Signed frequency-band contributions & error cancellation ratio
                blo = b_res[f"dF_{tk}_low_0_200"][rf_mask]
                bmid = b_res[f"dF_{tk}_mid_200_500"][rf_mask]
                bhi = b_res[f"dF_{tk}_high_500_2000"][rf_mask]
                tot_abs = np.abs(blo + bmid + bhi)
                sum_abs = np.abs(blo) + np.abs(bmid) + np.abs(bhi)
                cancel_frac = 1.0 - np.mean(tot_abs) / np.maximum(np.mean(sum_abs), 1e-12)
                flo_th = b_res[f"dFth_{tk}_low_0_200"][rf_mask]
                fmid_th = b_res[f"dFth_{tk}_mid_200_500"][rf_mask]
                fhi_th = b_res[f"dFth_{tk}_high_500_2000"][rf_mask]
                band_rows.append({
                    "backbone": bb, "model": mname, "T_K": T,
                    "dF_low_bias": round(float(np.mean(blo)), 3), "dF_mid_bias": round(float(np.mean(bmid)), 3), "dF_high_bias": round(float(np.mean(bhi)), 3),
                    "dF_total_mae": round(float(np.mean(tot_abs)), 3), "dF_sum_band_mae": round(float(np.mean(sum_abs)), 3),
                    "cancellation_ratio": round(float(cancel_frac), 3),
                    "dFth_low_bias": round(float(np.mean(flo_th)), 3), "dFth_mid_bias": round(float(np.mean(fmid_th)), 3), "dFth_high_bias": round(float(np.mean(fhi_th)), 3),
                })

            # Log-frequency moment L recovery, sensitivity (nob0, nob01, top_bin_mass), and exact two-term + pure-shape high-T residuals
            dL = th["L"][rf_mask] - th_dft["L"][rf_mask]
            dL_nob0 = th["L_nob0"][rf_mask] - th_dft["L_nob0"][rf_mask]
            dL_nob01 = th["L_nob01"][rf_mask] - th_dft["L_nob01"][rf_mask]
            sp_L = float(spearmanr(th["L"][rf_mask], th_dft["L"][rf_mask]).statistic)
            # Scale each model spectrum directly to DFT <w> to isolate pure spectral shape error in Fth
            alpha_to_dft_w1 = th_dft["w1"][rf_mask] / np.maximum(th["w1"][rf_mask], 1e-6)
            th_shape_at_dftw1 = thermo_from_weights_and_freqs(pm[rf_mask], BIN_CENTERS[None, :] * alpha_to_dft_w1[:, None])
            dlog_w1 = np.log(np.maximum(th["w1"][rf_mask], 1e-6) / np.maximum(th_dft["w1"][rf_mask], 1e-6))

            row_l = {
                "backbone": bb, "model": mname, "N_rf": int(rf_mask.sum()),
                "L_mae_all": round(float(np.mean(np.abs(dL))), 4), "L_bias_all": round(float(np.mean(dL)), 4),
                "L_spearman": round(sp_L, 4),
                "L_mae_nob0": round(float(np.mean(np.abs(dL_nob0))), 4), "L_bias_nob0": round(float(np.mean(dL_nob0)), 4),
                "L_mae_nob01": round(float(np.mean(np.abs(dL_nob01))), 4), "L_bias_nob01": round(float(np.mean(dL_nob01)), 4),
                "top_bin_mass_mean": round(float(np.mean(th["top_bin_mass"][rf_mask])), 6),
            }
            for T in (300, 500, 800):
                tk = str(T)
                coeff = (3.0 * R_GAS * T) / J_PER_MEV
                dfvib_exact = th[f"Fvib_{tk}"][rf_mask] - th_dft[f"Fvib_{tk}"][rf_mask]
                two_term_fvib = coeff * dlog_w1 + coeff * dL
                dfth_shape_exact = th_shape_at_dftw1[f"Fth_{tk}"] - th_dft[f"Fth_{tk}"][rf_mask]
                row_l[f"two_term_Fvib_resid_T{T}_mae"] = round(float(np.mean(np.abs(dfvib_exact - two_term_fvib))), 3)
                row_l[f"pure_shape_Fth_resid_T{T}_mae"] = round(float(np.mean(np.abs(dfth_shape_exact - coeff * dL))), 3)
            logm_model_rows.append(row_l)

        # Diagnostic same-predicted-mean-frequency control (alpha_i = w1_SDN_Full / w1_Raw)
        w1_full = per_model["SDN_Full"]["th"]["w1"]
        w1_raw = per_model["Raw"]["th"]["w1"]
        alpha_samew1 = w1_full / np.maximum(w1_raw, 1e-6)
        freqs_sw1 = BIN_CENTERS[None, :] * alpha_samew1[:, None]
        th_sw1_dir = thermo_from_weights_and_freqs(p_raw, freqs_sw1)
        p_sw1_red, out_sw1_red = operator_grid_redistribute(p_raw, alpha_samew1)
        th_sw1_red = thermo_from_weights_and_freqs(p_sw1_red, np.broadcast_to(BIN_CENTERS, p_raw.shape))
        g_sw1_warp = operator_neural_warp(g_raw, alpha_samew1)
        th_sw1_warp = thermo_from_weights_and_freqs(normalize_prob(g_sw1_warp), np.broadcast_to(BIN_CENTERS, p_raw.shape))

        # Per-fold rows for Diag_SameW1_Dir
        for fi in range(5):
            fn = f"fold_{fi}"
            fr = (folds == fn) & rf_mask
            fold_rows.append({
                "backbone": bb, "model": "Diag_SameW1_Dir", "fold": fn,
                "n_all": int((folds == fn).sum()), "n_rf": int(fr.sum()),
                "wd1_mean": np.nan,
                "F300_rf_mae": round(float(np.mean(np.abs(th_sw1_dir["Fvib_300"][fr] - th_dft["Fvib_300"][fr]))), 3),
                "Fth300_rf_mae": round(float(np.mean(np.abs(th_sw1_dir["Fth_300"][fr] - th_dft["Fth_300"][fr]))), 3),
                "S300_rf_mae": round(float(np.mean(np.abs(th_sw1_dir["S_300"][fr] - th_dft["S_300"][fr]))), 3),
                "L_mae_rf": round(float(np.mean(np.abs(th_sw1_dir["L"][fr] - th_dft["L"][fr]))), 4),
            })

        # Add SameW1(dir) to kernel_rows across 300, 500, 800 K
        for T in (300, 500, 800):
            tk = str(T)
            kernel_rows.append({
                "backbone": bb, "model": "Diag_SameW1_Dir", "T_K": T, "N_rf": int(rf_mask.sum()),
                "ZPE_mae": round(float(np.mean(np.abs(th_sw1_dir["zpe_mev"][rf_mask] - th_dft["zpe_mev"][rf_mask]))), 3),
                "ZPE_bias": round(float(np.mean(th_sw1_dir["zpe_mev"][rf_mask] - th_dft["zpe_mev"][rf_mask])), 3),
                "Fth_mae": round(float(np.mean(np.abs(th_sw1_dir[f"Fth_{tk}"][rf_mask] - th_dft[f"Fth_{tk}"][rf_mask]))), 3),
                "Fth_bias": round(float(np.mean(th_sw1_dir[f"Fth_{tk}"][rf_mask] - th_dft[f"Fth_{tk}"][rf_mask])), 3),
                "Fvib_mae": round(float(np.mean(np.abs(th_sw1_dir[f"Fvib_{tk}"][rf_mask] - th_dft[f"Fvib_{tk}"][rf_mask]))), 3),
                "Fvib_bias": round(float(np.mean(th_sw1_dir[f"Fvib_{tk}"][rf_mask] - th_dft[f"Fvib_{tk}"][rf_mask])), 3),
                "Svib_mae": round(float(np.mean(np.abs(th_sw1_dir[f"S_{tk}"][rf_mask] - th_dft[f"S_{tk}"][rf_mask]))), 3),
                "Svib_bias": round(float(np.mean(th_sw1_dir[f"S_{tk}"][rf_mask] - th_dft[f"S_{tk}"][rf_mask])), 3),
                "Cv_mae": round(float(np.mean(np.abs(th_sw1_dir[f"Cv_{tk}"][rf_mask] - th_dft[f"Cv_{tk}"][rf_mask]))), 3),
                "Cv_bias": round(float(np.mean(th_sw1_dir[f"Cv_{tk}"][rf_mask] - th_dft[f"Cv_{tk}"][rf_mask])), 3),
            })

        # Operator-induced L drift on SDN_Scale_Wide_alpha & Diag_SameW1_alpha (vs exact 0.0 under Op1)
        a_sw_wide = per_model["SDN_Scale_Wide"]["alpha"]
        p_w_red, _ = operator_grid_redistribute(p_raw, a_sw_wide)
        th_w_red = thermo_from_weights_and_freqs(p_w_red, np.broadcast_to(BIN_CENTERS, p_raw.shape))
        g_w_warp = operator_neural_warp(g_raw, a_sw_wide)
        th_w_warp = thermo_from_weights_and_freqs(normalize_prob(g_w_warp), np.broadcast_to(BIN_CENTERS, p_raw.shape))
        L_raw_rf = per_model["Raw"]["th"]["L"][rf_mask]
        L_drift_op2_sw = float(np.mean(np.abs(th_w_red["L"][rf_mask] - L_raw_rf)))
        L_drift_op3_sw = float(np.mean(np.abs(th_w_warp["L"][rf_mask] - L_raw_rf)))
        L_drift_op2_sw1 = float(np.mean(np.abs(th_sw1_red["L"][rf_mask] - L_raw_rf)))
        L_drift_op3_sw1 = float(np.mean(np.abs(th_sw1_warp["L"][rf_mask] - L_raw_rf)))

        # Evaluate log-moment approximation on SDN_Full vs Diag_SameW1_Dir (exact ZPE cancels identically so dF_exact == dFth_exact)
        for T in (300, 500, 800):
            tk = str(T)
            coeff = (3.0 * R_GAS * T) / J_PER_MEV
            dF_shape_exact = per_model["SDN_Full"]["th"][f"Fth_{tk}"][rf_mask] - th_sw1_dir[f"Fth_{tk}"][rf_mask]
            dL_shape = per_model["SDN_Full"]["th"]["L"][rf_mask] - th_sw1_dir["L"][rf_mask]
            resid_shape = np.abs(dF_shape_exact - coeff * dL_shape)
            w1_rf = th_dft["w1"][rf_mask]
            q33, q67 = np.percentile(w1_rf, [33.3, 66.7])
            logm_shape_rows.append({
                "backbone": bb, "T_K": T, "N_rf": int(rf_mask.sum()),
                "dL_abs_mean": round(float(np.mean(np.abs(dL_shape))), 4),
                "dL_bias": round(float(np.mean(dL_shape)), 4),
                "resid_mae_all": round(float(np.mean(resid_shape)), 3),
                "resid_soft_w1_tertile": round(float(np.mean(resid_shape[w1_rf <= q33])), 3),
                "resid_mid_w1_tertile": round(float(np.mean(resid_shape[(w1_rf > q33) & (w1_rf <= q67)])), 3),
                "resid_stiff_w1_tertile": round(float(np.mean(resid_shape[w1_rf > q67])), 3),
                "spearman_dL_dFth": round(float(spearmanr(dL_shape, dF_shape_exact).statistic), 4),
                "op1_L_drift": 0.0,
                "op2_L_drift_ScaleWide": round(L_drift_op2_sw, 5),
                "op3_L_drift_ScaleWide": round(L_drift_op3_sw, 5),
                "op2_L_drift_SameW1": round(L_drift_op2_sw1, 5),
                "op3_L_drift_SameW1": round(L_drift_op3_sw1, 5),
            })

        # Paired chemsys cluster bootstrap comparisons (10,000 reps):
        cs_rf = cs_all[rf_mask]
        for base in ["Raw", "LinearScale", "LightGBM", "SDN_Scale", "SDN_Scale_Wide", "SDN_Warp"]:
            d_wd, lo_w, hi_w, ncs = chemsys_cluster_boot(cs_all, per_model["SDN_Full"]["wd"], per_model[base]["wd"], n_boot=10000)
            med_w = float(np.median(per_model["SDN_Full"]["wd"] - per_model[base]["wd"]))
            win_w = 100.0 * float(np.mean(per_model["SDN_Full"]["wd"] < per_model[base]["wd"]))
            pair_rows.append({
                "backbone": bb, "ref_type": "DFT_160bin", "subset": "All_1884", "metric": "WD1_cm1", "cand": "SDN_Full", "base": base,
                "n": N, "n_chemsys": ncs, "cand_mean": round(float(np.mean(per_model["SDN_Full"]["wd"])), 3),
                "base_mean": round(float(np.mean(per_model[base]["wd"])), 3),
                "delta": round(d_wd, 3), "delta_median": round(med_w, 3), "ci_lo": round(lo_w, 3), "ci_hi": round(hi_w, 3), "win_pct": round(win_w, 1),
            })
            for met_key, m_lbl in [
                ("Fvib_300", "Fvib_300_meV"), ("Fth_300", "Fth_300_meV"), ("S_300", "S_300_J"),
                ("Fvib_500", "Fvib_500_meV"), ("Fth_500", "Fth_500_meV"), ("S_500", "S_500_J"),
                ("Fvib_800", "Fvib_800_meV"), ("Fth_800", "Fth_800_meV"), ("S_800", "S_800_J"),
                ("L", "LogMoment_L"),
            ]:
                ea = np.abs(per_model["SDN_Full"]["th"][met_key][rf_mask] - th_dft[met_key][rf_mask])
                eb = np.abs(per_model[base]["th"][met_key][rf_mask] - th_dft[met_key][rf_mask])
                d_m, lo_m, hi_m, ncs_r = chemsys_cluster_boot(cs_rf, ea, eb, n_boot=10000)
                pair_rows.append({
                    "backbone": bb, "ref_type": "DFT_160bin", "subset": "RealFreq_1309", "metric": m_lbl, "cand": "SDN_Full", "base": base,
                    "n": int(rf_mask.sum()), "n_chemsys": ncs_r, "cand_mean": round(float(np.mean(ea)), 4),
                    "base_mean": round(float(np.mean(eb)), 4),
                    "delta": round(d_m, 4), "delta_median": round(float(np.median(ea - eb)), 4),
                    "ci_lo": round(lo_m, 4), "ci_hi": round(hi_m, 4), "win_pct": round(100.0 * float(np.mean(ea < eb)), 1),
                })

        # SDN_Full vs Diag_SameW1_Dir on DFT_160bin AND dual check against MP_Phonopy_meta (also vs SDN_Scale_Wide)
        for met_key, m_lbl in [
            ("Fvib_300", "Fvib_300_meV"), ("Fth_300", "Fth_300_meV"), ("S_300", "S_300_J"),
            ("Fvib_500", "Fvib_500_meV"), ("Fth_500", "Fth_500_meV"), ("S_500", "S_500_J"),
            ("Fvib_800", "Fvib_800_meV"), ("Fth_800", "Fth_800_meV"), ("S_800", "S_800_J"),
            ("L", "LogMoment_L"),
        ]:
            ea = np.abs(per_model["SDN_Full"]["th"][met_key][rf_mask] - th_dft[met_key][rf_mask])
            eb = np.abs(th_sw1_dir[met_key][rf_mask] - th_dft[met_key][rf_mask])
            d_m, lo_m, hi_m, ncs_r = chemsys_cluster_boot(cs_rf, ea, eb, n_boot=10000)
            pair_rows.append({
                "backbone": bb, "ref_type": "DFT_160bin", "subset": "RealFreq_1309", "metric": m_lbl, "cand": "SDN_Full", "base": "Diag_SameW1_Dir",
                "n": int(rf_mask.sum()), "n_chemsys": ncs_r, "cand_mean": round(float(np.mean(ea)), 4),
                "base_mean": round(float(np.mean(eb)), 4),
                "delta": round(d_m, 4), "delta_median": round(float(np.median(ea - eb)), 4),
                "ci_lo": round(lo_m, 4), "ci_hi": round(hi_m, 4), "win_pct": round(100.0 * float(np.mean(ea < eb)), 1),
            })

        # Dual Reference Sensitivity Audit: Original MP v1.2 Phonopy metadata reference
        for met_key, m_lbl in [
            ("Fvib_300", "Fvib_300_meV"), ("S_300", "S_300_J"),
            ("Fvib_500", "Fvib_500_meV"), ("S_500", "S_500_J"),
            ("Fvib_800", "Fvib_800_meV"), ("S_800", "S_800_J"),
        ]:
            fin = rf_mask & np.isfinite(th_mp_meta[met_key])
            for base_lbl, th_b in [("Diag_SameW1_Dir", th_sw1_dir), ("SDN_Scale_Wide", per_model["SDN_Scale_Wide"]["th"])]:
                ea = np.abs(per_model["SDN_Full"]["th"][met_key][fin] - th_mp_meta[met_key][fin])
                eb = np.abs(th_b[met_key][fin] - th_mp_meta[met_key][fin])
                d_m, lo_m, hi_m, ncs_r = chemsys_cluster_boot(cs_all[fin], ea, eb, n_boot=10000)
                pair_rows.append({
                    "backbone": bb, "ref_type": "MP_Phonopy_meta", "subset": f"RealFreq_{int(fin.sum())}", "metric": m_lbl,
                    "cand": "SDN_Full", "base": base_lbl,
                    "n": int(fin.sum()), "n_chemsys": ncs_r, "cand_mean": round(float(np.mean(ea)), 4),
                    "base_mean": round(float(np.mean(eb)), 4),
                    "delta": round(d_m, 4), "delta_median": round(float(np.median(ea - eb)), 4),
                    "ci_lo": round(lo_m, 4), "ci_hi": round(hi_m, 4), "win_pct": round(100.0 * float(np.mean(ea < eb)), 1),
                })

        # 3-Operator Discretization Audit (unified threshold out_mass < 1e-7)
        for op_tag, a_src in [("SDN_Scale_Wide_alpha", per_model["SDN_Scale_Wide"]["alpha"]), ("Diag_SameW1_alpha", alpha_samew1)]:
            wd_op1 = np.array([wd1_exact_discrete(p_raw[i], BIN_CENTERS * a_src[i], p_dft[i], BIN_CENTERS) for i in range(N)])
            p_op2, out_op2 = operator_grid_redistribute(p_raw, a_src)
            wd_op2 = np.sum(np.abs(np.cumsum(p_op2, axis=1) - np.cumsum(p_dft, axis=1)), axis=1) * DW_CM1
            g_op3 = operator_neural_warp(g_raw, a_src)
            wd_op3 = wd1_grid_batch(g_op3, g_dft)
            nc = out_op2 < 1e-7
            wd_full = per_model["SDN_Full"]["wd"]
            shift_theo = float(np.mean(6.25 * (1.0 - 1.0 / np.maximum(a_src[nc], 1e-4))))
            for msk_lbl, msk in [("All_1884", np.ones(N, dtype=bool)), ("NonClipped_1e-7", nc)]:
                for op_name, w_arr in [("Op1_DirectPhysFreq", wd_op1), ("Op2_SameGridRedist", wd_op2), ("Op3_NeuralGridSample", wd_op3)]:
                    d_op, lo_op, hi_op, ncs_op = chemsys_cluster_boot(cs_all[msk], wd_full[msk], w_arr[msk], n_boot=5000)
                    disc_rows.append({
                        "backbone": bb, "alpha_source": op_tag, "subset": msk_lbl, "N": int(msk.sum()),
                        "operator": op_name, "sdn_full_wd1": round(float(np.mean(wd_full[msk])), 3),
                        "op_wd1": round(float(np.mean(w_arr[msk])), 3),
                        "sdn_minus_op": round(d_op, 3), "ci_lo": round(lo_op, 3), "ci_hi": round(hi_op, 3),
                        "op_oracle_cont_wd1": round(float(np.mean(orac_cont[msk])), 3),
                        "op_oracle_grid_wd1": round(float(np.mean(orac_grid[msk])), 3),
                        "mean_coord_shift_cm1": round(shift_theo, 3),
                    })

        # Exploratory has_nac stratification separating LightGBM vs SDN_Scale_Wide vs SDN_Full
        for nac_v in (False, True):
            mn = np.ones(N, dtype=bool) & (has_nac == nac_v)
            mn_rf = rf_mask & (has_nac == nac_v)
            d_fs, lo_fs, hi_fs, _ = chemsys_cluster_boot(cs_all[mn], per_model["SDN_Full"]["wd"][mn], per_model["SDN_Scale_Wide"]["wd"][mn], n_boot=5000)
            d_fl, lo_fl, hi_fl, _ = chemsys_cluster_boot(cs_all[mn], per_model["SDN_Full"]["wd"][mn], per_model["LightGBM"]["wd"][mn], n_boot=5000)
            eF_full = np.abs(per_model["SDN_Full"]["th"]["Fvib_300"][mn_rf] - th_dft["Fvib_300"][mn_rf])
            eF_sw = np.abs(per_model["SDN_Scale_Wide"]["th"]["Fvib_300"][mn_rf] - th_dft["Fvib_300"][mn_rf])
            d_Ffs, lo_Ffs, hi_Ffs, _ = chemsys_cluster_boot(cs_all[mn_rf], eF_full, eF_sw, n_boot=5000)
            nac_rows.append({
                "backbone": bb, "has_nac": nac_v, "N_all": int(mn.sum()), "N_rf": int(mn_rf.sum()),
                "WD1_Raw": round(float(per_model["Raw"]["wd"][mn].mean()), 2),
                "WD1_LGBM": round(float(per_model["LightGBM"]["wd"][mn].mean()), 2),
                "WD1_ScaleWide": round(float(per_model["SDN_Scale_Wide"]["wd"][mn].mean()), 2),
                "WD1_Full": round(float(per_model["SDN_Full"]["wd"][mn].mean()), 2),
                "WD1_Full_minus_ScaleWide": f"{d_fs:+.2f} [{lo_fs:+.2f}, {hi_fs:+.2f}]",
                "WD1_Full_minus_LGBM": f"{d_fl:+.2f} [{lo_fl:+.2f}, {hi_fl:+.2f}]",
                "F300_ScaleWide": round(float(eF_sw.mean()), 2),
                "F300_Full": round(float(eF_full.mean()), 2),
                "F300_Full_minus_ScaleWide": f"{d_Ffs:+.2f} [{lo_Ffs:+.2f}, {hi_Ffs:+.2f}]",
            })

        cache_plot[bb] = {
            "per_model": per_model, "th_dft": th_dft, "th_sw1": th_sw1_dir,
            "rf_mask": rf_mask, "orac_cont": orac_cont, "orac_grid": orac_grid,
        }

    pd.DataFrame(ladder_rows).to_csv(os.path.join(DEEP_DIR, "table_7model_ladder.csv"), index=False)
    pd.DataFrame(fold_rows).to_csv(os.path.join(DEEP_DIR, "table_per_fold_details.csv"), index=False)
    pd.DataFrame(pair_rows).to_csv(os.path.join(DEEP_DIR, "table_paired_10k_bootstrap.csv"), index=False)
    pd.DataFrame(kernel_rows).to_csv(os.path.join(DEEP_DIR, "table_kernel_zpe_fth_300_800K.csv"), index=False)
    pd.DataFrame(band_rows).to_csv(os.path.join(DEEP_DIR, "table_band_signed_cancellation.csv"), index=False)
    pd.DataFrame(logm_model_rows).to_csv(os.path.join(DEEP_DIR, "table_log_moment_models.csv"), index=False)
    pd.DataFrame(logm_shape_rows).to_csv(os.path.join(DEEP_DIR, "table_log_moment_shapediff.csv"), index=False)
    pd.DataFrame(disc_rows).to_csv(os.path.join(DEEP_DIR, "table_discretization_3operators.csv"), index=False)
    pd.DataFrame(nac_rows).to_csv(os.path.join(DEEP_DIR, "table_exploratory_nac_control.csv"), index=False)
    return cache_plot


# ==============================================================================
# PART 6: NIST-JANAF 70-COMPOUND (300/500/800 K) + 33/37/17 MUTUALLY EXCLUSIVE
# ==============================================================================
def verify_bartel_eq4(AM: dict, df_b: pd.DataFrame):
    def parse_f(s):
        d = {}
        for el, cnt in re.findall(r"([A-Z][a-z]*)([0-9.]*)", str(s)):
            d[el] = d.get(el, 0.0) + (float(cnt) if cnt else 1.0)
        return d

    def bartel_mu_eq4(comp):
        els = list(comp.keys())
        k = len(els)
        if k < 2:
            return np.nan
        tot = sum(comp.values())
        xs = {e: comp[e] / tot for e in els}
        return float((1.0 / (k - 1.0)) * sum((xs[els[i]] + xs[els[j]]) * (AM[els[i]] * AM[els[j]] / (AM[els[i]] + AM[els[j]])) for i in range(k) for j in range(i + 1, k)))

    b_errs = [abs(bartel_mu_eq4(parse_f(r["formula"])) - float(r["m"])) for _, r in df_b.iterrows() if len(parse_f(r["formula"])) >= 2]
    max_err = float(np.max(b_errs))
    assert max_err < 1e-5, f"Bartel formula drift: {max_err}"
    return parse_f, bartel_mu_eq4, max_err


def run_janaf_70_and_subgroups(df_meta: pd.DataFrame):
    AM = load_atomic_masses()
    df_j = pd.read_csv(os.path.join(DATA_DIR, "nist_janaf_matched.csv"))
    meta_map = df_meta.set_index("mp_id").to_dict("index")

    # Verify Bartel 2018 exact reduced mass Eq. (4) on 440 rows first
    df_b = pd.read_csv(os.path.join(PROJ, "literature", "si", "Bartel_2018_SupplementaryData1_FactSage.csv"))
    parse_f, bartel_mu_eq4, _ = verify_bartel_eq4(AM, df_b)

    # Load Direct3D_Wide tr_no_janaf predictions
    z_d3 = np.load(os.path.join(DEEP_DIR, "deepening_janaf_direct_wide.npz"), allow_pickle=True)
    d3_map = {str(m): z_d3["g_direct_wide"][i].astype(np.float64) for i, m in enumerate(z_d3["mp_ids"])}

    def gd_from_weights_and_freqs(p_arr, freqs_arr, T):
        th = thermo_from_weights_and_freqs(p_arr, freqs_arr, temps=(float(T),))
        x298 = (HC_KB_CM_K * freqs_arr) / 298.15
        ex298 = np.exp(-x298)
        u298 = (1.5 * R_GAS * HC_KB_CM_K * th["w1"] + 3.0 * R_GAS * 298.15 * np.sum(p_arr * (x298 * ex298 / np.maximum(1.0 - ex298, 1e-300)), axis=1)) / J_PER_MEV
        return th[f"Fvib_{T:g}"] - u298, th[f"S_{T:g}"]

    def gd_from_phdos(g_arr, T):
        p = normalize_prob(g_arr)
        return gd_from_weights_and_freqs(p, np.broadcast_to(BIN_CENTERS, p.shape), T)

    rows_70 = []
    rows_sub = []
    z0 = np.load(os.path.join(DEEP_DIR, "deepening_janaf_chgnet.npz"), allow_pickle=True)
    jmids0 = [str(m) for m in z0["mp_ids"]]
    j_sub = df_j.set_index("mp_id").loc[jmids0].reset_index()
    j_sub["nelements"] = [meta_map[m]["nelements"] for m in jmids0]
    j_sub["v_atom"] = [meta_map[m]["v_atom"] for m in jmids0]
    m87 = (np.isfinite(j_sub["S_exp_300"]) & (~j_sub["is_mag_or_hub"].astype(bool)) & (j_sub["phonon_stability_class"] == "real_frequencies")).to_numpy()
    m70 = m87 & (j_sub["nelements"].to_numpy() >= 2)
    fin_s3 = np.isfinite(j_sub["S_exp_300"].to_numpy())
    fin_g3 = np.isfinite(j_sub["Gd_exp_300"].to_numpy())
    fin_g5 = np.isfinite(j_sub["Gd_exp_500"].to_numpy())
    fin_g8 = np.isfinite(j_sub["Gd_exp_800"].to_numpy())

    def excl_lbl(r):
        if r["nelements"] == 1:
            return "G3_Elemental_17"
        return "G1_BartelExact_33" if r["match_method"] == "bartel_moesm4_exact_mpid" else "G2_OtherComp_37"
    j_sub["excl_group"] = j_sub.apply(excl_lbl, axis=1)

    # Exact Bartel 2018 on 70 compounds
    bartel_vals = {}
    for T in (300, 500, 800):
        arr = []
        for _, r in j_sub.iterrows():
            if r["nelements"] < 2:
                arr.append(np.nan)
            else:
                mu = bartel_mu_eq4(parse_f(r["reduced_formula"]))
                v = float(r["v_atom"])
                arr.append(((-2.48e-4 * math.log(v) - 8.94e-5 * mu / v) * T + 0.181 * math.log(T) - 0.882) * 1000.0)
        bartel_vals[T] = np.array(arr, dtype=np.float64)

    for lbl_ref, get_gd_s in [
        ("MP_v12_DFT_PBEsol", lambda T: (j_sub[f"Gd_mp_{T}"].to_numpy() / J_PER_MEV, j_sub[f"S_mp_{T}"].to_numpy())),
        ("Bartel_2018_ExactEq4", lambda T: (bartel_vals[T], np.full(len(j_sub), np.nan))),
        ("Direct3D_GNN_Wide", lambda T: gd_from_phdos(np.stack([d3_map[m] for m in jmids0], axis=0), T)),
    ]:
        gd3, s3 = get_gd_s(300)
        gd5, _ = get_gd_s(500)
        gd8, _ = get_gd_s(800)
        rows_70.append({
            "protocol": "tr_no_janaf", "backbone": "Reference", "model": lbl_ref,
            "N_300": int((m70 & fin_g3).sum()), "N_500": int((m70 & fin_g5).sum()), "N_800": int((m70 & fin_g8).sum()),
            "S300_mae_70": round(float(np.mean(np.abs(s3[m70 & fin_s3] - j_sub.loc[m70 & fin_s3, "S_exp_300"]))), 3) if np.all(np.isfinite(s3[m70 & fin_s3])) else np.nan,
            "Gd300_mae_70": round(float(np.mean(np.abs(gd3[m70 & fin_g3] - j_sub.loc[m70 & fin_g3, "Gd_exp_300"] / J_PER_MEV))), 2),
            "Gd500_mae_70": round(float(np.mean(np.abs(gd5[m70 & fin_g5] - j_sub.loc[m70 & fin_g5, "Gd_exp_500"] / J_PER_MEV))), 2),
            "Gd800_mae_70": round(float(np.mean(np.abs(gd8[m70 & fin_g8] - j_sub.loc[m70 & fin_g8, "Gd_exp_800"] / J_PER_MEV))), 2),
            "Gd300_mae_all87": np.nan, "Gd800_mae_all87": np.nan,
        })

    for bb in BACKBONES:
        jz = np.load(os.path.join(DEEP_DIR, f"deepening_janaf_{bb}.npz"), allow_pickle=True)
        jmids = [str(m) for m in jz["mp_ids"]]
        assert jmids == jmids0
        cs_j = j_sub["chemsys"].to_numpy()

        model_list = [("Raw", "g_raw"), ("LinearScale", "g_lin"), ("LightGBM", "g_lgbm"), ("SDN_Scale", "g_SDN_Scale")]
        if "g_SDN_Scale_Wide" in jz.files:
            model_list.append(("SDN_Scale_Wide", "g_SDN_Scale_Wide"))
        model_list.extend([("SDN_Warp", "g_SDN_Warp"), ("SDN_Full", "g_SDN_Full")])

        # Also construct Diag_SameW1_Dir on tr_no_janaf JANAF spectra
        p_jraw = normalize_prob(jz["g_raw"].astype(np.float64))
        p_jfull = normalize_prob(jz["g_SDN_Full"].astype(np.float64))
        w1_jraw = np.sum(p_jraw * BIN_CENTERS[None, :], axis=1)
        w1_jfull = np.sum(p_jfull * BIN_CENTERS[None, :], axis=1)
        alpha_jsw1 = w1_jfull / np.maximum(w1_jraw, 1e-6)
        freqs_jsw1 = BIN_CENTERS[None, :] * alpha_jsw1[:, None]

        j_preds = {}
        eval_entries = [(mlbl, ("grid", jz[key].astype(np.float64))) for mlbl, key in model_list]
        eval_entries.append(("Diag_SameW1_Dir", ("freqs", (p_jraw, freqs_jsw1))))

        for mlbl, payload in eval_entries:
            kind, data = payload
            if kind == "grid":
                gd3, s3 = gd_from_phdos(data, 300)
                gd5, _ = gd_from_phdos(data, 500)
                gd8, _ = gd_from_phdos(data, 800)
            else:
                p_arr, f_arr = data
                gd3, s3 = gd_from_weights_and_freqs(p_arr, f_arr, 300)
                gd5, _ = gd_from_weights_and_freqs(p_arr, f_arr, 500)
                gd8, _ = gd_from_weights_and_freqs(p_arr, f_arr, 800)

            eS3 = np.abs(s3 - j_sub["S_exp_300"].to_numpy())
            eG3 = np.abs(gd3 - j_sub["Gd_exp_300"].to_numpy() / J_PER_MEV)
            eG5 = np.abs(gd5 - j_sub["Gd_exp_500"].to_numpy() / J_PER_MEV)
            eG8 = np.abs(gd8 - j_sub["Gd_exp_800"].to_numpy() / J_PER_MEV)
            j_preds[mlbl] = {"eS3": eS3, "eG3": eG3, "eG5": eG5, "eG8": eG8}

            m70_3, m70_5, m70_8 = m70 & fin_g3, m70 & fin_g5, m70 & fin_g8
            m87_3, m87_8 = m87 & fin_g3, m87 & fin_g8
            rows_70.append({
                "protocol": "tr_no_janaf", "backbone": bb, "model": mlbl,
                "N_300": int(m70_3.sum()), "N_500": int(m70_5.sum()), "N_800": int(m70_8.sum()),
                "S300_mae_70": round(float(eS3[m70 & fin_s3].mean()), 3),
                "S300_bias_70": round(float((s3[m70 & fin_s3] - j_sub.loc[m70 & fin_s3, "S_exp_300"]).mean()), 3),
                "Gd300_mae_70": round(float(eG3[m70_3].mean()), 2),
                "Gd500_mae_70": round(float(eG5[m70_5].mean()), 2),
                "Gd800_mae_70": round(float(eG8[m70_8].mean()), 2),
                "Gd300_mae_all87": round(float(eG3[m87_3].mean()), 2),
                "Gd800_mae_all87": round(float(eG8[m87_8].mean()), 2),
            })

            for glbl, gmask in [
                ("G1_BartelExact_33", m87 & (j_sub["excl_group"].to_numpy() == "G1_BartelExact_33")),
                ("G2_OtherComp_37", m87 & (j_sub["excl_group"].to_numpy() == "G2_OtherComp_37")),
                ("G3_Elemental_17", m87 & (j_sub["excl_group"].to_numpy() == "G3_Elemental_17")),
                ("All_Compounds_70", m70),
                ("All_NonMagRF_87", m87),
            ]:
                ms, m3, m5, m8 = gmask & fin_s3, gmask & fin_g3, gmask & fin_g5, gmask & fin_g8
                rows_sub.append({
                    "protocol": "tr_no_janaf", "backbone": bb, "group": glbl,
                    "N_300": int(m3.sum()), "N_500": int(m5.sum()), "N_800": int(m8.sum()), "model": mlbl,
                    "S300_mae": round(float(eS3[ms].mean()), 3),
                    "S300_bias": round(float((s3[ms] - j_sub.loc[ms, "S_exp_300"]).mean()), 3),
                    "Gd300_mae": round(float(eG3[m3].mean()), 2),
                    "Gd500_mae": round(float(eG5[m5].mean()), 2),
                    "Gd800_mae": round(float(eG8[m8].mean()), 2),
                })

        boot_bases = ["Raw", "LinearScale", "LightGBM", "SDN_Scale"]
        if "SDN_Scale_Wide" in j_preds:
            boot_bases.append("SDN_Scale_Wide")
        boot_bases.append("Diag_SameW1_Dir")

        for glbl, gmask in [
            ("G1_BartelExact_33", m87 & (j_sub["excl_group"].to_numpy() == "G1_BartelExact_33")),
            ("G2_OtherComp_37", m87 & (j_sub["excl_group"].to_numpy() == "G2_OtherComp_37")),
            ("G3_Elemental_17", m87 & (j_sub["excl_group"].to_numpy() == "G3_Elemental_17")),
            ("All_Compounds_70", m70),
        ]:
            ms, m3, m5, m8 = gmask & fin_s3, gmask & fin_g3, gmask & fin_g5, gmask & fin_g8
            for base in boot_bases:
                d_s, lo_s, hi_s, _ = chemsys_cluster_boot(cs_j[ms], j_preds["SDN_Full"]["eS3"][ms], j_preds[base]["eS3"][ms], n_boot=30000)
                d_g3, lo_g3, hi_g3, _ = chemsys_cluster_boot(cs_j[m3], j_preds["SDN_Full"]["eG3"][m3], j_preds[base]["eG3"][m3], n_boot=30000)
                d_g5, lo_g5, hi_g5, _ = chemsys_cluster_boot(cs_j[m5], j_preds["SDN_Full"]["eG5"][m5], j_preds[base]["eG5"][m5], n_boot=30000)
                d_g8, lo_g8, hi_g8, _ = chemsys_cluster_boot(cs_j[m8], j_preds["SDN_Full"]["eG8"][m8], j_preds[base]["eG8"][m8], n_boot=30000)
                rows_sub.append({
                    "protocol": "tr_no_janaf_boot30k", "backbone": bb, "group": glbl,
                    "N_300": int(m3.sum()), "N_500": int(m5.sum()), "N_800": int(m8.sum()),
                    "model": f"SDN_Full_vs_{base}",
                    "S300_mae": round(d_s, 3), "S300_ci": f"[{lo_s:+.3f}, {hi_s:+.3f}]",
                    "Gd300_mae": round(d_g3, 2), "Gd300_ci": f"[{lo_g3:+.2f}, {hi_g3:+.2f}]",
                    "Gd500_mae": round(d_g5, 2), "Gd500_ci": f"[{lo_g5:+.2f}, {hi_g5:+.2f}]",
                    "Gd800_mae": round(d_g8, 2), "Gd800_ci": f"[{lo_g8:+.2f}, {hi_g8:+.2f}]",
                })
            if glbl != "G3_Elemental_17":
                eb_3 = np.abs(bartel_vals[300][m3] - j_sub.loc[m3, "Gd_exp_300"].to_numpy() / J_PER_MEV)
                eb_5 = np.abs(bartel_vals[500][m5] - j_sub.loc[m5, "Gd_exp_500"].to_numpy() / J_PER_MEV)
                eb_8 = np.abs(bartel_vals[800][m8] - j_sub.loc[m8, "Gd_exp_800"].to_numpy() / J_PER_MEV)
                d_b3, lo_b3, hi_b3, _ = chemsys_cluster_boot(cs_j[m3], j_preds["SDN_Full"]["eG3"][m3], eb_3, n_boot=30000)
                d_b5, lo_b5, hi_b5, _ = chemsys_cluster_boot(cs_j[m5], j_preds["SDN_Full"]["eG5"][m5], eb_5, n_boot=30000)
                d_b8, lo_b8, hi_b8, _ = chemsys_cluster_boot(cs_j[m8], j_preds["SDN_Full"]["eG8"][m8], eb_8, n_boot=30000)
                rows_sub.append({
                    "protocol": "tr_no_janaf_boot30k", "backbone": bb, "group": glbl,
                    "N_300": int(m3.sum()), "N_500": int(m5.sum()), "N_800": int(m8.sum()),
                    "model": "SDN_Full_vs_BartelExact",
                    "Gd300_mae": round(d_b3, 2), "Gd300_ci": f"[{lo_b3:+.2f}, {hi_b3:+.2f}]",
                    "Gd500_mae": round(d_b5, 2), "Gd500_ci": f"[{lo_b5:+.2f}, {hi_b5:+.2f}]",
                    "Gd800_mae": round(d_b8, 2), "Gd800_ci": f"[{lo_b8:+.2f}, {hi_b8:+.2f}]",
                })

    df70 = pd.DataFrame(rows_70)
    dfsub = pd.DataFrame(rows_sub)
    df70.to_csv(os.path.join(DEEP_DIR, "table_janaf_70compounds_tr_no_janaf.csv"), index=False)
    dfsub.to_csv(os.path.join(DEEP_DIR, "table_janaf_mutually_exclusive_subgroups.csv"), index=False)
    return df70, dfsub


# ==============================================================================
# PART 7: 4 DIAGNOSTIC PREVIEW FIGURES (Saved ONLY in results/stage2_deepening/)
# ==============================================================================
def build_preview_figures(cache_plot: dict, df70: pd.DataFrame):
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
        "axes.spines.top": False, "axes.spines.right": False, "axes.facecolor": "#FFFFFF",
        "figure.facecolor": "#FFFFFF", "axes.unicode_minus": False,
    })

    # Preview 1: 7-model WD1 ladder (1,884 dev) + Scale-vs-ScaleWide saturation/alpha comparison
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.2))
    df_lad = pd.read_csv(os.path.join(DEEP_DIR, "table_7model_ladder.csv"))
    cols_m = ["#8C96A5", "#6B8EAD", "#3B7A75", "#D9A05B", "#E07A5F", "#B5445A", "#8B1E3F"]
    ax = axes[0]
    x = np.arange(len(BACKBONES))
    bw = 0.115
    for j, m in enumerate(MODELS_7):
        vals = [float(df_lad[(df_lad["backbone"] == b) & (df_lad["model"] == m)]["wd1_mean"].iloc[0]) for b in BACKBONES]
        ax.bar(x + (j - 3.0) * bw, vals, width=bw * 0.90, color=cols_m[j], label=m.replace("_", "-"))
    ax.set_xticks(x); ax.set_xticklabels(["CHGNet", "MACE-MP-0", "MACE-MPA-0"], fontsize=9)
    ax.set_ylabel("PhDOS WD1 (cm-1), N=1,884", fontsize=9.5, fontweight="bold")
    ax.set_title("a. Controlled 7-Model Ladder", fontsize=10, fontweight="bold")
    ax.legend(frameon=False, fontsize=6.5, loc="upper right", ncol=2)

    ax = axes[1]
    for j, m in enumerate(MODELS_7):
        vals = [float(df_lad[(df_lad["backbone"] == b) & (df_lad["model"] == m)]["F300_rf_mae"].iloc[0]) for b in BACKBONES]
        ax.bar(x + (j - 3.0) * bw, vals, width=bw * 0.90, color=cols_m[j])
    ax.set_xticks(x); ax.set_xticklabels(["CHGNet", "MACE-MP-0", "MACE-MPA-0"], fontsize=9)
    ax.set_ylabel("F_vib(300 K) MAE (meV/atom), N=1,309", fontsize=9.5, fontweight="bold")
    ax.set_title("b. Real-Freq Free Energy Ladder", fontsize=10, fontweight="bold")

    ax = axes[2]
    for bb, col, lbl in [("chgnet", "#C0392B", "CHGNet"), ("mace_mp0", "#2980B9", "MACE-MP-0"), ("mace_mpa0", "#27AE60", "MACE-MPA-0")]:
        pm = cache_plot[bb]["per_model"]
        rf = cache_plot[bb]["rf_mask"]
        a_n = np.sort(pm["SDN_Scale"]["alpha"][rf])
        a_w = np.sort(pm["SDN_Scale_Wide"]["alpha"][rf])
        y_c = np.linspace(0, 1, len(a_n))
        ax.plot(a_n, y_c, ls="--", lw=1.4, color=col, label=f"{lbl} Narrow [0.65,1.35]")
        ax.plot(a_w, y_c, ls="-", lw=1.8, color=col, label=f"{lbl} Wide [0.45,2.20]")
    ax.axvline(1.35, color="#272727", ls=":", lw=1.0)
    ax.set_xlim(0.75, 2.25); ax.set_ylim(0, 1.02)
    ax.set_xlabel("Predicted Frequency Scale Factor alpha", fontsize=9.5, fontweight="bold")
    ax.set_ylabel("CDF (N=1,309)", fontsize=9.5, fontweight="bold")
    ax.set_title("c. Alpha Range Saturation Check", fontsize=10, fontweight="bold")
    ax.legend(frameon=False, fontsize=6.5, loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(PREV_DIR, "preview_1_ladder_and_saturation.png"), dpi=160)
    plt.close(fig)

    # Preview 2: ZPE vs F_th(300,500,800) & SameW1 vs SDN-Full + signed band cancellation
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.2))
    df_k = pd.read_csv(os.path.join(DEEP_DIR, "table_kernel_zpe_fth_300_800K.csv"))
    df_b = pd.read_csv(os.path.join(DEEP_DIR, "table_band_signed_cancellation.csv"))

    ax = axes[0]
    temps = [300, 500, 800]
    for bb, col, lbl in [("chgnet", "#C0392B", "CHGNet"), ("mace_mp0", "#2980B9", "MACE-MP-0"), ("mace_mpa0", "#27AE60", "MACE-MPA-0")]:
        sw_fth = [float(df_k[(df_k["backbone"] == bb) & (df_k["model"] == "Diag_SameW1_Dir") & (df_k["T_K"] == t)]["Fth_mae"].iloc[0]) for t in temps]
        sd_fth = [float(df_k[(df_k["backbone"] == bb) & (df_k["model"] == "SDN_Full") & (df_k["T_K"] == t)]["Fth_mae"].iloc[0]) for t in temps]
        ax.plot(temps, sw_fth, marker="o", ls="--", lw=1.4, color=col, label=f"{lbl} Same-w1")
        ax.plot(temps, sd_fth, marker="s", ls="-", lw=1.8, color=col, label=f"{lbl} SDN-Full")
    ax.set_xticks(temps); ax.set_xlabel("Temperature (K)", fontsize=9.5, fontweight="bold")
    ax.set_ylabel("F_th(T) MAE (meV/atom)", fontsize=9.5, fontweight="bold")
    ax.set_title("a. Pure Thermal F_th(T) Shape Gain", fontsize=10, fontweight="bold")
    ax.legend(frameon=False, fontsize=6.5, ncol=2, loc="upper left")

    ax = axes[1]
    bx = np.arange(3)
    comps = ["ZPE", "F_th (300 K)", "F_vib (300 K)"]
    for j, (ml, col) in enumerate([("SDN_Scale_Wide", "#E07A5F"), ("Diag_SameW1_Dir", "#3B7A75"), ("SDN_Full", "#8B1E3F")]):
        # Show CHGNet as primary shape-sensitive case
        r3 = df_k[(df_k["backbone"] == "chgnet") & (df_k["model"] == ml) & (df_k["T_K"] == 300)].iloc[0]
        ax.bar(bx + (j - 1.0) * 0.24, [r3["ZPE_mae"], r3["Fth_mae"], r3["Fvib_mae"]], width=0.22, color=col, label=ml)
    ax.set_xticks(bx); ax.set_xticklabels(comps, fontsize=8.8)
    ax.set_ylabel("CHGNet MAE (meV/atom)", fontsize=9.5, fontweight="bold")
    ax.set_title("b. ZPE vs F_th Decomposition (CHGNet)", fontsize=10, fontweight="bold")
    ax.legend(frameon=False, fontsize=7.5)

    ax = axes[2]
    b_sub = df_b[(df_b["T_K"] == 300) & (df_b["model"] == "SDN_Full")]
    x3 = np.arange(3)
    for j, (col_k, lbl, col) in enumerate([("dF_low_bias", "[0,200)", "#2E86AB"), ("dF_mid_bias", "[200,500)", "#A23B72"), ("dF_high_bias", "[500,2000]", "#F18F01")]):
        vals = [float(b_sub[b_sub["backbone"] == b][col_k].iloc[0]) for b in BACKBONES]
        ax.bar(x3 + (j - 1.0) * 0.24, vals, width=0.22, color=col, label=lbl)
    ax.axhline(0, color="#272727", lw=0.8)
    ax.set_xticks(x3); ax.set_xticklabels(["CHGNet", "MACE-MP-0", "MACE-MPA-0"], fontsize=9)
    ax.set_ylabel("Signed Band Bias in dF_300 (meV/atom)", fontsize=9, fontweight="bold")
    ax.set_title("c. Signed Cross-Band Error Cancellation", fontsize=10, fontweight="bold")
    ax.legend(frameon=False, fontsize=7.5)
    fig.tight_layout()
    fig.savefig(os.path.join(PREV_DIR, "preview_2_zpe_fth_kernel_300_800K.png"), dpi=160)
    plt.close(fig)

    # Preview 3: Log-frequency moment recovery & 3-operator discretization comparison
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.2))
    df_l = pd.read_csv(os.path.join(DEEP_DIR, "table_log_moment_models.csv"))
    df_d = pd.read_csv(os.path.join(DEEP_DIR, "table_discretization_3operators.csv"))

    ax = axes[0]
    m_show = ["Raw", "LinearScale", "LightGBM", "SDN_Scale_Wide", "SDN_Warp", "SDN_Full"]
    c_show = ["#8C96A5", "#6B8EAD", "#3B7A75", "#E07A5F", "#B5445A", "#8B1E3F"]
    bwl = 0.13
    for j, m in enumerate(m_show):
        vals = [float(df_l[(df_l["backbone"] == b) & (df_l["model"] == m)]["L_mae_all"].iloc[0]) for b in BACKBONES]
        ax.bar(x3 + (j - 2.5) * bwl, vals, width=bwl * 0.90, color=c_show[j], label=m.replace("_", "-"))
    ax.set_xticks(x3); ax.set_xticklabels(["CHGNet", "MACE-MP-0", "MACE-MPA-0"], fontsize=9)
    ax.set_ylabel("Log-Moment L = <ln(w/<w>)> MAE", fontsize=9.2, fontweight="bold")
    ax.set_title("a. Log-Frequency Moment Recovery", fontsize=10, fontweight="bold")
    ax.legend(frameon=False, fontsize=6.5, ncol=2)

    ax = axes[1]
    # Exact dF_th vs 3RT*dL scatter on CHGNet at 300 K
    pm_c = cache_plot["chgnet"]["per_model"]
    rf_c = cache_plot["chgnet"]["rf_mask"]
    dF_ex = pm_c["SDN_Full"]["th"]["Fth_300"][rf_c] - cache_plot["chgnet"]["th_sw1"]["Fth_300"][rf_c]
    dL_ex = pm_c["SDN_Full"]["th"]["L"][rf_c] - cache_plot["chgnet"]["th_sw1"]["L"][rf_c]
    approx_val = (3.0 * R_GAS * 300.0 / J_PER_MEV) * dL_ex
    ax.scatter(approx_val, dF_ex, s=8, alpha=0.45, color="#8B1E3F", edgecolors="none")
    lims = [np.percentile(approx_val, 1), np.percentile(approx_val, 99)]
    ax.plot(lims, lims, "k--", lw=1.0)
    ax.set_xlabel("3RT dL Log-Moment Prediction (meV/at)", fontsize=9, fontweight="bold")
    ax.set_ylabel("Exact dF_th(300 K) (meV/at)", fontsize=9, fontweight="bold")
    ax.set_title("b. Log-Moment vs Exact dF_th (CHGNet, 300 K)", fontsize=10, fontweight="bold")

    ax = axes[2]
    d_sub = df_d[(df_d["alpha_source"] == "SDN_Scale_Wide_alpha") & (df_d["subset"] == "NonClipped_1e-7")]
    ops = ["Op1_DirectPhysFreq", "Op2_SameGridRedist", "Op3_NeuralGridSample"]
    for j, (op, lbl, col) in enumerate(zip(ops, ["Direct Phys Freq", "Same-Grid Redist", "Neural GridSample"], ["#2980B9", "#E67E22", "#8E44AD"])):
        vals = [float(d_sub[(d_sub["backbone"] == b) & (d_sub["operator"] == op)]["sdn_minus_op"].iloc[0]) for b in BACKBONES]
        ax.bar(x3 + (j - 1.0) * 0.24, vals, width=0.22, color=col, label=lbl)
    ax.axhline(0, color="#272727", lw=0.9)
    ax.set_xticks(x3); ax.set_xticklabels(["CHGNet", "MACE-MP-0", "MACE-MPA-0"], fontsize=9)
    ax.set_ylabel("SDN_Full - Scale_Wide WD1 (cm-1)", fontsize=9, fontweight="bold")
    ax.set_title("c. Operator Discretization Sensitivity", fontsize=10, fontweight="bold")
    ax.legend(frameon=False, fontsize=7.0)
    fig.tight_layout()
    fig.savefig(os.path.join(PREV_DIR, "preview_3_log_moment_and_discretization.png"), dpi=160)
    plt.close(fig)

    # Preview 4: NIST-JANAF 70 multi-element compounds (300/500/800 K) vs Exact Bartel 2018 + 33/37/17 S300
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.2))
    df_jsub = pd.read_csv(os.path.join(DEEP_DIR, "table_janaf_mutually_exclusive_subgroups.csv"))

    ax = axes[0]
    temps = [300, 500, 800]
    curves = [
        ("Reference", "Bartel_2018_ExactEq4", "Bartel 2018 (Exact Eq. 4)", "#7D4873", "v", "--"),
        ("Reference", "Direct3D_GNN_Wide", "Direct3D-Wide (tr_no_janaf)", "#7F8C8D", "^", ":"),
        ("chgnet", "Raw", "Raw CHGNet", "#C0392B", "o", ":"),
        ("chgnet", "SDN_Full", "SDN-Full CHGNet", "#C0392B", "o", "-"),
        ("mace_mp0", "Raw", "Raw MACE-MP-0", "#2980B9", "s", ":"),
        ("mace_mp0", "SDN_Full", "SDN-Full MACE-MP-0", "#2980B9", "s", "-"),
        ("mace_mpa0", "SDN_Full", "SDN-Full MACE-MPA-0", "#27AE60", "D", "-"),
        ("Reference", "MP_v12_DFT_PBEsol", "MP v1.2 DFT PBEsol", "#272727", "*", "-."),
    ]
    for bb, mod, lbl, col, mk, ls in curves:
        r = df70[(df70["backbone"] == bb) & (df70["model"] == mod)].iloc[0]
        ax.plot(temps, [r["Gd300_mae_70"], r["Gd500_mae_70"], r["Gd800_mae_70"]], marker=mk, ls=ls, lw=1.6, ms=5.5, color=col, label=lbl)
    ax.set_xticks(temps); ax.set_xlabel("Temperature (K)", fontsize=9.5, fontweight="bold")
    ax.set_ylabel("70 Compounds G^delta(T) MAE (meV/atom)", fontsize=9.5, fontweight="bold")
    ax.set_title("a. Unified tr_no_janaf 70 Compounds vs Bartel", fontsize=10, fontweight="bold")
    ax.legend(frameon=False, fontsize=6.8, loc="upper left", ncol=1)

    ax = axes[1]
    grps = ["G1_BartelExact_33", "G2_OtherComp_37", "G3_Elemental_17"]
    gx = np.arange(len(grps))
    sub_specs = [
        ("chgnet", "Raw", "CHGNet Raw", "#E6B0AA"),
        ("chgnet", "SDN_Full", "CHGNet SDN-Full", "#C0392B"),
        ("mace_mp0", "Raw", "MP-0 Raw", "#AED6F1"),
        ("mace_mp0", "SDN_Full", "MP-0 SDN-Full", "#2980B9"),
        ("mace_mpa0", "Raw", "MPA-0 Raw", "#A9DFBF"),
        ("mace_mpa0", "SDN_Full", "MPA-0 SDN-Full", "#27AE60"),
    ]
    bwj = 0.13
    for j, (bb, mod, lbl, col) in enumerate(sub_specs):
        vals = [float(df_jsub[(df_jsub["protocol"] == "tr_no_janaf") & (df_jsub["backbone"] == bb) & (df_jsub["group"] == g) & (df_jsub["model"] == mod)]["S300_mae"].iloc[0]) for g in grps]
        ax.bar(gx + (j - 2.5) * bwj, vals, width=bwj * 0.90, color=col, label=lbl)
    ax.axhline(0.90, color="#272727", ls="--", lw=1.0, label="DFT Reference (~0.90)")
    ax.set_xticks(gx); ax.set_xticklabels(["Bartel Exact\nCompounds (33)", "Other Comp.\n(37)", "Elementals\n(17)"], fontsize=8.5)
    ax.set_ylabel("Experimental S300 MAE (J K-1 mol-1)", fontsize=9.2, fontweight="bold")
    ax.set_title("b. Mutually Exclusive Subgroups (tr_no_janaf)", fontsize=10, fontweight="bold")
    ax.legend(frameon=False, fontsize=6.6, ncol=2)
    fig.tight_layout()
    fig.savefig(os.path.join(PREV_DIR, "preview_4_janaf_70comp_300_800K.png"), dpi=160)
    plt.close(fig)


def run_self_test():
    """Verify Bartel Eq.4, exact weighted-median Oracle WD1, scale-invariance of L, Fvib=ZPE+Fth, and signed band sum."""
    AM = load_atomic_masses()
    df_b = pd.read_csv(os.path.join(PROJ, "literature", "si", "Bartel_2018_SupplementaryData1_FactSage.csv"))
    _, _, max_b_err = verify_bartel_eq4(AM, df_b)
    print(f"[Self-Test 1] Bartel Eq.4 on 440 FactSage rows: max_err={max_b_err:.2e} (<1e-5 PASS)")

    rng = np.random.default_rng(123)
    for k in range(10):
        pu = rng.dirichlet(np.ones(N_BINS) * 0.6)
        pt = rng.dirichlet(np.ones(N_BINS) * 0.6)
        w_wm, a_wm = oracle_pure_continuous_wd1(pu, pt)
        # Compare against Brent + grid sweep
        grid_a = np.linspace(0.40, 2.50, 200)
        w_grid = min(wd1_exact_discrete(pu, BIN_CENTERS * a, pt, BIN_CENTERS) for a in grid_a)
        res = minimize_scalar(lambda a: wd1_exact_discrete(pu, BIN_CENTERS * a, pt, BIN_CENTERS), bounds=(max(0.35, a_wm * 0.7), min(2.6, a_wm * 1.3)), method="bounded")
        assert w_wm <= min(w_grid, float(res.fun)) + 1e-12, f"Weighted median suboptimal on test {k}: {w_wm} vs {min(w_grid, res.fun)}"
    print("[Self-Test 2] Exact weighted-median oracle_pure_continuous_wd1 <= Brent/grid on 10 synthetic spectra (tol 1e-12 PASS)")

    p_rand = rng.dirichlet(np.ones(N_BINS) * 0.8, size=10)
    p_true = rng.dirichlet(np.ones(N_BINS) * 0.8, size=10)
    alphas = rng.uniform(0.6, 1.9, size=(10, 1))
    th0 = thermo_from_weights_and_freqs(p_rand, np.broadcast_to(BIN_CENTERS, p_rand.shape))
    th1 = thermo_from_weights_and_freqs(p_rand, BIN_CENTERS[None, :] * alphas)
    l_drift = float(np.max(np.abs(th1["L"] - th0["L"])))
    assert l_drift < 1e-14, f"L not scale-invariant under Op1: {l_drift}"
    print(f"[Self-Test 3] Scale-invariance of log-moment L under Op1: max_drift={l_drift:.2e} (<1e-14 PASS)")

    for T in (300, 500, 800):
        tk = str(T)
        id_err = float(np.max(np.abs(th0[f"Fvib_{tk}"] - (th0["zpe_mev"] + th0[f"Fth_{tk}"]))))
        assert id_err < 1e-12, f"Fvib != ZPE + Fth at {T} K: {id_err}"
    print("[Self-Test 4] Fvib(T) == ZPE + Fth(T) identity at 300/500/800 K (<1e-12 PASS)")

    b_res = signed_band_contributions(p_rand, p_true)
    th_t = thermo_from_weights_and_freqs(p_true, np.broadcast_to(BIN_CENTERS, p_true.shape))
    for T in (300, 500, 800):
        tk = str(T)
        s_F = b_res[f"dF_{tk}_low_0_200"] + b_res[f"dF_{tk}_mid_200_500"] + b_res[f"dF_{tk}_high_500_2000"]
        s_Fth = b_res[f"dFth_{tk}_low_0_200"] + b_res[f"dFth_{tk}_mid_200_500"] + b_res[f"dFth_{tk}_high_500_2000"]
        s_S = b_res[f"dS_{tk}_low_0_200"] + b_res[f"dS_{tk}_mid_200_500"] + b_res[f"dS_{tk}_high_500_2000"]
        assert np.max(np.abs(s_F - (th0[f"Fvib_{tk}"] - th_t[f"Fvib_{tk}"]))) < 1e-12
        assert np.max(np.abs(s_Fth - (th0[f"Fth_{tk}"] - th_t[f"Fth_{tk}"]))) < 1e-12
        assert np.max(np.abs(s_S - (th0[f"S_{tk}"] - th_t[f"S_{tk}"]))) < 1e-12
    print("[Self-Test 5] Signed 3-band sum == total dFvib, dFth, dS at 300/500/800 K (<1e-12 PASS)")
    print("ALL SELF-TESTS PASSED")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return

    df_meta = pd.read_csv(os.path.join(DATA_DIR, "mp_v12_meta.csv"))
    print("[1/4] Auditing reproduction parity vs frozen Stage-2 closure...")
    df_rep = audit_reproduction_parity(df_meta)
    print(df_rep.to_string(index=False))

    print("\n[2/4] Running 7-model ladder, kernel decomposition, log-moment, and 3-operator audit...")
    cache_plot = run_main_deepening_analysis(df_meta)

    print("\n[3/4] Running unified tr_no_janaf NIST-JANAF 70-compound & 33/37/17 subgroup audit...")
    df70, dfsub = run_janaf_70_and_subgroups(df_meta)
    print(df70.to_string(index=False))

    print("\n[4/4] Building 4 diagnostic preview PNGs...")
    build_preview_figures(cache_plot, df70)
    print("DEEPENING CPU ANALYSIS COMPLETE ->", DEEP_DIR)


if __name__ == "__main__":
    main()
