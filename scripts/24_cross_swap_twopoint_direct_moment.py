"""Stage A deepening verification:
1. Symmetric 2x2 mean-frequency x relative-spectral-shape cross-swap (Scale-Wide vs Full).
2. Exact two-point moment-matched compression & low-T / high-stiffness boundary diagnostic.
3. Fold-isolated CPU direct-moment (Delta ln mu, Delta L) prediction baselines vs neural models.
"""

import argparse
import gzip
import importlib.util
import json
import os
import sys
import warnings

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor, early_stopping, log_evaluation
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=UserWarning)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PROC = os.path.join(ROOT, "data", "processed")
DATA_RAW = os.path.join(ROOT, "data", "raw")
PRIORS_DIR = os.path.join(ROOT, "results", "stage2_closure", "priors")
DEEP_DIR = os.path.join(ROOT, "results", "stage2_deepening")

# Import physical quadrature and bootstrap helpers from script 23 without duplication.
_SPEC23 = importlib.util.spec_from_file_location(
    "d23_helpers", os.path.join(ROOT, "scripts", "23_deepening_analysis_and_previews.py")
)
_D23 = importlib.util.module_from_spec(_SPEC23)
_SPEC23.loader.exec_module(_D23)

BIN_CENTERS = _D23.BIN_CENTERS
DW_CM1 = _D23.DW_CM1
J_PER_MEV = _D23.J_PER_MEV
N_BINS = _D23.N_BINS
normalize_prob = _D23.normalize_prob
thermo_from_weights_and_freqs = _D23.thermo_from_weights_and_freqs
wd1_exact_discrete = _D23.wd1_exact_discrete
chemsys_cluster_boot = _D23.chemsys_cluster_boot

BACKBONES = ["chgnet", "mace_mp0", "mace_mpa0"]
AVOGADRO_AMU_TO_G_CM3 = 1.66053906660

# Standard element symbols (Z=0..103) and ASE Cordero (2008) / Pyykko covalent radii (Angstrom).
CHEMICAL_SYMBOLS = [
    "X",
    "H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne",
    "Na", "Mg", "Al", "Si", "P", "S", "Cl", "Ar", "K", "Ca",
    "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn",
    "Ga", "Ge", "As", "Se", "Br", "Kr", "Rb", "Sr", "Y", "Zr",
    "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd", "In", "Sn",
    "Sb", "Te", "I", "Xe", "Cs", "Ba", "La", "Ce", "Pr", "Nd",
    "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb",
    "Lu", "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg",
    "Tl", "Pb", "Bi", "Po", "At", "Rn", "Fr", "Ra", "Ac", "Th",
    "Pa", "U", "Np", "Pu", "Am", "Cm", "Bk", "Cf", "Es", "Fm",
    "Md", "No", "Lr",
]
SYM_TO_Z = {s: i for i, s in enumerate(CHEMICAL_SYMBOLS)}

COVALENT_RADII = [
    0.20,
    0.31, 0.28, 1.28, 0.96, 0.84, 0.76, 0.71, 0.66, 0.57, 0.58,
    1.66, 1.41, 1.21, 1.11, 1.07, 1.05, 1.02, 1.06, 2.03, 1.76,
    1.70, 1.60, 1.53, 1.39, 1.39, 1.32, 1.26, 1.24, 1.32, 1.22,
    1.22, 1.20, 1.19, 1.20, 1.20, 1.16, 2.20, 1.95, 1.90, 1.75,
    1.64, 1.54, 1.47, 1.46, 1.42, 1.39, 1.45, 1.44, 1.42, 1.39,
    1.39, 1.38, 1.39, 1.40, 2.44, 2.15, 2.07, 2.04, 2.03, 2.01,
    1.99, 1.98, 1.98, 1.96, 1.94, 1.92, 1.92, 1.89, 1.90, 1.87,
    1.87, 1.75, 1.70, 1.62, 1.51, 1.44, 1.41, 1.36, 1.36, 1.32,
    1.45, 1.46, 1.48, 1.40, 1.50, 1.50, 2.60, 2.21, 2.15, 2.06,
    2.00, 1.96, 1.90, 1.87, 1.80, 1.69, 1.66, 1.68, 1.65, 1.67,
    1.73, 1.76, 1.61,
]

# Pauling electronegativities matching scripts/04_stage1_fast_probe.py.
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

with open(os.path.join(DATA_RAW, "predict-gibbs-energies", "masses.json"), "r", encoding="utf-8") as _f:
    ATOMIC_MASSES = json.load(_f)

STRUCT_COLS = [
    "nelements", "nsites", "v_atom", "density", "m_avg", "m_min", "m_max", "m_ratio",
    "en_mean", "en_std", "en_max_diff", "en_mean_bond", "en_max_bond", "ionicity_mean",
    "rad_mean", "min_bond_dist", "mean_bond_dist", "std_bond_dist", "mean_inv_sqrt_m",
    "harm_proxy", "sg_number", "has_mag_el",
]
UMLIP_COLS = [
    "u_pressure_gpa", "u_stress_aniso_gpa", "u_fmax_unpert", "u_energy_per_atom",
    "u_min_freq_thz", "u_max_freq_cm1", "u_imag_dos_frac", "u_w1_cm1", "u_w2_cm1",
    "u_w99_cm1", "u_F_300", "u_S_300", "u_Cv_300", "u_F_800", "u_S_800",
]
SPEC_COLS = [
    "spec_mu", "spec_log_mu", "spec_L", "spec_w_geo", "spec_std", "spec_cv",
    "spec_skew", "spec_kurt", "spec_q10", "spec_q25", "spec_q50", "spec_q75",
    "spec_q90", "spec_frac_low", "spec_frac_mid", "spec_frac_high",
]

# Precomputed lattice integer shift grid [-3, 3]^3 covering > 8.5 A in small cells.
_R = np.arange(-3, 4, dtype=np.float64)
_SX, _SY, _SZ = np.meshgrid(_R, _R, _R, indexing="ij")
SHIFT_GRID = np.column_stack([_SX.ravel(), _SY.ravel(), _SZ.ravel()])
ZERO_SHIFT_IDX = int(np.where(np.all(SHIFT_GRID == 0.0, axis=1))[0][0])


def parse_poscar(poscar_str: str) -> tuple[np.ndarray, list[str], np.ndarray]:
    """Parse VASP5 POSCAR string into (cell 3x3 rows, element symbols per atom, cart_coords)."""
    lines = [ln.strip() for ln in poscar_str.strip().splitlines() if ln.strip()]
    scale_raw = float(lines[1].split()[0])
    cell = np.array([[float(x) for x in lines[2 + i].split()[:3]] for i in range(3)], dtype=np.float64)
    vol_unscaled = abs(float(np.linalg.det(cell)))
    if scale_raw < 0.0:
        scale = (-scale_raw / max(vol_unscaled, 1e-12)) ** (1.0 / 3.0)
    else:
        scale = scale_raw
    cell = cell * scale

    elems_line = lines[5].split()
    counts_line = [int(x) for x in lines[6].split()]
    idx = 7
    if lines[idx][0].lower() == "s":
        idx += 1
    coord_mode = lines[idx][0].lower()
    idx += 1

    symbols = []
    for el, cnt in zip(elems_line, counts_line):
        symbols.extend([el] * cnt)
    n_at = len(symbols)
    raw_coords = np.array([[float(x) for x in lines[idx + i].split()[:3]] for i in range(n_at)], dtype=np.float64)
    if coord_mode in ("d",):
        frac = np.mod(raw_coords, 1.0)
        cart = frac @ cell
    else:
        cart = raw_coords * scale
        inv_cell = np.linalg.inv(cell)
        frac = np.mod(cart @ inv_cell, 1.0)
        cart = frac @ cell
    return cell, symbols, cart


def extract_struct_features_from_poscar(poscar_str: str, sg_number: int, has_mag_el: int) -> dict[str, float]:
    """Extract the 22 structural features matching scripts/04_stage1_fast_probe.py without ASE."""
    cell, symbols, cart = parse_poscar(poscar_str)
    n_at = len(symbols)
    vol = abs(float(np.linalg.det(cell)))
    zs = [SYM_TO_Z[s] for s in symbols]
    masses = np.array([float(ATOMIC_MASSES[s]) for s in symbols], dtype=np.float64)
    ens = np.array([PAULING_EN.get(z, 1.5) for z in zs], dtype=np.float64)
    rads = np.array([COVALENT_RADII[z] for z in zs], dtype=np.float64)

    # Compute periodic image displacements across all [-3, 3]^3 lattice shifts.
    shift_cart = SHIFT_GRID @ cell  # (343, 3)
    # Pairwise base vectors cart[j] - cart[i]: (n_at, n_at, 3)
    base_diff = cart[None, :, :] - cart[:, None, :]
    # Expand to (n_at, n_at, 343, 3)
    all_vecs = base_diff[:, :, None, :] + shift_cart[None, None, :, :]
    dists = np.linalg.norm(all_vecs, axis=-1)  # (n_at, n_at, 343)

    ed = []
    d_en = []
    for i in range(n_at):
        d_i = dists[i].copy()  # (n_at, 343)
        j_idx = np.repeat(np.arange(n_at)[:, None], SHIFT_GRID.shape[0], axis=1)
        flat_d = d_i.ravel()
        flat_j = j_idx.ravel()
        mask55 = (flat_d > 1e-4) & (flat_d <= 5.5)
        if np.any(mask55):
            cand_d = flat_d[mask55]
            cand_j = flat_j[mask55]
        else:
            mask80 = (flat_d > 1e-4) & (flat_d <= 8.0)
            cand_d = flat_d[mask80]
            cand_j = flat_j[mask80]
        if len(cand_d) > 0:
            order = np.argsort(cand_d)[:16]
            for idx_k in order:
                ed.append(float(cand_d[idx_k]))
                d_en.append(float(abs(ens[i] - ens[cand_j[idx_k]])))

    if len(ed) == 0:
        ed_arr = np.full(n_at, 2.5, dtype=np.float64)
        den_arr = np.zeros(n_at, dtype=np.float64)
    else:
        ed_arr = np.asarray(ed, dtype=np.float64)
        den_arr = np.asarray(d_en, dtype=np.float64)

    v_atom = vol / max(n_at, 1)
    density = float(np.sum(masses)) * AVOGADRO_AMU_TO_G_CM3 / max(vol, 1e-6)
    m_avg = float(np.mean(masses))
    m_min = float(np.min(masses))
    m_max = float(np.max(masses))
    m_ratio = m_max / max(m_min, 1e-6)
    mean_inv_sqrt_m = float(np.mean(1.0 / np.sqrt(np.maximum(masses, 1.0))))
    harm_proxy = mean_inv_sqrt_m / (max(v_atom, 1.0) ** (1.0 / 3.0))

    return {
        "nelements": float(len(set(symbols))),
        "nsites": float(n_at),
        "v_atom": float(v_atom),
        "density": density,
        "m_avg": m_avg,
        "m_min": m_min,
        "m_max": m_max,
        "m_ratio": m_ratio,
        "en_mean": float(np.mean(ens)),
        "en_std": float(np.std(ens)),
        "en_max_diff": float(np.max(ens) - np.min(ens)),
        "en_mean_bond": float(np.mean(den_arr)),
        "en_max_bond": float(np.max(den_arr)),
        "ionicity_mean": float(np.mean(1.0 - np.exp(-0.25 * (den_arr ** 2)))),
        "rad_mean": float(np.mean(rads)),
        "min_bond_dist": float(np.min(ed_arr)),
        "mean_bond_dist": float(np.mean(ed_arr)),
        "std_bond_dist": float(np.std(ed_arr)),
        "mean_inv_sqrt_m": mean_inv_sqrt_m,
        "harm_proxy": float(harm_proxy),
        "sg_number": float(sg_number),
        "has_mag_el": float(has_mag_el),
    }


def extract_spectral_descriptors(g_mat: np.ndarray) -> np.ndarray:
    """Compute 16 raw-PhDOS spectral descriptors from raw uMLIP normalized spectra."""
    p = normalize_prob(g_mat)
    w = BIN_CENTERS[None, :]
    mu = np.sum(p * w, axis=1)
    log_mu = np.log(np.maximum(mu, 1e-12))
    mean_ln_w = np.sum(p * np.log(w), axis=1)
    L_val = mean_ln_w - log_mu
    w_geo = np.exp(mean_ln_w)
    var = np.sum(p * ((w - mu[:, None]) ** 2), axis=1)
    std = np.sqrt(np.maximum(var, 1e-12))
    cv = std / np.maximum(mu, 1e-12)
    z = (w - mu[:, None]) / std[:, None]
    skew = np.sum(p * (z ** 3), axis=1)
    kurt = np.sum(p * (z ** 4), axis=1)

    cdf = np.cumsum(p, axis=1)
    qs = []
    for q in (0.10, 0.25, 0.50, 0.75, 0.90):
        idx = np.argmax(cdf >= q, axis=1)
        qs.append(BIN_CENTERS[idx])

    frac_low = np.sum(p[:, BIN_CENTERS < 300.0], axis=1)
    frac_mid = np.sum(p[:, (BIN_CENTERS >= 300.0) & (BIN_CENTERS < 800.0)], axis=1)
    frac_high = np.sum(p[:, BIN_CENTERS >= 800.0], axis=1)

    return np.column_stack([
        mu, log_mu, L_val, w_geo, std, cv, skew, kurt,
        qs[0], qs[1], qs[2], qs[3], qs[4],
        frac_low, frac_mid, frac_high,
    ])


def two_point_moments(p: np.ndarray, freqs: np.ndarray = BIN_CENTERS) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute (mu, L, w_minus, w_plus) for an exact two-point moment-matched compression."""
    p_norm = normalize_prob(p)
    w = freqs[None, :] if freqs.ndim == 1 else freqs
    mu = np.sum(p_norm * w, axis=1)
    mean_ln = np.sum(p_norm * np.log(np.maximum(w, 1e-12)), axis=1)
    L_val = np.minimum(mean_ln - np.log(np.maximum(mu, 1e-12)), 0.0)
    delta = np.sqrt(np.maximum(0.0, 1.0 - np.exp(2.0 * L_val)))
    w_minus = mu * (1.0 - delta)
    w_plus = mu * (1.0 + delta)
    return mu, L_val, w_minus, w_plus


def thermo_two_point(mu: np.ndarray, L_val: np.ndarray, temps: tuple[float, ...]) -> dict[str, np.ndarray]:
    """Evaluate exact harmonic thermodynamics of equal-weight two-point spectrum [w_minus, w_plus]."""
    L_safe = np.minimum(L_val, 0.0)
    mu_safe = np.maximum(mu, 1e-6)
    delta = np.sqrt(np.maximum(0.0, 1.0 - np.exp(2.0 * L_safe)))
    w_minus = np.maximum(mu_safe * (1.0 - delta), 1e-6)
    w_plus = np.maximum(mu_safe * (1.0 + delta), 1e-6)
    probs = np.full((len(mu_safe), 2), 0.5, dtype=np.float64)
    freqs = np.column_stack([w_minus, w_plus])
    return thermo_from_weights_and_freqs(probs, freqs, temps=temps)


def compute_gd_kj(res_dict: dict[str, np.ndarray], temp_int: int) -> np.ndarray:
    """Compute Gd(T) = (G(T) - H(298.15)) in kJ/mol-atom using Fth(T) - Uth(298.15)."""
    u_th_298_j = res_dict["Fth_298.15"] * J_PER_MEV + 298.15 * res_dict["S_298.15"]
    f_th_t_j = res_dict[f"Fth_{temp_int}"] * J_PER_MEV
    return (f_th_t_j - u_th_298_j) / 1000.0


def build_feature_cache(meta_df: pd.DataFrame) -> tuple[dict[str, np.ndarray], dict[str, pd.DataFrame]]:
    """Parse POSCARs once and build Tab37 and struct-only feature lookup by mp_id."""
    with gzip.open(os.path.join(DATA_PROC, "mp_v12_poscars.json.gz"), "rt", encoding="utf-8") as f:
        poscars = json.load(f)["poscars"]

    struct_rows = {}
    max_rel_v = 0.0
    max_rel_d = 0.0
    for _, row in meta_df.iterrows():
        mid = str(row["mp_id"])
        feats = extract_struct_features_from_poscar(
            poscars[mid], int(row["sg_number"]), int(row["has_mag_el"])
        )
        assert int(round(feats["nsites"])) % int(row["nsites"]) == 0
        rel_v = abs(feats["v_atom"] - float(row["v_atom"])) / max(float(row["v_atom"]), 1e-12)
        rel_d = abs(feats["density"] - float(row["density"])) / max(float(row["density"]), 1e-12)
        max_rel_v = max(max_rel_v, rel_v)
        max_rel_d = max(max_rel_d, rel_d)
        assert rel_v < 1e-4 and rel_d < 5e-3
        struct_rows[mid] = feats
    print(f"  Feature cache POSCAR parity OK (N={len(struct_rows)}, max_rel_v={max_rel_v:.2e}, max_rel_d={max_rel_d:.2e})")

    struct_df = pd.DataFrame.from_dict(struct_rows, orient="index")
    struct_df.index.name = "mp_id"

    umlip_by_bb = {}
    for bb in BACKBONES:
        udf = pd.read_csv(os.path.join(PRIORS_DIR, f"umlip_{bb}_full.csv")).set_index("mp_id")
        udf = udf.copy()
        udf["u_pressure_gpa"] = np.clip(udf["u_pressure_gpa"].to_numpy(dtype=np.float64), -50.0, 50.0)
        udf["u_stress_aniso_gpa"] = np.clip(udf["u_stress_aniso_gpa"].to_numpy(dtype=np.float64), 0.0, 50.0)
        udf["u_fmax_unpert"] = np.clip(udf["u_fmax_unpert"].to_numpy(dtype=np.float64), 0.0, 20.0)
        merged = struct_df.join(udf[UMLIP_COLS], how="inner")
        umlip_by_bb[bb] = merged[STRUCT_COLS + UMLIP_COLS]
    return struct_rows, umlip_by_bb


METRIC_TO_KEY = {"Fvib": "Fvib", "Fth": "Fth", "Svib": "S", "Cv": "Cv"}


def parse_fold_ids(arr: np.ndarray) -> np.ndarray:
    """Convert fold labels such as 'fold_0' or 0 into integer fold indices."""
    return np.array([int(str(x).replace("fold_", "")) for x in arr], dtype=int)


def run_module_1_cross_swap(meta_idx: pd.DataFrame) -> None:
    """Symmetric 2x2 cross-swap between SDN_Scale_Wide and SDN_Full on N=1,309 real-freq crystals."""
    print("\n=== Module 1: Symmetric 2x2 Mean-Frequency x Spectral-Shape Cross-Swap ===")
    temps = (300.0, 500.0, 800.0)
    summary_rows = []
    fold_rows = []

    ref_targets_300_fvib = {
        "chgnet": (6.3158, 6.8508, 6.2740, 5.3615, -0.1887, -0.7655),
        "mace_mp0": (4.8798, 4.5367, 4.7246, 4.2173, -0.4251, -0.2373),
        "mace_mpa0": (3.4966, 3.4596, 3.5360, 3.4627, -0.0552, 0.0213),
    }

    for bb in BACKBONES:
        z = np.load(os.path.join(DEEP_DIR, f"deepening_chemsys_{bb}.npz"), allow_pickle=True)
        mp_ids = np.array([str(x) for x in z["mp_ids"]])
        sub_m = meta_idx.loc[mp_ids]
        real_mask = (sub_m["phonon_stability_class"] == "real_frequencies").to_numpy()
        assert int(real_mask.sum()) == 1309, f"Expected 1309 real-freq crystals, got {real_mask.sum()}"

        cs_real = np.array([str(x) for x in z["chemsys"][real_mask]])
        folds_real = parse_fold_ids(z["folds"][real_mask])
        sub_real = sub_m.iloc[real_mask]

        p_sw = normalize_prob(z["g_SDN_Scale_Wide"][real_mask])
        p_full = normalize_prob(z["g_SDN_Full"][real_mask])
        p_dft = normalize_prob(z["g_dft"][real_mask])

        w_base = np.broadcast_to(BIN_CENTERS, p_sw.shape)
        mu_sw = np.sum(p_sw * w_base, axis=1)
        mu_full = np.sum(p_full * w_base, axis=1)

        w_B = w_base * (mu_full / mu_sw)[:, None]
        w_C = w_base * (mu_sw / mu_full)[:, None]

        res_A = thermo_from_weights_and_freqs(p_sw, w_base, temps)
        res_B = thermo_from_weights_and_freqs(p_sw, w_B, temps)
        res_C = thermo_from_weights_and_freqs(p_full, w_C, temps)
        res_D = thermo_from_weights_and_freqs(p_full, w_base, temps)
        res_dft = thermo_from_weights_and_freqs(p_dft, w_base, temps)

        # Verify exact mean-frequency construction on B vs D and C vs A.
        assert np.max(np.abs(res_B["w1"] - res_D["w1"])) < 1e-10
        assert np.max(np.abs(res_C["w1"] - res_A["w1"])) < 1e-10

        for ref_name in ("DFT_160bin", "MP_Phonopy_meta"):
            metrics = ("Fvib", "Svib", "Fth") if ref_name == "DFT_160bin" else ("Fvib", "Svib")
            for T in (300, 500, 800):
                for met in metrics:
                    if ref_name == "DFT_160bin":
                        ref_arr = res_dft[f"{METRIC_TO_KEY[met]}_{T}"]
                    else:
                        if met == "Fvib":
                            ref_arr = sub_real[f"F_{T}"].to_numpy(dtype=np.float64) / J_PER_MEV
                        else:
                            ref_arr = sub_real[f"S_{T}"].to_numpy(dtype=np.float64)
                        assert np.all(np.isfinite(ref_arr)), f"Non-finite MP_Phonopy_meta for {bb} {met}_{T}"

                    key = f"{METRIC_TO_KEY[met]}_{T}"
                    eA = np.abs(res_A[key] - ref_arr)
                    eB = np.abs(res_B[key] - ref_arr)
                    eC = np.abs(res_C[key] - ref_arr)
                    eD = np.abs(res_D[key] - ref_arr)

                    d_scale = 0.5 * ((eB - eA) + (eD - eC))
                    d_shape = 0.5 * ((eC - eA) + (eD - eB))
                    inter = (eD - eC) - (eB - eA)

                    # Exact identity: (eD - eA) == d_scale + d_shape.
                    assert np.max(np.abs((eD - eA) - (d_scale + d_shape))) < 1e-12

                    mA, mB, mC, mD = float(eA.mean()), float(eB.mean()), float(eC.mean()), float(eD.mean())
                    ms_sc, lo_sc, hi_sc, _ = chemsys_cluster_boot(cs_real, eA + d_scale, eA, n_boot=10000, seed=42)
                    ms_sh, lo_sh, hi_sh, _ = chemsys_cluster_boot(cs_real, eA + d_shape, eA, n_boot=10000, seed=43)
                    _, lo_tot, hi_tot, _ = chemsys_cluster_boot(cs_real, eD, eA, n_boot=10000, seed=44)
                    fi_sc = float(np.mean(d_scale < 0.0))
                    fi_sh = float(np.mean(d_shape < 0.0))
                    fi_tot = float(np.mean(eD < eA))

                    if ref_name == "DFT_160bin" and T == 300 and met == "Fvib":
                        tA, tB, tC, tD, t_sc, t_sh = ref_targets_300_fvib[bb]
                        assert abs(mA - tA) < 5e-4, f"{bb} A mismatch: {mA} vs {tA}"
                        assert abs(mB - tB) < 5e-4, f"{bb} B mismatch: {mB} vs {tB}"
                        assert abs(mC - tC) < 5e-4, f"{bb} C mismatch: {mC} vs {tC}"
                        assert abs(mD - tD) < 5e-4, f"{bb} D mismatch: {mD} vs {tD}"
                        assert abs(ms_sc - t_sc) < 5e-4, f"{bb} scale mismatch: {ms_sc} vs {t_sc}"
                        assert abs(ms_sh - t_sh) < 5e-4, f"{bb} shape mismatch: {ms_sh} vs {t_sh}"
                        print(f"  [PARITY OK] {bb} 300K DFT_160bin Fvib: A={mA:.4f}, B={mB:.4f}, C={mC:.4f}, D={mD:.4f}, scale={ms_sc:+.4f}, shape={ms_sh:+.4f} [{lo_sh:+.3f}, {hi_sh:+.3f}]")

                    summary_rows.append({
                        "backbone": bb,
                        "reference": ref_name,
                        "T_K": T,
                        "metric": met,
                        "unit": "meV/atom" if met in ("Fvib", "Fth") else "J/(mol*atom*K)",
                        "n_crystals": len(cs_real),
                        "n_chemsys": len(np.unique(cs_real)),
                        "MAE_A_ScaleWide": mA,
                        "MAE_B_FullMean_SWShape": mB,
                        "MAE_C_SWMean_FullShape": mC,
                        "MAE_D_Full": mD,
                        "total_diff_D_minus_A": mD - mA,
                        "total_95CI_lo": lo_tot,
                        "total_95CI_hi": hi_tot,
                        "total_frac_improved": fi_tot,
                        "scale_contrib_mean": ms_sc,
                        "scale_95CI_lo": lo_sc,
                        "scale_95CI_hi": hi_sc,
                        "scale_frac_improved": fi_sc,
                        "shape_contrib_mean": ms_sh,
                        "shape_95CI_lo": lo_sh,
                        "shape_95CI_hi": hi_sh,
                        "shape_frac_improved": fi_sh,
                        "interaction_mean": float(inter.mean()),
                    })

                    for fk in range(5):
                        fm = folds_real == fk
                        fold_rows.append({
                            "backbone": bb,
                            "reference": ref_name,
                            "T_K": T,
                            "metric": met,
                            "fold": fk,
                            "n_fold": int(fm.sum()),
                            "MAE_A": float(eA[fm].mean()),
                            "MAE_B": float(eB[fm].mean()),
                            "MAE_C": float(eC[fm].mean()),
                            "MAE_D": float(eD[fm].mean()),
                            "scale_contrib": float(d_scale[fm].mean()),
                            "shape_contrib": float(d_shape[fm].mean()),
                            "interaction": float(inter[fm].mean()),
                        })

    pd.DataFrame(summary_rows).to_csv(os.path.join(DEEP_DIR, "table_cross_swap_2x2.csv"), index=False)
    pd.DataFrame(fold_rows).to_csv(os.path.join(DEEP_DIR, "table_cross_swap_per_fold.csv"), index=False)
    print("  Saved table_cross_swap_2x2.csv & table_cross_swap_per_fold.csv")


def run_module_2_twopoint_compression(meta_idx: pd.DataFrame) -> None:
    """Exact two-point moment-matched compression across 10-800 K and post-hoc SDN_Full spectra."""
    print("\n=== Module 2: Exact Two-Point Moment-Matched Compression & Boundary Diagnostic ===")
    # Use CHGNet npz for reference g_dft / chemsys / mp_ids (identical g_dft across all 3 backbones).
    z0 = np.load(os.path.join(DEEP_DIR, "deepening_chemsys_chgnet.npz"), allow_pickle=True)
    mp_ids = np.array([str(x) for x in z0["mp_ids"]])
    sub_m = meta_idx.loc[mp_ids]
    real_mask = (sub_m["phonon_stability_class"] == "real_frequencies").to_numpy()
    sub_real = sub_m.iloc[real_mask]
    cs_real = np.array([str(x) for x in z0["chemsys"][real_mask]])
    p_dft = normalize_prob(z0["g_dft"][real_mask])
    w_base = np.broadcast_to(BIN_CENTERS, p_dft.shape)

    mu_dft, L_dft, wm_dft, wp_dft = two_point_moments(p_dft, BIN_CENTERS)
    # Conservation checks
    mu_chk = 0.5 * (wm_dft + wp_dft)
    L_chk = 0.5 * (np.log(wm_dft) + np.log(wp_dft)) - np.log(mu_chk)
    assert np.max(np.abs(mu_chk - mu_dft)) < 1e-11
    assert np.max(np.abs(L_chk - L_dft)) < 1e-11

    wd1_dft_2pt = np.array([
        wd1_exact_discrete(np.array([0.5, 0.5]), np.array([wm_dft[i], wp_dft[i]]), p_dft[i], BIN_CENTERS)
        for i in range(len(p_dft))
    ], dtype=np.float64)
    assert abs(float(wd1_dft_2pt.mean()) - 54.75) < 0.05, f"DFT 2-pt WD1 mismatch: {wd1_dft_2pt.mean()}"
    print(f"  [PARITY OK] g_dft 2-pt WD1 = {wd1_dft_2pt.mean():.2f} cm^-1 (expected: 54.75)")

    temps_sweep = (10.0, 20.0, 30.0, 50.0, 75.0, 100.0, 150.0, 200.0, 300.0, 500.0, 800.0)
    res_dft_full = thermo_from_weights_and_freqs(p_dft, w_base, temps_sweep)
    res_dft_2pt = thermo_two_point(mu_dft, L_dft, temps_sweep)
    assert np.max(np.abs(res_dft_2pt["zpe_mev"] - res_dft_full["zpe_mev"])) < 1e-11

    # Stiffness groups based on DFT mean frequency mu_dft
    q33, q67 = np.quantile(mu_dft, [1.0 / 3.0, 2.0 / 3.0])
    q90 = np.quantile(mu_dft, 0.90)
    groups = {
        "all_1309": np.ones(len(mu_dft), dtype=bool),
        "stiff_T1_low": mu_dft <= q33,
        "stiff_T2_mid": (mu_dft > q33) & (mu_dft <= q67),
        "stiff_T3_high": mu_dft > q67,
        "top10pct_stiffest": mu_dft >= q90,
    }

    dft_rows = []
    for T in temps_sweep:
        t_lbl = f"{int(T)}" if abs(T - round(T)) < 1e-6 else f"{T:g}"
        if T in (300.0, 500.0, 800.0):
            abs_dF_all = np.abs(res_dft_2pt[f"Fvib_{t_lbl}"] - res_dft_full[f"Fvib_{t_lbl}"])
            targets = {300.0: 0.1803, 500.0: 0.1490, 800.0: 0.1079}
            assert abs(float(abs_dF_all.mean()) - targets[T]) < 5e-4, (
                f"DFT 2-pt dF at {T}K mismatch: {abs_dF_all.mean()} vs {targets[T]}"
            )
            print(f"  [PARITY OK] g_dft 2-pt |dF| at {int(T)} K = {abs_dF_all.mean():.4f} meV/atom")

        for gname, gmask in groups.items():
            for met, unit in (("Fvib", "meV/atom"), ("Fth", "meV/atom"), ("Svib", "J/(mol*atom*K)"), ("Cv", "J/(mol*atom*K)")):
                k = f"{METRIC_TO_KEY[met]}_{t_lbl}"
                diff = res_dft_2pt[k][gmask] - res_dft_full[k][gmask]
                adiff = np.abs(diff)
                dft_rows.append({
                    "group": gname,
                    "n_crystals": int(gmask.sum()),
                    "mu_min_cm1": float(mu_dft[gmask].min()),
                    "mu_max_cm1": float(mu_dft[gmask].max()),
                    "T_K": float(T),
                    "metric": met,
                    "unit": unit,
                    "mean_abs_diff": float(adiff.mean()),
                    "median_abs_diff": float(np.median(adiff)),
                    "p95_abs_diff": float(np.quantile(adiff, 0.95)),
                    "max_abs_diff": float(adiff.max()),
                    "mean_signed_diff": float(diff.mean()),
                    "wd1_mean_cm1": float(wd1_dft_2pt[gmask].mean()),
                })

    pd.DataFrame(dft_rows).to_csv(os.path.join(DEEP_DIR, "table_twopoint_compression_dft_temps.csv"), index=False)

    # Worst-case table at 100 K and 300 K
    dF_100 = np.abs(res_dft_2pt["Fvib_100"] - res_dft_full["Fvib_100"])
    dF_300 = np.abs(res_dft_2pt["Fvib_300"] - res_dft_full["Fvib_300"])
    dS_300 = np.abs(res_dft_2pt["S_300"] - res_dft_full["S_300"])
    worst_rows = []
    for crit_name, arr in (("worst_100K_Fvib", dF_100), ("worst_300K_Fvib", dF_300)):
        top_idx = np.argsort(arr)[::-1][:10]
        for rnk, idx in enumerate(top_idx, start=1):
            r = sub_real.iloc[idx]
            worst_rows.append({
                "criterion": crit_name,
                "rank": rnk,
                "mp_id": str(r.name),
                "formula_pretty": str(r["formula_pretty"]),
                "chemsys": str(r["chemsys"]),
                "mu_dft_cm1": float(mu_dft[idx]),
                "L_dft": float(L_dft[idx]),
                "wd1_2pt_cm1": float(wd1_dft_2pt[idx]),
                "abs_dF_100_meV": float(dF_100[idx]),
                "abs_dF_300_meV": float(dF_300[idx]),
                "abs_dS_300_JmolK": float(dS_300[idx]),
            })
    pd.DataFrame(worst_rows).to_csv(os.path.join(DEEP_DIR, "table_twopoint_worst_cases.csv"), index=False)

    # Part 2c: Post-hoc compression of SDN_Full OOF spectra (100, 300, 500, 800 K)
    sdn_temps = (100.0, 300.0, 500.0, 800.0)
    res_dft_s = thermo_from_weights_and_freqs(p_dft, w_base, sdn_temps)
    ref_sdn_300 = {
        "chgnet": (5.3615, 5.3948, 58.03),
        "mace_mp0": (4.2173, 4.2526, 56.90),
        "mace_mpa0": (3.4627, 3.4928, 56.07),
    }

    sdn_rows = []
    for bb in BACKBONES:
        z = np.load(os.path.join(DEEP_DIR, f"deepening_chemsys_{bb}.npz"), allow_pickle=True)
        p_full = normalize_prob(z["g_SDN_Full"][real_mask])
        mu_f, L_f, wm_f, wp_f = two_point_moments(p_full, BIN_CENTERS)

        res_full = thermo_from_weights_and_freqs(p_full, w_base, sdn_temps)
        res_2pt = thermo_two_point(mu_f, L_f, sdn_temps)

        wd1_full = np.array([wd1_exact_discrete(p_full[i], BIN_CENTERS, p_dft[i], BIN_CENTERS) for i in range(len(p_full))])
        wd1_2pt = np.array([
            wd1_exact_discrete(np.array([0.5, 0.5]), np.array([wm_f[i], wp_f[i]]), p_dft[i], BIN_CENTERS)
            for i in range(len(p_full))
        ])

        for T in (100, 300, 500, 800):
            for met, unit in (("Fvib", "meV/atom"), ("Fth", "meV/atom"), ("Svib", "J/(mol*atom*K)")):
                k = f"{METRIC_TO_KEY[met]}_{T}"
                err_full = np.abs(res_full[k] - res_dft_s[k])
                err_2pt = np.abs(res_2pt[k] - res_dft_s[k])
                dmean, lo, hi, _ = chemsys_cluster_boot(cs_real, err_2pt, err_full, n_boot=10000, seed=42)
                frac_2pt_better = float(np.mean(err_2pt < err_full))
                if T == 300 and met == "Fvib":
                    tf, t2, tw = ref_sdn_300[bb]
                    assert abs(float(err_full.mean()) - tf) < 5e-4
                    assert abs(float(err_2pt.mean()) - t2) < 5e-4
                    assert abs(float(wd1_2pt.mean()) - tw) < 0.05
                    print(f"  [PARITY OK] {bb} SDN_Full 300K Fvib: Full={err_full.mean():.4f} vs 2pt={err_2pt.mean():.4f}, WD1_2pt={wd1_2pt.mean():.2f}")

                sdn_rows.append({
                    "backbone": bb,
                    "T_K": T,
                    "metric": met,
                    "unit": unit,
                    "n_crystals": len(cs_real),
                    "MAE_SDN_Full": float(err_full.mean()),
                    "MAE_SDN_Full_2pt": float(err_2pt.mean()),
                    "diff_2pt_minus_Full": dmean,
                    "diff_95CI_lo": lo,
                    "diff_95CI_hi": hi,
                    "frac_2pt_lower_err": frac_2pt_better,
                    "WD1_Full_cm1": float(wd1_full.mean()),
                    "WD1_2pt_cm1": float(wd1_2pt.mean()),
                })

    pd.DataFrame(sdn_rows).to_csv(os.path.join(DEEP_DIR, "table_twopoint_compression_sdn.csv"), index=False)
    print("  Saved table_twopoint_compression_dft_temps.csv, table_twopoint_worst_cases.csv, table_twopoint_compression_sdn.csv")


def fit_predict_ridge(X_tr: np.ndarray, y_tr: np.ndarray, g_tr: np.ndarray, X_te: np.ndarray) -> np.ndarray:
    """Fold-isolated Ridge with GroupKFold alpha tuning inside training fold only."""
    X_tr = np.where(np.isfinite(X_tr), X_tr, np.nan)
    X_te = np.where(np.isfinite(X_te), X_te, np.nan)
    alphas = np.logspace(-3, 5, 25)
    gkf = GroupKFold(n_splits=min(5, len(np.unique(g_tr))))
    best_alpha = 10.0
    best_mse = float("inf")
    for a in alphas:
        mses = []
        for itr, iva in gkf.split(X_tr, y_tr, g_tr):
            pipe = Pipeline([
                ("imp", SimpleImputer(strategy="median")),
                ("sc", StandardScaler()),
                ("reg", Ridge(alpha=float(a))),
            ])
            pipe.fit(X_tr[itr], y_tr[itr])
            pred = pipe.predict(X_tr[iva])
            mses.append(float(np.mean((pred - y_tr[iva]) ** 2)))
        m_mse = float(np.mean(mses))
        if m_mse < best_mse:
            best_mse = m_mse
            best_alpha = float(a)

    final_pipe = Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("sc", StandardScaler()),
        ("reg", Ridge(alpha=best_alpha)),
    ])
    final_pipe.fit(X_tr, y_tr)
    return final_pipe.predict(X_te)


def fit_predict_lgbm(X_tr: np.ndarray, y_tr: np.ndarray, g_tr: np.ndarray, X_te: np.ndarray, seed: int) -> np.ndarray:
    """Fold-isolated LightGBM with inner chemsys-grouped hyperparam CV & early stopping inside tr_idx."""
    X_tr = np.where(np.isfinite(X_tr), X_tr, np.nan)
    X_te = np.where(np.isfinite(X_te), X_te, np.nan)
    imp = SimpleImputer(strategy="median")
    X_tr_i = imp.fit_transform(X_tr)
    X_te_i = imp.transform(X_te)

    candidates = [
        {"num_leaves": 15, "min_child_samples": 25, "reg_lambda": 5.0},
        {"num_leaves": 31, "min_child_samples": 20, "reg_lambda": 5.0},
        {"num_leaves": 31, "min_child_samples": 15, "reg_lambda": 1.0},
    ]
    gkf = GroupKFold(n_splits=min(3, len(np.unique(g_tr))))
    best_cfg = candidates[0]
    best_mse = float("inf")
    for cfg in candidates:
        mses = []
        for itr, iva in gkf.split(X_tr_i, y_tr, g_tr):
            mdl = LGBMRegressor(
                n_estimators=1000,
                learning_rate=0.03,
                subsample=0.8,
                subsample_freq=1,
                colsample_bytree=0.8,
                reg_alpha=0.5,
                random_state=seed,
                n_jobs=4,
                verbosity=-1,
                **cfg,
            )
            mdl.fit(
                X_tr_i[itr], y_tr[itr],
                eval_set=[(X_tr_i[iva], y_tr[iva])],
                callbacks=[early_stopping(40, verbose=False), log_evaluation(0)],
            )
            mses.append(float(np.mean((mdl.predict(X_tr_i[iva]) - y_tr[iva]) ** 2)))
        m_mse = float(np.mean(mses))
        if m_mse < best_mse:
            best_mse = m_mse
            best_cfg = cfg

    # Final grouped validation split within tr_idx for early stopping.
    gss = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=seed)
    itr_f, iva_f = next(gss.split(X_tr_i, y_tr, g_tr))
    final_mdl = LGBMRegressor(
        n_estimators=1500,
        learning_rate=0.03,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        reg_alpha=0.5,
        random_state=seed,
        n_jobs=4,
        verbosity=-1,
        **best_cfg,
    )
    final_mdl.fit(
        X_tr_i[itr_f], y_tr[itr_f],
        eval_set=[(X_tr_i[iva_f], y_tr[iva_f])],
        callbacks=[early_stopping(50, verbose=False), log_evaluation(0)],
    )
    return final_mdl.predict(X_te_i)


def build_janaf_subgroups(janaf_df: pd.DataFrame, janaf_npz_ids: np.ndarray) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Build mutually exclusive JANAF subgroups aligned to deepening_janaf_{bb}.npz order."""
    j_map = janaf_df.set_index("mp_id")
    sub = j_map.loc[janaf_npz_ids]
    nonmag_rf = (
        (~sub["is_mag_or_hub"].to_numpy(dtype=bool))
        & (sub["phonon_stability_class"].to_numpy() == "real_frequencies")
        & np.isfinite(sub["S_exp_300"].to_numpy(dtype=np.float64))
        & np.isfinite(sub["Gd_exp_300"].to_numpy(dtype=np.float64))
    )
    is_comp = np.array(["-" in str(cs) for cs in sub["chemsys"]])
    in_bartel = sub["in_bartel"].to_numpy(dtype=bool)
    is_bartel_exact = in_bartel & (sub["match_method"].to_numpy() == "bartel_moesm4_exact_mpid")
    assert int(nonmag_rf.sum()) == 87, f"Expected 87 JANAF nonmag_rf, got {nonmag_rf.sum()}"

    masks = {
        "All_Compounds_70": nonmag_rf & is_comp,
        "G1_BartelExact_33": nonmag_rf & is_comp & is_bartel_exact,
        "G2_OtherComp_37": nonmag_rf & is_comp & (~is_bartel_exact),
        "G3_Elemental_17": nonmag_rf & (~is_comp),
        "All_NonMagRF_87": nonmag_rf,
    }
    assert int(masks["G1_BartelExact_33"].sum()) == 33
    assert int(masks["G2_OtherComp_37"].sum()) == 37
    assert int(masks["G3_Elemental_17"].sum()) == 17
    assert int(masks["All_Compounds_70"].sum()) == 70
    return sub, masks


def run_module_3_direct_moment(
    meta_idx: pd.DataFrame,
    janaf_df: pd.DataFrame,
    umlip_by_bb: dict[str, pd.DataFrame],
) -> None:
    """Train & evaluate fold-isolated CPU Direct-Moment predictors on chemsys 5-fold and tr_no_janaf."""
    print("\n=== Module 3: Leak-Free CPU Direct-Moment Baselines (Ridge & LightGBM) ===")
    dm_temps = (100.0, 300.0, 500.0, 800.0)
    janaf_temps = (298.15, 300.0, 500.0, 800.0)

    dm_models = [
        ("DM_Ridge_Tab37", "ridge", "Tab37"),
        ("DM_Ridge_RichSpec", "ridge", "RichSpec"),
        ("DM_LGBM_Tab37", "lgbm", "Tab37"),
        ("DM_LGBM_RichSpec", "lgbm", "RichSpec"),
    ]

    chemsys_rows = []
    boot_rows = []
    constraint_rows = []
    janaf_rows = []

    for bb in BACKBONES:
        print(f"  Running CPU direct-moment models for {bb}...")
        zc = np.load(os.path.join(DEEP_DIR, f"deepening_chemsys_{bb}.npz"), allow_pickle=True)
        zj = np.load(os.path.join(DEEP_DIR, f"deepening_janaf_{bb}.npz"), allow_pickle=True)

        mp_dev = np.array([str(x) for x in zc["mp_ids"]])
        cs_dev = np.array([str(x) for x in zc["chemsys"]])
        folds_dev = parse_fold_ids(zc["folds"])
        sub_m_dev = meta_idx.loc[mp_dev]
        real_mask = (sub_m_dev["phonon_stability_class"] == "real_frequencies").to_numpy()
        cs_real = cs_dev[real_mask]

        p_raw_dev = normalize_prob(zc["g_raw"])
        p_dft_dev = normalize_prob(zc["g_dft"])
        mu_raw_dev, L_raw_dev, _, _ = two_point_moments(p_raw_dev, BIN_CENTERS)
        mu_dft_dev, L_dft_dev, _, _ = two_point_moments(p_dft_dev, BIN_CENTERS)
        y_dlnmu_dev = np.log(np.maximum(mu_dft_dev, 1e-12)) - np.log(np.maximum(mu_raw_dev, 1e-12))
        y_dL_dev = L_dft_dev - L_raw_dev

        X_tab_dev = umlip_by_bb[bb].loc[mp_dev].to_numpy(dtype=np.float64)
        X_spec_dev = extract_spectral_descriptors(zc["g_raw"])
        X_rich_dev = np.hstack([X_tab_dev, X_spec_dev])

        # Reference thermodynamics on real_mask (1,309)
        w_base_real = np.broadcast_to(BIN_CENTERS, p_dft_dev[real_mask].shape)
        res_dft_real = thermo_from_weights_and_freqs(p_dft_dev[real_mask], w_base_real, dm_temps)

        # Evaluate neural baselines on identical real_mask for head-to-head comparison
        neural_res = {}
        for nm_key in ("g_raw", "g_lin", "g_lgbm", "g_SDN_Scale_Wide", "g_SDN_Warp", "g_SDN_Full"):
            p_m = normalize_prob(zc[nm_key][real_mask])
            neural_res[nm_key] = thermo_from_weights_and_freqs(p_m, w_base_real, dm_temps)

        # Save OOF predictions for DM models
        oof_store = {
            "mp_ids": mp_dev,
            "chemsys": cs_dev,
            "folds": folds_dev,
            "real_mask": real_mask,
            "mu_raw": mu_raw_dev,
            "L_raw": L_raw_dev,
            "mu_dft": mu_dft_dev,
            "L_dft": L_dft_dev,
        }

        dm_real_res = {}
        for mname, mtype, fset in dm_models:
            X_dev = X_tab_dev if fset == "Tab37" else X_rich_dev
            oof_dlnmu = np.zeros(len(mp_dev), dtype=np.float64)
            oof_dL = np.zeros(len(mp_dev), dtype=np.float64)

            for fk in range(5):
                te_idx = np.where(folds_dev == fk)[0]
                tr_idx = np.where(folds_dev != fk)[0]
                if mtype == "ridge":
                    oof_dlnmu[te_idx] = fit_predict_ridge(X_dev[tr_idx], y_dlnmu_dev[tr_idx], cs_dev[tr_idx], X_dev[te_idx])
                    oof_dL[te_idx] = fit_predict_ridge(X_dev[tr_idx], y_dL_dev[tr_idx], cs_dev[tr_idx], X_dev[te_idx])
                else:
                    oof_dlnmu[te_idx] = fit_predict_lgbm(X_dev[tr_idx], y_dlnmu_dev[tr_idx], cs_dev[tr_idx], X_dev[te_idx], seed=42 + fk)
                    oof_dL[te_idx] = fit_predict_lgbm(X_dev[tr_idx], y_dL_dev[tr_idx], cs_dev[tr_idx], X_dev[te_idx], seed=142 + fk)

            mu_hat_raw = mu_raw_dev * np.exp(np.clip(oof_dlnmu, -10.0, 10.0))
            L_hat_raw = L_raw_dev + oof_dL
            n_mu_nonpos = int(np.sum((~np.isfinite(mu_hat_raw)) | (mu_hat_raw <= 0.0)))
            n_L_gt0 = int(np.sum(L_hat_raw > 0.0))
            n_mu_extreme_clip = int(np.sum(np.abs(oof_dlnmu) > 10.0))

            mu_hat = np.maximum(np.where(np.isfinite(mu_hat_raw), mu_hat_raw, mu_raw_dev), 1e-6)
            L_hat = np.minimum(L_hat_raw, 0.0)

            constraint_rows.append({
                "backbone": bb,
                "protocol": "chemsys_5fold",
                "model": mname,
                "n_eval": len(mp_dev),
                "mu_nonpos_or_nonfinite": n_mu_nonpos,
                "mu_extreme_clip": n_mu_extreme_clip,
                "L_gt_zero_clamped": n_L_gt0,
                "L_gt_zero_pct": 100.0 * n_L_gt0 / len(mp_dev),
                "L_max_raw": float(L_hat_raw.max()),
                "dlnmu_MAE": float(np.mean(np.abs(oof_dlnmu - y_dlnmu_dev))),
                "L_MAE": float(np.mean(np.abs(L_hat - L_dft_dev))),
            })

            res_dm_real = thermo_two_point(mu_hat[real_mask], L_hat[real_mask], dm_temps)
            dm_real_res[mname] = res_dm_real
            oof_store[f"mu_hat_{mname}"] = mu_hat
            oof_store[f"L_hat_{mname}"] = L_hat
            for T in (100, 300, 500, 800):
                for met in ("Fvib", "Fth", "Svib"):
                    oof_store[f"{met}_{T}_{mname}"] = res_dm_real[f"{METRIC_TO_KEY[met]}_{T}"]

        np.savez_compressed(os.path.join(DEEP_DIR, f"direct_moment_oof_{bb}.npz"), **oof_store)

        # Record chemsys summary and paired bootstraps
        all_methods = [
            ("Raw", neural_res["g_raw"]),
            ("LinearScale", neural_res["g_lin"]),
            ("LightGBM_Scale", neural_res["g_lgbm"]),
            ("SDN_Scale_Wide", neural_res["g_SDN_Scale_Wide"]),
            ("SDN_Warp", neural_res["g_SDN_Warp"]),
            ("SDN_Full", neural_res["g_SDN_Full"]),
        ] + [(mname, dm_real_res[mname]) for mname, _, _ in dm_models]

        for T in (100, 300, 500, 800):
            for met, unit in (("Fvib", "meV/atom"), ("Fth", "meV/atom"), ("Svib", "J/(mol*atom*K)")):
                k = f"{METRIC_TO_KEY[met]}_{T}"
                ref = res_dft_real[k]
                for meth_name, rdict in all_methods:
                    err = np.abs(rdict[k] - ref)
                    chemsys_rows.append({
                        "backbone": bb,
                        "T_K": T,
                        "metric": met,
                        "unit": unit,
                        "model": meth_name,
                        "n_crystals": len(cs_real),
                        "MAE": float(err.mean()),
                        "median_AE": float(np.median(err)),
                    })

                for mname, _, _ in dm_models:
                    err_dm = np.abs(dm_real_res[mname][k] - ref)
                    for comp_name, comp_key in (
                        ("SDN_Scale_Wide", "g_SDN_Scale_Wide"),
                        ("SDN_Warp", "g_SDN_Warp"),
                        ("SDN_Full", "g_SDN_Full"),
                    ):
                        err_cmp = np.abs(neural_res[comp_key][k] - ref)
                        dmean, lo, hi, _ = chemsys_cluster_boot(
                            cs_real, err_dm, err_cmp, n_boot=10000, seed=42
                        )
                        frac_dm_wins = float(np.mean(err_dm < err_cmp))
                        boot_rows.append({
                            "backbone": bb,
                            "T_K": T,
                            "metric": met,
                            "unit": unit,
                            "dm_model": mname,
                            "comparator": comp_name,
                            "MAE_dm": float(err_dm.mean()),
                            "MAE_comparator": float(err_cmp.mean()),
                            "diff_dm_minus_comp": dmean,
                            "diff_95CI_lo": lo,
                            "diff_95CI_hi": hi,
                            "frac_dm_better": frac_dm_wins,
                        })

        # --- JANAF specialized holdout protocol (tr_no_janaf -> janaf_87) ---
        mp_tr_j = np.array([str(x) for x in zj["tr_no_janaf_mp_ids"]])
        assert len(mp_tr_j) == 1711
        dev_idx_map = {mid: i for i, mid in enumerate(mp_dev)}
        tr_j_pos = np.array([dev_idx_map[mid] for mid in mp_tr_j], dtype=int)
        cs_tr_j = cs_dev[tr_j_pos]

        mp_janaf = np.array([str(x) for x in zj["mp_ids"]])
        cs_janaf = np.array([str(x) for x in zj["chemsys"]])
        sub_j, j_masks = build_janaf_subgroups(janaf_df, mp_janaf)

        p_raw_j = normalize_prob(zj["g_raw"])
        p_dft_j = normalize_prob(zj["g_dft"])
        mu_raw_j, L_raw_j, _, _ = two_point_moments(p_raw_j, BIN_CENTERS)
        mu_dft_j, L_dft_j, _, _ = two_point_moments(p_dft_j, BIN_CENTERS)
        y_dlnmu_j = np.log(np.maximum(mu_dft_j, 1e-12)) - np.log(np.maximum(mu_raw_j, 1e-12))
        X_tab_j = umlip_by_bb[bb].loc[mp_janaf].to_numpy(dtype=np.float64)
        X_spec_j = extract_spectral_descriptors(zj["g_raw"])
        X_rich_j = np.hstack([X_tab_j, X_spec_j])

        w_base_j = np.broadcast_to(BIN_CENTERS, p_raw_j.shape)
        janaf_neural = {}
        for nm_key in ("g_raw", "g_lin", "g_lgbm", "g_SDN_Scale_Wide", "g_SDN_Warp", "g_SDN_Full"):
            p_m = normalize_prob(zj[nm_key])
            janaf_neural[nm_key] = thermo_from_weights_and_freqs(p_m, w_base_j, janaf_temps)

        janaf_dm = {}
        for mname, mtype, fset in dm_models:
            X_tr = (X_tab_dev if fset == "Tab37" else X_rich_dev)[tr_j_pos]
            X_te = X_tab_j if fset == "Tab37" else X_rich_j
            if mtype == "ridge":
                pred_dlnmu = fit_predict_ridge(X_tr, y_dlnmu_dev[tr_j_pos], cs_tr_j, X_te)
                pred_dL = fit_predict_ridge(X_tr, y_dL_dev[tr_j_pos], cs_tr_j, X_te)
            else:
                pred_dlnmu = fit_predict_lgbm(X_tr, y_dlnmu_dev[tr_j_pos], cs_tr_j, X_te, seed=77)
                pred_dL = fit_predict_lgbm(X_tr, y_dL_dev[tr_j_pos], cs_tr_j, X_te, seed=177)

            mu_hat_raw = mu_raw_j * np.exp(np.clip(pred_dlnmu, -10.0, 10.0))
            L_hat_raw = L_raw_j + pred_dL
            n_mu_nonpos = int(np.sum((~np.isfinite(mu_hat_raw)) | (mu_hat_raw <= 0.0)))
            n_L_gt0 = int(np.sum(L_hat_raw > 0.0))
            mu_hat = np.maximum(np.where(np.isfinite(mu_hat_raw), mu_hat_raw, mu_raw_j), 1e-6)
            L_hat = np.minimum(L_hat_raw, 0.0)

            m_j87 = j_masks["All_NonMagRF_87"]
            constraint_rows.append({
                "backbone": bb,
                "protocol": "tr_no_janaf_to_janaf87",
                "model": mname,
                "n_eval": int(m_j87.sum()),
                "mu_nonpos_or_nonfinite": n_mu_nonpos,
                "mu_extreme_clip": int(np.sum(np.abs(pred_dlnmu) > 10.0)),
                "L_gt_zero_clamped": n_L_gt0,
                "L_gt_zero_pct": 100.0 * n_L_gt0 / len(mp_janaf),
                "L_max_raw": float(L_hat_raw.max()),
                "dlnmu_MAE": float(np.mean(np.abs(pred_dlnmu[m_j87] - y_dlnmu_j[m_j87]))),
                "L_MAE": float(np.mean(np.abs(L_hat[m_j87] - L_dft_j[m_j87]))),
            })
            janaf_dm[mname] = thermo_two_point(mu_hat, L_hat, janaf_temps)

        j_methods = [
            ("Raw", janaf_neural["g_raw"]),
            ("LinearScale", janaf_neural["g_lin"]),
            ("LightGBM_Scale", janaf_neural["g_lgbm"]),
            ("SDN_Scale_Wide", janaf_neural["g_SDN_Scale_Wide"]),
            ("SDN_Warp", janaf_neural["g_SDN_Warp"]),
            ("SDN_Full", janaf_neural["g_SDN_Full"]),
        ] + [(mname, janaf_dm[mname]) for mname, _, _ in dm_models]

        for grp_name, gmask in j_masks.items():
            for T in (300, 500, 800):
                for met_kind, col_prefix, unit in (
                    ("S_exp", f"S_exp_{T}", "J/(mol*atom*K)"),
                    ("Gd_exp", f"Gd_exp_{T}", "kJ/mol-atom"),
                ):
                    raw_exp = sub_j[col_prefix].to_numpy(dtype=np.float64)
                    if met_kind == "Gd_exp":
                        raw_exp = raw_exp / 1000.0
                    valid = gmask & np.isfinite(raw_exp)
                    cs_v = cs_janaf[valid]
                    ref_v = raw_exp[valid]

                    # Compute SDN_Scale_Wide & SDN_Full errors for paired boot
                    sw_pred = janaf_neural["g_SDN_Scale_Wide"][f"S_{T}"][valid] if met_kind == "S_exp" else compute_gd_kj(janaf_neural["g_SDN_Scale_Wide"], T)[valid]
                    fl_pred = janaf_neural["g_SDN_Full"][f"S_{T}"][valid] if met_kind == "S_exp" else compute_gd_kj(janaf_neural["g_SDN_Full"], T)[valid]
                    err_sw = np.abs(sw_pred - ref_v)
                    err_fl = np.abs(fl_pred - ref_v)

                    for meth_name, rdict in j_methods:
                        pred_v = rdict[f"S_{T}"][valid] if met_kind == "S_exp" else compute_gd_kj(rdict, T)[valid]
                        err_v = np.abs(pred_v - ref_v)
                        _, lo_sw, hi_sw, _ = chemsys_cluster_boot(cs_v, err_v, err_sw, n_boot=30000, seed=42)
                        _, lo_fl, hi_fl, _ = chemsys_cluster_boot(cs_v, err_v, err_fl, n_boot=30000, seed=43)
                        janaf_rows.append({
                            "backbone": bb,
                            "subgroup": grp_name,
                            "T_K": T,
                            "metric": met_kind,
                            "unit": unit,
                            "model": meth_name,
                            "n_eval": int(valid.sum()),
                            "n_chemsys": len(np.unique(cs_v)),
                            "MAE": float(err_v.mean()),
                            "median_AE": float(np.median(err_v)),
                            "diff_vs_ScaleWide": float((err_v - err_sw).mean()),
                            "vs_SW_95CI_lo": lo_sw,
                            "vs_SW_95CI_hi": hi_sw,
                            "diff_vs_Full": float((err_v - err_fl).mean()),
                            "vs_Full_95CI_lo": lo_fl,
                            "vs_Full_95CI_hi": hi_fl,
                        })

    pd.DataFrame(chemsys_rows).to_csv(os.path.join(DEEP_DIR, "table_direct_moment_chemsys.csv"), index=False)
    pd.DataFrame(boot_rows).to_csv(os.path.join(DEEP_DIR, "table_direct_moment_paired_boot.csv"), index=False)
    pd.DataFrame(constraint_rows).to_csv(os.path.join(DEEP_DIR, "table_direct_moment_constraints.csv"), index=False)
    pd.DataFrame(janaf_rows).to_csv(os.path.join(DEEP_DIR, "table_direct_moment_janaf70.csv"), index=False)
    print("  Saved table_direct_moment_{chemsys,paired_boot,constraints,janaf70}.csv + direct_moment_oof_{bb}.npz")


def run_self_test() -> None:
    """Fast self-test verifying POSCAR parser parity, two-point identities, and cross-swap additivity."""
    print("=== Running Self-Test ===")
    meta_df = pd.read_csv(os.path.join(DATA_PROC, "mp_v12_meta.csv")).set_index("mp_id")
    with gzip.open(os.path.join(DATA_PROC, "mp_v12_poscars.json.gz"), "rt", encoding="utf-8") as f:
        poscars = json.load(f)["poscars"]

    # 1. POSCAR parser parity across all 2,061 mp_ids in umlip_chgnet_full.csv
    udf = pd.read_csv(os.path.join(PRIORS_DIR, "umlip_chgnet_full.csv"))
    max_rel_v = 0.0
    max_rel_d = 0.0
    for mid in udf["mp_id"].astype(str):
        row = meta_df.loc[mid]
        feats = extract_struct_features_from_poscar(poscars[mid], int(row["sg_number"]), int(row["has_mag_el"]))
        assert int(round(feats["nsites"])) % int(row["nsites"]) == 0
        rel_v = abs(feats["v_atom"] - float(row["v_atom"])) / max(float(row["v_atom"]), 1e-12)
        rel_d = abs(feats["density"] - float(row["density"])) / max(float(row["density"]), 1e-12)
        max_rel_v = max(max_rel_v, rel_v)
        max_rel_d = max(max_rel_d, rel_d)
        assert rel_v < 1e-4, f"{mid} v_atom rel_err={rel_v}"
        assert rel_d < 5e-3, f"{mid} density rel_err={rel_d}"
    print(f"  [PASS] POSCAR parity across {len(udf)} crystals: max_rel_v={max_rel_v:.2e}, max_rel_d={max_rel_d:.2e}")

    # 2. Exact two-point moment conservation
    rng = np.random.default_rng(123)
    p_rand = normalize_prob(rng.gamma(2.0, 1.0, size=(20, N_BINS)))
    mu, L_val, wm, wp = two_point_moments(p_rand, BIN_CENTERS)
    mu_2 = 0.5 * (wm + wp)
    wg_2 = np.exp(0.5 * (np.log(wm) + np.log(wp)))
    wg_true = np.exp(np.sum(p_rand * np.log(BIN_CENTERS[None, :]), axis=1))
    L_2 = np.log(wg_2) - np.log(mu_2)
    assert np.max(np.abs(mu_2 - mu)) < 1e-11
    assert np.max(np.abs(wg_2 - wg_true)) < 1e-11
    assert np.max(np.abs(L_2 - L_val)) < 1e-11
    r_full = thermo_from_weights_and_freqs(p_rand, np.broadcast_to(BIN_CENTERS, p_rand.shape), (300.0,))
    r_2pt = thermo_two_point(mu, L_val, (300.0,))
    assert np.max(np.abs(r_2pt["zpe_mev"] - r_full["zpe_mev"])) < 1e-11
    print("  [PASS] Two-point moment & ZPE conservation < 1e-11")

    # 3. Cross-swap exact additivity
    eA, eB, eC, eD = rng.uniform(0, 10, 50), rng.uniform(0, 10, 50), rng.uniform(0, 10, 50), rng.uniform(0, 10, 50)
    sc = 0.5 * ((eB - eA) + (eD - eC))
    sh = 0.5 * ((eC - eA) + (eD - eB))
    assert np.max(np.abs((eD - eA) - (sc + sh))) < 1e-12
    print("  [PASS] Cross-swap symmetric additivity < 1e-12")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true", help="Run fast algebraic & POSCAR parity self-tests only.")
    args = parser.parse_args()

    if args.self_test:
        run_self_test()
        return

    meta_df = pd.read_csv(os.path.join(DATA_PROC, "mp_v12_meta.csv"))
    meta_idx = meta_df.set_index("mp_id")
    janaf_df = pd.read_csv(os.path.join(DATA_PROC, "nist_janaf_matched.csv"))

    run_module_1_cross_swap(meta_idx)
    run_module_2_twopoint_compression(meta_idx)
    _, umlip_by_bb = build_feature_cache(meta_df[meta_df["mp_id"].isin(
        set(pd.read_csv(os.path.join(PRIORS_DIR, "umlip_chgnet_full.csv"))["mp_id"].astype(str))
    )])
    run_module_3_direct_moment(meta_idx, janaf_df, umlip_by_bb)
    print("\nALL STAGE A VERIFICATION MODULES COMPLETED SUCCESSFULLY.")


if __name__ == "__main__":
    main()
