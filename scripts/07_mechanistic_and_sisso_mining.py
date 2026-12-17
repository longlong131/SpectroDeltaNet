"""Step 2.3: Mechanistic Softening Diagnosis & Leak-Free SISSO Symbolic Descriptor Mining.
Fits compact 1D/2D/3D analytical descriptors inside each chemsys training fold for
Delta_ln_w1 = ln(w1_DFT / w1_uMLIP) across CHGNet-0.3.0, MACE-MP-0, and MACE-MPA-0."""

import argparse
import gzip
import importlib.util
import json
import os
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge


def load_mod04(scripts_dir: str):
    spec = importlib.util.spec_from_file_location("m04", os.path.join(scripts_dir, "04_stage1_fast_probe.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def build_primary_physical_features(df_all: pd.DataFrame, df_tab: pd.DataFrame) -> tuple[dict, np.ndarray]:
    """Dimensionally clean primary observables strictly prior to DFT phonons."""
    p_gpa = np.clip(df_tab["u_pressure_gpa"].to_numpy(dtype=np.float64), -30.0, 30.0)
    v_at = np.maximum(df_tab["v_atom"].to_numpy(dtype=np.float64), 3.0)
    m_avg = np.maximum(df_tab["m_avg"].to_numpy(dtype=np.float64), 1.0)
    w1_u = np.maximum(df_tab["u_w1_cm1"].to_numpy(dtype=np.float64), 20.0)
    f_ion = np.clip(df_tab["ionicity_mean"].to_numpy(dtype=np.float64), 0.0, 1.0)
    d_en = np.maximum(df_tab["en_mean_bond"].to_numpy(dtype=np.float64), 0.0)
    d_min = np.maximum(df_tab["min_bond_dist"].to_numpy(dtype=np.float64), 0.8)
    s_aniso = np.clip(df_tab["u_stress_aniso_gpa"].to_numpy(dtype=np.float64), 0.0, 30.0)
    m_rat = np.maximum(df_tab["m_ratio"].to_numpy(dtype=np.float64), 1.0)
    has_mag = df_tab["has_mag_el"].to_numpy(dtype=np.float64)

    # Energy-density-normalized pressure Pv = P * V_atom (in eV/atom) & Gruneisen stiffness m * w1^2
    pv_ev = p_gpa * v_at / 160.21766208
    stiff = (m_avg * (w1_u / 100.0) ** 2)

    prim = {
        "P_u": p_gpa / 10.0,                    # Virial pressure [10 GPa]
        "PV": pv_ev,                            # Stress energy [eV/atom]
        "sigma_dev": s_aniso / 10.0,            # Deviatoric stress [10 GPa]
        "f_ion": f_ion,                         # Pauling bond ionicity
        "dEN": d_en,                            # Mean bond electronegativity diff
        "w1_u": w1_u / 500.0,                   # Normalized uMLIP mean frequency
        "V_at": v_at / 20.0,                    # Atomic volume [20 A^3/at]
        "m_avg": m_avg / 50.0,                  # Mean atomic mass [50 amu]
        "d_min": d_min / 2.5,                   # Shortest bond [2.5 A]
        "K_stiff": np.log1p(stiff),             # Log harmonic bond stiffness
        "m_rat": np.log(m_rat),                 # Log mass contrast
        "I_mag": has_mag,                       # Magnetic element indicator
    }
    return prim, w1_u


def expand_symbolic_space(prim: dict):
    """Build Phi_1 symbolic expression dictionary + numpy matrix."""
    names = list(prim.keys())
    exprs = {}

    def _safe_add(name, arr):
        if np.all(np.isfinite(arr)) and np.std(arr) > 1e-6:
            exprs[name] = arr

    for n in names:
        v = prim[n]
        _safe_add(n, v)
        if n != "I_mag":
            _safe_add(f"({n})^2", v ** 2)
            _safe_add(f"abs({n})", np.abs(v))
            if np.all(v > 0):
                _safe_add(f"sqrt({n})", np.sqrt(v))
                _safe_add(f"log({n})", np.log(np.maximum(v, 1e-3)))

    # Pairwise symbolic combinations
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            va, vb = prim[a], prim[b]
            _safe_add(f"({a}*{b})", va * vb)
            _safe_add(f"({a}-{b})", va - vb)
            _safe_add(f"({a}+{b})", va + vb)
            if b != "I_mag" and np.all(np.abs(vb) > 0.05):
                _safe_add(f"({a}/{b})", np.clip(va / vb, -50.0, 50.0))
            if a != "I_mag" and np.all(np.abs(va) > 0.05):
                _safe_add(f"({b}/{a})", np.clip(vb / va, -50.0, 50.0))

    mat = np.column_stack(list(exprs.values()))
    feat_names = list(exprs.keys())
    return feat_names, mat


def fit_sisso_l0(X_tr: np.ndarray, y_tr: np.ndarray, feat_names: list[str], sis_k: int = 24, max_dim: int = 3):
    """Sure-Independence Screening + exact L0 subset search on training fold only."""
    # Standardize columns ONLY using train stats for fair SIS correlation screening
    mu = np.mean(X_tr, axis=0)
    sd = np.maximum(np.std(X_tr, axis=0), 1e-8)
    Z_tr = (X_tr - mu) / sd
    yc = y_tr - np.mean(y_tr)
    corrs = np.abs(np.dot(Z_tr.T, yc)) / (np.sqrt(len(yc)) * np.maximum(np.std(yc), 1e-8) * np.sqrt(len(yc)))
    top_idx = np.argsort(corrs)[::-1][:sis_k]

    best_by_dim = {}
    for d in range(1, max_dim + 1):
        best_rmse = float("inf")
        best_combo = None
        best_reg = None
        for combo in combinations(top_idx, d):
            Xc = X_tr[:, combo]
            reg = Ridge(alpha=1e-4).fit(Xc, y_tr)
            pred = reg.predict(Xc)
            rmse = float(np.sqrt(np.mean((pred - y_tr) ** 2)))
            if rmse < best_rmse:
                best_rmse = rmse
                best_combo = combo
                best_reg = reg
        terms = [f"{best_reg.coef_[j]:+.5f} * {feat_names[c]}" for j, c in enumerate(best_combo)]
        eq_str = f"{best_reg.intercept_:+.5f} " + " ".join(terms)
        best_by_dim[d] = {"combo": best_combo, "reg": best_reg, "equation": eq_str, "train_rmse": best_rmse}
    return best_by_dim


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--priors-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    m04 = load_mod04(os.path.dirname(os.path.abspath(__file__)))
    df_mp = pd.read_csv(os.path.join(args.data_dir, "mp_v12_meta.csv"))
    mp_npz = np.load(os.path.join(args.data_dir, "mp_v12_2102.npz"), allow_pickle=True)
    mp_dos_map = {str(m): mp_npz["phdos"][i] for i, m in enumerate(mp_npz["mp_ids"])}
    with gzip.open(os.path.join(args.data_dir, "mp_v12_poscars.json.gz"), "rt", encoding="utf-8") as f:
        poscars = json.load(f)["poscars"]
    with open(os.path.join(args.data_dir, "splits_frozen_v1.json"), "r", encoding="utf-8") as f:
        splits = json.load(f)
    with open(os.path.join(args.priors_dir, "common_mp_ids.json"), "r", encoding="utf-8") as f:
        common_ids = set(json.load(f))

    results_rows = []
    formulas_dump = {}

    for backbone in ["chgnet", "mace_mp0", "mace_mpa0"]:
        df_u = pd.read_csv(os.path.join(args.priors_dir, f"umlip_{backbone}_full.csv"))
        uz = np.load(os.path.join(args.priors_dir, f"umlip_{backbone}_full_phdos.npz"), allow_pickle=True)
        u_dos_map = {str(m): uz["phdos"][i] for i, m in enumerate(uz["mp_ids"])}

        df_all = df_mp[df_mp["mp_id"].isin(common_ids)].merge(df_u, on="mp_id", suffixes=("", "_dup")).sort_values("mp_id").reset_index(drop=True)
        all_mp_ids = df_all["mp_id"].tolist()
        id_to_idx = {m: i for i, m in enumerate(all_mp_ids)}
        y_phdos = np.stack([mp_dos_map[m] for m in all_mp_ids], axis=0)
        u_phdos = np.stack([u_dos_map[m] for m in all_mp_ids], axis=0)

        th_y = m04.bose_einstein_np(y_phdos)
        th_u = m04.bose_einstein_np(u_phdos)
        # Target: log frequency softening ratio ln(w1_DFT / w1_uMLIP)
        y_log_ratio = np.log(np.clip(th_y["w1"] / np.maximum(th_u["w1"], 15.0), 0.5, 2.0))

        _, df_tab = m04.build_crystal_graphs_and_tab_features(df_all, poscars)
        prim, w1_u = build_primary_physical_features(df_all, df_tab)
        feat_names, X_sym = expand_symbolic_space(prim)

        # Evaluate 5-fold chemsys OOD
        formulas_dump[backbone] = {"n_symbolic_features": len(feat_names), "folds": {}}
        for dim in [1, 2, 3]:
            for fi in range(5):
                fname = f"fold_{fi}"
                tr_idx = np.array([id_to_idx[m] for m in splits["protocol_chemsys_5fold"][fname]["train"] if m in id_to_idx], dtype=int)
                te_idx = np.array([id_to_idx[m] for m in splits["protocol_chemsys_5fold"][fname]["test"] if m in id_to_idx], dtype=int)

                # Exclude pathological acoustic collapses (w1_u < 20 cm^-1) only during regression fit if needed, never drop from test!
                fit_mask = (th_u["w1"][tr_idx] >= 25.0) & (th_y["w1"][tr_idx] >= 25.0)
                fit_idx = tr_idx[fit_mask]
                fitted = fit_sisso_l0(X_sym[fit_idx], y_log_ratio[fit_idx], feat_names, sis_k=24, max_dim=dim)
                info = fitted[dim]
                pred_lr_te = np.clip(info["reg"].predict(X_sym[te_idx][:, info["combo"]]), -0.4, 0.5)
                alpha_te = np.exp(pred_lr_te)

                g_sisso = np.zeros((len(te_idx), m04.N_BINS), dtype=np.float32)
                for k, idx in enumerate(te_idx):
                    g_sisso[k] = m04.scale_phdos_np(u_phdos[idx : idx + 1], float(alpha_te[k]))[0]

                df_te = df_all.iloc[te_idx].reset_index(drop=True)
                m, _, _ = m04.phdos_metrics(g_sisso, y_phdos[te_idx], df_te)
                results_rows.append({
                    "backbone": backbone, "protocol": "protocol_chemsys_5fold", "fold": fname,
                    "sisso_dim": dim, "N": m["N"], "N_real_freq": m["N_real_freq"],
                    "phdos_wd1_cm1": m["phdos_wd1_cm1"], "w1_mae_cm1": m["w1_mae_cm1"],
                    "w1_bias_cm1": m["w1_bias_cm1"], "F300_rf_mae_mev": m["F300_rf_mae_mev"],
                    "S300_rf_mae": m["S300_rf_mae"], "equation": info["equation"],
                })
                if dim == 2 and fi == 0:
                    formulas_dump[backbone]["folds"][fname] = info["equation"]

        # Full-dev consensus 2D/3D equation (for interpretable physics reporting, never for OOD scoring)
        dev_idx = np.array([i for i in range(len(df_all)) if not df_all.iloc[i]["is_high_id_ood"] and th_u["w1"][i] >= 25.0], dtype=int)
        dev_fit = fit_sisso_l0(X_sym[dev_idx], y_log_ratio[dev_idx], feat_names, sis_k=24, max_dim=3)
        for d_k in [1, 2, 3]:
            formulas_dump[backbone][f"dev_consensus_{d_k}D"] = dev_fit[d_k]["equation"]

        # Single-variable physical correlations on softening residual Delta_w1 = w1_u - w1_DFT
        dw1 = th_u["w1"] - th_y["w1"]
        corrs = {}
        for pn, pv in prim.items():
            corrs[pn] = float(spearmanr(pv, dw1).statistic)
        formulas_dump[backbone]["spearman_with_softening_dw1"] = corrs

    df_res = pd.DataFrame(results_rows)
    df_res.to_csv(os.path.join(args.out_dir, "sisso_softening_5fold.csv"), index=False)
    with open(os.path.join(args.out_dir, "sisso_softening_formulas.json"), "w", encoding="utf-8") as f:
        json.dump(formulas_dump, f, indent=2)

    print("=== SISSO 5-Fold Chemsys OOD Summary ===")
    grp = df_res.groupby(["backbone", "sisso_dim"])[["phdos_wd1_cm1", "w1_mae_cm1", "w1_bias_cm1", "F300_rf_mae_mev", "S300_rf_mae"]].mean()
    print(grp.round(3).to_string())
    for bb in ["chgnet", "mace_mp0", "mace_mpa0"]:
        print(f"\n[{bb}] 2D Dev Consensus Equation:\n  Delta ln(w1) = {formulas_dump[bb]['dev_consensus_2D']}")


if __name__ == "__main__":
    main()
