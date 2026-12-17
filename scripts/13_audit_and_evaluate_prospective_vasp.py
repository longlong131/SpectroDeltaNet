"""Prospective calculations and harmonic benchmarks.
1. Strict post-run convergence & structural-integrity audit of all prospective VASP runs.
2. Reconstruct harmonic Phonopy force constants, PhDOS (160 bins [0, 2000] cm^-1),
   Bose-Einstein thermodynamics (F300, S300, F800, S800), and stability class (with & without NAC).
3. Calibration parity on mp-1265 (MgO) and mp-149 (Si) vs official MP v1.2.
4. Blind evaluation (strictly separating 1-seed vs 3-seed ensemble, and primary
   pre-registered initial-geometry blind vs secondary VASP-relaxed-geometry parity).
"""

import argparse
import importlib.util
import json
import os
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import phonopy
from phonopy.interface.vasp import get_born_vasprunxml
from scipy.stats import spearmanr


def load_mod(path: str, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def classify_stability_from_freqs(freqs_thz: np.ndarray, qpoints: np.ndarray) -> str:
    min_f = float(np.min(freqs_thz))
    if min_f >= -0.05:
        return "real_frequencies"
    # Simple distinction consistent with MP phonon_stability_class
    qnorm = np.linalg.norm(qpoints, axis=1)
    gamma_idx = int(np.argmin(qnorm))
    if np.min(freqs_thz[gamma_idx]) < -0.1:
        return "imag_gamma"
    return "imag_away_from_gamma"


def compute_phonopy_from_extracted(disp_yaml: str, sub_res: dict, diel_info: dict = None, use_nac: bool = True):
    ph = phonopy.load(phonopy_yaml=disp_yaml, produce_fc=False)
    f0_info = sub_res["unperturbed"]
    f0 = np.array(f0_info["forces"], dtype=np.float64)

    n_disps = len(ph.displacements)
    forces_list = []
    for i in range(1, n_disps + 1):
        dk = f"disp_{i:03d}"
        fk = np.array(sub_res[dk]["forces"], dtype=np.float64) - f0
        forces_list.append(fk)

    ph.forces = forces_list
    ph.produce_force_constants()
    ph.symmetrize_force_constants()

    nac_applied = False
    if use_nac and diel_info and diel_info.get("converged") and diel_info.get("born") and diel_info.get("eps_inf"):
        try:
            ph.nac_params = {
                "born": np.array(diel_info["born"], dtype=np.float64),
                "dielectric": np.array(diel_info["eps_inf"], dtype=np.float64),
                "factor": 14.399652,
            }
            nac_applied = True
        except Exception:
            nac_applied = False

    lengths = np.linalg.norm(ph.primitive.cell, axis=1)
    mesh = [int(max(11, min(27, round(45.0 / max(L, 1.5))))) for L in lengths]
    ph.run_mesh(mesh)
    md = ph.get_mesh_dict()
    freqs = md["frequencies"]
    qpts = md["qpoints"]
    min_f = float(np.min(freqs))
    max_f = float(np.max(freqs))

    ph.run_total_dos(freq_min=-10.0, freq_max=70.0, freq_pitch=0.05)
    td = ph.get_total_dos_dict()

    ph.run_thermal_properties(t_min=0.0, t_max=1000.0, t_step=10.0)
    tp = ph.get_thermal_properties_dict()

    return {
        "td_freq_thz": td["frequency_points"],
        "td_dos": td["total_dos"],
        "min_freq_thz": min_f,
        "max_freq_thz": max_f,
        "stab_class": classify_stability_from_freqs(freqs, qpts),
        "tp": tp,
        "nsites_prim": len(ph.primitive),
        "nac_applied": nac_applied,
    }


def extract_tp_values(tp: dict, nsites: int):
    t_map = {float(round(t, 2)): i for i, t in enumerate(tp["temperatures"])}
    out = {}
    for T in (300.0, 500.0, 800.0):
        idx = t_map[T]
        tk = f"{T:g}"
        out[f"F_{tk}_mev"] = float(tp["free_energy"][idx]) * 1000.0 / nsites / 96.48533212
        out[f"S_{tk}"] = float(tp["entropy"][idx]) / nsites
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--locked-json", required=True)
    ap.add_argument("--relax-audit-json", required=True)
    ap.add_argument("--extracted-vasp-json", required=True)
    ap.add_argument("--disp-dir", required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    scripts_dir = os.path.dirname(os.path.abspath(__file__))
    m03 = load_mod(os.path.join(scripts_dir, "03_run_umlip_phonons.py"), "m03")
    m04 = load_mod(os.path.join(scripts_dir, "04_stage1_fast_probe.py"), "m04")

    with open(args.locked_json, "r", encoding="utf-8") as f:
        locked = json.load(f)
    with open(args.relax_audit_json, "r", encoding="utf-8") as f:
        relax_audit = {r["mp_id"]: r for r in json.load(f)}
    with open(args.extracted_vasp_json, "r", encoding="utf-8") as f:
        extracted = json.load(f)

    # Load official MP v1.2 for calibration check
    df_mp = pd.read_csv(os.path.join(args.data_dir, "mp_v12_meta.csv")).set_index("mp_id")
    mp_npz = np.load(os.path.join(args.data_dir, "mp_v12_2102.npz"), allow_pickle=True)
    mp_dos_map = {str(m): mp_npz["phdos"][i] for i, m in enumerate(mp_npz["mp_ids"])}

    audit_rows = []
    vasp_truth = {}
    vasp_phdos = {}
    calib_rows = []

    for c in locked:
        mid = c["mp_id"]
        tag = f"{mid}_{c['formula']}"
        ra = relax_audit.get(mid, {})
        ex = extracted.get(tag, {})

        r_conv = bool(ra.get("converged", False))
        sub_res = ex.get("sub_dirs", {})
        all_disp_conv = bool(sub_res) and all(v.get("converged", False) for v in sub_res.values())
        failed_subs = [k for k, v in sub_res.items() if not v.get("converged", False)]
        max_scf = max([v.get("scf_steps") or 0 for v in sub_res.values()], default=0)
        max_drift = max([v.get("force_sum_drift") or 0.0 for v in sub_res.values()], default=0.0)

        passed = bool(r_conv and all_disp_conv)
        row = {
            "mp_id": mid,
            "role": c["role"],
            "family": c["family"],
            "formula": c["formula"],
            "chemsys": c["chemsys"],
            "relax_converged": r_conv,
            "relax_fmax_ev_a": ra.get("max_force_ev_a"),
            "relax_vol_drift": ra.get("vol_drift_frac"),
            "band_gap_ev": ra.get("band_gap_ev"),
            "n_statics_expected": len(sub_res),
            "all_disp_converged": all_disp_conv,
            "failed_disps": ",".join(failed_subs),
            "max_scf_steps": max_scf,
            "max_force_drift": round(max_drift, 5),
            "diel_converged": bool(ex.get("dielectric", {}).get("converged", False)),
            "audit_passed": passed,
            "nac_applied": False,
            "vasp_stab_class": "",
            "vasp_min_freq_thz": np.nan,
            "vasp_w1_cm1": np.nan,
            "vasp_F300_mev": np.nan,
            "vasp_S300": np.nan,
            "vasp_F800_mev": np.nan,
            "vasp_S800": np.nan,
            "vasp_F300_be_mev": np.nan,
            "vasp_S300_be": np.nan,
            "vasp_S800_be": np.nan,
        }

        if passed:
            disp_yaml = os.path.join(args.disp_dir, tag, "phonopy_disp.yaml")
            res_nac = compute_phonopy_from_extracted(disp_yaml, sub_res, ex.get("dielectric"), use_nac=True)
            g_vasp, imag_f, w1, w2, w99 = m03.resample_phdos(res_nac["td_freq_thz"] * m03.THZ_TO_CM1, res_nac["td_dos"])
            th_be = m04.bose_einstein_np(g_vasp[None, :])
            tp_exact = extract_tp_values(res_nac["tp"], res_nac["nsites_prim"])

            row.update({
                "nac_applied": res_nac["nac_applied"],
                "vasp_stab_class": res_nac["stab_class"],
                "vasp_min_freq_thz": round(res_nac["min_freq_thz"], 4),
                "vasp_w1_cm1": round(w1, 3),
                "vasp_F300_mev": round(tp_exact["F_300_mev"], 3),
                "vasp_S300": round(tp_exact["S_300"], 4),
                "vasp_F800_mev": round(tp_exact["F_800_mev"], 3),
                "vasp_S800": round(tp_exact["S_800"], 4),
                "vasp_F300_be_mev": round(float(th_be["F_300"][0] / m04.J_PER_MEV), 3),
                "vasp_S300_be": round(float(th_be["S_300"][0]), 4),
                "vasp_S800_be": round(float(th_be["S_800"][0]), 4),
            })
            vasp_truth[mid] = row
            vasp_phdos[mid] = g_vasp

            if c["role"] == "calibration" and mid in mp_dos_map:
                g_ref = mp_dos_map[mid]
                dw = m04.DW_CM1
                wd1_nac = float(np.sum(np.abs(np.cumsum(g_vasp * dw) - np.cumsum(g_ref * dw))) * dw)
                r_ref = df_mp.loc[mid]
                calib_rows.append({
                    "mp_id": mid, "formula": c["formula"], "variant": "VASP6.4.3_with_NAC" if res_nac["nac_applied"] else "VASP6.4.3_no_NAC",
                    "phdos_wd1_vs_MPv12_cm1": wd1_nac,
                    "w1_ours": w1, "w1_MPv12": float(r_ref["w1_cm1"]),
                    "F300_ours_mev": tp_exact["F_300_mev"], "F300_MPv12_mev": float(r_ref["F_300"] / m04.J_PER_MEV),
                    "S300_ours": tp_exact["S_300"], "S300_MPv12": float(r_ref["S_300"]),
                })
                if res_nac["nac_applied"]:
                    res_nonac = compute_phonopy_from_extracted(disp_yaml, sub_res, None, use_nac=False)
                    g_nonac, _, w1_nn, _, _ = m03.resample_phdos(res_nonac["td_freq_thz"] * m03.THZ_TO_CM1, res_nonac["td_dos"])
                    tp_nn = extract_tp_values(res_nonac["tp"], res_nonac["nsites_prim"])
                    wd1_nn = float(np.sum(np.abs(np.cumsum(g_nonac * dw) - np.cumsum(g_ref * dw))) * dw)
                    calib_rows.append({
                        "mp_id": mid, "formula": c["formula"], "variant": "VASP6.4.3_no_NAC_ablation",
                        "phdos_wd1_vs_MPv12_cm1": wd1_nn,
                        "w1_ours": w1_nn, "w1_MPv12": float(r_ref["w1_cm1"]),
                        "F300_ours_mev": tp_nn["F_300_mev"], "F300_MPv12_mev": float(r_ref["F_300"] / m04.J_PER_MEV),
                        "S300_ours": tp_nn["S_300"], "S300_MPv12": float(r_ref["S_300"]),
                    })

        audit_rows.append(row)

    df_audit = pd.DataFrame(audit_rows)
    df_audit.to_csv(os.path.join(args.out_dir, "prospective_vasp_audit.csv"), index=False)
    df_calib = pd.DataFrame(calib_rows)
    df_calib.to_csv(os.path.join(args.out_dir, "calibration_parity.csv"), index=False)
    np.savez_compressed(os.path.join(args.out_dir, "prospective_vasp_truth_phdos.npz"), **{k: v for k, v in vasp_phdos.items()})

    # Evaluate both primary pre-registered (initial geom) and secondary relaxed-geometry predictions
    summary_rows = []
    per_crys_rows = []
    dw = m04.DW_CM1

    for eval_mode, csv_list, npz_list in [
        ("Primary_PreRegistered_InitialGeom_Blind",
         ["preregistered_blind_predictions.csv", "preregistered_wave2_predictions.csv"],
         ["preregistered_blind_phdos.npz", "preregistered_wave2_phdos.npz"]),
        ("Secondary_VASP_RelaxedGeom_Parity",
         ["relaxed_geom_predictions.csv", "wave2_relaxed_geom_predictions.csv"],
         ["relaxed_geom_phdos.npz", "wave2_relaxed_geom_phdos.npz"]),
    ]:
        dfs = [pd.read_csv(os.path.join(args.out_dir, cn)) for cn in csv_list if os.path.exists(os.path.join(args.out_dir, cn))]
        if not dfs:
            continue
        df_pred = pd.concat(dfs, ignore_index=True).drop_duplicates(subset=["mp_id", "backbone", "model"], keep="last")

        dos_lookup = {}
        for nn in npz_list:
            np_p = os.path.join(args.out_dir, nn)
            if not os.path.exists(np_p):
                continue
            z = np.load(np_p, allow_pickle=True)
            z_ids = [str(m) for m in z["mp_ids"]]
            for key in z.files:
                if key == "mp_ids":
                    continue
                arr = z[key]
                dos_lookup.setdefault(key, {})
                for idx_m, mid_k in enumerate(z_ids):
                    dos_lookup[key][mid_k] = arr[idx_m]

        # Strictly blind passed crystals
        blind_passed = [r["mp_id"] for r in audit_rows if r["audit_passed"] and r["role"] == "blind"]

        for bb in ["chgnet", "mace_mp0", "mace_mpa0"]:
            sub_bb = df_pred[(df_pred["backbone"] == bb) & (df_pred["mp_id"].isin(blind_passed))]
            for mname, grp in sub_bb.groupby("model"):
                mids_here = [m for m in blind_passed if m in set(grp["mp_id"])]
                if not mids_here:
                    continue
                grp = grp.set_index("mp_id").loc[mids_here].reset_index()
                npz_key_map = {
                    "B1_Raw_uMLIP": f"{bb}__raw",
                    "B2_LinearScale": f"{bb}__B2_LinearScale",
                    "Ours_SpectroDeltaNetV1": f"{bb}__SpectroDeltaNetV1_seed42",
                    "Ours_SpectroDeltaNetV1_3SeedEns": f"{bb}__SpectroDeltaNetV1_3SeedEns",
                }
                wd1_vals = []
                for mid in mids_here:
                    g_t = vasp_phdos[mid]
                    k_map = npz_key_map.get(mname, "")
                    if k_map in dos_lookup and mid in dos_lookup[k_map]:
                        g_p = dos_lookup[k_map][mid]
                        wd1 = float(np.sum(np.abs(np.cumsum(g_p * dw) - np.cumsum(g_t * dw))) * dw)
                    else:
                        wd1 = np.nan
                    wd1_vals.append(wd1)
                    vt = vasp_truth[mid]
                    pr = grp[grp["mp_id"] == mid].iloc[0]
                    per_crys_rows.append({
                        "eval_mode": eval_mode, "backbone": bb, "model": mname,
                        "mp_id": mid, "formula": vt["formula"], "family": vt["family"],
                        "vasp_stab_class": vt["vasp_stab_class"],
                        "wd1_cm1": wd1,
                        "w1_true": vt["vasp_w1_cm1"], "w1_pred": float(pr["w1_pred"]),
                        "F300_true_be_mev": vt["vasp_F300_be_mev"], "F300_true_tp_mev": vt["vasp_F300_mev"],
                        "F300_pred_mev": float(pr["F300_pred_mev"]),
                        "S300_true_be": vt["vasp_S300_be"], "S300_true_tp": vt["vasp_S300"],
                        "S300_pred": float(pr["S300_pred"]),
                        "S800_true_be": vt["vasp_S800_be"], "S800_true_tp": vt["vasp_S800"],
                        "S800_pred": float(pr["S800_pred"]),
                        "prob_real_freq": float(pr["prob_real_freq"]),
                    })

                w1_t = np.array([vasp_truth[m]["vasp_w1_cm1"] for m in mids_here])
                f3_be_t = np.array([vasp_truth[m]["vasp_F300_be_mev"] for m in mids_here])
                s3_be_t = np.array([vasp_truth[m]["vasp_S300_be"] for m in mids_here])
                s8_be_t = np.array([vasp_truth[m]["vasp_S800_be"] for m in mids_here])
                f3_tp_t = np.array([vasp_truth[m]["vasp_F300_mev"] for m in mids_here])
                s3_tp_t = np.array([vasp_truth[m]["vasp_S300"] for m in mids_here])

                w1_p = grp["w1_pred"].to_numpy()
                f3_p = grp["F300_pred_mev"].to_numpy()
                s3_p = grp["S300_pred"].to_numpy()
                s8_p = grp["S800_pred"].to_numpy()
                prob_rf = grp["prob_real_freq"].to_numpy()

                rf_mask = np.array([vasp_truth[m]["vasp_stab_class"] == "real_frequencies" for m in mids_here], dtype=bool)
                no_rec_mask = np.array([m != "mp-1009663" for m in mids_here], dtype=bool)
                wd1_arr = np.array(wd1_vals, dtype=float)
                stab_bin_acc = float(np.mean((prob_rf >= 0.5) == rf_mask))
                summary_rows.append({
                    "eval_mode": eval_mode,
                    "backbone": bb,
                    "model": mname,
                    "seed_protocol": str(grp["seed_protocol"].iloc[0]),
                    "N_blind_passed": len(mids_here),
                    "N_blind_realfreq": int(rf_mask.sum()),
                    "phdos_wd1_cm1": float(np.nanmean(wd1_arr)),
                    "phdos_wd1_med_cm1": float(np.nanmedian(wd1_arr)),
                    "phdos_wd1_noReC_cm1": float(np.nanmean(wd1_arr[no_rec_mask])) if no_rec_mask.any() else np.nan,
                    "w1_mae_cm1": float(np.mean(np.abs(w1_p - w1_t))),
                    "F300_all_be_mae_mev": float(np.mean(np.abs(f3_p - f3_be_t))),
                    "S300_all_be_mae": float(np.mean(np.abs(s3_p - s3_be_t))),
                    "S300_all_be_bias": float(np.mean(s3_p - s3_be_t)),
                    "S300_all_be_spearman": float(spearmanr(s3_p, s3_be_t).statistic),
                    "S800_all_be_mae": float(np.mean(np.abs(s8_p - s8_be_t))),
                    "F300_rf_mae_mev": float(np.mean(np.abs(f3_p[rf_mask] - f3_tp_t[rf_mask]))) if rf_mask.sum() > 0 else np.nan,
                    "S300_rf_mae": float(np.mean(np.abs(s3_p[rf_mask] - s3_tp_t[rf_mask]))) if rf_mask.sum() > 0 else np.nan,
                    "S300_rf_bias": float(np.mean(s3_p[rf_mask] - s3_tp_t[rf_mask])) if rf_mask.sum() > 0 else np.nan,
                    "stab_bin_acc": stab_bin_acc,
                })

    df_sum = pd.DataFrame(summary_rows)
    df_sum.to_csv(os.path.join(args.out_dir, "prospective_blind_summary.csv"), index=False)
    pd.DataFrame(per_crys_rows).to_csv(os.path.join(args.out_dir, "prospective_per_crystal.csv"), index=False)

    print("\n=== PROSPECTIVE AUDIT ===")
    print(df_audit[["mp_id", "role", "formula", "relax_converged", "all_disp_converged", "audit_passed", "nac_applied", "vasp_stab_class", "vasp_w1_cm1", "vasp_S300"]].to_string(index=False))
    print("\n=== CALIBRATION PARITY vs MP v1.2 ===")
    print(df_calib.to_string(index=False))
    print("\n=== PROSPECTIVE BLIND SUMMARY ===")
    print(df_sum.to_string(index=False))


if __name__ == "__main__":
    main()
