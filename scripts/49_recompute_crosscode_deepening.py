"""Unified cross-code external re-evaluation using Stage-2 deepening OOF spectra.

Re-evaluates Raw, LinearScale, LightGBM, SDN_Scale, SDN_Scale_Wide, SDN_Warp, and SDN_Full
from results/stage2_deepening/deepening_chemsys_{bb}.npz against:
  - Petretto et al. (2018) ABINIT DFPT PBEsol (N = 240)
  - Han & Cheng (2025, MLST 6:030504 / Zenodo 10.5281/zenodo.15298435) VASP PBE (N = 623,
    plus strict zero-imaginary subset N = 578 where imag_dos_frac == 0)

Reports WD1, F_vib MAE (300/500/800 K), S_vib MAE (300/500/800 K), and 10,000 chemical-system
cluster paired bootstrap 95% CIs (SDN_Scale_Wide - SDN_Full and Raw - SDN_Full).
"""

from __future__ import annotations

import importlib.util
import json
import pathlib
import argparse
import reference_inputs

import numpy as np
import pandas as pd

PROJ = pathlib.Path(__file__).resolve().parent.parent
DATA_DIR = PROJ / "data" / "processed"
PROBE_DIR = PROJ / "results" / "stage1_probe"
DEEP_DIR = PROJ / "results" / "stage2_deepening"


def _load_m23():
    spec = importlib.util.spec_from_file_location(
        "m23", PROJ / "scripts" / "23_deepening_analysis_and_previews.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--from-source", action="store_true", help="Read the full processed upstream references"
    )
    parser.add_argument("--output", type=pathlib.Path, default=PROJ / "recomputed")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    m23 = _load_m23()
    dw = m23.DW_CM1
    bins = m23.BIN_CENTERS
    j_per_mev = m23.J_PER_MEV

    if args.from_source:
        df_pet = pd.read_csv(DATA_DIR / "petretto_meta.csv").set_index("mp_id")
        pet_npz = np.load(DATA_DIR / "petretto_1521.npz", allow_pickle=True)
        pet_dos = {str(m): pet_npz["phdos"][i] for i, m in enumerate(pet_npz["mp_ids"])}

        df_han = pd.read_csv(PROBE_DIR / "loew_pbe_computed.csv").set_index("mp_id")
        han_npz = np.load(PROBE_DIR / "loew_pbe_phdos.npz", allow_pickle=True)
        han_dos = {str(m): han_npz["phdos"][i] for i, m in enumerate(han_npz["mp_ids"])}

    else:
        df_pet, pet_dos = reference_inputs.reference("petretto", m23.J_PER_MEV)
        df_han, han_dos = reference_inputs.reference("han_cheng", m23.J_PER_MEV)
    df_han_noimag = df_han[df_han["imag_dos_frac"] == 0.0]

    cohorts = [
        ("Petretto_ABINIT_DFPT_240", df_pet, pet_dos),
        ("HanCheng_VASP_PBE_623", df_han, han_dos),
        ("HanCheng_VASP_PBE_noimag_578", df_han_noimag, han_dos),
    ]

    pet_ids_matched = set()
    han_ids_matched = set()

    rows = []
    boot_rows = []

    for bb in m23.BACKBONES:
        cs_z = np.load(DEEP_DIR / f"deepening_chemsys_{bb}.npz", allow_pickle=True)
        mids_all = [str(m) for m in cs_z["mp_ids"]]
        cs_all = [str(c) for c in cs_z["chemsys"]]
        id_to_pos = {m: i for i, m in enumerate(mids_all)}

        for cname, ext_df, ext_dos in cohorts:
            matched_ids = [
                m
                for m in mids_all
                if m in ext_dos and m in ext_df.index and np.isfinite(ext_df.loc[m, "S_300"])
            ]
            pos = np.array([id_to_pos[m] for m in matched_ids], dtype=int)
            cs_sub = np.array([cs_all[i] for i in pos])
            g_true = np.stack([ext_dos[m] for m in matched_ids], axis=0).astype(np.float64)

            if cname == "Petretto_ABINIT_DFPT_240":
                pet_ids_matched.update(matched_ids)
            elif cname == "HanCheng_VASP_PBE_623":
                han_ids_matched.update(matched_ids)

            model_errs = {}
            for mlbl in m23.MODELS_7:
                g_pred = cs_z[m23.NPZ_KEYS[mlbl]][pos].astype(np.float64)
                wd1 = float(
                    np.mean(
                        np.sum(
                            np.abs(np.cumsum(g_pred * dw, axis=1) - np.cumsum(g_true * dw, axis=1)),
                            axis=1,
                        )
                        * dw
                    )
                )
                th_p = m23.thermo_from_weights_and_freqs(
                    m23.normalize_prob(g_pred),
                    np.broadcast_to(bins, g_pred.shape),
                    temps=(300.0, 500.0, 800.0),
                )
                row = {
                    "potential": bb,
                    "cohort": cname,
                    "model": mlbl,
                    "N": len(matched_ids),
                    "n_chemsys": int(len(set(cs_sub))),
                    "wd1_cm1": wd1,
                }
                model_errs[mlbl] = {}
                for T in (300, 500, 800):
                    f_ref = (
                        np.array([ext_df.loc[m, f"F_{T}"] for m in matched_ids], dtype=np.float64)
                        / j_per_mev
                    )
                    s_ref = np.array(
                        [ext_df.loc[m, f"S_{T}"] for m in matched_ids], dtype=np.float64
                    )
                    ef = np.abs(th_p[f"Fvib_{T}"] - f_ref)
                    es = np.abs(th_p[f"S_{T}"] - s_ref)
                    row[f"F{T}_mae_mev"] = float(np.mean(ef))
                    row[f"S{T}_mae_jmolK"] = float(np.mean(es))
                    model_errs[mlbl][f"F{T}"] = ef
                    model_errs[mlbl][f"S{T}"] = es
                rows.append(row)

            # Paired 10k chemical-system cluster bootstrap: Scale_Wide - Full (pos = Full better) & Raw - Full
            for T in (300, 500, 800):
                gain_sw, lo_sw, hi_sw, n_cs = m23.chemsys_cluster_boot(
                    cs_sub,
                    model_errs["SDN_Scale_Wide"][f"F{T}"],
                    model_errs["SDN_Full"][f"F{T}"],
                    n_boot=10000,
                    seed=42,
                )
                gain_raw, lo_raw, hi_raw, _ = m23.chemsys_cluster_boot(
                    cs_sub,
                    model_errs["Raw"][f"F{T}"],
                    model_errs["SDN_Full"][f"F{T}"],
                    n_boot=10000,
                    seed=42,
                )
                gain_s_sw, lo_s_sw, hi_s_sw, _ = m23.chemsys_cluster_boot(
                    cs_sub,
                    model_errs["SDN_Scale_Wide"][f"S{T}"],
                    model_errs["SDN_Full"][f"S{T}"],
                    n_boot=10000,
                    seed=42,
                )
                boot_rows.append(
                    {
                        "potential": bb,
                        "cohort": cname,
                        "T": T,
                        "N": len(matched_ids),
                        "n_chemsys": n_cs,
                        "F_raw": float(np.mean(model_errs["Raw"][f"F{T}"])),
                        "F_scale_wide": float(np.mean(model_errs["SDN_Scale_Wide"][f"F{T}"])),
                        "F_full": float(np.mean(model_errs["SDN_Full"][f"F{T}"])),
                        "F_gain_sw_minus_full": gain_sw,
                        "F_ci_lo": lo_sw,
                        "F_ci_hi": hi_sw,
                        "F_gain_raw_minus_full": gain_raw,
                        "F_raw_ci_lo": lo_raw,
                        "F_raw_ci_hi": hi_raw,
                        "S_scale_wide": float(np.mean(model_errs["SDN_Scale_Wide"][f"S{T}"])),
                        "S_full": float(np.mean(model_errs["SDN_Full"][f"S{T}"])),
                        "S_gain_sw_minus_full": gain_s_sw,
                        "S_ci_lo": lo_s_sw,
                        "S_ci_hi": hi_s_sw,
                    }
                )

    df_all = pd.DataFrame(rows)
    df_boot = pd.DataFrame(boot_rows)

    out_csv = args.output / "table_crosscode_unified_deepening.csv"
    out_boot_csv = args.output / "table_crosscode_unified_bootstrap.csv"
    out_json = args.output / "crosscode_unified_deepening_summary.json"
    df_all.to_csv(out_csv, index=False)
    df_boot.to_csv(out_boot_csv, index=False)

    summary = {
        "n_petretto": len(pet_ids_matched),
        "n_han_cheng_all": len(han_ids_matched),
        "n_han_cheng_noimag": int(
            (df_han.loc[sorted(han_ids_matched), "imag_dos_frac"] == 0.0).sum()
        ),
        "overlap_petretto_han_cheng": len(pet_ids_matched & han_ids_matched),
    }
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print("\n--- 300 K Scale-Wide vs Full summary ---")
    print(
        df_boot[df_boot["T"] == 300][
            [
                "potential",
                "cohort",
                "N",
                "F_raw",
                "F_scale_wide",
                "F_full",
                "F_gain_sw_minus_full",
                "F_ci_lo",
                "F_ci_hi",
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
