"""Statistical & Parity Analysis for Same-Architecture Neural Direct-Moment Control.

Compares identically-split, frozen-array models across all 3 backbones on:
  1. Development real-frequency cohort (N_rf = 1,309, 1,082 chemical systems) under DFT-160bin
     (F300, S300, F500, F800, mu MAE, L MAE, w_minus clamp rate, 5/5 fold consistency, 10k boot CIs)
  2. 70 multi-element non-magnetic real-frequency NIST-JANAF compounds (S300, Gd300/500/800)
  3. Cross-code external benchmarks (Petretto ABINIT DFPT 240, Han & Cheng VASP PBE 623 / 578)

Writes tables and a Markdown summary under --output (default recomputed/).
"""

from __future__ import annotations

import importlib.util
import pathlib
import argparse
import reference_inputs

import numpy as np
import pandas as pd

PROJ = pathlib.Path(__file__).resolve().parent.parent
DATA_DIR = PROJ / "data" / "processed"
PROBE_DIR = PROJ / "results" / "stage1_probe"
DEEP_DIR = PROJ / "results" / "stage2_deepening"
NM_DIR = PROJ / "results" / "stage2_neural_moment_control"


def _load_m23():
    spec = importlib.util.spec_from_file_location(
        "m23", PROJ / "scripts" / "23_deepening_analysis_and_previews.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _twopoint_thermo(
    m23, w_minus: np.ndarray, w_plus: np.ndarray, temps=(300.0, 500.0, 800.0)
) -> dict:
    p = np.full((len(w_minus), 2), 0.5, dtype=np.float64)
    freqs = np.stack([w_minus, w_plus], axis=1).astype(np.float64)
    return m23.thermo_from_weights_and_freqs(p, freqs, temps=temps)


def _gd_from_2pt(m23, w_minus: np.ndarray, w_plus: np.ndarray, T: int):
    p = np.full((len(w_minus), 2), 0.5, dtype=np.float64)
    freqs = np.stack([w_minus, w_plus], axis=1).astype(np.float64)
    th = m23.thermo_from_weights_and_freqs(p, freqs, temps=(float(T),))
    x298 = (m23.HC_KB_CM_K * freqs) / 298.15
    ex298 = np.exp(-x298)
    u298 = (
        1.5 * m23.R_GAS * m23.HC_KB_CM_K * th["w1"]
        + 3.0
        * m23.R_GAS
        * 298.15
        * np.sum(p * (x298 * ex298 / np.maximum(1.0 - ex298, 1e-300)), axis=1)
    ) / m23.J_PER_MEV
    return th[f"Fvib_{T:g}"] - u298, th[f"S_{T:g}"]


def _gd_from_phdos(m23, g_arr: np.ndarray, T: int):
    p = m23.normalize_prob(g_arr)
    freqs = np.broadcast_to(m23.BIN_CENTERS, p.shape)
    th = m23.thermo_from_weights_and_freqs(p, freqs, temps=(float(T),))
    x298 = (m23.HC_KB_CM_K * freqs) / 298.15
    ex298 = np.exp(-x298)
    u298 = (
        1.5 * m23.R_GAS * m23.HC_KB_CM_K * th["w1"]
        + 3.0
        * m23.R_GAS
        * 298.15
        * np.sum(p * (x298 * ex298 / np.maximum(1.0 - ex298, 1e-300)), axis=1)
    ) / m23.J_PER_MEV
    return th[f"Fvib_{T:g}"] - u298, th[f"S_{T:g}"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--from-source", action="store_true", help="Read the full processed upstream references"
    )
    parser.add_argument("--output", type=pathlib.Path, default=PROJ / "recomputed")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    m23 = _load_m23()
    df_meta = pd.read_csv(DATA_DIR / "mp_v12_meta.csv")
    meta_map = df_meta.set_index("mp_id").to_dict("index")
    if args.from_source:
        df_janaf = pd.read_csv(DATA_DIR / "nist_janaf_matched.csv")
        df_pet = pd.read_csv(DATA_DIR / "petretto_meta.csv").set_index("mp_id")
        df_han = pd.read_csv(PROBE_DIR / "loew_pbe_computed.csv").set_index("mp_id")
    else:
        df_pet, _ = reference_inputs.reference("petretto", m23.J_PER_MEV)
        df_han, _ = reference_inputs.reference("han_cheng", m23.J_PER_MEV)
    df_han_noimag = df_han[df_han["imag_dos_frac"] == 0.0]

    dev_rows = []
    boot_rows = []
    janaf_rows = []
    ext_rows = []

    for bb in m23.BACKBONES:
        cs_d = np.load(DEEP_DIR / f"deepening_chemsys_{bb}.npz", allow_pickle=True)
        dm_z = np.load(DEEP_DIR / f"direct_moment_oof_{bb}.npz", allow_pickle=True)
        nm_z = np.load(NM_DIR / f"neural_moment_chemsys_{bb}.npz", allow_pickle=True)

        mids = [str(m) for m in cs_d["mp_ids"]]
        assert mids == [str(m) for m in dm_z["mp_ids"]] == [str(m) for m in nm_z["mp_ids"]], (
            "MP-ID order mismatch!"
        )
        folds = np.array([str(f) for f in cs_d["folds"]])
        cs_all = np.array([str(c) for c in cs_d["chemsys"]])
        rf = np.array([meta_map[m]["phonon_stability_class"] == "real_frequencies" for m in mids])
        assert int(rf.sum()) == 1309

        th_dft = m23.thermo_from_weights_and_freqs(
            m23.normalize_prob(cs_d["g_dft"]), np.broadcast_to(m23.BIN_CENTERS, cs_d["g_dft"].shape)
        )

        # Build model predictions dict on all 1884 (moments & thermo)
        models_th = {}
        for mname, key in [
            ("Raw", "g_raw"),
            ("SDN_Scale_Wide", "g_SDN_Scale_Wide"),
            ("SDN_Full", "g_SDN_Full"),
        ]:
            g_arr = cs_d[key]
            models_th[mname] = {
                "th": m23.thermo_from_weights_and_freqs(
                    m23.normalize_prob(g_arr), np.broadcast_to(m23.BIN_CENTERS, g_arr.shape)
                ),
                "clamped_all": 0,
                "clamped_rf": 0,
            }
        # DM_LGBM_RichSpec & DM_Ridge_RichSpec (check exact keys in dm_z)
        for mname in ("DM_Ridge_RichSpec", "DM_LGBM_RichSpec"):
            mu_k = f"mu_hat_{mname}"
            L_k = f"L_hat_{mname}"
            wm = (
                dm_z[f"w_minus_{mname}"]
                if f"w_minus_{mname}" in dm_z.files
                else (dm_z[mu_k] * (1.0 - np.sqrt(np.maximum(1.0 - np.exp(2.0 * dm_z[L_k]), 0.0))))
            )
            wp = (
                dm_z[f"w_plus_{mname}"]
                if f"w_plus_{mname}" in dm_z.files
                else (dm_z[mu_k] * (1.0 + np.sqrt(np.maximum(1.0 - np.exp(2.0 * dm_z[L_k]), 0.0))))
            )
            wm_safe = np.maximum(wm, 1.0)
            models_th[mname] = {
                "th": _twopoint_thermo(m23, wm_safe, wp),
                "clamped_all": int((wm < 1.0).sum()),
                "clamped_rf": int((wm[rf] < 1.0).sum()),
            }

        for vname in ("SDN_Moment", "SDN_Moment_SpecAux"):
            wm = nm_z[f"w_minus_{vname}"]
            wp = nm_z[f"w_plus_{vname}"]
            cl = nm_z[f"w_minus_clamped_{vname}"]
            th = _twopoint_thermo(m23, wm, wp)
            # Sanity check: saved F_2pt vs recomputed _twopoint_thermo at 300 K (index 1)
            f300_diff = float(np.max(np.abs(nm_z[f"F_2pt_{vname}"][:, 1] - th["Fvib_300"])))
            assert f300_diff < 5e-3, f"F_2pt mismatch on {bb} {vname}: {f300_diff}"
            models_th[vname] = {
                "th": th,
                "clamped_all": int(cl.sum()),
                "clamped_rf": int(cl[rf].sum()),
            }
            if vname == "SDN_Moment_SpecAux" and f"aux_g_{vname}" in nm_z.files:
                g_aux = nm_z[f"aux_g_{vname}"]
                models_th["SDN_Moment_SpecAux_AuxHead"] = {
                    "th": m23.thermo_from_weights_and_freqs(
                        m23.normalize_prob(g_aux), np.broadcast_to(m23.BIN_CENTERS, g_aux.shape)
                    ),
                    "clamped_all": 0,
                    "clamped_rf": 0,
                }

        for mname, obj in models_th.items():
            th = obj["th"]
            dev_rows.append(
                {
                    "potential": bb,
                    "model": mname,
                    "N_rf": int(rf.sum()),
                    "w1_mae_rf": float(np.mean(np.abs(th["w1"][rf] - th_dft["w1"][rf]))),
                    "L_mae_rf": float(np.mean(np.abs(th["L"][rf] - th_dft["L"][rf]))),
                    "F300_mae": float(np.mean(np.abs(th["Fvib_300"][rf] - th_dft["Fvib_300"][rf]))),
                    "S300_mae": float(np.mean(np.abs(th["S_300"][rf] - th_dft["S_300"][rf]))),
                    "F500_mae": float(np.mean(np.abs(th["Fvib_500"][rf] - th_dft["Fvib_500"][rf]))),
                    "F800_mae": float(np.mean(np.abs(th["Fvib_800"][rf] - th_dft["Fvib_800"][rf]))),
                    "S800_mae": float(np.mean(np.abs(th["S_800"][rf] - th_dft["S_800"][rf]))),
                    "clamped_all_1884": obj["clamped_all"],
                    "clamped_rf_1309": obj["clamped_rf"],
                }
            )

        # Paired 10,000 chemical-system bootstrap CIs & 5/5 fold wins
        cs_rf = cs_all[rf]
        folds_rf = folds[rf]
        uniq_folds = sorted(set(folds_rf))
        pairs = [
            ("SDN_Moment", "SDN_Full"),
            ("SDN_Moment_SpecAux", "SDN_Full"),
            ("SDN_Moment_SpecAux", "SDN_Moment"),
            ("SDN_Moment", "DM_LGBM_RichSpec"),
            ("SDN_Moment", "SDN_Scale_Wide"),
            ("SDN_Moment_SpecAux", "SDN_Scale_Wide"),
        ]
        for ma, mb in pairs:
            for met, key in [("F300", "Fvib_300"), ("S300", "S_300"), ("F800", "Fvib_800")]:
                ea = np.abs(models_th[ma]["th"][key][rf] - th_dft[key][rf])
                eb = np.abs(models_th[mb]["th"][key][rf] - th_dft[key][rf])
                diff, lo, hi, n_cs = m23.chemsys_cluster_boot(cs_rf, ea, eb, n_boot=10000, seed=42)
                fold_wins_a_better = sum(
                    1
                    for fn in uniq_folds
                    if float(np.mean(ea[folds_rf == fn])) < float(np.mean(eb[folds_rf == fn]))
                )
                boot_rows.append(
                    {
                        "potential": bb,
                        "metric": met,
                        "contrast": f"{ma} - {mb}",
                        "MAE_A": float(np.mean(ea)),
                        "MAE_B": float(np.mean(eb)),
                        "diff_A_minus_B": diff,
                        "ci95_lo": lo,
                        "ci95_hi": hi,
                        "n_chemsys": n_cs,
                        "folds_A_lower": fold_wins_a_better,
                    }
                )

        # Cross-code external evaluation for SDN_Moment and SDN_Moment_SpecAux
        id_to_pos = {m: i for i, m in enumerate(mids)}
        for cname, ext_df in [
            ("Petretto_240", df_pet),
            ("HanCheng_623", df_han),
            ("HanCheng_noimag_578", df_han_noimag),
        ]:
            m_ids = [m for m in mids if m in ext_df.index and np.isfinite(ext_df.loc[m, "S_300"])]
            pos = np.array([id_to_pos[m] for m in m_ids], dtype=int)
            for mname in ("SDN_Scale_Wide", "SDN_Full", "SDN_Moment", "SDN_Moment_SpecAux"):
                th = models_th[mname]["th"]
                f_ref300 = (
                    np.array([ext_df.loc[m, "F_300"] for m in m_ids], dtype=np.float64)
                    / m23.J_PER_MEV
                )
                s_ref300 = np.array([ext_df.loc[m, "S_300"] for m in m_ids], dtype=np.float64)
                f_ref800 = (
                    np.array([ext_df.loc[m, "F_800"] for m in m_ids], dtype=np.float64)
                    / m23.J_PER_MEV
                )
                ext_rows.append(
                    {
                        "potential": bb,
                        "cohort": cname,
                        "N": len(m_ids),
                        "model": mname,
                        "F300_mae": float(np.mean(np.abs(th["Fvib_300"][pos] - f_ref300))),
                        "S300_mae": float(np.mean(np.abs(th["S_300"][pos] - s_ref300))),
                        "F800_mae": float(np.mean(np.abs(th["Fvib_800"][pos] - f_ref800))),
                    }
                )

        # JANAF 70 multi-element evaluation
        if not args.from_source:
            janaf_rows.extend(reference_inputs.janaf_means(bb))
            continue
        jz_d = np.load(DEEP_DIR / f"deepening_janaf_{bb}.npz", allow_pickle=True)
        jz_n = np.load(NM_DIR / f"neural_moment_janaf_{bb}.npz", allow_pickle=True)
        jmids = [str(m) for m in jz_d["mp_ids"]]
        assert jmids == [str(m) for m in jz_n["mp_ids"]]
        j_sub = df_janaf.set_index("mp_id").loc[jmids].reset_index()
        j_sub["nelements"] = [meta_map[m]["nelements"] for m in jmids]
        m70 = (
            np.isfinite(j_sub["S_exp_300"])
            & (~j_sub["is_mag_or_hub"].astype(bool))
            & (j_sub["phonon_stability_class"] == "real_frequencies")
            & (j_sub["nelements"] >= 2)
        ).to_numpy()
        fin_s3 = np.isfinite(j_sub["S_exp_300"].to_numpy())
        fin_g3 = np.isfinite(j_sub["Gd_exp_300"].to_numpy())
        fin_g5 = np.isfinite(j_sub["Gd_exp_500"].to_numpy())
        fin_g8 = np.isfinite(j_sub["Gd_exp_800"].to_numpy())

        j_models = [
            ("SDN_Scale_Wide", lambda T, k="g_SDN_Scale_Wide": _gd_from_phdos(m23, jz_d[k], T)),
            ("SDN_Full", lambda T, k="g_SDN_Full": _gd_from_phdos(m23, jz_d[k], T)),
            (
                "SDN_Moment",
                lambda T: _gd_from_2pt(
                    m23, jz_n["w_minus_SDN_Moment"], jz_n["w_plus_SDN_Moment"], T
                ),
            ),
            (
                "SDN_Moment_SpecAux",
                lambda T: _gd_from_2pt(
                    m23, jz_n["w_minus_SDN_Moment_SpecAux"], jz_n["w_plus_SDN_Moment_SpecAux"], T
                ),
            ),
        ]
        for mname, fn_eval in j_models:
            gd3, s3 = fn_eval(300)
            gd5, _ = fn_eval(500)
            gd8, _ = fn_eval(800)
            janaf_rows.append(
                {
                    "potential": bb,
                    "model": mname,
                    "N_300": int((m70 & fin_g3).sum()),
                    "S300_mae": float(
                        np.mean(np.abs(s3[m70 & fin_s3] - j_sub.loc[m70 & fin_s3, "S_exp_300"]))
                    ),
                    "Gd300_mae": float(
                        np.mean(
                            np.abs(
                                gd3[m70 & fin_g3]
                                - j_sub.loc[m70 & fin_g3, "Gd_exp_300"] / m23.J_PER_MEV
                            )
                        )
                    ),
                    "Gd500_mae": float(
                        np.mean(
                            np.abs(
                                gd5[m70 & fin_g5]
                                - j_sub.loc[m70 & fin_g5, "Gd_exp_500"] / m23.J_PER_MEV
                            )
                        )
                    ),
                    "Gd800_mae": float(
                        np.mean(
                            np.abs(
                                gd8[m70 & fin_g8]
                                - j_sub.loc[m70 & fin_g8, "Gd_exp_800"] / m23.J_PER_MEV
                            )
                        )
                    ),
                }
            )

    df_dev = pd.DataFrame(dev_rows)
    df_boot = pd.DataFrame(boot_rows)
    df_jan = pd.DataFrame(janaf_rows)
    df_ext = pd.DataFrame(ext_rows)

    df_dev.to_csv(args.output / "table_neural_moment_control.csv", index=False)
    df_boot.to_csv(args.output / "table_neural_moment_paired_boot.csv", index=False)
    df_jan.to_csv(args.output / "table_neural_moment_janaf70.csv", index=False)
    df_ext.to_csv(args.output / "table_neural_moment_crosscode.csv", index=False)

    md = [
        "# Same-Architecture Neural Direct-Moment Control Summary\n",
        "## 1. Development Real-Frequency Cohort (N_rf = 1,309, DFT-160bin)\n",
        df_dev.round(4).to_markdown(index=False),
        "\n\n## 2. Paired Chemical-System Bootstrap Contrasts (10,000 resamples, 1,082 chemsys)\n",
        df_boot[df_boot["metric"] == "F300"].round(4).to_markdown(index=False),
        "\n\n## 3. JANAF 70 Multi-Element Compounds\n",
        df_jan.round(3).to_markdown(index=False),
        "\n\n## 4. Cross-Code External Validation (300 K F_vib & S_vib)\n",
        df_ext.round(3).to_markdown(index=False),
    ]
    (args.output / "NEURAL_MOMENT_CONTROL_SUMMARY.md").write_text("\n".join(md), encoding="utf-8")
    print("Wrote all tables & summary to", args.output)
    print(
        df_dev[
            df_dev["model"].isin(
                [
                    "SDN_Scale_Wide",
                    "DM_LGBM_RichSpec",
                    "SDN_Moment",
                    "SDN_Moment_SpecAux",
                    "SDN_Full",
                ]
            )
        ]
        .round(4)
        .to_string(index=False)
    )
    print("\n--- Paired F300 contrasts ---")
    print(df_boot[df_boot["metric"] == "F300"].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
