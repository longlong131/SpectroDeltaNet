"""Compute exact VASP-PBE harmonic PhDOS and thermodynamics from Han and Cheng archive (Cheng23 subset)
Phonopy FORCE_SETS + POSCAR-unitcell + BORN, then build the 87-crystal Triple-DFT parity table."""

import argparse
import os
import re
import tarfile
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd
import phonopy

THZ_TO_CM1 = 33.3564095198152
HC_KB_CM_K = 1.4387768775039337
R_GAS = 8.31446261815324

N_BINS = 160
F_MAX_CM1 = 2000.0
BIN_EDGES = np.linspace(0.0, F_MAX_CM1, N_BINS + 1)
BIN_CENTERS = 0.5 * (BIN_EDGES[:-1] + BIN_EDGES[1:])
DW_CM1 = F_MAX_CM1 / N_BINS
TEMPS = [100.0, 200.0, 298.15, 300.0, 500.0, 800.0, 1000.0]


NP_TRAPZ = np.trapezoid if hasattr(np, "trapezoid") else np.trapz


def resample_phdos(freqs_cm1: np.ndarray, dos_vals: np.ndarray):
    freqs = np.asarray(freqs_cm1, dtype=np.float64)
    dos = np.maximum(np.asarray(dos_vals, dtype=np.float64), 0.0)
    order = np.argsort(freqs)
    freqs, dos = freqs[order], dos[order]
    total_area = float(NP_TRAPZ(dos, freqs)) if len(freqs) > 1 else 0.0
    neg_mask = freqs < -1.0
    neg_area = float(NP_TRAPZ(dos[neg_mask], freqs[neg_mask])) if neg_mask.sum() > 1 else 0.0
    imag_frac = neg_area / total_area if total_area > 0 else 0.0

    fine_grid = np.linspace(0.0, F_MAX_CM1, N_BINS * 8 + 1)
    fine_dos = np.interp(fine_grid, freqs, dos, left=0.0, right=0.0)
    bin_dos = np.zeros(N_BINS, dtype=np.float64)
    for b in range(N_BINS):
        sub_x = fine_grid[b * 8 : (b + 1) * 8 + 1]
        sub_y = fine_dos[b * 8 : (b + 1) * 8 + 1]
        bin_dos[b] = NP_TRAPZ(sub_y, sub_x) / DW_CM1
    area = float(np.sum(bin_dos) * DW_CM1)
    g_norm = (bin_dos / area) if area > 1e-12 else np.zeros(N_BINS, dtype=np.float64)
    w = g_norm * DW_CM1
    w1 = float(np.sum(w * BIN_CENTERS))
    w2 = float(np.sqrt(np.sum(w * (BIN_CENTERS ** 2))))
    return g_norm.astype(np.float32), imag_frac, w1, w2


def parse_mesh_conf(path: str):
    dim = [2, 2, 2]
    prim = "auto"
    mesh = [15, 15, 15]
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            ls = line.split("#")[0].strip()
            if "=" not in ls:
                continue
            k, v = [x.strip() for x in ls.split("=", 1)]
            ku = k.upper()
            if ku == "DIM":
                nums = [int(x) for x in v.split()]
                if len(nums) == 3:
                    dim = np.diag(nums).tolist()
                elif len(nums) == 9:
                    dim = np.array(nums).reshape(3, 3).tolist()
            elif ku == "MP":
                nums = [int(x) for x in v.split()]
                if len(nums) == 3:
                    mesh = [max(9, min(25, x)) for x in nums]
            elif ku == "PRIMITIVE_AXES":
                if v.lower() == "auto":
                    prim = "auto"
                else:
                    try:
                        nums = [float(eval(tok)) for tok in v.split()]
                        if len(nums) == 9:
                            prim = np.array(nums).reshape(3, 3).tolist()
                    except Exception:
                        prim = "auto"
    return dim, prim, mesh


def process_one(args):
    mp_id, folder_path = args
    try:
        poscar = os.path.join(folder_path, "POSCAR-unitcell")
        fsets = os.path.join(folder_path, "FORCE_SETS")
        mconf = os.path.join(folder_path, "mesh.conf")
        born = os.path.join(folder_path, "BORN")
        if not (os.path.exists(poscar) and os.path.exists(fsets) and os.path.exists(mconf)):
            return None
        dim, prim, mesh = parse_mesh_conf(mconf)
        born_arg = born if os.path.exists(born) else None
        ph = phonopy.load(
            supercell_matrix=dim,
            primitive_matrix=prim,
            unitcell_filename=poscar,
            force_sets_filename=fsets,
            born_filename=born_arg,
            is_nac=born_arg is not None,
        )
        nsites = len(ph.primitive)
        ph.run_mesh(mesh)
        mesh_dict = ph.get_mesh_dict()
        freqs_all = mesh_dict["frequencies"]
        min_freq_thz = float(np.min(freqs_all))
        max_freq_thz = float(np.max(freqs_all))

        ph.run_total_dos(freq_min=-5.0, freq_max=65.0, freq_pitch=0.05)
        td = ph.get_total_dos_dict()
        g_norm, imag_frac, w1, w2 = resample_phdos(td["frequency_points"] * THZ_TO_CM1, td["total_dos"])

        ph.run_thermal_properties(t_min=0.0, t_max=1000.0, t_step=10.0)
        tp = ph.get_thermal_properties_dict()
        t_arr = tp["temperatures"]
        t_map = {float(round(t, 2)): i for i, t in enumerate(t_arr)}

        row = {
            "mp_id": mp_id,
            "nsites_prim": nsites,
            "has_born": born_arg is not None,
            "min_freq_thz": min_freq_thz,
            "max_freq_thz": max_freq_thz,
            "imag_dos_frac": imag_frac,
            "w1_cm1": w1,
            "w2_cm1": w2,
        }
        for T in TEMPS:
            tk = f"{T:g}"
            if T in t_map:
                idx = t_map[T]
                F_v = float(tp["free_energy"][idx]) * 1000.0 / nsites
                S_v = float(tp["entropy"][idx]) / nsites
                Cv_v = float(tp["heat_capacity"][idx]) / nsites
                U_v = F_v + T * S_v
            elif abs(T - 298.15) < 1e-6 and 290.0 in t_map and 300.0 in t_map:
                i1, i2 = t_map[290.0], t_map[300.0]
                F_v = (0.185 * tp["free_energy"][i1] + 0.815 * tp["free_energy"][i2]) * 1000.0 / nsites
                S_v = (0.185 * tp["entropy"][i1] + 0.815 * tp["entropy"][i2]) / nsites
                Cv_v = (0.185 * tp["heat_capacity"][i1] + 0.815 * tp["heat_capacity"][i2]) / nsites
                U_v = F_v + 298.15 * S_v
            else:
                F_v = U_v = S_v = Cv_v = np.nan
            row[f"F_{tk}"] = F_v
            row[f"U_{tk}"] = U_v
            row[f"S_{tk}"] = S_v
            row[f"Cv_{tk}"] = Cv_v
        u298 = row["U_298.15"]
        for T in [300.0, 500.0, 800.0, 1000.0]:
            tk = f"{T:g}"
            row[f"Gd_harm_{tk}"] = row[f"F_{tk}"] - u298
        return row, g_norm
    except Exception as exc:
        return {"mp_id": mp_id, "error": str(exc)}, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--tar-path", required=True)
    ap.add_argument("--work-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(args.work_dir, exist_ok=True)

    df_mp = pd.read_csv(os.path.join(args.data_dir, "mp_v12_meta.csv"))
    df_pet = pd.read_csv(os.path.join(args.data_dir, "petretto_meta.csv"))
    df_janaf = pd.read_csv(os.path.join(args.data_dir, "nist_janaf_matched.csv"))
    mp_npz = np.load(os.path.join(args.data_dir, "mp_v12_2102.npz"), allow_pickle=True)
    pet_npz = np.load(os.path.join(args.data_dir, "petretto_1521.npz"), allow_pickle=True)

    target_ids = set(df_mp["mp_id"]) | set(df_pet["mp_id"]) | set(df_janaf["mp_id"])
    print(f"Extracting external force-set benchmark archive to {args.work_dir} (filtering {len(target_ids)} target mp_ids)...")

    extracted_dirs = {}
    with tarfile.open(args.tar_path, "r:gz") as tf:
        members = []
        for m in tf:
            parts = m.name.split("/")
            if len(parts) >= 2 and parts[1].startswith("mp-"):
                mm = re.match(r"(mp-\d+)", parts[1])
                if mm and mm.group(1) in target_ids:
                    members.append(m)
                    extracted_dirs[mm.group(1)] = os.path.join(args.work_dir, parts[0], parts[1])
        tf.extractall(path=args.work_dir, members=members)

    print(f"Computing Phonopy VASP-PBE spectra on {len(extracted_dirs)} overlapping crystals with {args.workers} workers...")
    rows, phdos_list, ids_ok, errors = [], [], [], []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(process_one, item) for item in sorted(extracted_dirs.items())]
        for fut in as_completed(futs):
            res = fut.result()
            if res is None:
                continue
            r, g = res
            if g is None:
                errors.append(r)
            else:
                rows.append(r)
                phdos_list.append(g)
                ids_ok.append(r["mp_id"])

    df_loew = pd.DataFrame(rows).sort_values("mp_id").reset_index(drop=True)
    order_map = {mid: i for i, mid in enumerate(ids_ok)}
    phdos_arr = np.stack([phdos_list[order_map[mid]] for mid in df_loew["mp_id"]], axis=0)
    df_loew.to_csv(os.path.join(args.out_dir, "loew_pbe_computed.csv"), index=False)
    np.savez_compressed(
        os.path.join(args.out_dir, "loew_pbe_phdos.npz"),
        mp_ids=df_loew["mp_id"].to_numpy(dtype=str),
        bin_centers_cm1=BIN_CENTERS.astype(np.float32),
        phdos=phdos_arr,
    )
    print(f"external force-set done: ok={len(df_loew)}, errors={len(errors)}")

    # Build Triple-DFT Parity Table (MP v1.2 ∩ Petretto ∩ external force-set)
    mp_dos_map = {str(m): mp_npz["phdos"][i] for i, m in enumerate(mp_npz["mp_ids"])}
    pet_dos_map = {str(m): pet_npz["phdos"][i] for i, m in enumerate(pet_npz["mp_ids"])}
    loew_dos_map = {str(m): phdos_arr[i] for i, m in enumerate(df_loew["mp_id"])}

    def wd1(g1, g2):
        return float(np.sum(np.abs(np.cumsum(g1 * DW_CM1) - np.cumsum(g2 * DW_CM1))) * DW_CM1)

    m3 = (
        df_mp.merge(df_pet, on="mp_id", suffixes=("_mp", "_pet"))
        .merge(df_loew.add_suffix("_loew"), left_on="mp_id", right_on="mp_id_loew")
    )
    parity_rows = []
    for _, r in m3.iterrows():
        mid = r["mp_id"]
        g_mp, g_pet, g_loew = mp_dos_map[mid], pet_dos_map[mid], loew_dos_map[mid]
        parity_rows.append({
            "mp_id": mid,
            "formula_pretty": r["formula_pretty"],
            "chemsys": r["chemsys_mp"],
            "stability_mp": r["phonon_stability_class"],
            "has_nac_mp": r["has_nac"],
            "is_hubbard_mp": r["is_hubbard"],
            "S300_mp_pbesol": r["S_300_mp"],
            "S300_pet_dfpt": r["S_300_pet"],
            "S300_loew_pbe": r["S_300_loew"],
            "F300_mp_mev": r["F_300_mp"] / 96.485332,
            "F300_pet_mev": r["F_300_pet"] / 96.485332,
            "F300_loew_mev": r["F_300_loew"] / 96.485332,
            "w1_mp": r["w1_cm1_mp"],
            "w1_pet": r["w1_cm1_pet"],
            "w1_loew": r["w1_cm1_loew"],
            "wd1_mp_vs_pet": wd1(g_mp, g_pet),
            "wd1_mp_vs_loew": wd1(g_mp, g_loew),
            "wd1_pet_vs_loew": wd1(g_pet, g_loew),
        })
    df_tri = pd.DataFrame(parity_rows)
    df_tri.to_csv(os.path.join(args.out_dir, "triple_dft_parity_87.csv"), index=False)

    rf = df_tri[(df_tri["stability_mp"] == "real_frequencies")].dropna(subset=["S300_mp_pbesol", "S300_pet_dfpt", "S300_loew_pbe"])
    print(f"\n=== Triple-DFT Intrinsic Disagreement Floor (total={len(df_tri)}, real_freq={len(rf)}) ===")
    for label, a, b, wcol in [
        ("MP(VASP-PBEsol) vs Petretto(ABINIT-DFPT)", "mp_pbesol", "pet_dfpt", "wd1_mp_vs_pet"),
        ("MP(VASP-PBEsol) vs Loew(VASP-PBE)", "mp_pbesol", "loew_pbe", "wd1_mp_vs_loew"),
        ("Petretto(ABINIT-DFPT) vs Loew(VASP-PBE)", "pet_dfpt", "loew_pbe", "wd1_pet_vs_loew"),
    ]:
        s_mae = np.mean(np.abs(rf[f"S300_{a}"] - rf[f"S300_{b}"]))
        s_bias = np.mean(rf[f"S300_{a}"] - rf[f"S300_{b}"])
        f_a = "F300_" + a.split("_")[0] + "_mev"
        f_b = "F300_" + b.split("_")[0] + "_mev"
        f_mae = np.mean(np.abs(rf[f_a] - rf[f_b]))
        wd_mean = np.mean(rf[wcol])
        print(f"  {label:42s}: S300 MAE={s_mae:.3f} (bias={s_bias:+.3f}) J/K/mol-at | F300 MAE={f_mae:.2f} meV/at | WD1={wd_mean:.2f} cm^-1")


if __name__ == "__main__":
    main()
