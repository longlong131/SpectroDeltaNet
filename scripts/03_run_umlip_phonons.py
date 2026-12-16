"""Compute harmonic Phonopy PhDOS, thermodynamics, stability, and unperturbed Virial stress
for foundation uMLIPs (MACE-MP-0, MACE-MPA-0, CHGNet-0.3.0) on GPU."""

import argparse
import gzip
import io
import json
import os
import time

import numpy as np
import pandas as pd
import torch
from ase.io import read as ase_read
from phonopy import Phonopy
from phonopy.structure.atoms import PhonopyAtoms

THZ_TO_CM1 = 33.3564095198152
EV_A3_TO_GPA = 160.21766208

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
    cdf = np.cumsum(w)
    w99 = float(BIN_CENTERS[min(int(np.searchsorted(cdf, 0.99)), N_BINS - 1)])
    return g_norm.astype(np.float32), imag_frac, w1, w2, w99


def build_calculator(model_name: str, ckpt_dir: str, dtype: str = "float32"):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if model_name == "mace_mp0":
        from mace.calculators import MACECalculator
        path = os.path.join(ckpt_dir, "mace-mp-0-medium.model")
        return MACECalculator(model_paths=path, device=device, default_dtype=dtype)
    elif model_name == "mace_mpa0":
        from mace.calculators import MACECalculator
        path = os.path.join(ckpt_dir, "mace-mpa-0-medium.model")
        return MACECalculator(model_paths=path, device=device, default_dtype=dtype)
    elif model_name == "chgnet":
        from chgnet.model.dynamics import CHGNetCalculator
        from chgnet.model import CHGNet
        model = CHGNet.load(use_device=device)
        return CHGNetCalculator(model=model, use_device=device)
    else:
        raise ValueError(f"Unknown model: {model_name}")


def ase_to_phonopy(atoms) -> PhonopyAtoms:
    return PhonopyAtoms(
        symbols=atoms.get_chemical_symbols(),
        cell=atoms.get_cell().array,
        scaled_positions=atoms.get_scaled_positions(),
    )


def phonopy_to_ase(patoms: PhonopyAtoms):
    from ase import Atoms
    return Atoms(
        symbols=patoms.symbols,
        cell=patoms.cell,
        scaled_positions=patoms.scaled_positions,
        pbc=True,
    )


def adaptive_mesh(cell_lengths):
    return [int(max(9, min(25, round(45.0 / max(L, 1.5))))) for L in cell_lengths]


def eval_crystal(mp_id: str, poscar_str: str, sc_mat, calc, max_sc_atoms: int = 250, max_disp: int = 64):
    atoms = ase_read(io.StringIO(poscar_str), format="vasp")
    nsites = len(atoms)

    # 1. Evaluate unperturbed primitive cell for residual Virial pressure & force norm
    atoms.calc = calc
    e_prim = float(atoms.get_potential_energy())
    f_prim = atoms.get_forces()
    s_voigt = atoms.get_stress(voigt=True)  # eV/A^3: [xx, yy, zz, yz, xz, xy]
    s_gpa = np.asarray(s_voigt, dtype=np.float64) * EV_A3_TO_GPA
    p_gpa = -float(np.mean(s_gpa[:3]))  # positive = compressive residual stress
    s_dev = s_gpa[:3] + p_gpa
    s_aniso_gpa = float(np.sqrt(np.mean(s_dev ** 2) + np.mean(s_gpa[3:] ** 2)))
    fmax_prim = float(np.max(np.linalg.norm(f_prim, axis=1)))

    # 2. Setup Phonopy with MP supercell_matrix (fallback to capped diagonal if giant)
    patoms = ase_to_phonopy(atoms)
    sc_arr = np.array(sc_mat, dtype=int)
    det_sc = abs(int(round(np.linalg.det(sc_arr))))
    used_mp_sc = True
    if nsites * det_sc > max_sc_atoms:
        # Fallback to largest safe diagonal supercell <= max_sc_atoms
        used_mp_sc = False
        L = atoms.cell.lengths()
        reps = [1, 1, 1]
        for _ in range(12):
            idx = int(np.argmin([L[i] * reps[i] for i in range(3)]))
            cand = reps.copy()
            cand[idx] += 1
            if nsites * cand[0] * cand[1] * cand[2] <= max_sc_atoms:
                reps = cand
            else:
                break
        sc_arr = np.diag(reps)

    ph = Phonopy(patoms, supercell_matrix=sc_arr, symprec=1e-3)
    ph.generate_displacements(distance=0.01)
    scs = ph.supercells_with_displacements
    n_disp = len(scs)
    n_sc_atoms = len(ph.supercell)
    if n_disp == 0 or n_disp > max_disp:
        return None, None, f"skipped_n_disp={n_disp}_n_sc={n_sc_atoms}"

    # Unperturbed supercell force subtraction (matching Pheasy convention)
    sc0_ase = phonopy_to_ase(ph.supercell)
    sc0_ase.calc = calc
    f0 = sc0_ase.get_forces()

    forces_list = []
    for sc in scs:
        sc_ase = phonopy_to_ase(sc)
        sc_ase.calc = calc
        fk = sc_ase.get_forces() - f0
        forces_list.append(fk)

    ph.forces = forces_list
    ph.produce_force_constants()
    ph.symmetrize_force_constants()

    mesh = adaptive_mesh(atoms.cell.lengths())
    ph.run_mesh(mesh)
    freqs_all = ph.get_mesh_dict()["frequencies"]
    min_freq_thz = float(np.min(freqs_all))
    max_freq_thz = float(np.max(freqs_all))

    ph.run_total_dos(freq_min=-10.0, freq_max=70.0, freq_pitch=0.05)
    td = ph.get_total_dos_dict()
    g_norm, imag_frac, w1, w2, w99 = resample_phdos(td["frequency_points"] * THZ_TO_CM1, td["total_dos"])

    ph.run_thermal_properties(t_min=0.0, t_max=1000.0, t_step=10.0)
    tp = ph.get_thermal_properties_dict()
    t_map = {float(round(t, 2)): i for i, t in enumerate(tp["temperatures"])}

    row = {
        "mp_id": mp_id,
        "nsites": nsites,
        "n_sc_atoms": n_sc_atoms,
        "n_disp": n_disp,
        "used_mp_sc": used_mp_sc,
        "u_energy_per_atom": e_prim / nsites,
        "u_pressure_gpa": p_gpa,
        "u_stress_aniso_gpa": s_aniso_gpa,
        "u_fmax_unpert": fmax_prim,
        "u_min_freq_thz": min_freq_thz,
        "u_max_freq_thz": max_freq_thz,
        "u_max_freq_cm1": max_freq_thz * THZ_TO_CM1,
        "u_imag_dos_frac": imag_frac,
        "u_w1_cm1": w1,
        "u_w2_cm1": w2,
        "u_w99_cm1": w99,
        "u_has_imag": bool(min_freq_thz < -0.1),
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
        row[f"u_F_{tk}"] = F_v
        row[f"u_U_{tk}"] = U_v
        row[f"u_S_{tk}"] = S_v
        row[f"u_Cv_{tk}"] = Cv_v
    u298 = row["u_U_298.15"]
    for T in [300.0, 500.0, 800.0, 1000.0]:
        tk = f"{T:g}"
        row[f"u_Gd_harm_{tk}"] = row[f"u_F_{tk}"] - u298
    return row, g_norm, "ok"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["mace_mp0", "mace_mpa0", "chgnet"])
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--ckpt-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--subset", default="all_mp", choices=["all_mp", "probe_eval_union"])
    ap.add_argument("--shard-id", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--max-sc-atoms", type=int, default=250)
    ap.add_argument("--max-disp", type=int, default=64)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    df_mp = pd.read_csv(os.path.join(args.data_dir, "mp_v12_meta.csv"))
    with gzip.open(os.path.join(args.data_dir, "mp_v12_poscars.json.gz"), "rt", encoding="utf-8") as f:
        pdata = json.load(f)
    poscars = pdata["poscars"]
    sc_mats = pdata["supercell_matrices"]

    if args.subset == "all_mp":
        all_ids = sorted([m for m in df_mp["mp_id"].tolist() if m in poscars])
    else:
        with open(os.path.join(args.data_dir, "splits_frozen_v1.json"), "r", encoding="utf-8") as f:
            sp = json.load(f)
        df_janaf = pd.read_csv(os.path.join(args.data_dir, "nist_janaf_matched.csv"))
        df_pet = pd.read_csv(os.path.join(args.data_dir, "petretto_meta.csv"))
        df_loew = pd.read_csv(os.path.join(args.data_dir, "loew_pbe_index.csv"))
        tri_ids = set(df_mp["mp_id"]) & set(df_pet["mp_id"]) & set(df_loew["mp_id"])
        wanted = (
            set(sp["protocol_random_5fold"]["fold_0"]["test"])
            | set(sp["protocol_chemsys_5fold"]["fold_0"]["test"])
            | set(sp["protocol_unseen_element_5fold"]["fold_0"]["test"])
            | set(sp["protocol_high_id_ood"]["test"])
            | set(df_janaf["mp_id"])
            | tri_ids
        )
        all_ids = sorted([m for m in wanted if m in poscars])

    shard_ids = [mid for i, mid in enumerate(all_ids) if i % args.num_shards == args.shard_id]
    print(f"[{args.model}] subset={args.subset} shard {args.shard_id}/{args.num_shards}: {len(shard_ids)} crystals (cuda={torch.cuda.is_available()})")

    # Float32 vs Float64 parity check on first 5 crystals for MACE shard 0
    if args.model.startswith("mace") and args.shard_id == 0:
        calc32 = build_calculator(args.model, args.ckpt_dir, dtype="float32")
        calc64 = build_calculator(args.model, args.ckpt_dir, dtype="float64")
        diffs = []
        for mid in shard_ids[:5]:
            r32, _, st32 = eval_crystal(mid, poscars[mid], sc_mats[mid], calc32, args.max_sc_atoms, args.max_disp)
            r64, _, st64 = eval_crystal(mid, poscars[mid], sc_mats[mid], calc64, args.max_sc_atoms, args.max_disp)
            if r32 and r64:
                diffs.append(abs(r32["u_w1_cm1"] - r64["u_w1_cm1"]))
        if diffs:
            print(f"  [dtype parity check] {args.model} float32 vs float64 w1_cm1 max_diff={max(diffs):.4f} cm^-1 (mean={np.mean(diffs):.4f})")
        del calc64
        torch.cuda.empty_cache()
        calc = calc32
    else:
        calc = build_calculator(args.model, args.ckpt_dir, dtype="float32")

    rows, phdos_list, skipped = [], [], []
    t0 = time.time()
    for idx, mid in enumerate(shard_ids):
        try:
            r, g, status = eval_crystal(mid, poscars[mid], sc_mats[mid], calc, args.max_sc_atoms, args.max_disp)
            if r is not None:
                rows.append(r)
                phdos_list.append(g)
            else:
                skipped.append({"mp_id": mid, "reason": status})
        except Exception as exc:
            skipped.append({"mp_id": mid, "reason": f"exc:{str(exc)[:120]}"})
        if (idx + 1) % 50 == 0 or (idx + 1) == len(shard_ids):
            dt = time.time() - t0
            print(f"  [{args.model} s{args.shard_id}] {idx+1}/{len(shard_ids)} | ok={len(rows)} skip={len(skipped)} | {dt:.1f}s ({dt/(idx+1):.2f}s/crys)", flush=True)

    tag = f"{args.model}_{args.subset}_s{args.shard_id}of{args.num_shards}"
    df_out = pd.DataFrame(rows)
    df_out.to_csv(os.path.join(args.out_dir, f"umlip_{tag}.csv"), index=False)
    if skipped:
        pd.DataFrame(skipped).to_csv(os.path.join(args.out_dir, f"umlip_{tag}_skipped.csv"), index=False)
    if phdos_list:
        np.savez_compressed(
            os.path.join(args.out_dir, f"umlip_{tag}_phdos.npz"),
            mp_ids=df_out["mp_id"].to_numpy(dtype=str),
            bin_centers_cm1=BIN_CENTERS.astype(np.float32),
            phdos=np.stack(phdos_list, axis=0),
        )
    print(f"Saved {tag}: ok={len(rows)}, skipped={len(skipped)}, elapsed={time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
