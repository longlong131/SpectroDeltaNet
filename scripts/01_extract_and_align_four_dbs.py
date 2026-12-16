"""Stream-extract and unit-align MP Phonon v1.2, Petretto 2018 DFPT, Han and Cheng force-set index,
and NIST-JANAF experimental calorimetry, then freeze 4 leak-free evaluation protocols."""

import glob
import gzip
import json
import math
import os
import re
import tarfile
from collections import Counter

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, KFold

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data", "raw")
PROC = os.path.join(ROOT, "data", "processed")
AUDIT = os.path.join(ROOT, "results", "stage1_audit")
os.makedirs(PROC, exist_ok=True)
os.makedirs(AUDIT, exist_ok=True)

# Physical constants (CODATA 2018)
THZ_TO_CM1 = 33.3564095198152
HC_KB_CM_K = 1.4387768775039337  # hc / k_B in K * cm
R_GAS = 8.31446261815324  # J / (K * mol)
J_PER_EV = 96485.33212331001  # J / (mol * eV)

# Shared 160-bin PhDOS grid: [0, 2000] cm^-1, dw = 12.5 cm^-1
N_BINS = 160
F_MAX_CM1 = 2000.0
BIN_EDGES = np.linspace(0.0, F_MAX_CM1, N_BINS + 1)
BIN_CENTERS = 0.5 * (BIN_EDGES[:-1] + BIN_EDGES[1:])
DW_CM1 = F_MAX_CM1 / N_BINS

TEMPS = [100.0, 200.0, 298.15, 300.0, 500.0, 800.0, 1000.0]

MAGNETIC_ELEMENTS = {
    "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Ce", "Pr", "Nd", "Pm", "Sm",
    "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb", "U", "Np", "Pu",
}
UBIQUITOUS_ANIONS = {"O", "F", "Cl", "S", "N", "Br", "I", "H"}

# Load atomic masses from Bartel's masses.json
with open(os.path.join(RAW, "predict-gibbs-energies", "masses.json"), "r", encoding="utf-8") as f:
    ATOMIC_MASSES = json.load(f)


def parse_formula_counts(formula: str) -> dict:
    """Parse chemical formula (supports simple parentheses and floats/ints) into {el: count}."""
    s = formula.strip()
    # Expand single-level parentheses like Ca(OH)2
    while "(" in s:
        m = re.search(r"\(([^()]+)\)(\d*\.?\d*)", s)
        if not m:
            break
        inner, mult_str = m.group(1), m.group(2)
        mult = float(mult_str) if mult_str else 1.0
        inner_counts = parse_formula_counts(inner)
        repl = "".join(f"{el}{cnt * mult:g}" for el, cnt in inner_counts.items())
        s = s[:m.start()] + repl + s[m.end():]
    counts = {}
    for el, num in re.findall(r"([A-Z][a-z]?)(\d*\.?\d*)", s):
        val = float(num) if num else 1.0
        counts[el] = counts.get(el, 0.0) + val
    return counts


def canonical_reduced_formula(counts: dict) -> tuple[str, str, float]:
    """Return (reduced_formula_hill_alpha, chemsys, n_red)."""
    if not counts:
        return "", "", 0.0
    # Convert to integer counts if near integers
    vals = list(counts.values())
    if all(abs(v - round(v)) < 1e-4 for v in vals):
        ivals = [max(1, int(round(v))) for v in vals]
        g = ivals[0]
        for v in ivals[1:]:
            g = math.gcd(g, v)
        red = {el: int(round(counts[el])) // g for el in sorted(counts)}
        n_red = float(sum(red.values()))
        form = "".join(f"{el}{'' if c == 1 else c}" for el, c in red.items())
    else:
        mn = min(vals)
        red = {el: counts[el] / mn for el in sorted(counts)}
        n_red = float(sum(red.values()))
        form = "".join(f"{el}{c:.3g}" for el, c in red.items())
    chemsys = "-".join(sorted(counts.keys()))
    return form, chemsys, n_red


def resample_phdos_to_grid(freqs_cm1: np.ndarray, dos_vals: np.ndarray) -> tuple[np.ndarray, dict]:
    """Bin positive-frequency PhDOS onto shared [0, 2000] cm^-1 grid with unit area sum(g)*dw = 1."""
    freqs = np.asarray(freqs_cm1, dtype=np.float64)
    dos = np.maximum(np.asarray(dos_vals, dtype=np.float64), 0.0)
    order = np.argsort(freqs)
    freqs, dos = freqs[order], dos[order]

    total_area = float(np.trapezoid(dos, freqs)) if len(freqs) > 1 else 0.0
    neg_mask = freqs < -1.0  # exclude tiny numerical noise near 0
    neg_area = float(np.trapezoid(dos[neg_mask], freqs[neg_mask])) if neg_mask.sum() > 1 else 0.0
    imag_frac = neg_area / total_area if total_area > 0 else 0.0

    pos_mask = freqs > 0.0
    pos_area = float(np.trapezoid(dos[pos_mask], freqs[pos_mask])) if pos_mask.sum() > 1 else 0.0
    clip_mask = freqs > F_MAX_CM1
    clip_area = float(np.trapezoid(dos[clip_mask], freqs[clip_mask])) if clip_mask.sum() > 1 else 0.0
    clip_frac = clip_area / pos_area if pos_area > 0 else 0.0

    # Integrate onto uniform bins via fine trapezoidal sub-grid (4 sub-points per bin)
    fine_n = N_BINS * 8
    fine_grid = np.linspace(0.0, F_MAX_CM1, fine_n + 1)
    fine_dos = np.interp(fine_grid, freqs, dos, left=0.0, right=0.0)
    # Average over each bin
    bin_dos = np.zeros(N_BINS, dtype=np.float64)
    step = 8
    for b in range(N_BINS):
        sub_x = fine_grid[b * step : (b + 1) * step + 1]
        sub_y = fine_dos[b * step : (b + 1) * step + 1]
        bin_dos[b] = np.trapezoid(sub_y, sub_x) / DW_CM1

    area = float(np.sum(bin_dos) * DW_CM1)
    if area > 1e-12:
        g_norm = bin_dos / area
    else:
        g_norm = np.zeros(N_BINS, dtype=np.float64)

    # Spectral moments from normalized grid
    weights = g_norm * DW_CM1
    w1 = float(np.sum(weights * BIN_CENTERS))
    w2 = float(np.sqrt(np.sum(weights * (BIN_CENTERS ** 2))))
    cdf = np.cumsum(weights)
    idx99 = int(np.searchsorted(cdf, 0.99))
    w99 = float(BIN_CENTERS[min(idx99, N_BINS - 1)])

    stats = {
        "imag_dos_frac": imag_frac,
        "clipped_dos_frac": clip_frac,
        "w1_cm1": w1,
        "w2_cm1": w2,
        "w99_cm1": w99,
        "raw_max_pos_cm1": float(freqs[dos > 1e-6 * dos.max()].max()) if dos.max() > 0 else 0.0,
    }
    return g_norm.astype(np.float32), stats


def bose_einstein_thermo(g_norm: np.ndarray, temps: list[float]) -> dict:
    """Exact Bose-Einstein quadrature from unit-area normalized PhDOS (3 modes/atom).
    Returns J/(mol-atom) for F, U and J/(K*mol-atom) for S, Cv."""
    p = np.asarray(g_norm, dtype=np.float64) * DW_CM1
    w = BIN_CENTERS  # cm^-1, positive (starts at 6.25 cm^-1)
    out = {}
    for T in temps:
        x = (HC_KB_CM_K * w) / T
        ex_neg = np.exp(-x)
        one_minus = np.maximum(1.0 - ex_neg, 1e-300)
        log1m = np.log(one_minus)
        bose_occ = ex_neg / one_minus  # 1 / (exp(x) - 1)
        F_val = 3.0 * R_GAS * T * float(np.sum(p * (0.5 * x + log1m)))
        U_val = 3.0 * R_GAS * T * float(np.sum(p * (0.5 * x + x * bose_occ)))
        S_val = 3.0 * R_GAS * float(np.sum(p * (x * bose_occ - log1m)))
        Cv_val = 3.0 * R_GAS * float(np.sum(p * (x * x * ex_neg / (one_minus * one_minus))))
        tkey = f"{T:g}"
        out[f"F_be_{tkey}"] = F_val
        out[f"U_be_{tkey}"] = U_val
        out[f"S_be_{tkey}"] = S_val
        out[f"Cv_be_{tkey}"] = Cv_val
    return out


def parse_phonopy_thermal_yaml(txt: str, nsites: int) -> dict:
    """Fast line parser for Phonopy thermal_properties.yaml normalized per atom."""
    zpe = np.nan
    by_t = {}
    cur_t = None
    for line in txt.splitlines():
        ls = line.strip()
        if ls.startswith("zero_point_energy:"):
            zpe = float(ls.split(":", 1)[1].strip()) * 1000.0 / nsites
        elif ls.startswith("- temperature:"):
            cur_t = float(ls.split(":", 1)[1].strip())
            by_t[cur_t] = {}
        elif cur_t is not None and ":" in ls:
            k, v = ls.split(":", 1)
            k = k.strip()
            if k in ("free_energy", "entropy", "heat_capacity", "internal_energy"):
                try:
                    by_t[cur_t][k] = float(v.strip())
                except ValueError:
                    pass
    res = {"zpe_j_mol_atom": zpe}
    for T in TEMPS:
        tkey = f"{T:g}"
        if T in by_t and len(by_t[T]) == 4:
            d = by_t[T]
            res[f"F_{tkey}"] = d["free_energy"] * 1000.0 / nsites
            res[f"U_{tkey}"] = d["internal_energy"] * 1000.0 / nsites
            res[f"S_{tkey}"] = d["entropy"] / nsites
            res[f"Cv_{tkey}"] = d["heat_capacity"] / nsites
        elif abs(T - 298.15) < 1e-6 and 290.0 in by_t and 300.0 in by_t:
            w300 = 0.815
            w290 = 0.185
            d290, d300 = by_t[290.0], by_t[300.0]
            if len(d290) == 4 and len(d300) == 4:
                res[f"F_{tkey}"] = (w290 * d290["free_energy"] + w300 * d300["free_energy"]) * 1000.0 / nsites
                res[f"U_{tkey}"] = (w290 * d290["internal_energy"] + w300 * d300["internal_energy"]) * 1000.0 / nsites
                res[f"S_{tkey}"] = (w290 * d290["entropy"] + w300 * d300["entropy"]) / nsites
                res[f"Cv_{tkey}"] = (w290 * d290["heat_capacity"] + w300 * d300["heat_capacity"]) / nsites
        else:
            res[f"F_{tkey}"] = np.nan
            res[f"U_{tkey}"] = np.nan
            res[f"S_{tkey}"] = np.nan
            res[f"Cv_{tkey}"] = np.nan
    return res


def parse_born_gz(txt: str) -> tuple[float, float, float]:
    """Return (eps_inf_trace_mean, born_z_rms, born_z_max)."""
    lines = [l.strip() for l in txt.splitlines() if l.strip() and not l.strip().startswith("#")]
    if not lines:
        return np.nan, np.nan, np.nan
    eps = [float(x) for x in lines[0].split()]
    eps_mean = (eps[0] + eps[4] + eps[8]) / 3.0 if len(eps) == 9 else np.nan
    z_vals = []
    for l in lines[1:]:
        parts = [float(x) for x in l.split()]
        if len(parts) == 9:
            z_vals.extend(parts)
    if z_vals:
        arr = np.array(z_vals, dtype=np.float64)
        return float(eps_mean), float(np.sqrt(np.mean(arr ** 2))), float(np.max(np.abs(arr)))
    return float(eps_mean), np.nan, np.nan


def parse_incar_gz(txt: str) -> tuple[bool, int]:
    """Return (is_hubbard, ispin)."""
    is_hub = False
    ispin = 1
    for line in txt.splitlines():
        ls = line.split("#")[0].strip()
        if "=" not in ls:
            continue
        k, v = [x.strip().upper() for x in ls.split("=", 1)]
        if k == "LDAU" and ("T" in v):
            is_hub = True
        elif k == "ISPIN":
            try:
                ispin = int(v.split()[0])
            except ValueError:
                pass
    return is_hub, ispin


def avg_atomic_mass(comp_reduced: dict) -> float:
    tot_n = sum(comp_reduced.values())
    if tot_n <= 0:
        return np.nan
    tot_m = 0.0
    for el, cnt in comp_reduced.items():
        if el not in ATOMIC_MASSES:
            return np.nan
        tot_m += cnt * ATOMIC_MASSES[el]
    return tot_m / tot_n


def bartel_gd_sisso_ev_atom(T: float, m_avg: float, v_atom: float) -> float:
    """Exact Bartel et al. (Nat. Commun. 2018) Eq. 2 G^delta_SISSO(T) in eV/atom."""
    if np.isnan(m_avg) or np.isnan(v_atom) or v_atom <= 0 or T <= 0:
        return np.nan
    return (-2.48e-4 * math.log(v_atom) - 8.94e-5 * m_avg / v_atom) * T + 0.181 * math.log(T) - 0.882


def extract_mp_v12():
    print("[1/4] Streaming 6 MP Harmonic Phonon v1.2 tarballs...")
    tar_dir = os.path.join(RAW, "mp_phonon_26413")
    tar_files = sorted(glob.glob(os.path.join(tar_dir, "mp_*.tar")))
    records = []
    phdos_list = []
    poscar_dict = {}
    supercell_dict = {}

    wanted_suffixes = (
        "/06_harmonic_phonons/summary.json.gz",
        "/06_harmonic_phonons/total_dos.dat.gz",
        "/06_harmonic_phonons/thermal_properties.yaml.gz",
        "/06_harmonic_phonons/POSCAR.gz",
        "/06_harmonic_phonons/BORN.gz",
        "/03_static/INCAR.gz",
    )

    for tf_path in tar_files:
        shard_name = os.path.basename(tf_path)
        cache = {}
        with tarfile.open(tf_path, "r") as tf:
            for m in tf:
                if not m.isfile():
                    continue
                for suf in wanted_suffixes:
                    if m.name.endswith(suf):
                        mp_id = m.name.split("/")[0]
                        raw_bytes = tf.extractfile(m).read()
                        cache.setdefault(mp_id, {})[suf] = gzip.decompress(raw_bytes).decode("utf-8", errors="replace")
                        break

        for mp_id in sorted(cache.keys()):
            files = cache[mp_id]
            if "/06_harmonic_phonons/summary.json.gz" not in files:
                continue
            s = json.loads(files["/06_harmonic_phonons/summary.json.gz"])
            nsites = int(s["nsites"])
            comp_red = s["composition_reduced"]
            red_form, chemsys, n_red = canonical_reduced_formula(comp_red)
            vol = float(s["volume"])
            v_atom = vol / nsites
            m_avg = avg_atomic_mass(comp_red)

            # PhDOS
            dos_txt = files.get("/06_harmonic_phonons/total_dos.dat.gz", "")
            freqs_thz, dos_vals = [], []
            for line in dos_txt.splitlines():
                ls = line.strip()
                if not ls or ls.startswith("#"):
                    continue
                parts = ls.split()
                if len(parts) >= 2:
                    freqs_thz.append(float(parts[0]))
                    dos_vals.append(float(parts[1]))
            g_norm, dstats = resample_phdos_to_grid(np.array(freqs_thz) * THZ_TO_CM1, np.array(dos_vals))
            be_th = bose_einstein_thermo(g_norm, TEMPS)

            # Phonopy thermal YAML
            th_txt = files.get("/06_harmonic_phonons/thermal_properties.yaml.gz", "")
            th_dict = parse_phonopy_thermal_yaml(th_txt, nsites)

            # BORN & INCAR
            born_txt = files.get("/06_harmonic_phonons/BORN.gz", "")
            eps_mean, born_rms, born_max = parse_born_gz(born_txt) if born_txt else (np.nan, np.nan, np.nan)
            incar_txt = files.get("/03_static/INCAR.gz", "")
            is_hub, ispin = parse_incar_gz(incar_txt) if incar_txt else (False, 1)

            els = list(s["elements"])
            has_mag_el = any(e in MAGNETIC_ELEMENTS for e in els)

            row = {
                "mp_id": mp_id,
                "shard": shard_name,
                "is_high_id_ood": shard_name == "mp_2229945-3347425.tar",
                "formula_pretty": s["formula_pretty"],
                "reduced_formula": red_form,
                "chemsys": chemsys,
                "elements_json": json.dumps(els),
                "nelements": int(s["nelements"]),
                "nsites": nsites,
                "n_red": n_red,
                "nsites_supercell": int(s["nsites_supercell"]),
                "volume": vol,
                "v_atom": v_atom,
                "density": float(s["density"]),
                "m_avg": m_avg,
                "sg_number": int(s["symmetry"]["number"]),
                "crystal_system": s["symmetry"]["crystal_system"],
                "e_above_hull": float(s["e_above_hull"]) if s["e_above_hull"] is not None else np.nan,
                "pheasy_fit_rmse": float(s["pheasy_fit_rmse"]),
                "pheasy_fit_route": s["pheasy_fit_route"],
                "min_freq_thz": float(s["min_frequency"]),
                "max_freq_thz": float(s["max_frequency"]),
                "max_freq_cm1": float(s["max_frequency"]) * THZ_TO_CM1,
                "has_nac": bool(s["has_nac"]),
                "no_nac_reason": s["no_nac_reason"],
                "has_imaginary_modes": bool(s["has_imaginary_modes"]),
                "predicted_phonon_stable": bool(s["predicted_phonon_stable"]),
                "phonon_stability_class": s["phonon_stability_class"],
                "debye_temperature": float(s["debye_temperature"]) if s["debye_temperature"] is not None else np.nan,
                "eps_inf_mean": eps_mean,
                "born_z_rms": born_rms,
                "born_z_max": born_max,
                "is_hubbard": is_hub,
                "ispin": ispin,
                "has_mag_el": has_mag_el,
                "is_mag_or_hub": bool(is_hub or (ispin == 2 and has_mag_el)),
            }
            row.update(dstats)
            row.update(th_dict)
            row.update(be_th)
            # Harmonic G_delta(T) = F_vib(T) - U_vib(298.15 K)
            u298 = row["U_298.15"]
            for T in [300.0, 500.0, 800.0, 1000.0]:
                tk = f"{T:g}"
                row[f"Gd_harm_{tk}"] = row[f"F_{tk}"] - u298
                row[f"Gd_sisso_{tk}"] = bartel_gd_sisso_ev_atom(T, m_avg, v_atom) * J_PER_EV

            records.append(row)
            phdos_list.append(g_norm)
            if "/06_harmonic_phonons/POSCAR.gz" in files:
                poscar_dict[mp_id] = files["/06_harmonic_phonons/POSCAR.gz"]
            supercell_dict[mp_id] = s["supercell_matrix"]

        print(f"  parsed {shard_name}: {len(cache)} crystals")

    df = pd.DataFrame(records)
    phdos_arr = np.stack(phdos_list, axis=0)

    # Bose-Einstein self-consistency audit on real_frequencies
    rf = df[df["phonon_stability_class"] == "real_frequencies"].dropna(subset=["S_300", "S_be_300"])
    s_be_mae = float(np.mean(np.abs(rf["S_300"] - rf["S_be_300"])))
    s_be_med = float(np.median(np.abs(rf["S_300"] - rf["S_be_300"])))
    f_be_mae = float(np.mean(np.abs(rf["F_300"] - rf["F_be_300"]))) / 96.485332
    print(f"  MP v1.2 total={len(df)} (dev={(~df.is_high_id_ood).sum()}, high_id_ood={df.is_high_id_ood.sum()})")
    print(f"  Stability classes: {df['phonon_stability_class'].value_counts().to_dict()}")
    print(f"  Crystals with max_freq > 2000 cm^-1: {(df['max_freq_cm1'] > 2000).sum()} (max={df['max_freq_cm1'].max():.1f} cm^-1)")
    print(f"  BE quadrature vs Phonopy YAML (N={len(rf)} real_freq): S(300K) MAE={s_be_mae:.3f}, MedAE={s_be_med:.3f} J/(K*mol-atom); F(300K) MAE={f_be_mae:.3f} meV/atom")

    df.to_csv(os.path.join(PROC, "mp_v12_meta.csv"), index=False)
    np.savez_compressed(
        os.path.join(PROC, "mp_v12_2102.npz"),
        mp_ids=df["mp_id"].to_numpy(dtype=str),
        bin_centers_cm1=BIN_CENTERS.astype(np.float32),
        phdos=phdos_arr,
    )
    with gzip.open(os.path.join(PROC, "mp_v12_poscars.json.gz"), "wt", encoding="utf-8") as f:
        json.dump({"poscars": poscar_dict, "supercell_matrices": supercell_dict}, f)
    return df, phdos_arr


def extract_petretto():
    print("\n[2/4] Extracting Petretto 2018 ABINIT-DFPT (1,521 crystals)...")
    tar_path = os.path.join(RAW, "petretto_dfpt_2018", "phonon.tar.bz2")
    records = []
    phdos_list = []
    cifs = {}

    with tarfile.open(tar_path, "r:bz2") as tf:
        for m in tf:
            if not (m.isfile() and m.name.endswith(".json")):
                continue
            obj = json.loads(tf.extractfile(m).read().decode("utf-8"))
            meta = obj["metadata"]
            mp_id = meta["material_id"]
            formula = meta["formula"]
            nsites = int(meta["nsites"])
            counts = parse_formula_counts(formula)
            red_form, chemsys, n_red = canonical_reduced_formula(counts)

            ph = obj["phonon"]
            g_norm, dstats = resample_phdos_to_grid(ph["dos_frequencies"], ph["ph_dos"])
            be_th = bose_einstein_thermo(g_norm, TEMPS)

            th = obj.get("thermo", {})
            has_thermo = isinstance(th, dict) and ("temperature" in th) and len(th["temperature"]) > 0
            row = {
                "mp_id": mp_id,
                "formula": formula,
                "reduced_formula": red_form,
                "chemsys": chemsys,
                "nsites": nsites,
                "n_red": n_red,
                "has_neg_fr": bool(obj.get("flags", {}).get("has_neg_fr", False)),
                "has_thermo": has_thermo,
            }
            if has_thermo:
                t_list = th["temperature"]
                t_map = {float(t): i for i, t in enumerate(t_list)}
                for T in TEMPS:
                    tk = f"{T:g}"
                    if T in t_map:
                        idx = t_map[T]
                        row[f"F_{tk}"] = float(th["helmholtz_energy"][idx]) / n_red
                        row[f"U_{tk}"] = float(th["internal"][idx]) / n_red
                        row[f"S_{tk}"] = float(th["entropy"][idx]) / n_red
                        row[f"Cv_{tk}"] = float(th["C_v"][idx]) / n_red
                    elif abs(T - 298.15) < 1e-6 and 295.0 in t_map and 300.0 in t_map:
                        i1, i2 = t_map[295.0], t_map[300.0]
                        w2, w1 = 0.63, 0.37
                        row[f"F_{tk}"] = (w1 * th["helmholtz_energy"][i1] + w2 * th["helmholtz_energy"][i2]) / n_red
                        row[f"U_{tk}"] = (w1 * th["internal"][i1] + w2 * th["internal"][i2]) / n_red
                        row[f"S_{tk}"] = (w1 * th["entropy"][i1] + w2 * th["entropy"][i2]) / n_red
                        row[f"Cv_{tk}"] = (w1 * th["C_v"][i1] + w2 * th["C_v"][i2]) / n_red
                    else:
                        row[f"F_{tk}"] = np.nan
                        row[f"U_{tk}"] = np.nan
                        row[f"S_{tk}"] = np.nan
                        row[f"Cv_{tk}"] = np.nan
            else:
                for T in TEMPS:
                    tk = f"{T:g}"
                    row[f"F_{tk}"] = np.nan
                    row[f"U_{tk}"] = np.nan
                    row[f"S_{tk}"] = np.nan
                    row[f"Cv_{tk}"] = np.nan

            row.update(dstats)
            row.update(be_th)
            records.append(row)
            phdos_list.append(g_norm)
            if "structure" in meta:
                cifs[mp_id] = meta["structure"]

    df_pet = pd.DataFrame(records)
    phdos_pet = np.stack(phdos_list, axis=0)
    print(f"  Petretto total={len(df_pet)}, has_thermo={df_pet['has_thermo'].sum()}, has_neg_fr={df_pet['has_neg_fr'].sum()}")

    df_pet.to_csv(os.path.join(PROC, "petretto_meta.csv"), index=False)
    np.savez_compressed(
        os.path.join(PROC, "petretto_1521.npz"),
        mp_ids=df_pet["mp_id"].to_numpy(dtype=str),
        bin_centers_cm1=BIN_CENTERS.astype(np.float32),
        phdos=phdos_pet,
    )
    with gzip.open(os.path.join(PROC, "petretto_cifs.json.gz"), "wt", encoding="utf-8") as f:
        json.dump(cifs, f)
    return df_pet, phdos_pet


def index_loew_pbe():
    print("\n[3/4] Indexing Han and Cheng archive (Cheng23 subset) PBE Phonopy benchmark (3,009 crystals)...")
    p = os.path.join(RAW, "phonon_umlip_15298435", "phonon_benchmark_database.tar.gz")
    entries = {}
    with tarfile.open(p, "r:gz") as tf:
        for m in tf:
            parts = m.name.split("/")
            if len(parts) >= 2 and parts[1].startswith("mp-"):
                folder = parts[1]
                mm = re.match(r"(mp-\d+)", folder)
                if mm:
                    mp_id = mm.group(1)
                    ent = entries.setdefault(mp_id, {"mp_id": mp_id, "folder": folder, "has_born": False})
                    if m.name.endswith("/BORN"):
                        ent["has_born"] = True
    df_loew = pd.DataFrame(list(entries.values())).sort_values("mp_id").reset_index(drop=True)
    df_loew.to_csv(os.path.join(PROC, "loew_pbe_index.csv"), index=False)
    print(f"  Han and Cheng benchmark unique mp_ids={len(df_loew)}, has_born={df_loew['has_born'].sum()}")
    return df_loew


def parse_and_match_nist_janaf(df_mp: pd.DataFrame, df_pet: pd.DataFrame, df_loew: pd.DataFrame):
    print("\n[4/4] Parsing NIST-JANAF (cr) crystalline solids & aligning with MP v1.2 / Bartel MOESM4...")
    janaf_dir = os.path.join(RAW, "nist_janaf_py", "src", "janaf", "data")
    bartel_csv = os.path.join(ROOT, "literature", "si", "Bartel_2018_SupplementaryData1_FactSage.csv")
    df_bartel = pd.read_csv(bartel_csv)
    bartel_by_red = {}
    for _, r in df_bartel.iterrows():
        c = parse_formula_counts(str(r["formula"]))
        rf, _, _ = canonical_reduced_formula(c)
        # Prefer FactSage entries over PhononDB
        if rf not in bartel_by_red or "FactSage" in str(r["source"]):
            bartel_by_red[rf] = {
                "bartel_mp_id": str(r["MP_ID"]).strip(),
                "bartel_source": str(r["source"]),
                "bartel_sg": int(r["sg"]),
                "bartel_is_train": int(r["is_train"]),
            }

    candidates_by_red = {}
    for path in sorted(glob.glob(os.path.join(janaf_dir, "*.txt"))):
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            lines = f.read().splitlines()
        if len(lines) < 4:
            continue
        header = lines[0]
        parts_h = header.split("\t")
        if len(parts_h) < 2:
            continue
        desc = parts_h[0].strip()
        ftag = parts_h[1].strip()
        # Keep ONLY crystalline solids ending with (cr) (exclude (g), (l), (cr,l), ions, glassy/amorphous)
        if not ftag.endswith("(cr)"):
            continue
        if any(bad in desc.lower() for bad in ["glass", "amorphous", "vitreous", "liquid", "ion"]):
            continue
        f_raw = ftag[:-4].strip()
        if "+" in f_raw or "-" in f_raw or "," in f_raw or " " in f_raw:
            continue
        counts = parse_formula_counts(f_raw)
        if not counts or any(el not in ATOMIC_MASSES for el in counts):
            continue
        n_janaf = float(sum(counts.values()))
        red_form, chemsys, _ = canonical_reduced_formula(counts)

        # Parse table rows
        t_rows = {}
        for line in lines[2:]:
            cols = line.split("\t")
            if len(cols) < 5:
                continue
            try:
                T_val = float(cols[0].strip())
            except ValueError:
                continue
            def _flt(s):
                s = s.strip()
                if not s or "inf" in s.lower() or "nan" in s.lower():
                    return np.nan
                try:
                    return float(s)
                except ValueError:
                    return np.nan
            cp = _flt(cols[1])
            ent = _flt(cols[2])
            fef = _flt(cols[3])  # -[G - H(Tr)] / T in J/(K*mol-formula)
            h_diff = _flt(cols[4])  # kJ/(mol-formula)
            dfg = _flt(cols[6]) if len(cols) > 6 else np.nan
            if not np.isnan(ent):
                t_rows[T_val] = {"Cp": cp, "S": ent, "fef": fef, "H_diff": h_diff, "dfG": dfg}

        if 298.15 not in t_rows and 300.0 not in t_rows:
            continue

        t298 = t_rows.get(298.15, t_rows.get(300.0))
        dfg298 = t298["dfG"]
        entry = {
            "janaf_file": os.path.basename(path),
            "janaf_desc": desc,
            "janaf_formula": f_raw,
            "n_atoms_janaf": n_janaf,
            "reduced_formula": red_form,
            "chemsys": chemsys,
            "dfg298_per_atom": dfg298 / n_janaf if not np.isnan(dfg298) else np.inf,
            "t_rows": t_rows,
        }
        candidates_by_red.setdefault(red_form, []).append(entry)

    # Select ground-state (cr) polymorph per reduced_formula: lowest dfG(298.15 K) per atom
    # (Also retain Diamond explicitly for C mp-66 if present)
    selected_janaf = []
    for red_form, cands in sorted(candidates_by_red.items()):
        cands_sorted = sorted(cands, key=lambda x: (x["dfg298_per_atom"], "alpha" not in x["janaf_desc"].lower(), x["janaf_file"]))
        best = cands_sorted[0]
        selected_janaf.append((red_form, best, None))
        if red_form == "C":
            for c in cands_sorted:
                if "diamond" in c["janaf_desc"].lower():
                    selected_janaf.append(("C_diamond", c, "mp-66"))
                    break

    # Build MP v1.2 lookup by mp_id and by reduced_formula (lowest e_above_hull)
    mp_by_id = {r["mp_id"]: r for _, r in df_mp.iterrows()}
    mp_by_red = {}
    for _, r in df_mp.sort_values(["e_above_hull", "mp_id"], na_position="last").iterrows():
        rf = r["reduced_formula"]
        mp_by_red.setdefault(rf, []).append(r)

    pet_ids = set(df_pet["mp_id"])
    loew_ids = set(df_loew["mp_id"])

    matched_rows = []
    for key, j, forced_mp_id in selected_janaf:
        rf = j["reduced_formula"]
        n_j = j["n_atoms_janaf"]
        tr = j["t_rows"]

        mp_match = None
        match_method = None
        if forced_mp_id and forced_mp_id in mp_by_id:
            mp_match = mp_by_id[forced_mp_id]
            match_method = "explicit_polymorph"
        elif rf in bartel_by_red and bartel_by_red[rf]["bartel_mp_id"] in mp_by_id:
            mp_match = mp_by_id[bartel_by_red[rf]["bartel_mp_id"]]
            match_method = "bartel_moesm4_exact_mpid"
        elif rf in mp_by_red:
            cand = mp_by_red[rf][0]
            if np.isnan(cand["e_above_hull"]) or cand["e_above_hull"] <= 0.05:
                mp_match = cand
                match_method = "mp_lowest_ehull"

        if mp_match is None:
            continue

        row = {
            "mp_id": mp_match["mp_id"],
            "reduced_formula": rf,
            "chemsys": j["chemsys"],
            "janaf_file": j["janaf_file"],
            "janaf_desc": j["janaf_desc"],
            "janaf_formula": j["janaf_formula"],
            "n_atoms_janaf": n_j,
            "match_method": match_method,
            "in_bartel": rf in bartel_by_red,
            "in_petretto": mp_match["mp_id"] in pet_ids,
            "in_loew": mp_match["mp_id"] in loew_ids,
            "is_mag_or_hub": bool(mp_match["is_mag_or_hub"]),
            "phonon_stability_class": mp_match["phonon_stability_class"],
            "e_above_hull": float(mp_match["e_above_hull"]),
        }
        for T in [298.15, 300.0, 500.0, 800.0, 1000.0]:
            tk = f"{T:g}"
            if T in tr:
                row[f"S_exp_{tk}"] = tr[T]["S"] / n_j
                row[f"Cp_exp_{tk}"] = tr[T]["Cp"] / n_j
                row[f"Gd_exp_{tk}"] = -T * tr[T]["fef"] / n_j if not np.isnan(tr[T]["fef"]) else np.nan
            else:
                row[f"S_exp_{tk}"] = np.nan
                row[f"Cp_exp_{tk}"] = np.nan
                row[f"Gd_exp_{tk}"] = np.nan
            # Copy MP DFT & Bartel SISSO values for direct comparison
            if T in [300.0, 500.0, 800.0, 1000.0]:
                row[f"S_mp_{tk}"] = float(mp_match[f"S_{tk}"])
                row[f"Cv_mp_{tk}"] = float(mp_match[f"Cv_{tk}"])
                row[f"Gd_mp_{tk}"] = float(mp_match[f"Gd_harm_{tk}"])
                row[f"Gd_sisso_{tk}"] = float(mp_match[f"Gd_sisso_{tk}"])
            elif abs(T - 298.15) < 1e-6:
                row["S_mp_298.15"] = float(mp_match["S_298.15"])
                row["Cv_mp_298.15"] = float(mp_match["Cv_298.15"])

        matched_rows.append(row)

    df_janaf = pd.DataFrame(matched_rows).drop_duplicates(subset=["mp_id"]).reset_index(drop=True)
    df_janaf.to_csv(os.path.join(PROC, "nist_janaf_matched.csv"), index=False)

    # Parity checks
    valid_all = df_janaf.dropna(subset=["S_exp_300", "S_mp_300"])
    valid_nm = valid_all[(~valid_all["is_mag_or_hub"]) & (valid_all["phonon_stability_class"] == "real_frequencies")]
    valid_mag = valid_all[(valid_all["is_mag_or_hub"]) & (valid_all["phonon_stability_class"] == "real_frequencies")]

    print(f"  NIST-JANAF (cr) matched to MP v1.2: N={len(df_janaf)} unique crystals (valid S_300={len(valid_all)}, non-mag real_freq={len(valid_nm)}, mag/hub real_freq={len(valid_mag)})")
    print(f"  Match methods: {df_janaf['match_method'].value_counts().to_dict()}")
    if len(valid_nm) > 0:
        s_diff = np.abs(valid_nm["S_mp_300"] - valid_nm["S_exp_300"])
        gd300_mp = np.abs(valid_nm["Gd_mp_300"] - valid_nm["Gd_exp_300"]) / 96.485332
        gd300_sisso = np.abs(valid_nm["Gd_sisso_300"] - valid_nm["Gd_exp_300"]) / 96.485332
        v500 = valid_nm.dropna(subset=["Gd_exp_500", "Gd_mp_500"])
        gd500_mp = np.abs(v500["Gd_mp_500"] - v500["Gd_exp_500"]) / 96.485332
        gd500_sisso = np.abs(v500["Gd_sisso_500"] - v500["Gd_exp_500"]) / 96.485332
        print(f"  [GATE CHECK 2 - Non-Mag Real-Freq NIST-JANAF (N={len(valid_nm)})]:")
        print(f"    DFT vs Exp S(300K): MedAE={np.median(s_diff):.3f}, MAE={np.mean(s_diff):.3f} J/(K*mol-atom)")
        print(f"    G_delta(300K) MAE: DFT={np.mean(gd300_mp):.2f} meV/atom vs Bartel-SISSO={np.mean(gd300_sisso):.2f} meV/atom")
        print(f"    G_delta(500K) MAE (N={len(v500)}): DFT={np.mean(gd500_mp):.2f} meV/atom vs Bartel-SISSO={np.mean(gd500_sisso):.2f} meV/atom")
    if len(valid_mag) > 0:
        s_bias_mag = np.mean(valid_mag["S_mp_300"] - valid_mag["S_exp_300"])
        print(f"  [Magnetic/Hubbard Real-Freq (N={len(valid_mag)})]: DFT-Exp S(300K) bias={s_bias_mag:+.2f} J/(K*mol-atom) (expected negative due to S_mag)")

    # Show 8 spot-check classic crystals (e.g. C, MgO, Al2O3, SiO2, NaCl, etc.)
    spot = valid_nm[valid_nm["reduced_formula"].isin(["C", "MgO", "Al2O3", "O2Si", "ClNa", "CaO", "Si", "Al", "Cu", "O2Ti"])]
    if len(spot) > 0:
        print("  Spot-check crystals (DFT vs NIST-JANAF):")
        for _, r in spot.head(10).iterrows():
            print(f"    {r['mp_id']:9s} {r['reduced_formula']:8s} ({r['janaf_desc'][:26]:26s}): S300 DFT={r['S_mp_300']:6.2f} vs Exp={r['S_exp_300']:6.2f} | Gd500 DFT={r['Gd_mp_500']/96.485:7.1f} vs Exp={r['Gd_exp_500']/96.485:7.1f} meV/at")

    return df_janaf


def verify_mp_petretto_parity(df_mp: pd.DataFrame, phdos_mp: np.ndarray, df_pet: pd.DataFrame, phdos_pet: np.ndarray):
    print("\n=== [GATE CHECK 1] MP v1.2 (VASP-PBEsol) vs Petretto 2018 (ABINIT-DFPT) Parity ===")
    m = df_mp.merge(df_pet, on="mp_id", suffixes=("_mp", "_pet"))
    mp_idx = {mid: i for i, mid in enumerate(df_mp["mp_id"])}
    pet_idx = {mid: i for i, mid in enumerate(df_pet["mp_id"])}

    wd1_list = []
    for mid in m["mp_id"]:
        cdf1 = np.cumsum(phdos_mp[mp_idx[mid]] * DW_CM1)
        cdf2 = np.cumsum(phdos_pet[pet_idx[mid]] * DW_CM1)
        wd1_list.append(float(np.sum(np.abs(cdf1 - cdf2)) * DW_CM1))
    m["phdos_wd1_cm1"] = wd1_list

    rf = m[(m["phonon_stability_class"] == "real_frequencies") & (m["has_thermo"])].dropna(subset=["S_300_mp", "S_300_pet"])
    s_diff = np.abs(rf["S_300_mp"] - rf["S_300_pet"])
    f_diff = np.abs(rf["F_300_mp"] - rf["F_300_pet"]) / 96.485332
    w1_diff = np.abs(rf["w1_cm1_mp"] - rf["w1_cm1_pet"])
    print(f"  Total overlap MP ∩ Petretto: N={len(m)}, real_freq + thermo valid: N={len(rf)}")
    print(f"  S(300K): MedAE={np.median(s_diff):.3f}, MAE={np.mean(s_diff):.3f} J/(K*mol-atom), bias(MP-Pet)={np.mean(rf['S_300_mp']-rf['S_300_pet']):+.3f}")
    print(f"  F(300K): MedAE={np.median(f_diff):.3f}, MAE={np.mean(f_diff):.3f} meV/atom")
    print(f"  PhDOS WD1: Med={np.median(rf['phdos_wd1_cm1']):.2f}, Mean={np.mean(rf['phdos_wd1_cm1']):.2f} cm^-1; w1 MAE={np.mean(w1_diff):.2f} cm^-1")
    rf[["mp_id", "formula_pretty", "chemsys_mp", "S_300_mp", "S_300_pet", "F_300_mp", "F_300_pet", "w1_cm1_mp", "w1_cm1_pet", "phdos_wd1_cm1"]].to_csv(
        os.path.join(AUDIT, "mp_vs_petretto_parity.csv"), index=False
    )
    return float(np.median(s_diff))


def freeze_splits(df_mp: pd.DataFrame):
    print("\n=== Freezing 4 Leak-Free Evaluation Splits ===")
    dev = df_mp[~df_mp["is_high_id_ood"]].reset_index(drop=True)
    ood = df_mp[df_mp["is_high_id_ood"]].reset_index(drop=True)

    # Compute element frequencies on dev pool for rarest-element grouping
    el_counts = Counter()
    for ejs in dev["elements_json"]:
        for el in json.loads(ejs):
            el_counts[el] += 1

    def primary_element(ejs: str) -> str:
        els = json.loads(ejs)
        non_an = [e for e in els if e not in UBIQUITOUS_ANIONS]
        pool = non_an if non_an else els
        return min(pool, key=lambda e: (el_counts[e], e))

    dev_primary = dev["elements_json"].apply(primary_element).to_numpy()
    dev_ids = dev["mp_id"].to_numpy()
    dev_chemsys = dev["chemsys"].to_numpy()

    # 1. Random 5-fold
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    random_folds = {}
    for fi, (tr, te) in enumerate(kf.split(dev_ids)):
        random_folds[f"fold_{fi}"] = {"train": dev_ids[tr].tolist(), "test": dev_ids[te].tolist()}

    # 2. Chemsys GroupKFold
    gkf_cs = GroupKFold(n_splits=5)
    chemsys_folds = {}
    for fi, (tr, te) in enumerate(gkf_cs.split(dev_ids, groups=dev_chemsys)):
        tr_cs = set(dev_chemsys[tr])
        te_cs = set(dev_chemsys[te])
        assert len(tr_cs & te_cs) == 0, "Chemsys leakage detected!"
        chemsys_folds[f"fold_{fi}"] = {"train": dev_ids[tr].tolist(), "test": dev_ids[te].tolist()}

    # 3. Unseen Primary Element GroupKFold
    gkf_el = GroupKFold(n_splits=5)
    elem_folds = {}
    for fi, (tr, te) in enumerate(gkf_el.split(dev_ids, groups=dev_primary)):
        tr_el = set(dev_primary[tr])
        te_el = set(dev_primary[te])
        assert len(tr_el & te_el) == 0, "Primary element leakage detected!"
        elem_folds[f"fold_{fi}"] = {
            "train": dev_ids[tr].tolist(),
            "test": dev_ids[te].tolist(),
            "test_primary_elements": sorted(te_el),
        }

    # 4. High-ID Temporal OOD (remove any dev crystal whose chemsys overlaps OOD)
    ood_chemsys = set(ood["chemsys"])
    clean_dev_mask = ~dev["chemsys"].isin(ood_chemsys)
    removed_overlap = int((~clean_dev_mask).sum())
    high_id_split = {
        "train": dev.loc[clean_dev_mask, "mp_id"].tolist(),
        "test": ood["mp_id"].tolist(),
        "removed_chemsys_overlap_from_train": removed_overlap,
    }
    assert len(set(dev.loc[clean_dev_mask, "chemsys"]) & ood_chemsys) == 0

    splits = {
        "seed": 42,
        "dev_count": int(len(dev)),
        "high_id_ood_count": int(len(ood)),
        "protocol_random_5fold": random_folds,
        "protocol_chemsys_5fold": chemsys_folds,
        "protocol_unseen_element_5fold": elem_folds,
        "protocol_high_id_ood": high_id_split,
    }
    out_path = os.path.join(PROC, "splits_frozen_v1.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(splits, f, indent=2)
    print(f"  Saved frozen splits -> {out_path}")
    print(f"  Dev={len(dev)}, High-ID OOD={len(ood)} (train after chemsys scrub={len(high_id_split['train'])}, removed={removed_overlap})")
    print(f"  Fold-0 sizes: random={len(random_folds['fold_0']['test'])}, chemsys={len(chemsys_folds['fold_0']['test'])}, unseen_el={len(elem_folds['fold_0']['test'])}")
    return splits


if __name__ == "__main__":
    df_mp, phdos_mp = extract_mp_v12()
    df_pet, phdos_pet = extract_petretto()
    df_loew = index_loew_pbe()
    s_pet_med = verify_mp_petretto_parity(df_mp, phdos_mp, df_pet, phdos_pet)
    df_janaf = parse_and_match_nist_janaf(df_mp, df_pet, df_loew)
    freeze_splits(df_mp)
    print("\nALL STEP 2 EXTRACTIONS & AUDITS COMPLETE.")
