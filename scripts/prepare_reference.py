"""Build compact evaluation inputs from processed sources in a research checkout."""

from pathlib import Path
import argparse

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
PROCESSED = ROOT / "data/processed"
SPECTRA = RESULTS / "stage2_deepening"
NEURAL = RESULTS / "stage2_neural_moment_control"
PROBE = RESULTS / "stage1_probe"
R = 8.31446261815324
HC_K = 1.4387768775039337
J_PER_MEV = 96.48533212331001


def external(dest, name, ids, path, table):
    ref = pd.read_csv(table).set_index("mp_id")
    if not ref.index.is_unique:
        raise ValueError(f"Repeated identifiers in {table}")
    with np.load(path, allow_pickle=True) as source:
        index = {str(m): i for i, m in enumerate(source["mp_ids"])}
        mid = [m for m in ids if m in index and m in ref.index and np.isfinite(ref.at[m, "S_300"])]
        g = source["phdos"][[index[m] for m in mid]].astype(float)
    ref = ref.loc[mid]
    data = dict(mp_ids=np.array(mid, dtype=str), cdf=np.cumsum(g * 12.5, axis=1))
    if name == "han_cheng":
        data["imag_dos_frac"] = ref.imag_dos_frac.to_numpy(float)
    for t in (300, 500, 800):
        data[f"F{t}"] = ref[f"F_{t}"].to_numpy(float) / J_PER_MEV
        data[f"S{t}"] = ref[f"S_{t}"].to_numpy(float)
    np.savez_compressed(dest / f"{name}.npz", **data)


def thermal(w, t):
    x = HC_K * w / t
    log = np.log(-np.expm1(-x))
    gd = 3 * R * (t * log - HC_K * w / np.expm1(HC_K * w / 298.15)) / J_PER_MEV
    return {f"G{t}": gd, f"S{t}": 3 * R * (x / np.expm1(x) - log)}


def janaf(dest, meta, bb):
    """Store absolute errors grouped by system. Do not package the JANAF tables."""
    j = pd.read_csv(PROCESSED / "nist_janaf_matched.csv").set_index("mp_id")
    z = np.load(SPECTRA / f"deepening_janaf_{bb}.npz", allow_pickle=False)
    neural = np.load(NEURAL / f"neural_moment_janaf_{bb}.npz", allow_pickle=False)
    ids = z["mp_ids"]
    np.testing.assert_array_equal(ids, neural["mp_ids"])
    sub = j.loc[ids]
    keep = (~sub.is_mag_or_hub.astype(bool)) & (sub.phonon_stability_class == "real_frequencies")
    keep &= np.isfinite(sub.S_exp_300) & np.isfinite(sub.Gd_exp_300)
    compound = meta.loc[ids].nelements >= 2
    exact = sub.in_bartel.astype(bool) & (sub.match_method == "bartel_moesm4_exact_mpid")
    group = np.where(~compound, "element", np.where(exact, "exact", "other"))
    rows = []
    for t in (300, 500, 800):
        values = thermal(z["bin_centers_cm1"].astype(float), t)
        target = {
            f"G{t}": sub[f"Gd_exp_{t}"].to_numpy(float) / J_PER_MEV,
            f"S{t}": sub[f"S_exp_{t}"].to_numpy(float),
        }
        for metric, kernel in values.items():
            frame = pd.DataFrame({"system": sub.chemsys, "group": group})
            for key in ("raw", "lin", "SDN_Scale_Wide", "SDN_Full"):
                g = z[f"g_{key}"].astype(float)
                frame[key] = np.abs((g @ kernel) / g.sum(axis=1) - target[metric])
            for key in ("SDN_Moment", "SDN_Moment_SpecAux"):
                w = np.stack([neural[f"w_{side}_{key}"] for side in ("minus", "plus")], axis=1)
                frame[key] = np.abs(
                    thermal(w.astype(float), t)[metric].mean(axis=1) - target[metric]
                )
            frame["n"] = 1
            part = frame[keep & np.isfinite(target[metric])].groupby(["system", "group"]).sum()
            rows.append(part.reset_index().assign(metric=metric))
    pd.concat(rows, ignore_index=True).to_csv(
        dest / f"janaf_errors_{bb}.csv", index=False, lineterminator="\n"
    )
    z.close()
    neural.close()


def main(dest):
    dest.mkdir(parents=True, exist_ok=True)
    meta = pd.read_csv(PROCESSED / "mp_v12_meta.csv").set_index("mp_id")
    with np.load(SPECTRA / "deepening_chemsys_chgnet.npz", allow_pickle=False) as z:
        ids = z["mp_ids"].astype(str)
    data = dict(mp_ids=ids, has_nac=meta.loc[ids].has_nac.to_numpy(bool))
    for t in (300, 500, 800):
        data[f"F{t}"] = meta.loc[ids, f"F_{t}"].to_numpy(float) / J_PER_MEV
        data[f"S{t}"] = meta.loc[ids, f"S_{t}"].to_numpy(float)
    np.savez_compressed(dest / "mp_phonopy.npz", **data)
    external(dest, "han_cheng", ids, PROBE / "loew_pbe_phdos.npz", PROBE / "loew_pbe_computed.csv")
    external(
        dest, "petretto", ids, PROCESSED / "petretto_1521.npz", PROCESSED / "petretto_meta.csv"
    )
    for bb in ("chgnet", "mace_mp0", "mace_mpa0"):
        janaf(dest, meta, bb)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    main(parser.parse_args().destination)
