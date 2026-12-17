"""Read the processed reference data for the external comparisons."""

from pathlib import Path
import numpy as np
import pandas as pd

EX = Path(__file__).resolve().parents[1] / "results/external"


def reference(name, j_per_mev):
    with np.load(EX / (name + ".npz"), allow_pickle=False) as z:
        table = pd.DataFrame(index=z["mp_ids"])
        for t in (300, 500, 800):
            table[f"F_{t}"] = z[f"F{t}"] * j_per_mev
            table[f"S_{t}"] = z[f"S{t}"]
        if "imag_dos_frac" in z:
            table["imag_dos_frac"] = z["imag_dos_frac"]
        dos = np.diff(z["cdf"], axis=1, prepend=0.0) / 12.5
    return table, dict(zip(table.index, dos, strict=True))


def janaf_means(bb):
    errors = pd.read_csv(EX / f"janaf_errors_{bb}.csv")
    sums = errors[errors.group != "element"].groupby("metric").sum(numeric_only=True)
    for key in ("SDN_Scale_Wide", "SDN_Full", "SDN_Moment", "SDN_Moment_SpecAux"):
        means = sums[key] / sums["n"]
        yield dict(
            potential=bb,
            model=key,
            N_300=int(sums.at["G300", "n"]),
            S300_mae=means["S300"],
            Gd300_mae=means["G300"],
            Gd500_mae=means["G500"],
            Gd800_mae=means["G800"],
        )
