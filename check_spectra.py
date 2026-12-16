"""Recompute spectral swaps and two-point compression from the archived spectra."""

import csv
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parent / "results" / "stage2_deepening"
R = 8.31446261815324
HC_OVER_K = 1.4387768775039337  # K cm
J_PER_MOL_PER_MEV = 96.48533212331001


def probability(density):
    p = density.astype(float)
    return p / p.sum(axis=1, keepdims=True)


def thermal_properties(p, w, temperature):
    """Return free energy in meV/atom and entropy in J/(mol of atoms K)."""
    x = HC_OVER_K * w / temperature
    log_term = np.log(-np.expm1(-x))
    free_energy = (3 * R * temperature / J_PER_MOL_PER_MEV) * np.sum(
        p * (x / 2 + log_term), axis=1
    )
    entropy = 3 * R * np.sum(p * (x / np.expm1(x) - log_term), axis=1)
    return {"Fvib": free_energy, "Svib": entropy}


def interval(values, systems, seed):
    """Sample entire chemical systems, retaining the weight of each crystal."""
    _, group = np.unique(systems, return_inverse=True)
    counts = np.bincount(group)
    totals = np.bincount(group, weights=values)
    rng = np.random.default_rng(seed)
    draws = np.empty(10000)
    for start in range(0, len(draws), 250):
        index = rng.integers(len(counts), size=(250, len(counts)))
        draws[start:start + 250] = totals[index].sum(1) / counts[index].sum(1)
    return np.percentile(draws, [2.5, 97.5])


def swap(data, expected):
    mask = data["real_frequencies"]
    groups = data["chemsys"][mask]
    w = data["bin_centers_cm1"].reshape(-1)
    ref, scale, full = [
        probability(data[key][mask])
        for key in ("g_dft", "g_SDN_Scale_Wide", "g_SDN_Full")
    ]
    target = thermal_properties(ref, w, 300)["Fvib"]

    def error(p, grid):
        return np.abs(thermal_properties(p, grid, 300)["Fvib"] - target)

    # Moving the frequency grid changes the mean without interpolating the spectrum.
    ratio = ((full @ w) / (scale @ w))[:, None]
    a, b = error(scale, w), error(scale, w * ratio)
    c, d = error(full, w / ratio), error(full, w)
    for column, result in zip(
        ("MAE_A_ScaleWide", "MAE_B_FullMean_SWShape", "MAE_C_SWMean_FullShape", "MAE_D_Full"),
        (a, b, c, d),
    ):
        compare(result.mean(), expected[column])
    compare((d - c - b + a).mean(), expected["interaction_mean"])
    effects = {
        "scale": ((b - a) + (d - c)) / 2,
        "shape": ((c - a) + (d - b)) / 2,
        "total": d - a,
    }
    np.testing.assert_allclose(effects["scale"] + effects["shape"], effects["total"], atol=1e-10)
    for name, seed in (("scale", 42), ("shape", 43), ("total", 44)):
        values = effects[name]
        lo, hi = interval(values, groups, seed)
        key = "total_diff_D_minus_A" if name == "total" else f"{name}_contrib_mean"
        compare(values.mean(), expected[key])
        compare(lo, expected[f"{name}_95CI_lo"])
        compare(hi, expected[f"{name}_95CI_hi"])
        print(f"{expected['backbone']:10} {name:5} {values.mean():8.4f} [{lo:.4f}, {hi:.4f}]")


def compare(value, reference):
    np.testing.assert_allclose(value, float(reference), atol=1e-7, rtol=1e-7, equal_nan=False)


def compress(data, rows):
    p = probability(data["g_dft"][data["real_frequencies"]])
    w = data["bin_centers_cm1"].reshape(-1)
    mean = p @ w
    log_mean = p @ np.log(w)
    log_shape = np.minimum(log_mean - np.log(mean), 0)
    radius = np.sqrt(-np.expm1(2 * log_shape))
    pair = mean[:, None] * (1 + radius[:, None] * np.array([-1, 1]))
    np.testing.assert_allclose(pair.mean(1), mean, rtol=1e-12)
    np.testing.assert_allclose(np.log(pair).mean(1), log_mean, rtol=1e-12)
    for row in rows:
        temperature = float(row["T_K"])
        metric = row["metric"]
        compressed = thermal_properties(np.full_like(pair, 0.5), pair, temperature)
        original = thermal_properties(p, w, temperature)
        error = abs(compressed[metric] - original[metric])
        compare(error.mean(), row["mean_abs_diff"])
        compare(np.median(error), row["median_abs_diff"])
        compare(np.percentile(error, 95), row["p95_abs_diff"])
        compare(error.max(), row["max_abs_diff"])
        print(f"{temperature:3.0f} K  {metric}  mean {error.mean():.5f}  max {error.max():.5f}")


if __name__ == "__main__":
    with (DATA / "swap_300K.csv").open(encoding="utf-8") as f:
        swaps = list(csv.DictReader(f))
    with (DATA / "two_point.csv").open(encoding="utf-8") as f:
        temperatures = list(csv.DictReader(f))
    if len(swaps) != 3 or len(temperatures) != 22:
        raise ValueError("Expected three potential comparisons and 11 temperatures per observable.")
    for row in swaps:
        filename = f"deepening_chemsys_{row['backbone']}.npz"
        with np.load(DATA / filename, allow_pickle=False) as archive:
            swap(archive, row)
            if row["backbone"] == "chgnet":
                compress(archive, temperatures)
