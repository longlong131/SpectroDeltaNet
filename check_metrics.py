"""Check the archived spectral predictions and 300 K free-energy errors."""

import csv
import json
from pathlib import Path

import numpy as np

RESULTS = Path(__file__).resolve().parent / "results"
MAIN = RESULTS / "stage2_deepening"
POTENTIALS = ("chgnet", "mace_mp0", "mace_mpa0")
KEYS = {"Raw": "raw", "LinearScale": "lin", "LightGBM": "lgbm"}


def read_table(path):
    with path.open(encoding="utf-8-sig", newline="") as source:
        return list(csv.DictReader(source))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check(actual, expected, tol=0.001):
    np.testing.assert_allclose(actual, expected, atol=tol, rtol=0, equal_nan=False)


def probabilities(spectrum):
    density = spectrum.astype(float)
    return density / density.sum(axis=1, keepdims=True)


def main_benchmark():
    split_file = RESULTS.parent / "data/processed/splits_frozen_v1.json"
    split = json.loads(split_file.read_text(encoding="utf8"))["protocol_chemsys_5fold"]
    table = read_table(MAIN / "table_7model_ladder.csv")
    require(len(table) == 21, "Expected seven methods for each potential")
    for potential in POTENTIALS:
        rows = [r for r in table if r["backbone"] == potential]
        require(len({r["model"] for r in rows}) == 7, "Missing or duplicate method")
        with np.load(MAIN / f"deepening_chemsys_{potential}.npz", allow_pickle=False) as data:
            w = data["bin_centers_cm1"].reshape(-1)
            width = w[1] - w[0]
            check(np.diff(w), width)
            x = 1.4387768775039337 * w / 300
            kernel = 3 * 8.31446261815324 * 300 * (x / 2 + np.log(-np.expm1(-x))) / 96.48533212331
            stable = data["real_frequencies"]
            groups, folds = data["chemsys"], data["folds"]
            require(len(set(data["mp_ids"])) == len(stable) == 1884, "Unexpected crystal IDs")
            require(stable.sum() == 1309 and len(set(groups[stable])) == 1082, "Check real-frequency subset")
            require(len(set(folds)) == 5, "Expected five folds")
            for fold in set(folds):
                mask = folds == fold
                require(set(data["mp_ids"][mask]) <= set(split[fold]["test"]), "Incorrect test fold")
                require(set(groups[mask]).isdisjoint(groups[~mask]), "Overlapping chemical systems")
            reference = probabilities(data["g_dft"])
            for row in rows:
                model = row["model"]
                key = "g_" + KEYS.get(model, model)
                diff = probabilities(data[key]) - reference
                wd1 = np.abs(diff.cumsum(axis=1)).sum(axis=1).mean() * width
                mae = np.abs(diff[stable] @ kernel).mean()
                check(wd1, float(row["wd1_mean"]))
                check(mae, float(row["F300_rf_mae"]))
                print(f"{potential:10} {model:16} WD1 {wd1:.4f} cm^-1   MAE {mae:.4f} meV/atom")


def external_benchmark():
    # Separate run: the benchmark table was computed before the spectral ablation run.
    expected = [(27.96426, 5.86935), (12.31676, 4.73033), (4.08687, 3.88467)]
    records = read_table(RESULTS / "external" / "force_sets_300K.csv")
    for potential, reference in zip(POTENTIALS, expected):
        rows = [r for r in records if r["potential"] == potential]
        require(len(rows) == len({r["mp_id"] for r in rows}) == 623, "Check external IDs")
        target = np.array([float(r["reference_J_per_mol_atom"]) for r in rows]) / 96.48533212331
        predictions = np.array([[float(r[col + "_meV_per_atom"]) for r in rows]
                                for col in ("raw", "calibrated")])
        mae = np.abs(predictions - target).mean(axis=1)
        check(mae, reference)
        print(f"External {potential}: raw {mae[0]:.4f}, calibrated {mae[1]:.4f}")


def prospective_benchmark():
    rows = read_table(RESULTS / "stage2_prospective_vasp" / "prospective_per_crystal.csv")
    expected = [(22.35, 12.24, 33.65, 3.34), (13.30, 5.10, 13.46, 6.54),
                (17.01, 17.94, 10.01, 7.70)]
    for potential, reference in zip(POTENTIALS, expected):
        sample = [r for r in rows if r["backbone"] == potential and r["eval_mode"].startswith("Primary")]
        for index, model in enumerate(("B1_Raw_uMLIP", "Ours_SpectroDeltaNetV1")):
            group = [r for r in sample if r["model"] == model]
            real = [r for r in group if r["vasp_stab_class"] == "real_frequencies"]
            require(len({r["mp_id"] for r in group}) == len(group) == 13 and len(real) == 3,
                    "Unexpected prospective sample")
            for subset, column, offset in [(group, "F300_true_be_mev", 0), (real, "F300_true_tp_mev", 2)]:
                mae = np.mean([abs(float(r["F300_pred_mev"]) - float(r[column])) for r in subset])
                check(mae, reference[index + offset], tol=0.00501)
                print(f"Prospective {potential} {model} n={len(subset)}: {mae:.4f}")


if __name__ == "__main__":
    main_benchmark()
    external_benchmark()
    prospective_benchmark()
