"""Independent CPU checks against the numerical tables in the article and SI."""

import csv
import re
import sys
from pathlib import Path

import numpy as np

# Also work when called with python -I from verify.py.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_metrics import MAIN, RESULTS, KEYS, POTENTIALS, check, read_table, require
from check_spectra import HC_OVER_K, J_PER_MOL_PER_MEV, R, interval, probability, thermal_properties

NAMES = dict(zip(POTENTIALS, ("CHGNet", "MACE-MP-0", "MACE-MPA-0")))
EX = RESULTS / "external"
NN = RESULTS / "stage2_neural_moment_control"
FULL, SW = "SDN_Full", "SDN_Scale_Wide"
MOM, AUX = "SDN_Moment", "SDN_Moment_SpecAux"
TREE, RIDGE = "DM_LGBM_RichSpec", "DM_Ridge_RichSpec"
SPECTRAL = ("Raw", "LinearScale", "LightGBM", "SDN_Scale", SW, "SDN_Warp", FULL)
LABEL = {k: k.replace("_", "-") for k in (*SPECTRAL, MOM, AUX)}
LABEL.update({TREE: "DM-LGBM-Rich", RIDGE: "DM-Ridge-Rich"})
TIMES = (300, 500, 800)


def table(name):
    with (RESULTS / "tables" / f"Table{name}.csv").open(encoding="utf8", newline="") as f:
        return list(csv.reader(f))[1:]


def numbers(s):
    return re.findall(r"[+-]?\d+(?:\.\d+)?", s)


def printed(value, token, extra=0):
    """Allow half a unit in the final printed digit plus upstream CSV rounding."""
    decimals = len(token.partition(".")[2])
    check(value, float(token), 0.50001 * 10 ** (-decimals) + extra)


def row_close(values, tokens, extra=0):
    for value, token in zip(values, tokens, strict=True):
        printed(value, token, extra)


def row_for(rows, *keys):
    (match,) = [row for row in rows if row[: len(keys)] == list(keys)]
    return match


def load(path):
    with np.load(path, allow_pickle=False) as file:
        return {key: file[key] for key in file.files}


def properties(p, w):
    result = {}
    for t in TIMES:
        vals = thermal_properties(p, w, t)
        result[f"F{t}"] = vals["Fvib"]
        result[f"S{t}"] = vals["Svib"]
        result[f"H{t}"] = vals["Fvib"] - 1.5 * R * HC_OVER_K / J_PER_MOL_PER_MEV * (p * w).sum(1)
    return result


def two_point(mu, log_ratio):
    d = np.sqrt(np.maximum(1 - np.exp(2 * log_ratio), 0))
    return np.column_stack([mu * (1 - d), mu * (1 + d)])


def aligned(source, other):
    for key in ("mp_ids", "chemsys", "folds"):
        np.testing.assert_array_equal(source[key], other[key])


def predictions(bb, data):
    w = data["bin_centers_cm1"].ravel()
    nn = load(NN / f"neural_moment_chemsys_{bb}.npz")
    dm = load(MAIN / f"direct_moment_oof_{bb}.npz")
    aligned(data, nn)
    dm["folds"] = np.array([f"fold_{i}" for i in dm["folds"]])
    aligned(data, dm)
    valid = data["real_frequencies"]
    np.testing.assert_array_equal(dm["real_mask"], valid)
    pred, spectra = {}, {}
    for model in (*SPECTRAL, "dft"):
        g = data["g_" + KEYS.get(model, model)].astype(float)
        spectra[model] = g
        pred[model] = properties(probability(g), w)
    for key in (MOM, AUX):
        freq = np.column_stack([nn[f"w_{s}_{key}"] for s in ("minus", "plus")]).astype(float)
        require(np.all(freq[:, 0] >= 1) and not nn["w_minus_clamped_" + key].any(), key)
        pred[key] = properties(np.full_like(freq, 0.5), freq)
        check(pred[key]["F300"], nn["F_2pt_" + key][:, 1], 0.005)
    for key in (TREE, RIDGE, "DM_Ridge_Tab37", "DM_LGBM_Tab37"):
        freq = two_point(dm["mu_hat_" + key].astype(float), dm["L_hat_" + key].astype(float))
        pred[key] = properties(np.full_like(freq, 0.5), freq)
        for metric in ("F300", "S300", "F800"):
            arch = metric.replace("F", "Fvib_").replace("S", "Svib_")
            check(pred[key][metric][valid], dm[arch + "_" + key], 0.0001)
    p = probability(spectra[FULL])
    freq = two_point(p @ w, p @ np.log(w) - np.log(p @ w))
    pred["compressed"] = properties(np.full_like(freq, 0.5), freq)
    return pred, spectra


def errors(pred, idx, truth):
    return {k: {m: np.abs(y[m][idx] - truth[m]) for m in truth} for k, y in pred.items()}


def check_s13(bb, label, err, groups, folds=None):
    rows = [r for r in table("S13") if r[:2] == [label, NAMES[bb]]]
    require(len(rows) == (5 if label.startswith("MP-") else 2), "S13 cohort size")
    for row in rows:
        (model,) = [k for k, v in LABEL.items() if v == row[2]]
        e = err[model]
        row_close([e[m].mean() for m in ("F300", "S300", "F800")], row[3:6])
        delta = e["F300"] - err[FULL]["F300"]
        vals = [delta.mean()]
        if "[" in row[6]:
            vals.extend(interval(delta, groups, 42))
        if "/5" in row[6]:
            wins = sum(delta[folds == f].mean() > 0 for f in np.unique(folds))
            vals.extend((wins, 5))
        row_close(vals, numbers(row[6]))
    return len(rows)


def main_tables(bb, data, pred, spectra):
    valid = data["real_frequencies"]
    group = data["chemsys"][valid]
    w = data["bin_centers_cm1"].ravel()
    target = {k: v[valid] for k, v in pred["dft"].items()}
    err = errors(pred, valid, target)
    count = check_s13(bb, "MP-1309 Fvib", err, group, data["folds"][valid])
    mp = load(EX / "mp_phonopy.npz")
    np.testing.assert_array_equal(data["mp_ids"], mp["mp_ids"])
    ref = probability(spectra["dft"])
    for model in SPECTRAL:
        p = probability(spectra[model])
        diff = p - ref
        wd = np.abs(diff.cumsum(1)).sum(1).mean() * 12.5
        dmu = diff @ w
        dl = diff @ np.log(w) - np.log((p @ w) / (ref @ w))
        e = err[model]
        if model in ("Raw", "LightGBM", SW, FULL):
            row = row_for(table(1), NAMES[bb], LABEL[model])
            row_close(
                [
                    wd,
                    np.abs(dmu).mean(),
                    np.abs(dl[valid]).mean(),
                    e["F300"].mean(),
                    e["S300"].mean(),
                    e["F800"].mean(),
                ],
                row[2:],
                0.000501,
            )
        row = row_for(table("S2"), NAMES[bb], LABEL[model])
        alpha = data.get("alpha_" + KEYS.get(model, model), np.ones(len(valid)))
        row_close(np.quantile(alpha, [0.5, 0.05, 0.95]), numbers(row[6]))
        bounds = (0.456, 2.195) if model == SW else (0.655, 1.345)
        saturation = (
            [(alpha <= bounds[0]).sum(), (alpha >= bounds[1]).sum()]
            if model in (SW, "SDN_Scale")
            else [0, 0]
        )
        row_close(saturation, numbers(row[7]))
        phonopy = np.abs(pred[model]["F300"][valid] - mp["F300"][valid]).mean()
        row_close([wd, dmu.mean(), e["F300"].mean(), phonopy], row[2:6], 0.000501)
    for model, label in (
        (SW, LABEL[SW]),
        (FULL, LABEL[FULL]),
        ("compressed", "SDN-Full (2-pt)"),
        (RIDGE, LABEL[RIDGE]),
        (TREE, LABEL[TREE]),
    ):
        row = row_for(table(3), NAMES[bb], label)
        e = err[model]
        diff = e["F300"] - err[FULL]["F300"]
        vals = [diff.mean()]
        if model != FULL:
            # Table 3 takes the SW interval from the total swap (seed 44).
            vals.extend(interval(diff, group, 44 if model == SW else 42))
        row_close([e["F300"].mean(), e["S300"].mean(), *vals], row[3:5] + numbers(row[5]))
    for model in (TREE, RIDGE, "DM_Ridge_Tab37", "DM_LGBM_Tab37"):
        label = LABEL.get(model, model.replace("Tab37", "37").replace("_", "-"))
        row = row_for(table("S8"), NAMES[bb], label)
        (rec,) = [
            x
            for x in read_table(MAIN / "table_direct_moment_constraints.csv")
            if x["protocol"] == "chemsys_5fold" and x["backbone"] == bb and x["model"] == model
        ]
        row_close(
            [float(rec["L_gt_zero_clamped"]), float(rec["n_eval"]), float(rec["L_gt_zero_pct"])],
            numbers(row[2]),
        )
        row_close([float(rec["dlnmu_MAE"]), float(rec["L_MAE"])], row[3:5])
        e = err[model]
        row_close(
            [e["F300"].mean(), e["S300"].mean(), e["F300"].mean() - err[FULL]["F300"].mean()],
            row[5:],
        )
    return count


def cross_code(bb, data, pred, spectra):
    ids = {key: i for i, key in enumerate(data["mp_ids"])}
    scores = read_table(MAIN / "table_crosscode_unified_deepening.csv")
    boots = read_table(MAIN / "table_crosscode_unified_bootstrap.csv")
    shared, count = [], 0
    for name, n, label in (
        ("han_cheng", 623, "Han & Cheng 623"),
        ("han_cheng", 578, None),
        ("petretto", 240, "Petretto 240"),
    ):
        ref = load(EX / (name + ".npz"))
        if n == 578:
            keep = ref["imag_dos_frac"] == 0
            ref = {k: x[keep] for k, x in ref.items()}
        mid = ref["mp_ids"]
        require(len(mid) == len(set(mid)) == n, "External ID count")
        if label:
            shared.append(set(mid))
        pos = np.array([ids[key] for key in mid])
        if n == 623:
            rows = [r for r in read_table(EX / "force_sets_300K.csv") if r["potential"] == bb]
            np.testing.assert_array_equal([r["mp_id"] for r in rows], mid)
            np.testing.assert_array_equal([r["fold"] for r in rows], data["folds"][pos])
            check(
                [float(r["reference_J_per_mol_atom"]) for r in rows],
                ref["F300"] * J_PER_MOL_PER_MEV,
                1e-7,
            )
            for column, model in (("raw", "Raw"), ("scale_wide", SW), ("calibrated", FULL)):
                check(
                    [float(r[column + "_meV_per_atom"]) for r in rows],
                    pred[model]["F300"][pos],
                    1e-7,
                )
        group = data["chemsys"][pos]
        err = errors(
            pred, pos, {k: ref[k] for k in ("F300", "S300", "F500", "S500", "F800", "S800")}
        )
        if label:
            count += check_s13(bb, label, err, group, data["folds"][pos])
        for model in SPECTRAL:
            (row,) = [
                r for r in scores if (r["potential"], int(r["N"]), r["model"]) == (bb, n, model)
            ]
            cdf = (spectra[model][pos] * 12.5).cumsum(1)
            wd = np.abs(cdf - ref["cdf"]).sum(1).mean() * 12.5
            check(wd, float(row["wd1_cm1"]), 1e-6)
            for k, e in err[model].items():
                unit = "mev" if k.startswith("F") else "jmolK"
                check(e.mean(), float(row[f"{k}_mae_{unit}"]), 1e-6)
            if label and model in ("Raw", SW, FULL):
                dataset = "Petretto DFPT" if n == 240 else "Han & Cheng PBE"
                row = row_for(
                    table("S10"), dataset, NAMES[bb], "Scale-Wide" if model == SW else LABEL[model]
                )
                row_close([wd, err[model]["F300"].mean(), err[model]["S300"].mean()], row[3:6])
        for t in TIMES:
            (row,) = [r for r in boots if (r["potential"], int(r["N"]), int(r["T"])) == (bb, n, t)]
            for m in ("F", "S"):
                delta = err[SW][m + str(t)] - err[FULL][m + str(t)]
                check(
                    interval(delta, group, 42),
                    [float(row[m + "_ci_" + s]) for s in ("lo", "hi")],
                    1e-6,
                )
        print(
            bb,
            n,
            "raw / scaling / full:",
            *(f"{err[k]['F300'].mean():.5f}" for k in ("Raw", SW, FULL)),
        )
    require(len(shared[0] & shared[1]) == 81, "Cross-code overlap")
    return count


def auxiliary(bb, data, pred, spectra):
    import json

    name = NAMES[bb]
    base = RESULTS / "stage2_closure"
    old = read_table(base / "master_5fold_raw.csv")
    for model, tag in (
        ("Raw", "B1_Raw"),
        ("LinScale", "B2_LinearScale"),
        ("LGBM", "B4_PhysicsDelta_LGBM"),
        ("SDN-Full", "Ours_SpectroDeltaNetV1"),
    ):
        (source,) = [
            r
            for r in old
            if r["protocol"] == "protocol_high_id_ood" and r["model"] == tag + "_" + bb
        ]
        row = row_for(table("S10"), "High-ID (177)", name, model)
        row_close(
            [float(source[k]) for k in ("phdos_wd1_cm1", "F300_rf_mae_mev", "S300_rf_mae")],
            row[3:6],
        )

    def folds(records, seed):
        rows = [
            r
            for r in records
            if r["model"] == "Ours_SpectroDeltaNetV1_" + bb
            and r["protocol"] == "protocol_chemsys_5fold"
            and r["seed"] == seed
        ]
        if records is old:
            require(len(rows) == 5, "Expected five baseline folds")
        else:
            require(len(rows) == 1 and rows[0]["fold"] == "fold_0", "Three-seed check uses fold 0")
        return np.mean(
            [[float(r["phdos_wd1_cm1"]), float(r["F300_rf_mae_mev"])] for r in rows], axis=0
        )

    reference = folds(old, "42")
    three = read_table(base / "master_3seed_raw.csv")
    values = [folds(three, k)[0] for k in ("42", "123", "2025")]
    row = row_for(table("S3"), name)
    row_close([np.mean(values), np.std(values, ddof=1)], numbers(row[2]))
    w = data["bin_centers_cm1"].ravel()
    valid = data["real_frequencies"]
    p = {k: probability(x) for k, x in spectra.items()}
    # Preserve script 23's native archive precision for the single-run deltas.
    cdf = {k: (data["g_" + k] * 12.5).cumsum(1) for k in (SW, FULL, "dft")}
    wd = {k: np.abs(cdf[k] - cdf["dft"]).sum(1) * 12.5 for k in (SW, FULL)}
    energy = {k: np.abs(pred[k]["F300"] - pred["dft"]["F300"]) for k in (SW, FULL)}
    means = []
    for fold in np.unique(data["folds"]):
        idx = data["folds"] == fold
        means.append([wd[FULL][idx].mean(), energy[FULL][idx & valid].mean()])
    cur = np.mean(means, axis=0)
    cur[0] = np.mean([v[0] for v in means])
    row_close([cur[0], cur[0] - reference[0], reference[1], cur[1], cur[1] - reference[1]], row[3:])
    for k in ("Raw", SW, FULL):
        row = row_for(table("S5"), name, LABEL[k])
        diff = p[k][valid] - p["dft"][valid]
        zpe = np.abs(diff @ w).mean() * 1.5 * R * HC_OVER_K / J_PER_MOL_PER_MEV
        h = [
            np.abs(pred[k][f"H{t}"][valid] - pred["dft"][f"H{t}"][valid]).mean() for t in (300, 800)
        ]
        kernel = 3 * R * 300 / J_PER_MOL_PER_MEV * np.log(-np.expm1(-HC_OVER_K * w / 300))
        band = [(diff[:, mask] @ kernel[mask]).mean() for mask in (w < 200, (w >= 200) & (w < 500))]

        def log_moment(key, i):
            g = probability(p[key][valid, i:])
            return g @ np.log(w[i:]) - np.log(g @ w[i:])

        logs = [np.abs(log_moment(k, i) - log_moment("dft", i)).mean() for i in (0, 2)]
        row_close([zpe, *h, *band, *logs], row[2:7] + numbers(row[7]), 0.000501)
    operators = read_table(MAIN / "table_discretization_3operators.csv")
    for row in [r for r in table("S6") if r[0] == name]:
        sub = [
            r
            for r in operators
            if r["backbone"] == bb
            and r["N"] == row[2]
            and r["alpha_source"] == "SDN_Scale_Wide_alpha"
        ]
        vals = [
            sub[0]["sdn_full_wd1"],
            *(r["op_wd1"] for r in sorted(sub, key=lambda r: r["operator"])),
            sub[0]["op_oracle_cont_wd1"],
            sub[0]["op_oracle_grid_wd1"],
        ]
        row_close(list(map(float, vals)), row[3:7] + numbers(row[7]), 0.000501)
    formula = json.loads((base / "sisso_softening_formulas.json").read_text(encoding="utf8"))[bb]
    rho = formula["spearman_with_softening_dw1"]
    nac = load(EX / "mp_phonopy.npz")["has_nac"]
    for row in [r for r in table("S12") if r[1] == name]:
        if row[0].startswith("SISSO"):
            row_close([rho["V_at"], rho["f_ion"]], numbers(row[4]))
            fit = formula["dev_consensus_" + row[2]]
            require(
                re.findall(r"[+-]?\d+\.\d+", fit) == re.findall(r"[+-]?\d+\.\d+", row[3]),
                "SISSO coefficients",
            )
        else:
            use = nac if row[2] == "With NAC" else ~nac
            row_close([use.sum(), (use & valid).sum()], numbers(row[3]))
            parts = row[4].split("|")
            printed((wd[FULL] - wd[SW])[use].mean(), numbers(parts[0])[1])
            printed((energy[FULL] - energy[SW])[use & valid].mean(), numbers(parts[1])[1])
    if bb == "chgnet":
        g = p["dft"][valid]
        mu = g @ w
        two = two_point(mu, g @ np.log(w) - np.log(mu))
        bounds = np.quantile(mu, [1 / 3, 2 / 3, 0.9])
        subsets = {
            "Soft tercile": mu <= bounds[0],
            "Stiff tercile": mu > bounds[1],
            "Top 10% stiffest": mu >= bounds[2],
            "All (1,309)": np.ones(len(mu), bool),
        }
        for row in table("S7"):
            t = int(row[2])
            mask = subsets[row[0]]
            require(mask.sum() == int(row[1]), "S7 group")
            original = thermal_properties(g, w, t)
            comp = thermal_properties(np.full_like(two, 0.5), two, t)
            f, s = [np.abs(comp[k] - original[k])[mask] for k in ("Fvib", "Svib")]
            row_close(
                [f.mean(), np.median(f), np.quantile(f, 0.95), f.max(), s.mean(), s.max()],
                row[3:7] + numbers(row[7]),
            )


def janaf(bb):
    # Aggregated within system and subgroup. Preserve per-crystal weights on resampling.
    rows = read_table(EX / f"janaf_errors_{bb}.csv")
    z = load(MAIN / f"deepening_janaf_{bb}.npz")
    nn = load(NN / f"neural_moment_janaf_{bb}.npz")
    require(len(set(z["tr_no_janaf_mp_ids"])) == 1711, "Training ID count")
    np.testing.assert_array_equal(z["mp_ids"], nn["mp_ids"])
    require(set(z["mp_ids"]).isdisjoint(z["tr_no_janaf_mp_ids"]), "JANAF train/test overlap")

    def values(metric, column, group=None):
        part = [
            r
            for r in rows
            if r["metric"] == metric and (r["group"] == group if group else r["group"] != "element")
        ]
        systems = np.repeat([r["system"] for r in part], [int(r["n"]) for r in part])
        expected = {None: 70, "exact": 33, "other": 37, "element": 17}[group]
        require(len(systems) == expected, "JANAF subgroup size")
        return systems, np.concatenate(
            [np.full(int(r["n"]), float(r[column]) / int(r["n"])) for r in part]
        )

    groups, _ = values("G300", FULL)
    require(len(set(groups)) == 63, "JANAF chemical systems")
    err = {}
    for label, k in (
        ("Raw", "raw"),
        ("LinearScale", "lin"),
        (LABEL[SW], SW),
        (LABEL[FULL], FULL),
        (LABEL[MOM], MOM),
        (LABEL[AUX], AUX),
    ):
        e = {}
        for m in ("G300", "S300", "G500", "G800"):
            systems, mean = values(m, k)
            np.testing.assert_array_equal(groups, systems)
            e[m.replace("G", "F")] = mean
        err[k] = e
        if k in (MOM, AUX):
            continue
        row = row_for(table("S9"), NAMES[bb], label)
        row_close(
            [
                e["S300"].mean(),
                e["F300"].mean(),
                e["F800"].mean(),
                *(values("S300", k, part)[1].mean() for part in ("exact", "other", "element")),
            ],
            row[2:],
            0.000501,
        )
    for t in TIMES:
        lo, hi = interval(err[SW][f"F{t}"] - err[FULL][f"F{t}"], groups, 42)
        require(lo <= 0 <= hi, "Unexpected JANAF contrast")
    return check_s13(bb, "JANAF-70 Gδ", err, groups)


def prospective(bb):
    data = read_table(RESULTS / "stage2_prospective_vasp/prospective_per_crystal.csv")
    methods = (
        "B1_Raw_uMLIP",
        "B2_LinearScale",
        "B4_PhysicsDelta_LGBM",
        "Ours_SpectroDeltaNetV1",
        "Ours_SpectroDeltaNetV1_3SeedEns",
    )
    for n, key, label in (
        (13, "F300_true_be_mev", "13 Pos-Proxy"),
        (3, "F300_true_tp_mev", "3 Real-Freq"),
    ):
        row = row_for(table("S11"), label, NAMES[bb])
        expected_ids = None
        for k, token in zip(methods, row[2:7], strict=True):
            sub = [
                r
                for r in data
                if r["backbone"] == bb
                and r["model"] == k
                and r["eval_mode"].startswith("Primary")
                and (n == 13 or r["vasp_stab_class"] == "real_frequencies")
            ]
            ids = {r["mp_id"] for r in sub}
            require(len(sub) == len(ids) == n and ids == (expected_ids or ids), "Prospective IDs")
            expected_ids = ids
            printed(np.mean([abs(float(r[key]) - float(r["F300_pred_mev"])) for r in sub]), token)
            if k == methods[3]:
                printed(np.mean([float(r["wd1_cm1"]) for r in sub]), row[-1])


def swaps(bb, data, spectra):
    valid = data["real_frequencies"]
    groups = data["chemsys"][valid]
    w = data["bin_centers_cm1"].ravel()
    ref, scale, full = (probability(spectra[k][valid]) for k in ("dft", SW, FULL))
    ratio = ((full @ w) / (scale @ w))[:, None]
    cases = [
        properties(p, x) for p, x in ((scale, w), (scale, w * ratio), (full, w / ratio), (full, w))
    ]
    target = properties(ref, w)
    mp = load(EX / "mp_phonopy.npz")
    for row in table(2) + table("S4"):
        if row[0] != NAMES[bb]:
            continue
        short = row[1].isdigit()
        t = row[1] if short else "300"
        key = ("F" if row[2] == "Fvib" else "H") + t
        truth = mp[key][valid] if row[1] == "MP-Phonopy" else target[key]
        a, b, c, d = [np.abs(x[key] - truth) for x in cases]
        effects = [(b - a + d - c) / 2, (c - a + d - b) / 2]
        if short:
            row_close([a.mean(), d.mean(), (d - c - b + a).mean()], [row[3], row[4], row[7]])
        else:
            row_close([x.mean() for x in (a, b, c, d)], row[3:7])
        for diff, token, seed in zip(effects, row[5:7] if short else row[7:], (42, 43)):
            row_close([diff.mean(), *interval(diff, groups, seed)], numbers(token))


def cohorts():
    import json

    data_dir = RESULTS.parent / "data/processed"
    priors = RESULTS / "stage2_closure/priors"
    meta = {r["mp_id"]: r for r in read_table(data_dir / "mp_v12_meta.csv")}
    split = json.loads((data_dir / "splits_frozen_v1.json").read_text(encoding="utf8"))
    ids = set(json.loads((priors / "common_mp_ids.json").read_text(encoding="utf8")))
    high = ids.intersection(split["protocol_high_id_ood"]["test"])
    train = ids - high

    def systems(group):
        return {meta[i]["chemsys"] for i in group}

    for subset, size in [
        (ids, (2061, 1368, 1536, 1123)),
        (high, (177, 59, 145, 49)),
        (train, (1884, 1309, 1424, 1082)),
    ]:
        valid = {i for i in subset if meta[i]["phonon_stability_class"] == "real_frequencies"}
        require(
            (len(subset), len(valid), len(systems(subset)), len(systems(valid))) == size, "Table S1"
        )
    excluded = {r["chemsys"] for r in read_table(data_dir / "janaf_split.csv")}
    for bb in POTENTIALS:
        d = load(MAIN / f"deepening_chemsys_{bb}.npz")
        require(set(d["mp_ids"]) == train, "Development IDs")
        j = load(MAIN / f"deepening_janaf_{bb}.npz")
        require(systems(j["tr_no_janaf_mp_ids"]).isdisjoint(excluded), "JANAF group overlap")
        for file, field in [
            (priors / f"umlip_{bb}_full_phdos.npz", "g_raw"),
            (data_dir / "mp_v12_2102.npz", "g_dft"),
        ]:
            z = load(file)
            pos = {i: k for k, i in enumerate(z["mp_ids"])}
            check(d[field], z["phdos"][[pos[i] for i in d["mp_ids"]]], 1e-7)
    refs = read_table(MAIN / "table_janaf_70compounds_tr_no_janaf.csv")
    for r in refs[:2]:
        t = table("S9")[0 if r["model"] == "MP_v12_DFT_PBEsol" else 1]
        row_close([float(r["Gd300_mae_70"]), float(r["Gd800_mae_70"])], t[3:5])
    for bb in POTENTIALS:
        records = [
            r
            for r in read_table(MAIN / "table_direct_moment_janaf70.csv")
            if r["model"] == TREE and r["backbone"] == bb
        ]

        def score(sub, metric="S_exp", t="300"):
            (x,) = [
                r
                for r in records
                if r["subgroup"].startswith(sub) and r["metric"] == metric and r["T_K"] == t
            ]
            return float(x["MAE"]) * (1000 / J_PER_MOL_PER_MEV if metric == "Gd_exp" else 1)

        row = row_for(table("S9"), NAMES[bb], LABEL[TREE])
        row_close(
            [
                score("All_Comp"),
                score("All_Comp", "Gd_exp"),
                score("All_Comp", "Gd_exp", "800"),
                score("G1"),
                score("G2"),
                score("G3"),
            ],
            row[2:],
        )
    print("Checked aligned training spectra, cohort sizes, held-out systems and JANAF baselines.")


def main():
    cohorts()
    count = 0
    for bb in POTENTIALS:
        data = load(MAIN / f"deepening_chemsys_{bb}.npz")
        pred, spectra = predictions(bb, data)
        count += main_tables(bb, data, pred, spectra)
        count += janaf(bb)
        prospective(bb)
        count += cross_code(bb, data, pred, spectra)
        swaps(bb, data, spectra)
        auxiliary(bb, data, pred, spectra)
    require(count == len(table("S13")) == 33, "S13 row count")
    print("Table S13: 33 rows verified, including contrasts, intervals and fold counts.")


if __name__ == "__main__":
    main()
