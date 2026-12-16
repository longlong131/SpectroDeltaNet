# Reproducing the comparisons

Run `python verify.py` from the repository root. A failed comparison raises an exception. This command reads archived outputs and does not train a model.

## Spectral calibration

`results/stage2_deepening/` contains the three prediction archives and a reference table. In each NPZ file, rows are indexed by `mp_ids`. The arrays `chemsys`, `folds` and `real_frequencies` define the groups, test partitions and thermodynamic subset. The reference is `g_dft`. The raw, scaling and full predictions use `g_raw`, `g_SDN_Scale_Wide` and `g_SDN_Full`. The grid is in inverse centimeters. Normalize each spectrum before evaluating the cumulative distance or the harmonic kernel. The original split file contains 1,907 development IDs before matching predictions across potentials. The scored subset contains 1,884 of these IDs in the same folds. The split definitions are in `data/processed/splits_frozen_v1.json`.

## External force sets

The 623-crystal comparison uses the original benchmark run, separately from the spectral ablation run above. Use `results/external/force_sets_300K.csv`. The reference in J per mole of atoms is divided by 96.48533212331 to give meV per atom. Predictions are already in meV per atom. The fold and Materials Project identifier are supplied for each potential.

The archived force-set file contains 3,009 FORCE_SETS entries. Of the 798 entries with locally computed properties, 623 matched the benchmark IDs. The calibrated errors for CHGNet, MACE-MP-0 and MACE-MPA-0 are 5.869, 4.730 and 3.885 meV per atom. These are cross-reference comparisons on matching structures. The 623 records are not restricted to the main real-frequency subset. The `imag_dos_frac` column records the fraction of integrated density below −1 cm⁻¹ in the source processing routine. This file supports free-energy comparisons only.

## Prospective calculations

`results/stage2_prospective_vasp/prospective_per_crystal.csv` records multiple prediction modes. The check selects the primary initial-geometry evaluation, comparing the raw potential with the single-fit calibrated model. For the 13 completed cases it evaluates the positive-spectrum proxy against `F300_true_be_mev`. The three real-frequency cases are a subset of those 13 and use `F300_true_tp_mev` as the Phonopy reference.

## Scale and shape (Figure 4 and Table 2)

Run `python check_spectra.py` for these comparisons alone. The script exchanges mean wavenumbers between the neural scaling and full model predictions, keeping the normalized shape of each spectrum fixed. It recomputes all four mean absolute errors, the interaction, and the symmetric scale and shape contributions at 300 K against the 160-bin reference. A negative change means a lower error. Each 95% percentile interval uses 10,000 resamples of chemical systems with seeds 42, 43 and 44 for scale, shape and total change. Expected values are in `swap_300K.csv`.

## Two-point compression (Figure 5 and Table S7)

The same script replaces each real-frequency reference spectrum by two equally weighted frequencies. It checks the arithmetic and logarithmic means and compares the free energy and entropy against the original spectrum across 11 temperatures. The reported statistics are mean, median, 95th percentile and maximum absolute difference. At 300 K the mean free-energy deviation is approximately 0.18035 meV per atom. Expected values are in `two_point.csv`.

Both reference tables are subsets of the original analysis output in `results/stage2_deepening/`. The check calculates the observables from the archived spectra before comparing them with the tabulated values. It does not refit models or recompute the separate direct-moment baselines.

## Research scripts

The numeric prefixes preserve the original import paths. Run training experiments in a separate working copy because the scripts can write to the results directories.

| Files in scripts/ | Purpose |
|---|---|
| 01, 02 | Align reference structures and process external force sets |
| 03, 05 | Compute spectra from the three frozen potentials |
| 04, 06 | Baselines, model training and external evaluation |
| 22 | Frequency-scale and spectral-shape models |
| 23, 24 | Error decomposition, spectral moments and analysis |

The numerical checks require only the pinned NumPy release. Training and data preparation additionally use pandas, SciPy, scikit-learn, ASE, Phonopy, LightGBM, PyTorch, Matplotlib and the potential-specific packages. Intermediate products, including raw calculations and original training checkpoints, must be obtained or built separately. Some filenames and run identifiers retain the historical label `loew_pbe` for script compatibility. Refer to SOURCES.md for the archive actually used.
