# Reproducing the comparisons

Run commands from the repository root. The CPU checks read tracked files without changing them. Use `python verify.py` to run all checks, including the SHA-256 manifest. To see individual results, run `python check_metrics.py`, `python check_spectra.py` or `python check_tables.py`.

## Table and figure guide

The 16 CSV files in [results/tables](results/tables) transcribe the article and supplementary tables. Hyphens, minus signs and embedded line breaks have been normalized. The verification programs calculate metrics from saved spectra, predictions or grouped errors and compare them at the reported precision. Where only intermediate summaries are available, the checks compare those summaries with the tables. They do not refit models, rerun electronic structure calculations or regenerate artwork.

| Article | Input and check |
|---|---|
| Figures 1–3, Tables 1, S1–S3 | `stage2_deepening/deepening_chemsys_*.npz` under results, aligned by MP ID. Check chemical-system separation, the 1,884 spectral and 1,309 real-frequency records, errors, bias, scale quantiles and saturation. The architecture and ablation results are documented in scripts 06 and 22 and the stage2_closure summaries. |
| Figure 4, Tables 2, S4–S6 | Recompute all four mean/shape exchanges, grouped intervals, thermal and zero-point errors, band biases and log moments. Table S6 uses the operator summaries from script 23. |
| Figure 5, Tables 3, S7–S8 | Compute the two equal-weight frequencies from the arithmetic and logarithmic moments. Compare free energy and entropy with the original spectrum. Check direct-moment errors and the saved constraint diagnostics. |
| Figure 6a, Table S9 | Check JANAF compound and element results. The tree and reference rows use saved summary metrics. |
| Figure 6b, Table S10 | Check all seven models against Petretto and Han–Cheng, including the 578-record subset. The High-ID rows come from the separate benchmark in script 06. |
| Figure 6c, Table S11 | Use the initial-geometry predictions and check five methods. The 13 completed cases use the positive-frequency proxy. Only three have real frequencies throughout and use the Phonopy reference. |
| Table S12 | Check the NAC strata counts and mean differences, SISSO coefficients and correlations. Script 07 provides the descriptor analysis. Script 23 provides the NAC intervals. |
| Table S13 | Check all 33 rows, including energy and entropy MAEs, signed differences, paired intervals and fold counts where reported. |

### Sample definitions and sign conventions

- `splits_frozen_v1.json` precedes the intersection of the three potentials. Use `results/stage2_closure/priors/common_mp_ids.json` to restrict the original IDs to 2,061 crystals, with 1,884 in development and 177 held out. The reference grid has 160 bin centers from 6.25 to 1993.75 cm⁻¹. The spectral distance uses all development crystals. For thermodynamics, filter by the reference stability label.
- Table S3 has **two sampling designs**. The three-seed WD1 mean and sample SD use **fold 0 only** of the chemical-system split, seeds 42, 123 and 2025 (`master_3seed_raw.csv`). The single-run comparison averages five fold metrics without weighting by fold size. Its reference is the earlier single-seed run in `master_5fold_raw.csv`. Table 1 pools the individual crystal errors. The three-seed column is not a five-fold estimate of seed variability.
- Table 2 and Figure 4 use Full minus Scale-Wide for the total change. In Table 3 the corresponding baseline contrast reverses this sign. Bootstrap seeds for scale, shape and total are 42, 43 and 44. Table S13 uses seed 42 for its paired comparisons. This explains the small differences in interval endpoints for the same MAE difference. Each bootstrap samples whole chemical systems 10,000 times, retaining crystal weights.
- `results/external/force_sets_300K.csv` aligns every prediction with a potential, MP ID and fold. Divide `reference_J_per_mol_atom` by 96.48533212331 for meV per atom. The current results come from the common spectra in script 22. The older script 06 summaries in `stage2_closure` are retained for the separate split and seed analyses. Do not use that run for Figure 6b.
- JANAF predictions use 1,711 training crystals after excluding the experimental chemical systems. The fixed 300 K eligibility criteria yield 33 exact Bartel matches, 37 other compounds and 17 elemental solids. The compound-only comparison uses 70 crystals in 63 systems. Experimental energies are G(T) − H(298.15 K). `janaf_errors_*.csv` stores sums of absolute errors and counts by system, subgroup and observable. Each resampled system contributes its error sum and its crystal count. This reconstructs the paired intervals without redistributing the experimental tables.

## Recompute the detailed analysis files

Use a separate Python 3.12 environment for these commands.

```shell
python -m pip install -r requirements-analysis.txt
python scripts/49_recompute_crosscode_deepening.py
python scripts/51_analyze_neural_moment_control.py
```

The default destination is `recomputed/`. Compare the two cross-code CSVs with `results/stage2_deepening/` and the four neural-moment CSVs with `results/stage2_neural_moment_control/`. The analysis uses the processed cumulative spectra and thermodynamic references in `results/external/`. The JANAF portion uses grouped errors. Per-crystal signed changes, interactions and compressed-spectrum metrics are also available in the stage2_deepening tables.

For independent recalculation from the upstream data, prepare the following additional files in a separate research checkout, then pass `--from-source` to scripts 49 and 51. Scripts 01 and 02 document reference processing. Read [SOURCES.md](SOURCES.md) before obtaining the data.

- `data/processed/petretto_meta.csv` and `petretto_1521.npz`
- `results/stage1_probe/loew_pbe_computed.csv` and `loew_pbe_phdos.npz` (legacy filenames for the Han and Cheng force sets)
- `data/processed/nist_janaf_matched.csv` for script 51

With those files present, `python scripts/prepare_reference.py rebuilt_inputs` regenerates the compact reference inputs. Only use trusted local archives for the source-processing scripts.

## Train from the supplied inputs

Use a separate environment with PyTorch, ASE, LightGBM, scikit-learn, NumPy, SciPy and pandas. See the `env` records in the training metadata for the original runs. Use a PyTorch build appropriate for your accelerator. The minimal verification requirements are independent of this training environment.

Scripts 22 and 50 use the processed crystal structures, spectral targets and potential-specific features shipped here. Both accept `chgnet`, `mace_mp0` and `mace_mpa0`. For example, run the following commands for CHGNet. The self-test exercises both direct-moment branches and their gradients before any training.

```shell
python scripts/50_train_neural_moment_control.py --task selftest --data-dir data/processed --probe-dir results/stage1_probe --priors-dir results/stage2_closure/priors --out-dir runs/moment
python scripts/22_stage2_deepening_gpu.py --task chgnet --data-dir data/processed --probe-dir results/stage1_probe --priors-dir results/stage2_closure/priors --out-dir runs/spectral
python scripts/50_train_neural_moment_control.py --task chgnet --data-dir data/processed --probe-dir results/stage1_probe --priors-dir results/stage2_closure/priors --out-dir runs/moment
```

Repeat the two training commands with the other task names. The probe directory argument is retained for CLI compatibility. The training split uses only the ID and chemical-system columns in `janaf_split.csv`. The two neural readouts share the encoder design but differ in supervision. Both use seed 42, up to 120 epochs and patience 24. Archived training logs identify checkpoint filenames from the original runs. Weights are not bundled.

The historical scripts implement data preparation (01–05), separate benchmarks (06–07), prospective analysis (13), spectroscopy (22–23) and direct moment fits (24). Run them in a separate checkout because they can write to results directories. Full data preparation requires the upstream databases and potential weights. Script 13 additionally needs the original VASP run directories. Script 23 uses the Bartel FactSage supplementary file. Those resources are not required by the CPU checks.
