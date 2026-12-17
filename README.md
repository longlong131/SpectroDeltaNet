# SpectroDeltaNet

Code, processed inputs and held-out predictions for *Resolving Frequency-Scale and Spectral-Shape Errors in Machine-Learned Phonon Thermodynamics*.

SpectroDeltaNet corrects the phonon density of states from a fixed interatomic potential. Exchanging the predicted mean frequency and normalized spectral shape between two models separates their contributions to the vibrational free-energy error.

## Verify the results

Use Python 3.12 in a clean environment. From the repository root, run

```shell
python -m pip install -r requirements.txt
python verify.py
```

This CPU check requires only NumPy and the files in this repository. It verifies checksums, tests the two-frequency construction, integrates the predicted spectra and recomputes paired intervals by resampling chemical systems. The last line on success is `All archived comparisons passed.`

## 300 K vibrational free energy

Mean absolute errors in meV per atom. Each crystal contributes once. The main comparison uses 1,309 crystals with real reference frequencies across five chemical-system folds. Both neural methods use the same test partitions.

| Potential | Uncorrected | SDN-Scale-Wide | SDN-Full |
|---|---:|---:|---:|
| CHGNet | 27.151 | 6.316 | 5.362 |
| MACE-MP-0 | 13.232 | 4.880 | 4.217 |
| MACE-MPA-0 | 4.538 | 3.497 | 3.463 |

The external comparisons in Figure 6b and Tables S10 and S13 use the same out-of-fold predictions with independent reference calculations. For the 623 Han and Cheng force sets, the three SDN-Full errors are 5.724, 4.622 and 3.755 meV per atom. The 578 zero-imaginary-weight records are a subset. The 240 Petretto records share 81 crystal IDs with the 623-record set.

## Files

- [Article and supplementary tables](results/tables) contain the reported values at publication precision.
- [Spectra and direct-moment predictions](results/stage2_deepening) include the spectral swaps, discretization tests and two-point compression results.
- [Neural moment controls](results/stage2_neural_moment_control) include predictions for both neural readouts in Table S13.
- [External comparisons](results/external) and [prospective calculations](results/stage2_prospective_vasp) have separate reference conventions.
- [Reproduction instructions](REPRODUCE.md) describe individual checks, analysis scripts, training commands and the scope of each benchmark.
- [Sources and attribution](SOURCES.md) lists the upstream datasets and software.

The archived checks evaluate saved predictions. New training runs require additional packages and can differ across hardware and software versions.
