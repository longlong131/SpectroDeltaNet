# SpectroDeltaNet

Research code and archived predictions for *Resolving Frequency-Scale and Spectral-Shape Errors in Machine-Learned Phonon Thermodynamics*.

SpectroDeltaNet calibrates a phonon density of states calculated with a frozen interatomic potential. The benchmark compares frequency scaling against a learned change in spectral shape. The two-point example illustrates which spectral moments can be preserved while changing the free energy.

## Recompute the reported errors

Run these commands from a clean checkout with Python 3.12. The verification scripts use NumPy and the standard library. They run on CPU and read the data included here.

```shell
python -m pip install -r requirements.txt
python example_two_point.py
python check_metrics.py
```

The example uses four synthetic frequencies. The verification script checks seven methods on each of three potentials. It integrates spectra on the bin centers supplied with the predictions and checks that chemical systems do not cross test folds. Spectral distances use all 1,884 records. The primary free-energy comparison uses 1,309 real-frequency crystals.

| Potential | Raw | Neural scaling | Spectral calibration |
|---|---:|---:|---:|
| CHGNet | 27.151 | 6.316 | 5.362 |
| MACE-MP-0 | 13.232 | 4.880 | 4.217 |
| MACE-MPA-0 | 4.538 | 3.497 | 3.463 |

Entries are 300 K vibrational free-energy mean absolute errors in meV per atom. The external force-set comparison and the prospective calculations have different reference values and sample definitions. See [Reproducing the comparisons](REPRODUCE.md).

## Scope

This snapshot supports rescoring the main spectral benchmark, the external 623-crystal free-energy comparison and the prospective subsets. The research scripts document training and analysis. Full retraining requires upstream structures, intermediate graph and spectral features, separate potential environments and model weights. The repository does not include a turnkey training environment, VASP inputs or a complete reproduction of every figure.

See [Data sources and use conditions](SOURCES.md) before using the data. No general software license has been granted for this snapshot.
