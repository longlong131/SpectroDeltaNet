# Data and software sources

This repository contains processed numerical data and predictions. Original archives, third-party source trees and potential weights are not bundled. Follow the terms of each source when obtaining or redistributing its contents.

- **Materials Project Harmonic Phonon Dataset v1.2** — H. Sahasrabuddhe et al., [data record](https://doi.org/10.5281/zenodo.24510482), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The benchmark uses selected identifiers, normalized spectra on a common 160-bin grid and derived thermodynamic quantities. The legacy input directory name mp_phonon_26413 does not denote the release size.
- **External force sets** — B. Han and Y. Cheng, [archived data](https://doi.org/10.5281/zenodo.15298435), [associated software](https://github.com/maplewen4/phonon_uMLIP). The data record lists the MIT license. The archive used for the external comparison was phonon_benchmark_database.tar.gz (MD5 860c5fbc09ab550fd5b7315584295d0e). Its FORCE_SETS entries are in folders with the Cheng23 suffix. The table here contains derived quantities computed from these inputs. See [upstream notice](THIRD_PARTY.md).
- [Petretto et al., ab initio phonon dataset](https://doi.org/10.1038/sdata.2018.65) and [NIST-JANAF tables](https://janaf.nist.gov/) are additional references used by the research scripts. Obtain these from their providers.
- [CHGNet](https://github.com/CederGroupHub/chgnet), [MACE](https://github.com/ACEsuit/mace) and [Phonopy](https://github.com/phonopy/phonopy) are external software dependencies for generating new spectra. Check the terms for each model and weight release separately.

The prospective table contains derived results from the study calculations. No license for third-party code, weights or raw databases is implied by access to this repository.
