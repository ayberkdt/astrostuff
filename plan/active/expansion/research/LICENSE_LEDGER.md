# License and terms-of-use ledger (v1.1 appendix)

**Why a separate document?** v1.0 mentions the license in every package as "to be checked" but does not define where
the result of the check is to be written. The repo is "All rights reserved" (`LICENSE`); this can make **copying or adapting** external code
incompatible with the external license. In the table below an empty license column means that the text has not been read; no
license text was read while this document was written. In the task where the agent first uses a tool or data, it opens the license text, writes it
here together with the version, and keeps it consistent with `THIRD_PARTY_NOTICES.md`. The tool of an unfilled row may be
referred to only with the label "BLOCKED: license".

## Usage modes

- **ORACLE_PROCESS**: runs in a separate process/environment, kozmos does not import it, reads its output as a pinned fixture.
  The source code does not enter the repo. The safest mode.
- **OPTIONAL_EXTRA**: imported as an optional dependency in `pyproject.toml`; not mandatory at runtime.
- **DATA**: downloaded data; stays in an off-repo cache, only a small part whose redistribution is permitted as a fixture.
- **REFERENCE_ONLY**: the paper/document is read, the equation is rewritten citing the source; no code is copied.

## Ledger

Rows are in package order.

| Tool / data | Package | Planned use | License (from the text, with version) | Attribution/acknowledgement requirement | Redistribution | Where and when read |
|---|---|---|---|---|---|---|
| Einstein Toolkit / McLachlan | WP01 | ORACLE_PROCESS | | | | |
| ipole | WP02 | REFERENCE_ONLY, possible ORACLE_PROCESS | | | | |
| EHT code-to-code comparison data | WP02 | DATA | | | | |
| CAMB | WP03, WP04, PLAN-SYMMETRY, PLAN-COSMIC-LIMITS, PLAN-WITHOUT-FORMULAS | OPTIONAL_EXTRA in tests marked `oracle_heavy`, in `projects/dark_energy/spectra_analysis.py` and in `projects/cosmic_limits/spectra.py`; ORACLE_PROCESS | 2.0.5: LGPLv3 with conditions: a publication that uses results of the code goes to arXiv no later than to a journal, and confirmed bugs are reported | the condition also touches `early_universe.decoupling_redshift`, which contains a three-number fit to CAMB output | no code in the repository; `kozmos.cmb` is written from the papers, takes the correction parameters of the recombination of hydrogen from the numbers in `recfast.f90` and is compared with the program in `tests/oracle/test_cmb_oracle.py`; of its output that fit and the fitted parameters in `spectra_result.json` | `LICENCE.txt` in the PyPI wheel, 28 December 2026 |
| CLASS | WP03, WP04 | ORACLE_PROCESS | | | | |
| Cobaya | WP04, PLAN-SYMMETRY | ORACLE_PROCESS (`projects/dark_energy/compare_with_cobaya.py`) | 3.6.2: LGPL with the same two conditions as CAMB | as CAMB, for results of the comparison | none | `LICENCE.txt` of CobayaSampler/cobaya, 28 December 2026 |
| Planck likelihood (clik) and its data | WP04 | ORACLE_PROCESS + DATA | | | | |
| Planck 2018 plik-lite bandpowers, covariance and bins | WP04, PLAN-SYMMETRY | DATA (`archives.planck_lite`), downloaded from heatherprince/planck-lite-py at commit 2c0d0f6 | no licence file in the repository; the data are products of the Planck collaboration (ESA) | arXiv:1909.05869 for the compilation, arXiv:1907.12875 for the likelihood | not redistributed; the program there was not copied | 28 December 2026 |
| Planck 2018 lensing bandpowers, windows and covariance | PLAN-COSMIC-LIMITS | DATA (`projects/cosmic_limits/spectra.py`), downloaded from CobayaSampler/planck_supp_data_and_covmats at commit 621f4c5 | no licence file in the repository; its README asks for the sentence "Based on observations obtained with Planck (http://www.esa.int/Planck), an ESA science mission with instruments and contributions directly funded by ESA Member States, NASA, and Canada" | arXiv:1807.06210 | not redistributed | 29 December 2026 |
| SDSS growth and distance table (DR16) | PLAN-SYMMETRY, PLAN-COSMIC-LIMITS | DATA (`archives.growth_data`), downloaded from CobayaSampler/bao_data at commit bb0c1c9 | no licence file in the repository | the README names arXiv:2007.08991 | not redistributed; two values of a table of the paper are in the code | 28 December 2026 |
| DESI DR2 BAO table/covariance | WP04, WP05, PLAN-SYMMETRY, PLAN-COSMIC-LIMITS | DATA (`archives.distance_data`), downloaded from CobayaSampler/bao_data at commit bb0c1c9 | no licence file in the repository | the README names arXiv:2503.14738 and arXiv:2503.14739 | not redistributed | 28 December 2026 |
| Pantheon+ DataRelease | WP04, WP05, PLAN-SYMMETRY, PLAN-COSMIC-LIMITS | DATA (existing `archives.pantheon`) | no licence file in the repository | papers of the release | not redistributed | `THIRD_PARTY_NOTICES.md`, section Data |
| SH0ES distance ladder 2022 (data vector, equation matrix, covariance) | PLAN-WITHOUT-FORMULAS | DATA (`archives.sh0es`), downloaded from PantheonPlusSH0ES/DataRelease at commit 82af144 | no licence file in the repository | arXiv:2112.04510 | not redistributed; 49 MB in the local cache | 29 December 2026 |
| ACT DR6 bandpowers without foregrounds (values, covariance, windows) | PLAN-WITHOUT-FORMULAS | DATA (`archives.ground_cmb`), downloaded from Lbalkenhol/candl_data at commit c4eb8fb | MIT licence for the repository; the data are those of the ACT collaboration | arXiv:2503.14452, arXiv:2503.14454; arXiv:2401.13433 for the format | not redistributed; 10 MB in the local cache. The file in ACTCollaboration/DR6-ACT-lite is, by its README, a simulated test set and is not used | 29 December 2026 |
| SPT-3G D1 bandpowers without foregrounds (values, covariance, windows) | PLAN-WITHOUT-FORMULAS | DATA (`archives.ground_cmb`), downloaded from SouthPoleTelescope/spt_candl_data at commit f22611a | no licence file in the repository; its README asks for the papers to be cited | arXiv:2506.20707; arXiv:2401.13433 for the format | not redistributed; 22 MB in the local cache | 29 December 2026 |
| ACT DR6 lensing bandpowers (values, covariance, windows) | PLAN-WITHOUT-FORMULAS | DATA (`archives.ground_cmb.load_act_dr6_lensing`), downloaded from Lbalkenhol/candl_data at commit c4eb8fb | MIT licence for the repository; the data are those of the ACT collaboration | arXiv:2304.05202 | not redistributed; 1 MB in the local cache. The lensing likelihood of SPT-3G D1 in SouthPoleTelescope/spt_candl_data was withdrawn by its authors at commit f22611a (version 3.0.1, 28 September 2026) and is not used | 30 December 2026 |
| candl | PLAN-WITHOUT-FORMULAS | none: two numbers of its tests are compared in `tests/unit/test_cmb_likelihood.py` | MIT, Copyright (c) 2024 Balkenhol, Trendafilova, Benabed, Galli | arXiv:2401.13433 | code read for the sign and the order of calibration and aberration, not copied | 29 December 2026 |
| Star formation rates and stellar masses, tables 1 and 2 of Madau and Dickinson (2014) | PLAN-WITHOUT-FORMULAS | DATA: numbers copied by hand into `projects/star_formation_history/tables.py` | published measurements, arXiv:1403.0007 (arXiv licence to distribute) | the review and the surveys, named line by line | numbers only | 29 December 2026 |
| SUNDIALS (ARKODE) | PLAN-WITHOUT-FORMULAS | REFERENCE_ONLY: the coefficients of the method ARK4(3)6L[2]SA of Kennedy and Carpenter (2003) were read in the source files; the paper itself was not read | commit 312fc0f: BSD-3-Clause | none for numbers; cited as [SUNDIALS2026] | no code copied | 29 December 2026 |
| Union3 compressed sample | PLAN-SYMMETRY, PLAN-COSMIC-LIMITS | DATA, from CobayaSampler/sn_data at commit 61d9643 | no licence file there; the authors' release rubind/union3_release has the MIT licence | arXiv:2311.12098 | not redistributed | 28 December 2026 |
| Union3.1 compressed sample | PLAN-COSMIC-LIMITS | DATA (`archives.distance_data`), from the authors' release rubind/union3_release at commit f5c3873 | MIT | arXiv:2601.19424 | not redistributed | 29 December 2026 |
| Nuclear reaction rates of LINX | PLAN-WITHOUT-FORMULAS | DATA in the repository (`nucleosynthesis/reaction_rates.txt`), from cgiovanetti/LINX at commit 0e41596 | MIT; LINX has the tables from PRIMAT v0.2.2, whose program code is GPL-3 (not copied) | arXiv:2408.14538 and the paper of each rate | redistributed with the notice in `THIRD_PARTY_NOTICES.md` | 30 December 2026 |
| Mass table NUBASE2020 | PLAN-WITHOUT-FORMULAS | eight numbers copied by hand, read in cyrilpitrou/PRIMAT at commit 6f7e568 | published table | Chinese Physics C 45, 030001 | none | 30 December 2026 |
| DES-SN5YR and DES-Dovekie samples | PLAN-SYMMETRY, PLAN-COSMIC-LIMITS | DATA, from CobayaSampler/sn_data at commit 61d9643 | no licence file there or in des-science/DES-SN5YR | arXiv:2401.02929, arXiv:2511.07517 | not redistributed | 28 December 2026 |
| GUDHI | PLAN-SYMMETRY | OPTIONAL_EXTRA in tests marked `oracle_heavy` (cubical complexes, Hera) | 3.13.0: MIT; its module `hera` BSD-3-Clause; the modules that use CGAL, among them `bottleneck_distance`, GPLv3 and not used here | none beyond the notices | none | `LICENSE` and the module headers in the PyPI wheel, 28 December 2026 |
| scikit-image | PLAN-SYMMETRY | OPTIONAL_EXTRA in tests marked `oracle_heavy` | 0.26.0: BSD-3-Clause for the package's own files | none beyond the notice | none | `LICENSE.txt` in the PyPI wheel, 28 December 2026 |
| Stats-Lab / Uncertis | WP05 | OPTIONAL_EXTRA | | | | |
| YKN | WP00, WP05, PLAN-SYMMETRY | ORACLE_PROCESS (`theories/`, `claims/`, `tests/claims/`, `tests/oracle/test_theories.py`, `.github/workflows/claims.yml`) | 0.0.1.dev0, commit e337f7d: BSD-3-Clause | none beyond the notice | none | `LICENSE` of the repository, 28 December 2026 |
| AREPO / GADGET outputs | WP06 | DATA (comparison) | | | | |
| Cooling tables (to be selected) | WP06 | DATA | | | | |
| Gaia DR3 | WP07, WP08 | DATA (existing `archives.gaia`) | | | | |
| HEALPix implementation (healpy / astropy-healpix / native) | WP07 | to be selected by ADR | | | | |
| Astrometry.net and its indexes | WP07 | ORACLE_PROCESS | | | | |
| SDSS DR17 spectra | WP08 | DATA | | | | |
| DESI EDR/DR1 coadd | WP08 | DATA | | | | |
| Stellar template library (MaStar / PHOENIX / other) | WP08 | DATA | | | | |

## Rules

1. Instead of copying a line, structure or table from GPL-family code, re-derive from the primary paper; the code
   itself is used only as ORACLE_PROCESS.
2. If an oracle's output is going to enter the repo as a fixture, the distribution terms of the output are read separately.
3. If a data acknowledgement text (e.g. SDSS, Gaia, DESI) is mandatory, it is added to the result report and the README.
4. Licenses can change: a row is written with the version and date it was read; it is re-read on a version upgrade.
