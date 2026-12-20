# License and terms-of-use ledger (v1.1 appendix)

**Why a separate document?** v1.0 mentions the license in every package as "to be checked" but does not define where
the result of the check is to be written. The repo is "All rights reserved" (`LICENSE`); this can make **copying or adapting** external code
incompatible with the external license. In the table below the license column is **deliberately empty**: no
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
| CAMB | WP03, WP04 | ORACLE_PROCESS | | | | |
| CLASS | WP03, WP04 | ORACLE_PROCESS | | | | |
| Cobaya | WP04 | ORACLE_PROCESS | | | | |
| Planck likelihood (clik) and its data | WP04 | ORACLE_PROCESS + DATA | | | | |
| DESI DR2 BAO table/covariance | WP04, WP05 | DATA | | | | |
| Pantheon+ DataRelease | WP04, WP05 | DATA (existing `archives.pantheon`) | | | | |
| Stats-Lab / Uncertis | WP05 | OPTIONAL_EXTRA | | | | |
| YKN | WP00, WP05 | OPTIONAL_EXTRA | | | | |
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
