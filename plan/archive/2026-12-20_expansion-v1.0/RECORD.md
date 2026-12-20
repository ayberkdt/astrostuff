# Scientific expansion program v1.0 (archived)

**State:** archived on 2026-12-20, reason *superseded* by `PLAN-EXPANSION` (v1.1, `plan/active/expansion/`).

## What v1.0 was
An agent handoff package for extending kozmos into eight research areas (WP01 numerical relativity, WP02 relativistic
ray tracing, WP03 Einstein-Boltzmann solver, WP04 CMB/BAO likelihoods, WP05 nonparametric dark energy, WP06 galaxy
hydrodynamics, WP07 all-sky astrometry, WP08 observational spectroscopy) plus WP00 baseline and governance; 88 tasks in
`agent/backlog.json`. Written in mixed Turkish and English, dated 20 December 2026, based on commit
`c101ecea610afc30b1cb1e14294ca19a9cb82100`.

The original package is not stored in the repository (it is a mixed-language working document and v1.1 contains all
of its content). It is identified by the archive file `AstroStuff_Expansion_Plan_v1.0.zip`,
SHA-256 `641e9fbdc6c3068088b68dc101d807276938f8bc63c1250babda8b048a064026` (65 803 bytes), and by its files:

| File | Bytes | SHA-256 |
|---|---|---|
| `agent/backlog.json` | 30440 | `e0471bebc4dfe7bf4d0e223bb991be9f52ad2166396d66d9d3467c9d2ff3b84a` |
| `agent/DECISION_RECORD_TEMPLATE.md` | 621 | `e6c8f97a9afedeb73c42e6bbb9e565f7e5550f6de115f1c789f5f0b4e7f4fada` |
| `agent/REPORT_TEMPLATE.md` | 1244 | `6b657010835ffb0ad15d82b2122184868cf23198a08cd4f957f8028a112d2c15` |
| `agent/run_manifest_schema.json` | 1475 | `15962448180da5dfdeaf8efb2af165bf43cc0fc10957ebcfeb8fb9862dc2714c` |
| `agent/START_HERE.md` | 2878 | `1a8531d8170fb0862e9a5ce81739fbbf52eadfc651f70a2a18c4e8d6685c0103` |
| `architecture/ARCHITECTURE.md` | 7640 | `a1956a7dafccd64c0ab0fdbdd8efeda45e1a6f42fae115690e057469a4f1fe0b` |
| `MASTER_ROADMAP.md` | 6381 | `a0d6ec27bb92a21a40afccdcfa8a226d5486be3e3a66e244f42c51d68272be7b` |
| `README.md` | 3998 | `9df5943ac3e7940d2343b1c2b57c0355a402e454a8a8f3b8ada228b92e7a6f5a` |
| `research/SOURCES_AND_DATA.md` | 7269 | `1993706548fed8481cd952429ef2bbb8766d6d20914e099d2e4f411841baed93` |
| `verification/VERIFICATION_STANDARD.md` | 6092 | `3c5d4681ff9dca817bbc7a8a0ae943c9c380bf9afb34ce5fd0416df1c8b1c3e8` |
| `work_packages/WP00_BASELINE.md` | 2867 | `2a3e0cc7eddd7df653ab888fc76b12b58adb556e451c820cdd5b70f803556490` |
| `work_packages/WP01_NUMERICAL_RELATIVITY.md` | 8797 | `ab9930244eb368317fa9701e97ede07cc998083a8ed54c9747775970cac3ee9e` |
| `work_packages/WP02_RELATIVISTIC_RAY_TRACING.md` | 9517 | `268d2c002e32a0ce8227b3d756fd4213b284f144ee08205409915d99432592a1` |
| `work_packages/WP03_BOLTZMANN.md` | 9414 | `d428e878843888d2b5c2061dc617d3517a243d1d2a6f7df22e09460b86a74f41` |
| `work_packages/WP04_CMB_BAO_LIKELIHOODS.md` | 8957 | `49f7c89ed6e001c578adc63c899e108ccdb878aeb7bd5bc6adf237e36f2563c1` |
| `work_packages/WP05_DARK_ENERGY_RECONSTRUCTION.md` | 11517 | `78269fddb51ad8653c10d57907e460ff77af2dc36a43ca26059fcce459715e59` |
| `work_packages/WP06_GALAXY_HYDRODYNAMICS.md` | 10006 | `7f8601cbe105054d95afbb91d27b71e1af64d970f477f1d1d1eccd537182068c` |
| `work_packages/WP07_ALL_SKY_ASTROMETRY.md` | 10231 | `efe12f4ac0f2b15b5eab8681957d572673f16fb059a773180fbc06aed8a85494` |
| `work_packages/WP08_OBSERVATIONAL_SPECTROSCOPY.md` | 11736 | `b0c952d0a9b9c760d165b3e7132e7381099fe452544c00a9af59dda0455d6a75` |

## Why it was superseded
[REVIEW_v1.0_to_v1.1.md](REVIEW_v1.0_to_v1.1.md) compares v1.0 with the repository and lists 20 findings and every
change made for v1.1 (translated to English on integration; repository paths in it were updated to the
active/archive layout before this folder was frozen).

## Erratum (recorded before freezing)
v1.1 as first written (REPO_ALIGNMENT §6, MASTER_ROADMAP §10, WP00 §3) stated that "6 tests were deselected in random
order" in the last audit and treated it as possible order dependence. The audit says the 6 deselected tests are the network tests excluded by `-m "not network"`
(`plan/archive/2026-11-26_library-audit/AUDIT_2026-11-26.md`, lines 43 and 215). The claim came from reading line
215 alone. It was corrected in `plan/active/expansion/` (REPO_ALIGNMENT §6, MASTER_ROADMAP §10, WP00 §3); the review itself
does not contain the claim.
