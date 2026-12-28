# v1.0 → v1.1 review report

**What was done.** All 19 files in `AstroStuff_Expansion_Plan_v1.0.zip` were read, and the plan's claims about the repo
were compared with the local clone (`D:\Tasinan\Astronomy-and-Astrophysics`, HEAD
`c101ecea610afc30b1cb1e14294ca19a9cb82100`; `git ls-remote origin main` gave the same commit, working tree clean).
The repo was not modified, no tests were run. The original zip was not modified; v1.1 is this folder.

**Overall assessment.** The physics and verification philosophy of v1.0 are sound. All the equations I checked (below) agree
with their standard forms. The problems are not in the physics but **where the plan meets the repo** and **in the task graph**:
the first scientific product chosen by the plan itself fell to the wrong priority in the graph; the repo's source rule does not check the class-based
APIs in the plan; several parts the plan counts as "new" already exist in the repo.

## 1. Findings

In order of importance (high to low). The "Evidence" column is where the claim was read.

| # | Finding | Evidence | Done in v1.1 |
|---|---|---|---|
| 1 | The main task of the first scientific product, DE07, was at `G3/G4` priority; roadmap §6 and the G1 row count it as the first product. DE07 did not depend on LK11, which gives WP05 the Jacobian; LK11 was also `G3/G4` | `agent/backlog.json` v1.0; `MASTER_ROADMAP.md` §3 G1 row and §6 | DE07 and LK11 → G1; DE07 → LK11 dependency |
| 2 | The source rule test collects only functions (`inspect.isfunction`); classes and methods are not checked. The repo's code standard says "every function **and class**". The plan puts physics largely in class methods | `tests/test_source_rule.py` `_public_functions`; `plan/active/library/06_architecture/02_code_standards_and_source_citation.md` line 64 | New task BASE07 |
| 3 | v1.0 BASE02 says "the existing test only verifies path existence"; the test does more than that (key, `where`, `References`, `Verification`, English, exceptions ≤ 5) | `tests/test_source_rule.py` | WP00 text corrected; `REPO_ALIGNMENT.md` §1 |
| 4 | The `@infrastructure` exception ceiling is 5, 4 are filled. The plan's manifest/hash/cache/reader layer exceeds this ceiling in the first task | `plan/STATUS.md` "exempt … 4"; test `≤ 5` | Rule: infrastructure `_`-prefixed; ceiling only by ADR |
| 5 | START_HERE says "add the decorator only when verified"; the rule test requires a decorator on every public function. The two cannot be applied together | `agent/START_HERE.md` step 3; rule test | `pending` only on a branch, to `main` with `pending = 0` |
| 6 | All packages depended on BASE06 (optional Stats-Lab/YKN audit) and BASE01→…→BASE06 was a serial chain: an optional integration blocked all work | v1.0 backlog | Roots to BASE04 + BASE07; data tasks additionally to BASE05; BASE06 blocks only DE09 |
| 7 | LK06 asks for "free-rd and calibrated separate", but there was no task producing a calibrated r_drag before WP03 was finished. For the HY08 cosmological initial condition, the P(k) source was not in the dependencies | WP04 §5, WP06 §5, v1.0 backlog | New LK12 (pinned CAMB/CLASS, REFERENCE_BACKEND) and LK-V11; HY08 `depends_on_any [BL06, LK12]` |
| 8 | The originality review was at DE10, that is, after everything. v1.0 §6 and the repo rule ("each topic … field survey before") require it to be done first | `MASTER_ROADMAP.md` §6; `plan/active/library/07_roadmap.md` Phase 10 | New DE00 (G1), blocks DE07 and DE10 |
| 9 | WP08 asks for the barycentric correction with "verified ephemeris/time"; the repo has no TDB and no barycentric velocity | `plan/active/library/07_roadmap.md` Phase 2, Phase 6 "remaining" | New SP11 and SP-V11; SP07 → SP11 |
| 10 | Parts the plan proposes as "new" exist in the repo: `archives/gaia.py`, the `core/units.py` Quantity layer, the CPL code, the SN-only wCDM project, the Kerr/Schwarzschild EF metrics, the critical impact parameter and shadow diameter functions | `src/kozmos/...`, `projects/dark_energy/` | `REPO_ALIGNMENT.md` §3; WP appendices |
| 11 | The DESIDR2BAO, Planck2018VI and Pantheon records in the plan's source ledger exist in the repo under other keys (`DESI2025DR2`, `Planck2020`, `Scolnic2022`/`Brout2022`), Lang2010 exists under the same key; sources the plan says "to be added", such as HEALPix, the r_drag formula, the Kerr critical curve, barycentric time, are also ready (`Gorski2005`, `EisensteinHu1998`, `Bardeen1972`, `WrightEastman2014`, …). Also `Horne1986` and `TonryDavis1979` are defined in two `.bib` files in the repo and the `bib_keys` set union lets this pass silently | `grep` output, `bibliography/*.bib`; `_sources.bib_keys` | Mapping table; a "one key one file" test in BASE07 |
| 12 | Repo rule "a phase does not close until the acceptance project reproduces a published result"; this requirement is absent from the v1.0 gates | `plan/active/library/07_roadmap.md` Rules between phases | `MASTER_ROADMAP.md` §8 |
| 13 | The priority of 37 tasks was `G3/G4`: a scheduler cannot separate G3 from G4, priority monotonicity cannot be checked | v1.0 backlog; the validator gave 37 errors (Appendix B) | Split according to the phase table |
| 14 | NR-V08 (invalid input) is defined but no task is linked to it | Validator warning (Appendix B) | Linked to NR02 and NR05 |
| 15 | Manifest schema: no diff hash field when `dirty=true` (Architecture requires an "immutable diff hash"); no `NATIVE/REFERENCE_BACKEND` label (WP00 tests require it); no WAIVED status (roadmap §5.10 "PASS/waiver"); license not mandatory; the Verification standard says `peak_rss_mb`, the schema `peak_rss_mib` | `agent/run_manifest_schema.json` v1.0 | Schema v1.1 (Appendix C) |
| 16 | No oracle type in the report template: a comparison against an in-repo function can be reported as an "independent oracle" | `agent/REPORT_TEMPLATE.md` | Oracle type and backend columns; `SAME_REPO_CONSISTENCY` does not count as V3 |
| 17 | The hardware assumption ("M1 8 GB or GTX 1660 Ti") does not exactly match this machine; 21 GiB free on the C: disk | WMI reading (Appendix A) | `MASTER_ROADMAP.md` §4; cache on D: |
| 18 | A pilot coverage test with 100 mocks gives a ±9-point band for 68%; insufficient for an acceptance decision | Appendix A calculation | Power note in WP05 and the Verification standard |
| 19 | The license says "to be checked" everywhere, but there is no place to write the result; the repo is "All rights reserved" | `LICENSE` | `research/LICENSE_LEDGER.md` (license columns deliberately empty) |
| 20 | The architecture baseline module list is incomplete (10 subpackages and several modules missing); the API names do not follow the repo's unit-suffix rule | `find src -name '*.py'`; `core/units.py` | `ARCHITECTURE.md` and `REPO_ALIGNMENT.md` §2 |

## 2. Found correct (checked, not changed)

- Repo numbers: 414 sourced functions, 476 records, 35 constants (`plan/STATUS.md`); 3656 tests (`plan/archive/2026-11-26_library-audit/AUDIT_2026-11-26.md`
  line 215); 6 CI combinations (`ci.yml`: 3 OS × 2 Python). The baseline commit is the same as remote `main`.
- Memory calculation 24 × 8 B × 128³ = 384 MiB and 3 GiB for 256³ (Appendix A). The number 24 matches the BSSN variable count.
- The AS-V04 statement "0/1000 → 95% upper limit ≈ 0.3%": the exact value is 0.299% (Appendix A).
- Equations, compared with standard forms (not read from the primary source; this remains the job of the agent):
  the matter term in the ADM Hamiltonian constraint and K_ij evolution equation; BSSN φ = ln(det γ)/12; the 1+log gauge; the photon/baryon equations
  in the MB95 Newtonian gauge, R = 3ρ_b/(4ρ_γ), the free-streaming hierarchy, adiabatic initial ratios;
  c_s = c/√(3(1+R)); D_V = [z D_H D_M²]^(1/3); analytic M marginalization for SN χ² − B²/A; w = −1 + u′/3 and
  the DE Jacobian expression; Schwarzschild b_crit = 3√3 M, photon sphere 3M, weak field 4M/b; the I_ν/ν³, j_ν/ν², α_ν ν
  invariants; the g³ and g⁴ rules; the Sod initial state; Sedov scaling; the comoving Poisson and continuity
  equations; T ∝ a⁻² in homogeneous expansion; t_ff = √(3π/(32Gρ)); the Jeans dispersion relation; gnomonic projection;
  relativistic Doppler β; the f_λ→f_ν Jacobian; 1.4826·MAD; Horne variance.

## 3. Changed and added files

| File | Change |
|---|---|
| `REVIEW_v1.1.md` | new (this document) |
| `architecture/REPO_ALIGNMENT.md` | new: rules verified from the repo, reuse, bib mapping, roadmap mapping, CI facts |
| `research/LICENSE_LEDGER.md` | new: license ledger (to be filled in) |
| `agent/validate_backlog.py` | new: deterministic validator of the backlog (standard library only) |
| `agent/backlog.json` | 65 changes (Appendix B): 4 new tasks (BASE07, DE00, LK12, SP11), priority split, dependencies, new fields `gate_ids`, `depends_on_any`, `requires_authorization`, `evidence`, `field_notes` |
| `agent/run_manifest_schema.json` | v1.1: `backend`, `diff_sha256` (mandatory when dirty), WAIVED + `waiver`, input license mandatory, PASS forbidden with `UNREAD` license, `oracle_type` in metrics |
| `agent/REPORT_TEMPLATE.md`, `agent/START_HERE.md`, `agent/DECISION_RECORD_TEMPLATE.md` | oracle type, `pending` rule, CI reading, ADR location and the list of required ADRs |
| `MASTER_ROADMAP.md` | §4 hardware correction and memory working set; new §8 acceptance projects, §9 critical path, §10 risk register |
| `verification/VERIFICATION_STANDARD.md` | `peak_rss_mib`, `backend`, `oracle_type`; WAIVED; statistical power; zero-error bound; test order; checklist |
| `work_packages/WP00…WP08` | a "v1.1 additions" section in each; WP00 BASE02 text corrected; new gates LK-V11, SP-V11 |
| `architecture/ARCHITECTURE.md`, `research/SOURCES_AND_DATA.md`, `README.md` | missing module list, existing keys, reading order |

## 4. Not done and left open

- No primary source was opened. The added published-result targets (§8) are **a selection**; numerical values were deliberately
  not written. The LK-V11 (<0.1%) and SP-V11 (<1 cm/s, <1 µs) thresholds are proposals as in v1.0; the text states
  from which source they will be verified.
- Licenses were not read; the license columns in the ledger are empty.
- No tests were run in the repo; how many classes BASE07 will fail is unknown, the first job is to measure that.
- The real VRAM of the GTX 1660 Ti was not read (the WMI field saturates at 4 GiB).
- The Stats-Lab, Uncertis and YKN APIs were not examined (as in v1.0, the job of BASE06).
- The Markdown tables are textual mapping tables; the datawiz `tablo.denetle` numeric column check was not applied to them,
  from its red lines the natural order, the title being above the table and the unit being in the header were applied.

## Appendix A — numerical checks (script and output)

Script: `numeric_checks.py` in this session's workspace (only `math`). Output verbatim:

```
24 f64 fields x 128^3 bytes = 402653184 = 384.0 MiB
24 f64 fields x 256^3 bytes = 3221225472 = 3.0 GiB
BSSN vars chi+gt+K+At+Gt+alpha+beta+B = 24
n=32: state 6.0 MiB; x6 (RK4 stages+scratch) 36.0 MiB; +3 deriv/var 54.0 MiB
n=64: state 48.0 MiB; x6 (RK4 stages+scratch) 288.0 MiB; +3 deriv/var 432.0 MiB
n=128: state 384.0 MiB; x6 (RK4 stages+scratch) 2304.0 MiB; +3 deriv/var 3456.0 MiB
N=1000: exact Clopper-Pearson upper(0/N, 95% one-sided) = 0.29912%; rule of three = 0.30000%
N=3000: exact Clopper-Pearson upper(0/N, 95% one-sided) = 0.09981%; rule of three = 0.10000%
N=100: 68% coverage MC sd = 0.047; +/-2sd = [0.587, 0.773]
N=100: 95% coverage MC sd = 0.022; +/-2sd = [0.906, 0.994]
N=500: 68% coverage MC sd = 0.021; +/-2sd = [0.638, 0.722]
N=500: 95% coverage MC sd = 0.010; +/-2sd = [0.931, 0.969]
b_crit/M = 3 sqrt3 = 5.196152422706632
```

Hardware (PowerShell, WMI, 2026-12-20): `RAM_GiB=15.9`; `CPU=Intel(R) Core(TM) i7-9750H CPU @ 2.60GHz cores=6
threads=12`; `GPU=NVIDIA GeForce GTX 1660 Ti AdapterRAM_MiB=4095`; `Drive C free_GiB=21.1`; `Drive D
free_GiB=263.9`; `Python 3.12.1`.

## Appendix B — backlog validator

The v1.0 backlog (with the missing `gate_ids` field derived from the acceptance text) with the same validator:

```
Checked 88 tasks; 77 of 78 spec gates are referenced.
ERROR    NR06: priority 'G3/G4' is not a single phase. Fix: use one of G0, G1,
         G2, G3, G4.
… (37 ERROR lines, all of the same kind)
WARNING  gate NR-V08 is defined in a spec but no task checks it. Fix: name it in
         a task's acceptance.
RESULT   FAIL: 37 errors, 1 warnings. Next: fix the first ERROR above and run
         this script again.
```
All 37 errors are the invalid phase value `priority 'G3/G4'`.

The v1.1 backlog:

```
Checked 92 tasks; 80 of 80 spec gates are referenced.
RESULT   PASS: 0 errors, 0 warnings. Next: none; backlog is consistent.
```
Exit code 0; duration 0.24 s; longest line 80 columns.

The conversion script wrote every change line by line (65 lines); the main ones: 37 priority splits, BASE06 → BASE04,
8 root tasks BASE06 → [BASE04, BASE07], BASE05 added to 6 data tasks, DE07 → [DE00, DE06, LK06, LK11], DE10 → [DE00, DE09],
LK06 → [LK05, LK12], SP07 → [SP06, SP11], NR02/NR05/LK02 acceptance texts, 4 new tasks, HY08 `depends_on_any`.

## Appendix C — manifest schema test

`Draft202012Validator.check_schema` passed with `jsonschema 4.22.0`. Number of errors on the sample manifests:

```
good: errors=0
dirty_without_diff (expect fail): errors=1
dirty_with_diff: errors=0
waived_without_waiver (expect fail): errors=1
pass_with_unread_license (expect fail): errors=1
blocked_with_unread_license: errors=0
missing_backend (expect fail): errors=1
```
