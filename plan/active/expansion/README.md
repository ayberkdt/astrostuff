# AstroStuff / Kozmos — Scientific Expansion Program
**Agent handoff package · v1.1 · 20 December 2026** (repo-compared review on top of v1.0; change list and evidence in `plan/archive/2026-12-20_expansion-v1.0/REVIEW_v1.0_to_v1.1.md`)

## Where this plan lives and how it is tracked
- Register id `PLAN-EXPANSION`, state *active*, folder `plan/active/expansion/`; the register is `plan/PLANS.md`
  (generated from `plan/plans.json`). The superseded v1.0 is `plan/archive/2026-12-20_expansion-v1.0/`.
- Tracker: `agent/backlog.json`. A task's status changes only there, with run IDs in its `evidence` field; then run
  `python plan/tools/check_plans.py --write` (it validates the backlog through `agent/validate_backlog.py` and
  refreshes the progress line in `PLANS.md`). CI runs the same check in `tests/test_plan_tracking.py`.
- Decisions (ADRs) go to `plan/decisions/`. When the program closes or is replaced:
  `python plan/tools/check_plans.py --archive PLAN-EXPANSION --reason completed` (or `superseded --superseded-by …`).
- The relation to the library's own roadmap (`plan/active/library/07_roadmap.md`) is in
  `architecture/REPO_ALIGNMENT.md` §5: WP07 is the indexed solver of Phase 5, WP08 the spectroscopy of Phase 7,
  WP04/WP05 the combined probes and Gaussian processes of Phase 10.

## Purpose
To expand Kozmos, starting from the existing theoretical mechanics, cosmology, relativity and observational astronomy modules, so that it covers eight missing research areas. This is not a code delivery; it is an implementation specification, work list and scientific acceptance plan for a software agent with access to the source code.

**Starting point:** https://github.com/ayberkdt/astrostuff, `c101ecea610afc30b1cb1e14294ca19a9cb82100` seen on the `main` branch at review time (26 November 2026). Kozmos 0.2.0, Python ≥3.12, NumPy/SciPy. According to the STATUS.md records, 414 sourced functions, 476 source records, 35 constants; according to the audit report, 3656 test cases and 6 passing OS/Python combinations in the latest CI. The agent must reproduce the baseline measurements in its own working tree; the numbers in this ZIP are not a new test run.

## What should the agent read?
1. `agent/START_HERE.md` — the instruction to be given directly to the model.
2. `MASTER_ROADMAP.md` — dependencies, phases, priorities; in v1.1, §8 published-result acceptance projects, §9 critical path, §10 risk register.
3. `architecture/REPO_ALIGNMENT.md` (v1.1) — rules verified by reading the repo: the real scope of the source rule, the class gap, the exception ceiling, modules to reuse, existing bib keys, mapping to the existing roadmap. **Read before writing code.**
4. `architecture/ARCHITECTURE.md` — data contracts, modules, fit with the existing code.
5. `verification/VERIFICATION_STANDARD.md` — minimum scientific and numerical test policy.
6. `work_packages/WP*.md` — detailed physics, algorithms, work packages and acceptance criteria for each area.
7. `research/SOURCES_AND_DATA.md` — sources and data access routes; explicit tracking of source status.
8. `research/LICENSE_LEDGER.md` (v1.1) — the ledger in which tool and data licenses are to be recorded after being read.
9. `agent/backlog.json` — executable task graph, dependencies and acceptance; checked with `python plan/active/expansion/agent/validate_backlog.py` (v1.1).
10. `agent/REPORT_TEMPLATE.md` — the evidence report to be produced after each piece of work.

## First decision
Do not start writing all eight areas at once. First the WP00 infrastructure, then small, verifiable vertical slices. The first piece of work to present to a user in order to increase Kozmos's research value: non-parametric dark-energy information content with real SN+BAO data. Non-parallel alternative: a shadow model validated by black-hole ray tracing. Full Einstein-Boltzmann and numerical-relativity solvers are large independent projects; production-scale HPC, merging black holes or galaxy-formation predictions are not included in the MVP scope.

## Packages
| ID | Area | First scientific product | Upper scope |
|---|---|---|---|
| WP01 | Numerical relativity | Minkowski + gauge wave + linear wave | BSSNOK, constraints, horizon, puncture, wave extraction, AMR |
| WP02 | Relativistic ray tracing | Schwarzschild/Kerr null-ray shadow | Invariant radiative transfer, polarization, GRMHD snapshot |
| WP03 | Boltzmann perturbations | Linear matter + photon transfer | TT/TE/EE, neutrinos, lensing, accuracy control |
| WP04 | CMB/BAO likelihood | DESI DR2 BAO + Pantheon+ (v1.1: + LK12 r_drag provider) | Planck low/high-ell, nuisance, covariance |
| WP05 | Dark-energy inverse | w(z) information modes | GP, regularized inverse, Bayesian posterior, design |
| WP06 | Galaxy/hydro | Sod, Sedov, self gravity | Cosmological PM, cooling, subgrid comparison |
| WP07 | All-sky astrometry | Blind plate solve, all-sky index | HEALPix, epoch propagation, distortions, false-positive audit |
| WP08 | Spectroscopy | Real SDSS spectra redshifts/lines | DESI resolution, RV, covariance, raw extraction validation |

## What was not done?
- The repo was not modified; no tests or simulations were run.
- Plan thresholds are **proposed acceptance targets**; they are not results measured from existing performance or the literature.
- The identities and official sources of the references were researched. Verifying every equation at the level of full text, page and sign convention is the coding agent's task. A `read` status cannot be fabricated.
- No new data or software copies are being distributed. License and download terms will be checked at data acquisition.
- Priority and scope recommendations are my design decisions; durations are not guaranteed. (v1.1: the v1.0 hardware assumption was "M1 8 GB or GTX 1660 Ti"; the machine in this session was measured: i7-9750H, 15.9 GiB RAM, GTX 1660 Ti, C: 21 GiB free. Details in `MASTER_ROADMAP.md` §4.)
