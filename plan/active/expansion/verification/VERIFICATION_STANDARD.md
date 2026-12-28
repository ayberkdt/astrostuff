# Scientific verification and validation policy

## Terminology
Verification: solve the stated equation correctly. Validation: agreement of model predictions with a defined physical measurement, with uncertainty and scope. Code-to-code comparison is verification, not observational validation. Citation is traceability; it does not prove equation correctness. Every claimed result must have a measurable artifact.

## Evidence ladder
V0 dimensional and convention checks; V1 analytic limit/exact manufactured solution; V2 numerical order/refinement; V3 independent oracle; V4 observational or cross-instrument validation where appropriate; V5 adversarial robustness, uncertainty/coverage and performance. A given test may cover multiple rungs. No single number or test count implies science-ready.

## Standard tests
- Unit tests: analytic values, shape, domain, NaN/Inf rejection, error type, boundary, zero and small/large scale.
- Property tests with reproducible seeds: symmetries, frame/gauge invariants, conservation, positivity, identity maps, scaling; don't assert coordinate-dependent quantities invariant.
- MMS (manufactured solution): choose smooth solution, compute forcing with independent symbolic derivation or high precision; implement manufactured source separately. Use expected convergence before roundoff plateau. PDE physical source test and MMS separate.
- Refine h, dt, tolerance, ellmax, k-grid, image pixels, catalog density, wavelength separately; at least 3 levels and report norm. For same grid norms project to common grid without overstating order. p = log(E_coarse/E_fine)/log(r). For unknown exact solution three-grid Richardson use aligned grids; verify monotonic asymptotic range; report exceptions/shocks where expected degradation occurs. GCI only when assumptions hold; safety factor predeclared and both observed order and mesh ratios recorded. Do not use GCI to claim physical model uncertainty.
- Floating point/conditioning: nondimensionalize, cancellation, extreme regimes, Hessian near singular, Cholesky SPD or explicit rank-deficient model. Compare selected cases high precision (mpmath optional) or independent exact formula. No generic abs=1e-12 when physical scale 1e-27; per-component scale and abs+relative tolerance justified.
- External oracle: pin versions/config and units; independently generate fixture. Do not generate golden outputs from implementation under test. Avoid identical copied formulas. Record oracle limitations and compare more than a single point.
- Mutation testing targeted physics signs, factors, gauge indices, units, masks, boundary conditions; detect actual physics mutations; equivalent mutations documented. Baseline score per package, incremental score only meaningful on same mutant set. Never combine distinct mutation suites as one global percentage.
- CI fast network-free across current supported systems; slow/optional external tests separate and visibly SKIP with reason. New code should not break existing tests/style. Tests not run must be labeled NOT_RUN, not PASS.
- Real-data robustness: split calibration/validation/heldout by source/object, instrument/field, not random rows leaked across splits. Compare uncertainty-normalized residuals also high-S/N systematics and selection bias.
- Monte Carlo: seed registry, prior/predictive separation, synthetic coverage with binomial confidence interval, convergence diagnostics, effective sample size, independent chain checks. Use likelihood-consistent noise incl correlations; do not reuse same synthetic noise for tuning and final assessment.

## Acceptance metrics (proposed engineering targets)
Read each WP for domain-specific values. Establish exact units/norm; thresholds are starting proposals, not claims from references. If unreachable, record failure evidence; approve revised scope/tolerance only with physics/numerics justification before rerunning held-out cases. At least one metric for accuracy, one for convergence, one for robustness, one for reproducibility.
- Errors near zero: |a-b| ≤ atol + rtol × max(|a|,|b|) with atol on physical scale. For fields use L1/L2/L∞ and masked region defined before test.
- Conservation: residual normalized by characteristic energy/mass/momentum or flux budget, both instantaneous and worst over run. Boundary fluxes included.
- Covariance: symmetry and SPD checked; use solve and logdet via Cholesky. No silent jitter. Document any regularization, effect on likelihood and conditioning.
- Baseline performance: wall time and peak memory from controlled repeated runs; median, spread, number of iterations. Hardware and threads recorded. No claim of speedup without equal accuracy and workload.
- Observations: standardized residuals, median bias, robust scatter, catastrophic outliers, coverage and uncertainty intervals. Use independent instruments when feasible. A reference pipeline is itself uncertain; do not treat all differences as Kozmos error.

## Required benchmark deliverable
`benchmark_id, commit, date, dataset_hash, config_hash, algorithm, backend, domain, units, reference, oracle_type, expected, observed, threshold, pass_fail, time_s, peak_rss_mib, notes`. (v1.1: `peak_rss_mb` → `peak_rss_mib` to match the run manifest schema; `backend` ∈ {NATIVE, REFERENCE_BACKEND}; `oracle_type` ∈ {ANALYTIC, EXTERNAL_CODE, OBSERVATION, SAME_REPO_CONSISTENCY}.)
All plots with axes/units, units in data files, reference curves, residuals, convergence slopes, error bars where appropriate. CSV + JSON for audit; artifacts saved with run ID. Include failure examples and limitations. Threshold specification precedes code and test run. A PASS must link raw evidence.

## Exit checklist
- [ ] Source read and exact location, source license reviewed.
- [ ] Independent reference (not self compare); equations and conventions reviewed.
- [ ] Analytic/synthetic and property tests; near-singular, invalid domain tests.
- [ ] ≥3 refinement levels where appropriate.
- [ ] Oracle or observation test with pinned input/output.
- [ ] Regression: existing suite green, tool output recorded.
- [ ] No unnecessary network dependency in fast tests; explicit skipped tests.
- [ ] No new runtime external dependency without ADR.
- [ ] Artifact manifest includes all data and code versions, limitations, raw metrics.

## v1.1 additions
- **Same-repository comparisons are not V3.** Agreement with another kozmos function (for example
  `black_holes.basics.critical_impact_parameter_m` for RT03) is recorded as `oracle_type = SAME_REPO_CONSISTENCY`. V3
  requires an analytic reference written from the primary source or an external code.
- **WAIVED** is a status distinct from PASS: it needs a written reason, the person who approved it, the scope it
  covers and an expiry (for example "until LK12"). A waived gate never counts toward a release gate R2+.
- **Statistical power before a coverage gate.** State N and the Monte Carlo band of the estimated coverage before the
  run: for nominal 68%, √(0.68·0.32/N) (N = 100 → ±2σ band [0.587, 0.773]; N = 500 → [0.638, 0.722]). A pilot whose
  band contains every plausible failure is not an acceptance test.
- **Zero-failure bounds.** For 0 failures in N trials use the exact one-sided bound 1 − α^(1/N) (N = 1000, α = 0.05:
  0.299%), not "zero rate".
- **Test order.** Report file-order and random-order runs separately; a test that passes only in one order is a
  defect, not a PASS.
- **Exit checklist addition**: [ ] `pending` source records = 0 on the branch to be merged; [ ] `research/LICENSE_LEDGER.md`
  row filled for every tool and dataset used; [ ] `python plan/active/expansion/agent/validate_backlog.py` exits 0.
