# WP00 — Baseline, interface and scientific governance

## 0. Non-negotiable
Do not overwrite the repository, delete tests, lift tolerance without evidence, or mark pending sources read. Work in a new branch from user's actual HEAD after checking git status, use small commits. Preserve existing behavior and licensing. No large dependencies, paid compute, HPC job or full catalog download without budget/authorization. Existing contributors' uncommitted changes not ours.

## 1. Tasks
BASE01 inventory source files, public API, tests, dependency versions, source registry, actual license, packaging and CI. Run exact baseline commands `python -m pytest -m "not network"`, `ruff check .`, `ruff format --check .` in suitable available environment; record skipped/failed tests and walltime. If environment cannot run, record blocker not fabricated report. Capture existing STATUS and registry; do not edit generated status manually.
BASE02 source audit and documentation gate. Inspect tests/test_source_rule.py. (v1.1 correction: the existing test checks more than path existence — key defined in bibliography, non-empty `where`, status in {read, pending}, `References` section naming each key, `Verification` section naming an existing test file, English-only docstrings, at most 5 `@infrastructure` exemptions; see `architecture/REPO_ALIGNMENT.md` §1. It does not check semantic adequacy, classes or methods.) Add proposed mapping from equation to exact test identifiers/source location; ensure chosen independent reference. Add tests of source-key validity and status logic without changing existing contract.
BASE03 shared typed contracts and manifest. Unit conversions and nonfinite validation, data schema checks; versioned run/config/data manifests and data cache; test deterministic hashing. No unnecessary shared abstraction, use existing core where applicable. Optional extras for oracle.
BASE04 test hierarchy and fixture provenance: fast/slow/network/oracle/convergence, separate CI matrix with optional manual expensive workflow. Small offline smoke fixtures independent from code under test. Baseline reports with git SHA.
BASE05 resource estimates and job templates (no real execution): CPU threads, peak RSS, disk, walltime, run limit; start pilot only. Per-package risk and license review.
BASE06 integration ADRs: actual public APIs and permissions for Stats-Lab, YKN; if not available, write interface and leave adapter TODO (not fake API). Dependency graph and package task acceptance reports.

## 2. Acceptance criteria
- Exact base HEAD, no loss of existing public API, baseline status and regression.
- A new intentionally uncited public math routine fails source gate. Trace test checks location and exact test id for a sample new function. "Read" means actually opened source text and resolved notation, not DOI exists.
- Run manifest validated against schema and deterministic hash; data artifacts not committed unless appropriately licensed.
- CI fast network-free, optional jobs clearly labeled and no hidden failure suppression.
- ORACLE and NATIVE backend labels verified by test.
- Authorizations and compute estimates explicit. No unsupported solver status as done.

## 3. v1.1 additions
- **BASE07** (new, after BASE02): extend the source rule to public classes and public methods, as the repository's own
  code standard already requires ("every function and class", `plan/active/library/06_architecture/02_code_standards_and_source_citation.md`).
  First measure how many existing classes/methods would fail and record the list; fix or justify them in the same
  task so the main branch stays green. Add a test that a BibTeX key is defined in exactly one `.bib` file
  (`Horne1986` and `TonryDavis1979` are currently defined in both `references.bib` and `references_spectroscopy.bib`).
- **Infrastructure exemption budget**: 4 of 5 are used. Manifest, hashing, cache and reader helpers stay private
  (`_` prefix, or a `_`-prefixed module file such as `core/_manifest.py`). Raising the cap needs an ADR.
- **`pending` policy**: allowed on a work branch; merging to `main` requires `pending = 0`; no release gate R1+ is PASS
  with pending records. Project-derived relations use `@source("kozmos:derivation/<name>")` with the derivation under
  `plan/active/library/03_mathematics/`.
- **BASE01 addition**: run the suite in file order and in random order and report both (the last audit's random-order
  runs deselected only the 6 network tests, `plan/archive/2026-11-26_library-audit/AUDIT_2026-11-26.md` lines 43 and 215). Read the CI result from the GitHub API after each
  push; local Windows success is not CI success.
- **BASE03 scope**: `core/units.py` already provides `Dimension`, `Unit`, `Quantity`, `with_units` and suffix parsing.
  Extend it (missing units such as Mpc³, µK², Jy) instead of adding a parallel unit layer.
- **BASE04 addition**: heavy oracles (CAMB, CLASS, Cobaya, clik, Einstein Toolkit, Astrometry.net) never enter the
  6-job fast CI; they run in a separate manually triggered workflow with a pinned environment.
- **BASE05 addition**: fill `research/LICENSE_LEDGER.md` for each tool/dataset before its first use; data cache root
  on a disk with recorded free space (on the current machine D:, not C:).
- **Acceptance (additional)**: `python plan/active/expansion/agent/validate_backlog.py` exits 0 after every backlog status update.

## 4. Implementation-ready specifications for the first patches (v1.1, measured 2026-12-20)

These specify the first five tasks of the critical path down to files, tests and commands. Numbers marked
"measured" were read from the repository on 2026-12-20 (branch `plan-tracking-and-expansion`, base
`c101ecea610afc30b1cb1e14294ca19a9cb82100`); the agent re-measures before acting.

### BASE01 — baseline
Run from the repository root and keep the raw output under `benchmarks/baseline/<date>/` (not committed if large):
```
git rev-parse HEAD
git status --porcelain
python -m pip install -e ".[verification,dev,plotting]"
python -m ruff check .
python -m ruff format --check .
python -m pytest -m "not network" --junitxml=baseline.xml
python -m pytest -m "not network" -p randomly --junitxml=baseline-random.xml
python bibliography/verify.py --only citations
python plan/tools/check_plans.py
```
Note: `verify.py --only citations` rewrites the timestamp in `bibliography/VERIFICATION_SUMMARY.md` and
`bibliography/verification_record.json` (observed 2026-12-20); restore them with `git restore` unless a new record
is intended. Record: collected/passed/skipped/deselected per run and wall time; Python, NumPy, SciPy, Astropy versions; the CI
result of the base commit read from the GitHub REST API. The last audit's figures (3656 collected; 3655 passed and
1 skipped in file order; 6 network tests deselected under `-m "not network"`) are the comparison point
(`plan/archive/2026-11-26_library-audit/AUDIT_2026-11-26.md`, lines 43 and 215).

### BASE02 — source gate additions (tests only, no library change)
File: `tests/test_source_rule.py`. Add:
1. `test_bibtex_keys_are_defined_once`: parse every `bibliography/*.bib`, fail on a key defined in more than one file.
   Measured: fails today for `Horne1986` and `TonryDavis1979` (`references.bib` and `references_spectroscopy.bib`).
   The same patch removes the duplicate entries (keep the one in the domain file if identical; if they differ, stop
   and report).
2. `test_where_names_a_location`: `where` contains a section, equation, table, page, figure, TeX label or file
   name pattern (regex agreed in the patch), so that "read" records cannot point at a bare DOI.
3. A negative test that a deliberately uncited public function defined in a temporary module fails the rule
   (the roadmap's Phase 0 acceptance, now as a permanent test).

### BASE07 — classes and methods
Measured scope (script that walks `kozmos` like `_public_functions`): **39 public classes, none with `@source`**;
8 of them are exception classes and most of the rest are result containers (`WcsSolution`, `LinearFit`, `Chain`,
`OptimalExtraction` …). **14 public methods, none with `@source`**: 10 in `core.units`
(`Dimension.of`, `Dimension.is_dimensionless`, `Unit.is_convertible_to`, `Unit.conversion_numerator_denominator`,
`Unit.parse`, `Quantity.to_value`, `Quantity.to`, `Quantity.drop_angle`, `Quantity.isclose`, `Quantity.sqrt`),
`cosmology.distances.Cosmology.flat`, `mechanics.hamiltonian.LegendreHamiltonian.velocity` and `.derivatives`,
`statistics.mcmc.Chain.flatten`.

A blanket "every class carries `@source`" rule would fail 39 classes at once and push data containers into the
5-slot infrastructure budget (4 used). Proposed rule instead, to be accepted by ADR:
- Exception classes and classes whose only public callables are generated (dataclass fields, `__init__`, `__repr__`)
  are exempt by category; the test recognises them mechanically.
- Every other public method is checked exactly like a public function (record, `References`, `Verification`,
  English). Methods of one class that implement one documented equation set may share the class's records through a
  `@source` on the class, which the test then reads for each method.
- Proposed first mapping, **not verified** (the agent reads the cited text before writing `status="read"`):
  `Cosmology.flat` → the flat closure ΩΛ = 1 − Ωm − Ωr, same source as `e_function`; `LegendreHamiltonian.velocity`
  and `.derivatives` → the Legendre transform relations already cited in `mechanics/hamiltonian.py`;
  `core.units` methods → [SIBrochure9] sections already cited in the module docstring; `Chain.flatten` → pure array
  reshaping: rename to `_flatten` with a public alias is not allowed (it would bypass the rule), so either an
  infrastructure exemption (5 of 5) or a class-level exemption category "container helpers" in the ADR.
- Acceptance: the list above shrinks to zero unexplained items; full suite green; infrastructure exemptions ≤ 5.

### BASE03 — run record helper
Measured: `projects/hubble/hubble_analysis.py` (lines 164–179) and `projects/dark_energy/wcdm_analysis.py`
(lines 83–115) each build the same run record by hand (`time`, `code.kozmos`, `environment.python/numpy/scipy`; the
Hubble one also `git_summary()`). BASE03 moves this into one private helper (`src/kozmos/_provenance.py`; private,
so it stays outside the source rule and the exemption budget) that writes the v1.1 run-manifest fields
(`agent/run_manifest_schema.json`: commit, dirty + `diff_sha256`, `backend`, inputs with SHA-256 and licence, seed,
walltime, peak RSS). Acceptance: both projects use it; re-running them reproduces their stored numbers
(`result.json`, `wcdm_result.json`) within the stored precision; a manifest validates against the schema
(jsonschema is a test-only dependency, so it goes into the `dev` extra by the same patch).

### BASE04 — test hierarchy and heavy oracles
Measured: markers `oracle`, `network`, `slow` exist in `pyproject.toml`; the 6-job CI runs `-m "not network"`
and therefore runs the astropy/erfa oracle tests. Add a separate workflow `.github/workflows/oracle-heavy.yml`
(`workflow_dispatch` only, Ubuntu, pinned versions) for CAMB/CLASS/Cobaya/clik/Astrometry.net; mark such tests
`@pytest.mark.oracle_heavy` and skip them with a visible reason when the tool is absent. The fast CI must not install
any heavy oracle. Acceptance: fast CI time does not grow by more than the new unit tests; the heavy workflow runs
green on a pinned toy case.
