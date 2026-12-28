# Repo alignment — where the plan meets the existing kozmos rules (v1.1 appendix)

**Scope.** The v1.0 plan described the repo in general terms. This document lists the rules and ready-made parts verified by **reading** them on 20 December 2026 in the local clone
(`D:\Tasinan\Astronomy-and-Astrophysics`, HEAD `c101ecea610afc30b1cb1e14294ca19a9cb82100`, the same commit as `git ls-remote origin main`,
working tree clean). Next to each item is the file it was read from. The agent must still re-read in its
own working tree (the "reproduce the baseline measurements" rule in the README applies).

## 1. Source rule: the contract that v1.0 described incompletely

v1.0 (`WP00 BASE02`) said "the existing test only verifies path existence". This is incomplete. `tests/test_source_rule.py`
currently enforces the following:

1. At least one `@source` record on every public function; the key is defined in `bibliography/*.bib`; `where` is not empty;
   `status ∈ {read, pending}`.
2. A `References` section in the docstring, and in that section the name of each record in the form `[Key]`.
3. A `Verification` section in the docstring, and the `tests/...py` file named there must exist.
4. No Turkish letters in docstrings and record texts: **code documentation is in English**.
5. `@infrastructure("justification")` exceptions are justified and **at most 5** (4 filled at present; `plan/STATUS.md`).
6. The source of constants (`core/constants.py`) is defined.

The docstring section order is fixed: summary, equation, `Parameters`, `Returns`, `References`, `Validity`, `Verification`
(`plan/active/library/06_architecture/02_code_standards_and_source_citation.md` line 50).

### 1.1 Three gaps that directly affect the plan

| Gap | Evidence | Impact | Plan correction |
|---|---|---|---|
| The rule test **does not check classes and methods** | `_public_functions()` collects only `inspect.isfunction` objects; yet the code standard says "every function **and class**" (`02_code_standards…md` line 64) | Physics written in methods such as `Likelihood.loglike`, `Camera`, `HydroState`, `BSSNState.rhs` proposed by v1.0 enters without passing through the source gate | New task **BASE07**: extend the rule test to public classes and public methods; first measure how many classes fall out in the existing repo, then fix |
| Exception ceiling is 5, 4 are filled | `test_infrastructure_exemptions_are_justified_and_few` | Putting `@infrastructure` on all infrastructure functions such as manifest, hash, cache, reader exceeds the ceiling in the first task | Infrastructure helpers stay under a `_`-prefixed name or in a `_`-prefixed **module file** such as `core/_differentiation.py` (the rule test skips those whose last module-name component starts with `_`; modules such as `manifest.py` inside a `_`-prefixed **package** are not skipped). Raising the ceiling only by ADR |
| The same BibTeX key in two files | `Horne1986` and `TonryDavis1979` are in both `references.bib` and `references_spectroscopy.bib` | Since `bib_keys` takes a set union, the collision passes silently; since v1.0 proposed new `references_<domain>.bib` files, the risk grows | A "a key is defined in only one `.bib` file" test was added to the BASE02 acceptance |

### 1.2 The `pending` status and the "do not write before reading" prohibition

v1.0 `START_HERE` step 3 says "add the source decorator only when verified". The rule test, however, requires the decorator
on every public function; the two cannot be applied together. The repo's own rule is clearer: "Before a function is written, the
relevant section of the cited source is read" (`plan/active/library/07_roadmap.md`, Rules between phases), and the current number of `pending` records
is 0 (`plan/STATUS.md`). The v1.1 rule:

- `status="pending"` may be used temporarily on a branch; `pending = 0` before merging to the main branch.
- A release gate (R1 and above) cannot PASS while `pending > 0`.
- A relation derived in the project is linked with `@source("kozmos:derivation/<name>")` to the derivation under `plan/active/library/03_mathematics/`
  (the mechanism is defined at line 70 of `02_code_standards…md`; v1.0 did not mention it).

## 2. Naming and units

- Units are written as a suffix in the identifier (`mass_kg`, `comoving_distance_mpc`, `shadow_angular_diameter_uas`).
  `core/units.py` reads these suffixes with `unit_from_suffix` and checks them with `with_units`. The API names in v1.0
  (`drag_horizon(params)`, `matter_power(z, k)`) do not comply with this rule. Proposal: `drag_horizon_mpc`,
  `matter_power_mpc3`; no suffix for dimensionless outputs.
- Angle: the repo keeps angle as a separate `ANGLE` dimension (`core/units.py` header note); `rad s^-1` and `Hz` are separate.
  The v1.0 rule "all angles rad internal" is consistent with this; degree names with the `_deg` suffix.
- BASE03 "unit/quantity interface" is **not rewritten**: `core/units.py` (`Dimension`, `Unit`, `Quantity`,
  `with_units`) already exists. BASE03 only adds the missing units (e.g. `mpc3`, `uk2`, `jy`) and the manifest/hash part.

## 3. Ready-made parts per package (connect, do not rewrite)

The order is the package order. The note "not an independent oracle" is important: a comparison against a function in the same repo does not count as V3 in the verification
ladder (`VERIFICATION_STANDARD` "do not generate golden outputs from implementation under test").

| Package | Existing in the repo (read from STATUS.md) | How it is used |
|---|---|---|
| WP01 | `relativity.curvature` (`ricci_tensor`, `riemann_tensor`, `einstein_tensor`, `kretschmann_scalar`), `relativity.metrics` (6 metrics), `core/_differentiation.py` | In NR01, a cross-check of the 3+1 Ricci on a static metric; since both are in-repo, an analytic expression is also needed |
| WP02 | `relativity.geodesics.integrate_geodesic`, `stationary_axisymmetric_constants`, `normalize_tangent`; `relativity.metrics.kerr_eddington_finkelstein_metric` and `schwarzschild_eddington_finkelstein_metric` (a coordinate that crosses the horizon is **ready**); `black_holes.basics.critical_impact_parameter_m`, `photon_sphere_radius_m`, `shadow_angular_diameter_uas`, `kerr_photon_orbit_radius_rg`; `black_holes.kerr` circular-orbit energy/angular momentum/frequencies | The RT02 Hamilton solver is compared with `integrate_geodesic` (v1.0 mentions this as "existing Christoffel integrator" but does not give its name). The RT05 disk velocity from the `kerr_circular_orbit_*` functions. The EF metrics can be used for horizon crossing |
| WP03 | `cosmology.distances.Cosmology` (fields: `h0, omega_m, omega_lambda, w, wa, omega_r`), `cosmology.growth` | The BL01 parameter adapter derives from this class. The physical density (`omega_b_h2`) and `N_eff`, `T_CMB` fields **do not exist**; the adapter keeps them separate and does not modify `Cosmology` |
| WP04 | `archives.pantheon` (`load`, `read_covariance`, `read_table`), `cosmology.hubble_diagram` (`log_likelihood`, `best_absolute_magnitude`, `residual_vector`), `statistics.mcmc` (`ensemble_sample`, `split_rhat`, `rank_normalized_rhat`, `autocorrelation_time`, `sample_until_converged`) | The LK02 regression targets are **recorded in the repo**: `projects/hubble/result.json` (Ωm = 0.332 ± 0.018, H0 = 73.54 ± 1.02; `plan/active/library/07_roadmap.md` Phase 3) |
| WP05 | `cosmology.dark_energy.de_eos` and `de_rho_ratio` (CPL closed form); `projects/dark_energy/wcdm_analysis.py` and `wcdm_result.json` (SN-only wCDM grid posterior: w = −0.924 ± 0.154, Ωm = 0.292 ± 0.071, 1580 SN, no calibrators) | E1 "SN-only Pantheon+ reproduction" is partially **done**; this file is the CPL reference for DE-V01 and the regression target for E1. `distances.e_function` embeds CPL in the code; for arbitrary w(z) do not change `e_function`, open a separate `HistoryModel` path (backward compatibility) |
| WP06 | `star_formation.clouds` (`jeans_length_m`, `jeans_mass_kg`, `free_fall_time_s`, `sound_speed_m_s`), `mechanics.integrators` (`leapfrog_kdk_step`, `forest_ruth_step`) | The HY07 Jeans criterion and the HY06 KDK step must be consistent with these; again in-repo, not an independent oracle |
| WP07 | `astrometry.wcs` (TAN+SIP, `fit_sip`, `wcs_from_header`), `astrometry.triangles` (Groth 1986 triangle matching), `astrometry.solve` (`fit_wcs`, `refine_wcs`), `archives.gaia.cone_search` (via IRSA TAP), `archives.tap`, `archives.cache`, `photometry.detection` | The v1.0 architecture proposed `archives/gaia.py`: **the file already exists**. Gaia access is extended, not rewritten. v1.0 points to the ESA archive, the existing code uses IRSA: AS02 chooses which one to use by ADR |
| WP08 | `spectroscopy.extraction.optimal_extract` (Horne), `spectroscopy.velocity` (Tonry–Davis, `rebin_log_wavelength`), `spectroscopy.lines`, `spectroscopy.wavelengths.air_to_vacuum` | SP01–SP04 are built on top of these. There is **no** barycentric correction: there is no TDB in the `time` module (`plan/active/library/07_roadmap.md` Phase 2 and 6 "remaining"). New task SP11 |

## 4. Sources already in the bibliography

The v1.0 source ledger proposes its own keys; some **already exist** in the repo under a different name. Do not open duplicate records.

| v1.0 ledger key | Key in the repo | File |
|---|---|---|
| DESIDR2BAO | `DESI2025DR2` (arXiv 2503.14738) | `references.bib` |
| Planck2018VI | `Planck2020` (Planck 2018 VI, A&A 2020) | `references.bib` |
| Lang2010 | `Lang2010` | `references.bib` |
| Pantheon | `Scolnic2022`, `Brout2022` | `references.bib` |
| (none; WP07 HEALPix "official reference") | `Gorski2005` | `references.bib` |
| (none; WP04 approximate formula for r_d) | `EisensteinHu1998` | `references.bib` |
| (none; WP02 Kerr critical curve) | `Bardeen1972` | `references_black_holes.bib` |
| (none; WP08 barycentric time) | `Eastman2010`, `WrightEastman2014` | `references.bib` |
| (none; WP02 DOP853) | `DormandPrince1980` | `references.bib` |
| (none; WP04 sampler) | `GoodmanWeare2010`, `ForemanMackey2013`, `Gelman2013` | `references.bib` |

A key being present in the repo does not mean that record is `read` for a new use: the `where` field must point to the location of the new equation
and that section must be read.

## 5. Mapping to the existing roadmap

The repo's own roadmap (`plan/active/library/07_roadmap.md`) consists of Phase 0–10 and sets these rules:
(a) a phase does not close until the acceptance project **reproduces a published result**; (b) a field survey of its own is made before each
topic; (c) scope growth is written to the advanced-phase list, not to the running phase. v1.0 mentions none of these three.

| v1.1 package | Relation to the existing phase | Existing work left open as a prerequisite |
|---|---|---|
| WP00 | Phase 0–1 infrastructure | Phase 1 "remaining": `core/numerical/` (ODE, interpolation, root finding), uncertainty propagation. Before WP01/03/06 write their own ODE/interpolation code, it must be decided where this will stop (ADR) |
| WP04, WP05 | Phase 3 (done) and Phase 10 "combined probes", "Gaussian processes", "nested sampling" | none; the Phase 3 result is the regression target |
| WP07 | Phase 5 "remaining: an indexed (all-sky) astrometric solver" | WP07 is this item itself |
| WP08 | Phase 7 Spectroscopy (not started) and Phase 6 "barycentric correction" | Phase 2 TDB and Phase 6 barycentric correction → SP11 |
| WP02, WP01 | Phase 9 black_holes and Phase 10 "gravitational waves" | none |
| WP03, WP06 | Phase 10 "large-scale structure"; Phase 8 `galaxies/` | `core/numerical/` |

The counterpart of rule (a) for each package is in `MASTER_ROADMAP.md` §8: the published result to reproduce.

## 6. CI and environment facts

- CI: `ubuntu/windows/macos × Python 3.12/3.13` = 6 jobs; steps `pip install -e ".[verification,dev,plotting]"`,
  `ruff check`, `ruff format --check`, `pytest -m "not network"`. `mypy` is in the dev dependencies but does not run in CI
  (`.github/workflows/ci.yml`). Oracle tests (`astropy`, `pyerfa`) **run in fast CI**; if heavy
  oracles such as CAMB/CLASS/Cobaya are added to this setup, a build load is added to all 6 jobs → a separate, manually triggered job.
- The `gh` CLI is not installed; the CI result is read from the GitHub REST API (user memory note, 26 November 2026). There is no Linux
  locally; platform-specific breakages are visible only in CI. After every push, "passed" is not said until the CI result is read.
- Audit record (`plan/archive/2026-11-26_library-audit/AUDIT_2026-11-26.md` line 215): 3656 tests collected; in file order 3655 passed, 1 skipped;
  in random order 6 **network** tests were deselected by `-m "not network"` (the same audit, line 43). (Corrected on 2026-12-20: the review of that day read this as possible order dependence; it is not.)
- License: the repo is "All rights reserved" (`LICENSE`), `THIRD_PARTY_NOTICES.md` exists. No adaptation from GPL/LGPL code is made;
  external codes run only as oracles in a separate process. Details: `research/LICENSE_LEDGER.md`.
