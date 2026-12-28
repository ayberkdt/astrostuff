# Architecture & API contract

## Baseline
Existing `src/kozmos`: `core/_differentiation.py`, `core/units.py`, `mechanics/{lagrangian,hamiltonian,integrators,noether,energy}.py`, `relativity/{metrics,geodesics,curvature,special,weak_field}.py`, `black_holes/{basics,kerr,accretion}.py`, `cosmology/{distances,dark_energy,growth,hubble_diagram,scalar_field}.py`, `archives`, `astrometry/{matching,solve,triangles,wcs}.py`, `spectroscopy/{extraction,lines,velocity,wavelengths}.py`, `photometry`, `statistics`, `io/fits.py`. Source registry `_sources.py`, `tests/test_source_rule.py`, bibliography/*.bib, `plan/STATUS.md`. The agent must rediscover them; the paths below are proposals, do not directly delete/rename existing files.

## Proposed modular organization
```
src/kozmos/
  core/{grids,diagnostics,provenance,linear_algebra}.py
  numerical_relativity/{state,fd,adm,bssn,gauge,boundary,initial_data,evolve,constraints,waves,horizons}.py
  raytracing/{camera,metric_adapter,hamiltonian,trace,transport,emission,polarization,observables}.py
  cosmology/
    perturbations/{parameters,background,thermo,initial_conditions,hierarchy,solver,sources,los,spectra}.py
    likelihoods/{base,bao,supernova,cmb,combined,external}.py
    reconstruction/{basis,history,forward,jacobian,prior,inverse,diagnostics,design}.py
  hydrodynamics/{grid,eos,riemann,reconstruction,flux,update,boundary,gravity,cosmological,subgrid}.py
  astrometry/{index,hashing,all_sky,verification,epoch,distortion}.py
  spectroscopy/{spectrum,io,calibration,templates,redshift,rv,validation}.py
  archives/{desi,sdss,planck,gaia}.py
  verification/ (optional oracle adapters separated from runtime)
tests/
  unit/ property/ oracle/ convergence/ integration/
benchmarks/
  WP01/... WP08/...
projects/
  dark_energy_information/... raytracing_benchmark/...
bibliography/
  references_<domain>.bib
```
Optional extras: `verification` (Astropy/ERFA, existing), `boltzmann-oracle` (CAMB, CLASS separate due build), `cosmo-likelihood` (Cobaya/Planck clik optional), `spectroscopy-oracle`, `accel` (Numba/JAX or compiled backend; ADR + profiling first). No forced runtime dependencies. Keep NumPy/SciPy default if feasible. Heavy external codes run via subprocess/isolated environment, version pinned, machine-readable output. Licensing check before adapting code; cite equations and reimplement rather than copy. Public repo is not automatically open-source licensed.

## Data contracts
- Immutable dataclasses for configuration, typed enums for coordinate/gauge/convention. Arrays `np.float64`, shape documented; optional batch dimensions explicit. All angles rad internal, degrees named suffix only; unit conversion centralized.
- GR metric: signature (-,+,+,+), coordinates ordered (t, x1, x2, x3), geometric G=c=1 per config, `mass_scale` with explicit conversion; g_cov shape (...,4,4), g_inv likewise. `metric_derivatives(x)` shape (...,4,4,4) index convention documented; oracle test analytic derivative. Null tangent future-directed in physical orientation; backward ray integration affine parameter direction declared. No mix of contravariant and covariant momenta.
- 3+1 grid: spatial components xyz, tensor shape (3,3,nx,ny,nz) or packed symmetric 6 uniquely documented; ghost width and physical slice explicit; computational domain vs physical domain.
- Cosmology: h0 km/s/Mpc, physical density omega_b_h2 vs dimensionless Omega_b distinct, k in Mpc^-1, eta conformal comoving length Mpc (c=1 in solver), P(k) Mpc³, Cl dimensionless or µK² explicitly; no hidden h scaling. Parameter adapter from existing Cosmology and extensions validated; neutrino species, temperature and optical depth optional with defaults explicit.
- `Spectrum`: wavelength_vacuum_angstrom[λ], flux_density[N], inverse_variance[N], mask[N], optional resolution operator (banded), object_id, frame, metadata. Never silently convert air, loglam, barycentric frame or normalized flux. Unequal camera grids separate initially.
- `CatalogTile`: ICRS, epoch, proper motion convention with cos(dec), source IDs int64, uncertainty, magnitude; `PlateSolution`: CRPIX (FITS one-based), CRVAL, CD, projection, optional SIP, match IDs, score, flags, uncertainty.
- `HydroState`: conserved `rho, rho_v[ndim], E` per cell, units, EOS; distinguish physical/comoving convention. Negative densities/pressures fail or explicit positivity repair reported. Time step and floor events recorded.
- `ObservationBlock`: observed vector y, explicit row labels/units, model prediction callable, covariance OR versioned factor, selection, nuisance parameters, data digest; Cholesky-based whiten, no matrix inversion default. No double count common data. `RunResult`: status, arrays, error diagnostics, units, manifest.
- All API methods validate non-finite values, array shapes, monotonic coordinates, positive-definite covariance and physics domain. No hidden NaN-to-zero policy.

## Reproducibility
Run manifest JSON fields: schema_version; git_commit; dirty; command; config and SHA256; Python, NumPy, SciPy + oracle versions; OS/arch; seed/random generator; data ids, license, URL, SHA256, byte count; units/gauge; build flags; solver settings; walltime/peak RSS; convergence criteria; exclusions; status. Every benchmark writes metrics.csv/json, plots, manifest, stdout/stderr. Dirty-tree baseline permitted for development; release report must have clean commit or immutable diff hash.
Cache outside repo, content-addressed. Network downloads explicit and resumable; hash locally verified; do not commit large archives. Fixtures small and legally redistributable, else derive synthetic analogs and store public selection IDs. `data manifest` stores access dates and provenance.

## Source/YKN trace
Existing source decorator records key, specific equation location, status and note. Public scientific entry points must keep that. Use source keys already defined if matching genuine reference, else add BibTeX. Method derivations: assumptions, symbols and unit conversions; if new relation derived, link parent equations, derivation and verification. A bibliography existence test is not semantic evidence. Add test mapping to exact test IDs and independent oracle type. Proposed machine-readable registry records: subject, source_id, location, status, assumptions, equation_digest, implementation, tests, oracle, limitation, review_state. Do not weaken existing source gate; use YKN only once actual API validated; record adapter as optional rather than hard-code imagined decorator API.

## Cross-package interfaces
- `MetricProvider`: static analytic, tabulated 3+1 metric; `evaluate(x)->g_cov, derivatives, validity`. Dynamic interpolation error gets own validation.
- `BackgroundProvider` / `PerturbationProvider`: H(z), D_M(z), r_drag, Cl, P(k), transfer; flags for unsupported model or parameter domain. Native and external implementations return common structure.
- `Likelihood`: `predict(theta)`, `loglike(theta,nuisance)`, `whitened_residual()` when Gaussian; avoid pretending Poisson or exact low-ell likelihood is Gaussian.
- `HistoryModel`: `w(z)`, `log_density_ratio(z)`, domain, high-z extension, derivative support. WP05 -> background/likelihood. For arbitrary w crossing -1 no arbitrary fluid perturbation closure; background-only until PPF/other verified.
- `FieldSnapshot`: coordinate convention, sample spacing, timestamp, density/pressure/velocity/metric fields; ray tracing can read independently validated snapshots.
- `UncertaintyProvider`: Jacobian/JVP, factorized cov, posterior samples, resolution map; optional Uncertis adapter with numerical comparison to internal reference.

## v1.1 corrections
- **Baseline list is incomplete.** Also present in `src/kozmos` (read 2026-12-20): `coordinates/{precession,transforms}`,
  `ephemeris/kepler`, `observing/{detector,planning,refraction}`, `radiation/{infrared,magnitudes}`,
  `reduction/{calibration,cosmic_rays,sky}`, `stars/{imf,scaling,structure}`, `star_formation/{clouds,laws}`,
  `time/{julian,scales}`, `timeseries/periodogram`, `visualization/stretch`, `core/{angles,constants}`,
  `photometry/{aperture,background,detection,psf}`, `statistics/{fitting,mcmc,robust}`, and
  `archives/{cache,gaia,heasarc,pantheon,skyview,tap,twomass}`.
- **`archives/gaia.py` already exists** (IRSA TAP). The proposed `archives/{desi,sdss,planck,gaia}.py` therefore
  means: add `desi`, `sdss`, `planck`; extend `gaia`.
- **Source trace for classes.** The proposed classes (`MetricProvider`, `Likelihood`, `HistoryModel`, …) hold
  physics in methods, which the current rule test does not inspect. BASE07 closes this before the first such class.
- **`core/{grids,diagnostics,provenance,linear_algebra}.py`** overlaps the repository roadmap's planned
  `core/numerical/`; one ADR decides the layout (`agent/DECISION_RECORD_TEMPLATE.md`).
- Full list of repository-verified constraints: `architecture/REPO_ALIGNMENT.md`.
