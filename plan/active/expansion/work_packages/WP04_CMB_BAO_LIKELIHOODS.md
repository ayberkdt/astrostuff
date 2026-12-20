# WP04 — CMB, BAO and joint cosmological inference

## 1. Goal
Kozmos produces the Pantheon+ SN likelihood and the ΛCDM/wCDM result with `archives.pantheon`, `cosmology.hubble_diagram`, `statistics.mcmc`. Keep this module. New likelihood interface, DESI DR2 BAO, optional SDSS/eBOSS BAO with separate provenance, Planck 2018 baseline (explicit release) and combined SN+BAO(+CMB). The full Planck nuisance likelihood and the distance-prior approximation are not the same thing. First native BAO and the official Planck adapter; later a verified native lite likelihood. If our own CMB Cl solver is not ready, CAMB/CLASS as an explicit backend; do not wait for WP03 to finish.

## 2. Observable math
D_H(z)=c/H(z), D_M(z)=transverse comoving distance, D_V(z)=[z D_H D_M²]^(1/3). BAO release row types D_M/r_d, D_H/r_d, D_V/r_d or inverted reciprocals with different fiducial scales. The original row order and convention of the data table must be preserved. r_d is the comoving sound horizon at the drag epoch; model params include Ωb h², Ωm h², radiation, recombination or free-r_d. In separating H0 and r_d with BAO only there is a degeneracy; without a calibrator there is no H0 precision claim.
Gaussian joint vector residual r=y−m, Σ covariance. L=chol(Σ), u=L^-1 r, logL=-1/2(u·u+2∑log L_ii+n log2π) if normalization used. Fixed Σ normalization irrelevant for within-model relative logL, but evidence and model comparisons need consistency. Don't invert matrix. Validate units, indices, SPD, release checks; covariance with correlation coefficients converted only once. If covariance parameter-dependent include logdet.
SN data: existing Pantheon+ magnitude model and calibrators separate. For SN-only nuisance absolute magnitude M with flat prior, r=d−m0, A=1ᵀΣ^-1 1, B=1ᵀΣ^-1r, χ²_marg=rᵀΣ^-1r−B²/A (plus normalization log A and prior caveat). Cholesky solve. For SH0ES calibrators use correct distance-ladder covariance and absolute magnitude convention from data release; never independently multiply H0 prior derived from same calibrators.
CMB: primary ClTT/TE/EE, optional lensing φφ. Theory Cl vs bandpowers via windows/beam/calibration with release-specific conventions. Low-ell likelihood non-Gaussian; do not replace with simple Gaussian mean. High-ell Planck plik nuisance terms foreground, point sources/dust/calibration; use official version or lite released likelihood with known marginalization. Never use a digitized plot as raw likelihood. T/µK², Cl versus Dl, lens potential normalization, lmax and channel selection explicit.
Combined logL= sum of independent blocks only after independence/data overlap audit; correlated blocks require joint covariance or release-supported combination. Priors including parameter domain, normalization and origin logged. Use model indicator for free-r_d, CMB-calibrated, background-only or full perturbation.

## 3. Data acquisition
DESI DR2 BAO official publication and release page; download exact likelihood tables/covariance from linked releases (not transcribed PDF if machine readable). Pin file URLs/version/hash, parse robustly. DR1 separate for regression, never combine DR1 and DR2 overlapping measurements as independent. DESI Lyα combined SDSS/DESI variants must not be duplicated. Explicit row mapping, redshift, tracer, covariance units; check data release recommended full combination.
Pantheon+ existing archive; regression against stored Hubble result. Planck 2018 baseline TT/TE/EE low/high ell with official likelihood data and clik or verified lite; license and local download size check. Optional Planck PR4 likelihood separate study; do not blend baselines. Official release manifest includes nuisance parameter ranges and version. Reproducible minimal synthetic covariance fixtures in git.

## 4. Implementation
`ObservationBlock` abstract protocol; `BAOData`, `BAOLikelihood`, `SNAdapter`, `CMBLikelihood`, `JointLikelihood` and `ParameterSpace`. `BAOData.from_release(manifest)`; pair of covariance/data arrays with labelled rows. `predict(background, rd)` returns same ordering; user choice free rd vs derived verified WP03 drag horizon. `loglike(theta)` selects backend. `chi2_contributions` only appropriate Gaussian blocks; correlated rows not independent chi2.
External adapters `CambProvider`, `ClassProvider`, `CobayaPlanckAdapter`; pinned environment, no implicit installing huge deps. CMB external backend validates supported model and ell range, nuisance values. Cache theory spectra by full physics settings and model parameters, not only background. Theory error if approximation exceeds observational requirements quantified; if toy native solver inadequate, cannot fit real Planck-high-l with it.
Sampling: use current ensemble sampler only after diagnostics audit: Rhat, autocorr/ESS, independent seeds/walkers vs independent chains, initialization, prior and impossible proposals. Alternative verified MCMC via Cobaya/emcee; compare chain first two moments and quantiles with tolerances accounting MC error. Nested sampling/evidence only with proper priors; AIC/BIC limitations; no p-value without theory. Profile likelihood vs marginalized posterior distinct.
Whitened residual plot, covariance heatmap, posterior marginals, corner and prior sensitivity. Blinding/heldout tests (synthetic seed not tuned). Error propagation and cross-block residual tension; no claiming anomaly from posterior medians alone.

## 5. Tasks
LK01 common typed likelihood/parameter/data digest + Gaussian algebra tests. LK02 Pantheon+ adapter regression (SN-only vs calibrated). LK03 DESI DR2 source manifest and parser with row/cov alignment; DR1 comparison separately. LK04 native BAO distances/free rd; verify exact units/rd provider. LK05 reference Cobaya BAO at frozen parameter grid, covariance permutation consistency. LK06 combined SN+BAO baseline ΛCDM,wCDM,CPL (free-rd and calibrated separately). LK07 official Planck 2018 likelihood adapter with CLASS/CAMB, nuisance/ell/window release semantics. LK08 native Gaussian lite only if actual released likelihood matched; low-ell non-Gaussian wrapper retained. LK09 joint CMB+BAO+SN posterior reproduction with release-matched priors; validate convergence. LK10 optional RSD, lensing and prior robustness, likelihood model comparison with data independence review. LK11 WP05 API Jacobian/whitened predictions.

## 6. Verification
| ID | Check | Proposed target |
|---|---|---|
| LK-V01 | 2×2 and multivariate Gaussian analytic, logdet | abs ΔlogL <1e-10 regular cases, permutations invariant |
| LK-V02 | SPD, singular, nonsymmetric, missing tuples, invalid dimensions | explicit rejection; no silent jitter |
| LK-V03 | analytic SN M marginalization vs dense quadrature with compatible prior | Δχ² <1e-7, relative likelihood agreement |
| LK-V04 | current Pantheon+ regression | compare stored Ωm and H0 values under exact historical settings, differences within MC uncertainty; don't assert if source code/data hash changed |
| LK-V05 | DESI native vs pinned Cobaya BAO at ≥30 valid frozen parameter points | Δχ² <1e-6 with same background+rd+release; discrepancies from background measured independently |
| LK-V06 | synthetic noise drawn from full covariance | posterior coverage consistent with binomial CI; degeneracy recovered; no bias > predeclared MC interval |
| LK-V07 | CMB adapter compare official reference points and nuisance vectors | ΔlogL tolerance determined by official precision, starting target <1e-4 same exact Cl and settings; explicitly test Cl/Dl × T_CMB conversion |
| LK-V08 | Planck baseline chain regression | posterior means and interval widths agree within MC uncertainty and target 0.2σ where matched; if datasets/priors differ, report not comparable |
| LK-V09 | joint data independence audit | no duplicate rows/release or calibrator prior; explicit proof list |
| LK-V10 | native Cl vs external Cl effect on joint likelihood | Δχ² distribution across posterior samples; use official solver if theory errors scientifically material |
Report chi2/dof only if effective parameters and likelihood assumptions justify. Posterior H0/Ωm/w tension across probes under clearly specified calibration.

## 7. Deliverables and scope
A reproducible BAO/SN analysis script with versioned table, likelihood, plots and posterior; rerunnable without full high-performance WP03. Then Planck-only and joint posterior. No claim CMB complete while only distance priors exist. Public data files downloaded outside repo.
References: DESI DR2 BAO https://arxiv.org/abs/2503.14738, https://data.desi.lbl.gov/doc/papers/dr2/; Cobaya BAO https://cobaya.readthedocs.io/en/latest/likelihood_bao.html; Planck parameter reference https://arxiv.org/abs/1807.06209, official likelihood interfaces https://github.com/CobayaSampler/cobaya/blob/master/docs/likelihood_planck.rst; Pantheon+ https://github.com/PantheonPlusSH0ES/DataRelease (existing verified pipeline). Read corresponding likelihood paper/data release instructions, not just abstracts.

## 8. v1.1 additions
- **LK12 (new): r_drag and linear P(k) provider.** v1.0 required LK06 to run "free-rd and calibrated separately" but
  no task produced a calibrated r_drag before WP03 (BL02) finishes. LK12 builds a pinned CAMB or CLASS environment as
  REFERENCE_BACKEND (separate process, `research/LICENSE_LEDGER.md` row filled first). A fitting formula such as
  [EisensteinHu1998] (already in `references.bib`) may be offered only as a labelled approximation with its measured
  difference from the oracle. The same environment can supply the linear P(k) that WP06 HY08 needs before BL06 exists.

| ID | Check | Proposed target |
|---|---|---|
| LK-V11 | r_drag and P(k) from the pinned reference backend at the frozen WP03 cosmology, two independent installs or two codes | r_drag agreement between CAMB and CLASS recorded (target <0.1%, to be justified from CLASS II before the run); backend label REFERENCE_BACKEND tested; fitting-formula difference reported, never silently substituted |

- **Existing keys**: DESI DR2 is `DESI2025DR2`, Planck 2018 VI is `Planck2020` in `references.bib`; do not add
  `DESIDR2BAO`/`Planck2018VI` duplicates.
- **LK02 regression targets are in the repository**: `projects/hubble/result.json` (Ωm = 0.332 ± 0.018,
  H0 = 73.54 ± 1.02 km s⁻¹ Mpc⁻¹, `plan/active/library/07_roadmap.md` Phase 3) and `projects/dark_energy/wcdm_result.json`.
- **Published-result acceptance** (repository rule): reproduce the DESI DR2 BAO-only flat ΛCDM result and the
  DESI+Pantheon+ combination from the `DESI2025DR2` tables; values read from the tables, not from this plan.
