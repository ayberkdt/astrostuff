# WP05 — Non-parametric dark-energy reconstruction and information content

## 1. Research question
"Which time/redshift modes of the function w(z) do the current astronomical observations actually determine, and which are determined by the prior/regularization?" Combine the Kozmos physical forward model and Pantheon+ data, the new WP04 BAO+CMB interface, and the existing Stats-Lab/Uncertis Fisher/SVD/inverse tools. Source-assumption-test linkage with YKN. Success is not drawing a real w(z) plot; it is showing quantitatively the distinction among identifiability, resolution, priors, coverage and data combination. PCA, GP and smoothing are known methods; originality is not automatic. Hypotheses of original contribution must be verified in the literature.

## 2. Forward physics
Assume FLRW, GR background, separate conserved DE, matter/radiation dilution, unless explicitly alternative. Friedmann:
E²(z)=Ωr(1+z)^4+Ωm(1+z)^3+Ωk(1+z)^2+Ωde exp[3∫0^z(1+w(u))/(1+u) du].
Define x=ln(1+z), u(x)=ln[ρde(x)/ρde(0)] =3∫0^x[1+w(x')]dx'. Then w=-1+u'/3. Use either basis on w with exact/consistent integration or positive density via log-density; latter derivative sensitive. Flat Λ baseline w=-1. Do not impose w≥-1 unless model requires canonical quintessence; background parameterization can cross but perturbation model requires verified closure (PPF or exclude CMB perturbations).
D_C=c∫dz/H; D_M curvature mapping (existing Kozmos distance implementation), D_L=(1+z)D_M; μ=5log10(D_L/Mpc)+25. Double integration smooths w effects. BAO uses E, distances, r_d; SN absolute magnitude/H0 degeneracy. CMB model dependence: high-z extension controls early DE/r_d/perturbations; run explicit background-only vs full valid model. Do not extrapolate low-z w spline arbitrarily to recombination; specify high-z join and prior sensitivity.
Identity with flat smooth-DE from H(z): ρ_de,normalized=E²−Ωm(1+z)^3−Ωr(1+z)^4 [and curvature term], w=-1+(1+z)/3 d lnρ_de/dz when ρ_de>0 and separate conservation. Noise amplifies derivative and subtraction near small DE density. Not direct model-independent inference; Ωm/Ωk and assumptions matter.

## 3. Representations and priors
Use shared redshift range e.g. 0≤z≤2.5 initial (data-driven, extend to actual sample range), use x or a explicitly; freeze grid. Bins uniform in x vs z, cubic B-splines (degree 3, stable analytic integrals), smooth GP (SE and Matérn choices with hyperpriors), log-density basis. w(z)=w_ref(z)+Σ a_j B_j(z). Define inner product W (quadrature mass matrix) so modes orthonormal in a physically documented measure. Scaling coefficients changes Fisher eigenvalues; compare generalized eigenproblem in same metric, report units/grid. Hyperparameters amplitude, correlation length, derivative penalty and prior boundaries. Prior mean -1; test alternative broad mean and priors. `L2`, first/second-difference penalty and uniform physical priors distinguish. Regularization p(a)∝exp[-λ||La||²/2], singular precision requires explicit nullspace/proper prior; no fake evidence when improper. GP kernel smoothness dictates derivative prior. Data-driven hyperparameter choice must not tune on held-out synthetic truth; compare CV/evidence/prior sensitivity.
High-z junction: use continuous extension or physically justified taper, record z_join and model, constrain early dark energy effects if relevant. Cosmic acceleration and density positivity check where assumption demands; output invalid status if H²≤0.

## 4. Inverse maths
Data y, model f(a,η) nuisance η, covariance C. Cholesky C = LLᵀ, whiten residual and Jacobian J_w=L^-1 J. Compute Jacobian using analytic derivative of DE integral where possible and central/complex/AD validation as supported. Explicit analytic example δ ln E²(z)/δa_j = Ωde exp(u)/E² × 3 ∫0^z B_j/(1+u_z) du_z; use different variable name u_z for integration dummy. Derivative of D_C follows δ(1/E)=−(1/2E) δln E². Compare finite difference across step sizes. Numerical integration errors below Jacobian noise. Fisher F=J_wᵀJ_w for parameter-independent Gaussian covariance. If covariance depends on parameters add term 1/2 tr(C^-1 C_i C^-1 C_j); non-Gaussian Fisher from expected score/Hessian with assumptions. Nuisance marginalization via QR projector or Schur complement F_aa−F_aη (F_ηη+P_η)^-1 F_ηa with rank/priors explicit; avoid unstable explicit inverse.
Weighted basis W SPD, compute SVD on J_w W^-1/2, nuisance-projected; singular values and modes, sensitivity kernel and effective rank with threshold tied to noise/prior scaling. Data resolution R=(F+P)^-1 F for linear Gaussian inverse. Posterior covariance (F+P)^-1 proper, do not interpret diagonal alone. For prior whitening F_p=C_prior^1/2 F C_prior^1/2, information modes eigenvalues λ, prior-to-posterior variance reduction λ/(1+λ), expected Gaussian information gain 1/2 Σ log(1+λ), effective dof tr(R). Realized KL between posterior/prior includes mean shift; report assumptions. Null directions and data-only rank separate from prior regularized full rank.
Regularized solution via QR/SVD/augmented least squares, use LSQR for larger problems. Nonlinear trust-region MAP, test positivity and gradients. Bayesian sampling over coefficients + nuisance + hyperparameters, ESS and independent convergence, posterior predictive check. Hessian/Gaussian approximation benchmark against full posterior; nonlinearity and multimodality may invalidate Fisher.
Resolution kernel row at z, integrate weighted support; negative sidelobes not interpret as smoothing monotonic. Goal-oriented sensitivity for q(z), z_acc, distance and weighted integral of w. Error bars conditional on cosmology vs marginalized separated. Experimental design: add diagonal/correlated future mock observations, A/D/goal-oriented optimality; forecast only, not current data.

## 5. Experiment design
E0 synthetic oracle: analytic ΛCDM, wCDM/CPL truth, narrow feature, broad oscillation, compensated perturbation in null mode, late transition. At least 100 independent noise realizations for pilot, ≥500 for refined coverage if budget allows, binomial CI. Truth generated by independent solver/quad at higher accuracy, avoid inverse crime (different basis, sample and integration). Keep train/tune/evaluation seeds separate. Simulated SN covariance from exact dataset shape or declared artificial; BAO correlated.
E1 SN-only Pantheon+ reproduction, nuisance M/H0 degeneracy, Ωm free vs fixed. Estimate data-only singular spectrum; compare w0-wa to flexible basis. E2 SN+DESI DR2 BAO (free-rd and calibrated separately) and distinct release sensitivity. E3 + CMB with reference provider, compare full CMB vs distance-prior forecast separately. E4 increasing basis dimensions 8/16/32/64, grid measures, priors (weak/strong smoothness, kernels), robust redshift splits and calibration. E5 controlled misspecification: curvature fixed vs free, H0/r_d degeneracy, redshift-correlated systematics, high-z continuation. E6 goal-oriented: where observations provide maximum reduction in uncertainty for acceleration transition or chosen integrated functional.
Outputs: singular spectra on common metric; mode shapes with weighted orthonormality; averaging kernels; 68/95% intervals and prior/predictive bands; reconstructed w and density with explicit smoothing sensitivity; information gain vs probe combination; coverage vs z; prior-to-posterior contraction; resolution vs accuracy tradeoff; posterior predictive residual; conditional vs marginalized comparisons. If w=-1 resides within uncertainties, do not claim evolution. Distinguish statistical preference, physical significance and model prior; multiple tests require care.

## 6. API and work items
`HistoryBasis(knots, variable, degree)`, `DarkEnergyHistory(coeff, basis, extension)`, `make_forward(model, datasets, nuisance)`, `jacobian(theta, method)`, `whiten_jacobian(data_cov)`, `profile_nuisance(Ja, Jn, prior)`, `information_modes(J, metric, prior)`, `regularized_map(...)`, `posterior_sample(...)`, `resolution_kernel(...)`, `design_goal(...)`. Return covariance factor and diagnostic flags, rank/threshold, units. Uncertis adapter existing API audited; don't implement a fake public dependency.
DE01 history integration and basis (constant matches wCDM/CPL). DE02 independent analytic Jacobian and step scan. DE03 SVD weighted modes + nuisance projection + null tests. DE04 regularized inverse + synthetic truth/noise coverage. DE05 GP covariance with derivative convention and hyperprior sensitivity. DE06 nonlinear posterior and posterior predictive. DE07 SN/BAO comparison and real data splits. DE08 CMB extension/PPF conditions and prior dependence. DE09 design + information/contraction/resolution analysis. DE10 manuscript-quality replication package and novelty review.

## 7. Gates
| ID | Test | Initial target |
|---|---|---|
| DE-V01 | constant w and CPL basis vs current model | E, D_L fractional <1e-8 on valid z grid |
| DE-V02 | analytic Jacobian vs high-accuracy directional FD or independent integral | relative directional error <1e-5 away from zero; step plateau shown |
| DE-V03 | rank-deficient manufactured linear inverse, nuisance degeneracy | recover known singular values/modes (up to degenerate rotations), nullspace and Schur projection to 1e-10 scaled |
| DE-V04 | basis transform a↔Ta with induced metric/prior | physical resolution and variance agree to 1e-7 regular case |
| DE-V05 | linear-Gaussian MAP/cov vs closed form + posterior sampler | scaled error <1e-8 algebra; MC moments within sampling CI |
| DE-V06 | coverage over mocks | 68%/95% interval coverage reported with binomial CI, acceptance if nominal compatible on predeclared functionals; simultaneous versus pointwise separate |
| DE-V07 | prior/grid sensitivity | quantify mode stability, principal angles for degenerate subspaces, report prior-sensitive features rather than suppress |
| DE-V08 | data likelihood match | WP04 gates pass; held-out posterior predictive and null/injection experiments documented |
| DE-V09 | wrong Ωm/curvature, calibration, high-z join stress | bias and uncertainty explicitly tabulated; don't interpret as data detection |
| DE-V10 | information comparison Stats-Lab vs internal small oracle | factorized covariance/SVD outputs agree within justified threshold; provenance and API versions |

## 8. Potential research contribution (not verified novelty)
Measurement-conditioned resolution of continuous DE history across probe combinations; basis-invariant metric/prior comparison, goal-oriented experimental design and non-linear coverage testing. Prior domination vs data-driven information can be combined into one rigorous analysis. Before claim perform targeted literature search: Huterer/Starkman and subsequent DE PCA forecasts/actual data, GP reconstructions and kernel bias, DESI DR2 nonparametric reconstructions, information theory/prior-dependent rank, resolution kernel/functional inverse. Create comparison matrix (dataset, method, priors, modes, coverage, novelty) with DOI/arXiv; identify unaddressed question and fail criterion.
References: Huterer & Starkman, https://doi.org/10.1103/PhysRevLett.90.031301 ; Seikel, Clarkson & Smith, https://arxiv.org/abs/1204.2832 ; DESI DR2 https://arxiv.org/abs/2503.14738 ; current Pantheon+ pipeline and source registry. Additional methodological regularization, GP derivatives and information theory sources to be reviewed from originals before implementation.

## 9. v1.1 additions
- **DE00 (new, G1): field survey and novelty review first.** v1.0 placed the novelty review in DE10, after all the
  work. Both §8 above and the repository rule ("a field survey of its own is made before each topic is started")
  require it before research claims. DE01–DE06 (tools, synthetic tests) may proceed in parallel; DE07 and DE10 depend
  on DE00. Output: the comparison matrix of §8 and a written go/no-go with a fail criterion. No-go relabels WP05 as
  "tooling and reproduction" and drops the manuscript claim.
- **What already exists**: CPL closed form in `cosmology.dark_energy.de_eos`/`de_rho_ratio` and
  `cosmology.distances.e_function`; an SN-only wCDM grid posterior in `projects/dark_energy/` (1580 SNe, no
  calibrators; w = −0.924 ± 0.154, Ωm = 0.292 ± 0.071 in `wcdm_result.json`). DE-V01 uses the CPL code as reference;
  E1 starts from this result as a regression target. `e_function` hard-codes CPL: add a separate `HistoryModel` path
  instead of changing its signature (backward compatibility).
- **Statistical power of coverage tests (DE-V06)**: with N mocks the Monte Carlo standard deviation of an estimated
  68% coverage is √(0.68·0.32/N). N = 100 gives a ±2σ band [0.587, 0.773]; N = 500 gives [0.638, 0.722]
  (`plan/archive/2026-12-20_expansion-v1.0/REVIEW_v1.0_to_v1.1.md` Appendix A). The 100-mock pilot can only catch gross failures; the acceptance decision uses ≥500.
- **DE07 is the first scientific product** (MASTER_ROADMAP §6) and is G1 in the v1.1 backlog (it was G3/G4). It now
  depends on LK11 (whitened predictions and Jacobian), which also moved to G1.
- **Published anchor** before the nonparametric analysis: reproduce the CPL (w0, wa) posterior from DESI DR2 BAO +
  Pantheon+ (`DESI2025DR2`), values read from the paper's table.
