# WP03 — Einstein–Boltzmann cosmological perturbation solver

## 1. Scope
The existing `distances.py`, `dark_energy.py`, `growth.py` provide the background and smooth-DE subhorizon growth; they do not produce photon/neutrino hierarchies or the full CMB Cl. The goal is first flat ΛCDM scalar linear perturbations; a single gauge, adiabatic initial data, photons+baryons+CDM+massless neutrinos. Recombination/visibility and line-of-sight sources are separate. Lensing, massive neutrinos, curvature, tensor/isocurvature, neutrino hierarchy, w crossing/PPF are an advanced phase. Comparison with the mature CAMB/CLASS precision codes; the initial numerical prototype is not sold as production-grade.

## 2. Equations and convention
Conformal Newtonian gauge example metric ds²=a²[-(1+2ψ)dη²+(1-2φ)δij dx^i dx^j], Fourier e^{ik·x}, θ velocity divergence. c=1, k Mpc⁻¹, η Mpc. H_conformal= aH/c. Perturbations:
δ_c'=-θ_c+3φ'; θ_c'=-ℋθ_c+k²ψ.
δ_b'=-θ_b+3φ'; θ_b'=-ℋθ_b+c_s,b² k²δ_b + k²ψ + R^{-1} κ_dot(θ_γ-θ_b) where R=3ρ_b/(4ρ_γ), κ_dot := a n_e σ_T > 0 in comoving length units. Photons δγ'=-(4/3)θγ+4φ'; θγ'=k²(δγ/4-σγ)+k²ψ+κ_dot(θ_b-θγ). Sign check against Ma & Bertschinger with chosen positive collision rate; distinguish optical depth to today τ(η)=∫η^η0 κ_dot dη', τ'=-κ_dot and visibility g=κ_dot e^-τ.
Massless free-stream hierarchy F_l'=k/(2l+1)[l F_{l-1}-(l+1)F_{l+1}] for l≥3; low multipoles get metric source, photon collision/polarization terms differ. Need exact normalization F0/F1/F2 vs δ, θ, σ and Einstein constraints from source. Do not mix synchronous transfer and Newtonian gauge density. Einstein constraint/adaptive algebraic or evolved metric potentials verified by residuals; stress anisotropy φ−ψ from relativistic species.
Initial conditions at kη ≪1: adiabatic relationships δb=δc=3δγ/4=3δν/4 at leading order; compute species velocities, metric potentials, neutrino shear series with normalization to primordial curvature R, not arbitrary δ amplitude. Extend expansion order and test sensitivity to start time.
Recombination: n_e(x_e,z), helium, baryon temperature, optical depth, recombination + reionization. toy recombination can verify ODE pipeline; cannot claim precision CMB. Initial use pinned external thermodynamics table solely as reference input, marked hybrid backend. Native recombination after reviewed Peebles/RECFAST/HyRec equations and accuracy; atomic excited state physics scope.
Sound horizon r_s(a)=∫0^a c_s da/(a²H) where c_s=c/√(3(1+R)); drag epoch z_d differs from photon decoupling z_*; define τ_drag convention with source. BAO requires r_drag, not casually r_s(z_*).
LOS: Δ_l^X(k)=∫dη S_X(k,η) radial kernel; for scalar T j_l(k(η0−η)), polarization spin-2 kernel with normalization. C_l^{XY}=4π∫ d ln k P_R(k) Δ_l^X Δ_l^Y; P_R=A_s(k/k_pivot)^(n_s-1). C_l μK² conversion T_CMB²*10¹² if dimensionless. D_l=l(l+1)C_l/(2π). P_m gauge/transfer normalization explicit and h units. Do not confuse dimensionless primordial spectrum with P_m Mpc³. Lensing Cl needs additional potential and remapping; unlensed marked.

## 3. Solver design
- `CosmoParameters`: h, physical densities ω_b, ω_c, T_CMB, N_eff, A_s, n_s, tau_reio; derived Ω and radiation; flat closure checked; optional neutrino masses with explicit species, no unsupported arguments.
- Background sampled log a, integrate η, H and densities, monotonic interpolation. Ensure radiation dominates early, matter late, conformal H units. Use analytic radiation/matter limits.
- Thermodynamics independent provider, tabulated x_e, T_b, κ_dot, visibility, z_d; high/low z extrapolation specified. Integrate τ accurately using stable quadrature, not exponential underflow from inefficient formulas.
- Per-k state arrays; stiff tight coupling for κ_dot≫k,ℋ; TCA series with transition conditions and conservation/continuity test. Late free streaming closure, hierarchy lmax and approximation error by lmax ladder; adaptive integrator DOP853 or Radau/BDF based stiffness profiling; switching must preserve state meaning. Massive species momentum quadrature later.
- Compute sources at sufficient conformal time, integrate oscillatory Bessel kernels with controlled sampling; cache j_l carefully; stable high l; extrapolation fail. k integration with BAO resolution and logarithmic sampling, avoid spurious interpolation.
- Parallel k independent; no global random state; slice output to avoid large dense arrays; cache parameter digest. Accuracy profiles FAST/REFERENCE are configs and observable error plots, not arbitrary labels.
- Existing `growth.py` comparison only subhorizon matter regime under same assumptions; gauge-invariant/transfer mapping necessary. External provider return matching k,z,Cl arrays. Optional CAMB/CLASS Python adapters separate.

## 4. APIs
`BoltzmannParameters`, `BackgroundTable`, `ThermoTable`, `PerturbationConfig(k_grid, ell_max, gauge, accuracy, tca)`, `solve_mode(k, params, background, thermo)`, `source_terms(solution, thermo)`, `line_of_sight(sources, ell, k)`, `angular_spectra(transfer, primordial)`, `matter_power(z,k)`, `drag_horizon(params)`, `compute_spectra(config)->SpectraResult`; fields: ell, ClTT, TE, EE, optional lensing; k_mpc_inv, z, P_m_mpc3, transfer_species, units, gauge, flags, diagnostics. Unsupported models raise NotImplementedError with explanation.

## 5. Tasks
BL01 convention review + background and parameter adapter; pin oracle cosmology. BL02 thermo table, visibility and sound horizon/drag and normalization. BL03 adiabatic initial conditions plus CDM+metric equations. BL04 baryon/photon tight coupling, massless neutrino and free-stream hierarchy. BL05 full scalar mode integration with stiff regime switching + conservation. BL06 matter power/transfer tests with consistent gauge. BL07 LOS unpolarized TT; Bessel high-l tests. BL08 polarization E and TE, source normalization; unlensed baseline. BL09 native recombination and reionization, compare x_e/visibility. BL10 accuracy profile, oracle comparison across cosmologies. BL11 advanced: massive neutrinos/momentum bins, lensing, curvature/tensor, DE perturbations (PPF if crossing). Each advanced feature individually gated.

## 6. Verification
Frozen test cosmology (illustrative): h=0.67, ωb=0.0224, ωc=0.12, N_eff=3.046, T_CMB=2.7255 K, A_s=2.1e-9, n_s=.965, τ=.054, flat, massless species; identical assumptions in oracle. Do not compare to Planck published best-fit while changing mass assumptions. Obtain exact fixture configs and solver versions.
| ID | Experiment | Proposed gate |
|---|---|---|
| BL-V01 | pure matter/radiation background and conformal time | relative <1e-8 for background away from singular endpoint |
| BL-V02 | compare H,D_M,η and sound horizon to CAMB/CLASS same params | <1e-4 regular domain for background; r_drag <0.2% MVP with matched thermo |
| BL-V03 | adiabatic superhorizon IC constraints, start earlier ×2 | mode residual and transfer sensitivity decrease with initial-series order |
| BL-V04 | matter-era CDM δ growth, photon acoustic oscillations/phase, no-collision neutrino free-streaming | analytic limit residual <1e-3 on declared regime; include metric-only test |
| BL-V05 | k from 1e-4 to 0.2 Mpc⁻¹ at representative z, matched gauge | P(k) error <3% initial restricted domain; final target <0.5% after accuracy control; report tails |
| BL-V06 | hierarchy/time and k/ell/Bessel refinement | each changed independently, Cl and transfer convergent; no spurious power at hierarchy cutoff |
| BL-V07 | unlensed TT/EE/TE 30≤l≤1500 same exact params/thermo; TE near zero use normalized abs by √TT EE | target <2% normalized for TT/EE and <2% normalized TE research prototype; precision target <0.5% later, verified not assumed |
| BL-V08 | visibility normalization integral and baryon drag | integral matches optical depth limits, positivity; z* and zd from consistent definitions |
| BL-V09 | invalid parameters/units, unsupported physics | fail explicitly; no silent massless approximation |
Compare acoustic peak locations and heights, transfer residuals, stability near TCA switching. Use Cl weighted discrepancy against cosmic variance only if model/measurement setup explicit. A working TT toy is not a Planck-quality inference engine.

## 7. Resources and products
Per-k memory budget: state length ~ species × multipoles + fluid vars; store only needed sources, not dense all times×all multipoles×all k. Start 16–32 k modes, lmax modest; then grid refine. Profile speed vs CAMB/CLASS but aim correctness first. Plot H, η, Xe, visibility, potential, δ/θ, Pk, residuals, TT/TE/EE and convergence. Export a Background/PerturbationProvider for WP04 and IC spectrum for WP06.

## 8. References
- Ma & Bertschinger gauge equations: https://arxiv.org/abs/astro-ph/9506072 (read exact species hierarchy, sign, IC series).
- Seljak & Zaldarriaga LOS: https://arxiv.org/abs/astro-ph/9603033 (source terms, kernels).
- CLASS overview/approximations: https://arxiv.org/abs/1104.2932 , https://arxiv.org/abs/1104.2933; massive relics https://arxiv.org/abs/1104.2935.
- CAMB technical docs: https://camb.info/doc/modules/CAMBmain.html, https://camb.info/readme.html.
- Additional primary references required for recombination, reionization, lensing and DE PPF; do not guess equation labels. Source reading status pending until full text checked.

## 9. v1.1 additions
- **Parameter adapter**: the existing `cosmology.distances.Cosmology` has `h0, omega_m, omega_lambda, w, wa, omega_r`
  only; no ω_b h², T_CMB or N_eff. `BoltzmannParameters` keeps them separately and maps to `Cosmology` for background
  comparisons; `Cosmology` is not changed.
- **Naming**: public functions carry unit suffixes (`drag_horizon_mpc`, `matter_power_mpc3`), per the repository's
  naming rule checked by `core/units.py`.
- **Order with WP04**: LK12 (pinned CAMB/CLASS reference backend) gives the oracle that BL-V02/BL-V05/BL-V07 need, so
  BL tasks reuse that environment rather than building another.
- **Published-result acceptance**: reproduce the CLASS–CAMB agreement reported in CLASS II for the same cosmology,
  starting with background and r_drag; numbers read from the paper.
