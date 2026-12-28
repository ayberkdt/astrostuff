# WP01 — Numerical relativity and the Einstein field equations

## 1. Goal and boundary
The existing `relativity.metrics`, curvature and geodesics work with a fixed/analytic metric. The new layer will evolve spacetime as an initial value problem. The first product is real 3+1 vacuum BSSNOK verification tests, but in the first stage with 1D dependence or a small 3D uniform grid. Merging black holes, AMR, GRMHD and waveform inference are outside the MVP. Einstein Toolkit/McLachlan is the oracle; the production solution is a separate backend.

## 2. Physics and convention
Geometric G=c=1; metric signature (-,+,+,+), K_ij = -1/2 Lie_n γ_ij. ADM:
ds² = -α² dt² + γ_ij(dx^i+β^i dt)(dx^j+β^j dt).
Hamiltonian H = R + K² - K_ij K^ij - 16πρ.
Momentum M_i = D_j(K^j_i - δ^j_i K) - 8π S_i.
Evolution:
(∂t - L_β)γ_ij = -2 α K_ij;
(∂t - L_β)K_ij = -D_i D_j α + α(R_ij + K K_ij - 2 K_ik K^k_j) - 8πα[S_ij - γ_ij(S-ρ)/2].
For vacuum ρ=S_i=S_ij=0. ADM direct evolution as diagnostic only; not default stable production formulation.
BSSN: φ=(ln detγ)/12, γ̃_ij=e^{-4φ}γ_ij, K=γ^ij K_ij, Ã_ij=e^{-4φ}(K_ij-γ_ij K/3), Γ̃^i=-∂_j γ̃^ij (Cartesian det=1). Alternative χ=e^{-4φ}; choose one initially. Derive/convention-check every RHS from Baumgarte–Shapiro/verified BSSN reference. Document algebraic constraints det(γ̃)=1, tr(Ã)=0, connection constraint. Avoid treating ADM formula as full BSSN RHS. Enforce/projection policy explicit; measure before and after projection.
Gauge for puncture (advective convention): (∂t-β·∇)α=-2αK; Gamma-driver β and B driver variants (e.g. ∂tβ=3/4 B; ∂tB=∂tΓ̃-ηB) must consistently choose advection variant from source, η units inverse length. First exact gauge-wave test uses analytic gauge compatible with test. Lapse, shift, grid coordinate effects not physical radiation.
Physical diagnostics: 3+1 Ricci tensor, constraint norms, ADM mass estimates with finite-radius extrapolation, apparent-horizon expansion θ_+ (with chosen K sign), Newman–Penrose ψ4 via defined tetrad, wave extraction at multiple spheres; trajectories not coordinate-invariant.

## 3. Numerical design
- Grid: ghost width tied stencil; cell vs node center specified. 2nd then 4th centered derivatives; upwind for shift if selected; mixed derivatives and symmetry. Periodic first; Sommerfeld/radiative outer boundaries second; no simplistic copy boundary for outgoing waves. Kreiss–Oliger dissipation separate knob, order consistent, test impact.
- Method of lines RK4, CFL based on characteristic gauge/physical speed, record min dt. Avoid relying on a fixed CFL across gauges. Boundary/ghost fill every RK stage, physical constraint diagnostics on valid cells.
- Geometry: inverse and determinant positive spatial metric; Christoffel, curvature from one convention; independent symbolic/analytic tensor tests. Use unit mass and nondimensionalized grid. No blindly calling costly general numerical curvature solver per grid cell.
- Initial data: Minkowski, linearized TT wave (small amplitude, constraints at linear order; measure O(A²) residual), nonlinear gauge wave as specified by standard testbed; robust stability random noise standard setup. Later isotropic Schwarzschild or puncture analytic initial data, Brill–Lindquist time-symmetric multi-puncture if supported; general Hamiltonian/momentum elliptic solver required before spinning/boosted data claims.
- Boundary and stability: gauge-wave exponential instabilities are real formulation/gauge concerns; monitor constraints and growth rates, do not simply increase dissipation until PASS. Convergence at equal physical time. Outer boundary contamination distinguished from interior truncation. Before 3D binary, single BH stationarity and horizon mass benchmark.
- Optional AMR: Berger–Oliger style hierarchy, subcycling and prolong/restrict, interface flux/constraint consistency; no AMR before unigrid. Distributed parallel (MPI) isolated backend; no HPC run without resource estimate.

## 4. Proposed APIs
`Grid3D(shape, extent, ghost, boundary)`, `ADMState(lapse, shift, gamma, Kij)`, `BSSNState(chi_or_phi, gamma_tilde, K, A_tilde, Gamma_tilde, lapse, shift, driver)`.
`adm_to_bssn(state)`, `bssn_to_adm(state)`, `ricci_3d(state, grid)`, `constraints(state, matter, grid)`, `rhs(state, grid, gauge, config)`, `advance_rk4(state, dt, rhs)`, `evolve(initial, t_end, config)`.
`extract_psi4(snapshot, radii, tetrad_convention)`, `find_apparent_horizon(snapshot, seed_surface)`, `export_metric(snapshot)`. Error objects with diagnostics; output snapshots include both coordinate/gauge metadata and constraint metrics.

## 5. Work breakdown
- NR01: freeze signs, indexing, tensor packed order, nondimensionalization. Compare existing relativity curvature for static metric on sample points.
- NR02: grid operators, ghost fill, periodic manufactured sin derivatives, mixed partials; order 2/4.
- NR03: ADM↔BSSN transformations, conformal constraints, Ricci decomposition; analytic tensors, flat non-Cartesian only if implemented correctly.
- NR04: full vacuum BSSN RHS, independent symbolic derivation/check one term at a time; zero Minkowski RHS.
- NR05: RK4 and gauge drivers, robust stability + gauge/linear wave fixtures per published testbeds, compare time-series.
- NR06: radiative boundary/dissipation, single Schwarzschild/puncture evolution, horizon finder + mass drift.
- NR07: wave extraction, finite radius error, spin-weighted harmonics (normalization/tetrad), compare a known linear-wave test or Einstein Toolkit output.
- NR08: optional elliptic initial-data solver, AMR, binary merger and waveform comparison as separate advanced stage; not required for R2 vacuum testbed.
- NR09: WP02 dynamic metric provider, interpolate in time and space with error budget; static-limit image/ray test.

## 6. Verification matrix (initial proposed gates)
| ID | Experiment | Gate |
|---|---|---|
| NR-V01 | Minkowski 32³ periodic, 100 steps (nontrivial test separately) | zero RHS within roundoff scaled; H/M and algebraic constraints <1e-12 dimensionless for exact initial state |
| NR-V02 | smooth manufactured derivative and mixed partial, grids 16/32/64 | p≥1.8 for 2nd, p≥3.5 for 4th in asymptotic range; reference independently derived |
| NR-V03 | ADM/BSSN state roundtrip random SPD γ | rel L2 <1e-12 on well-conditioned tensors; det/tr criteria |
| NR-V04 | Apples-with-Apples linear wave and gauge wave, 3 sizes; amplitude/gauge per source | L2 difference decreases with resolution, p≥1.8 in smooth interior for 2nd-order variant; constraint histories, median/worst, no silent blow-up |
| NR-V05 | robust stability noise at 3 resolutions | growth documented against standard test definition; no growing mode that increases with refinement; fail threshold and times fixed from source before run |
| NR-V06 | single BH exterior, exclude puncture defined mask | horizon areal mass error target <1%, drift <1% across fixed time interval, improves with refinement; not claim outside tested gauge/domain |
| NR-V07 | Einstein Toolkit pinned equivalent setup | waveform/constraint comparison with aligned gauge/coordinates or physical invariant; quantify resolution mismatch; acceptance fixed before run |
| NR-V08 | invalid SPD, CFL, bad ghost sizes | reject/clear error; no NaN silently propagated |
For strong-field runs use proper time or physically defined observables where applicable, not coordinate position as invariant. Some shocks/punctures reduce formal order; report excludable regions honestly.

## 7. Practical design
MVP first 1D/periodic 3D 16³/32³, float64 NumPy. Memory estimate includes every stage, ghost, derivatives; allocate scratch arrays and profile before 64³. Profiling benchmark: time per grid point per RHS, peak RSS, compare optimized kernel to scalar reference. 128³ onward requires measured memory; user M1 8GB not suitable for general binary production. Use UHEM only after quota/approval.
Output: constraints vs time/resolution, metric snapshots, order table, horizon area/mass, ψ4 only once extraction verified. R2 label 'vacuum BSSN testbed', not 'complete numerical relativity'.

## 8. Source anchors
NR-1 Baumgarte & Shapiro, arXiv:gr-qc/9810065, https://arxiv.org/abs/gr-qc/9810065. Read decomposition/evolution equations and convention.
NR-2 Babiuc et al., standard testbeds, https://arxiv.org/abs/0709.3559. Read exact initial data, gauge, resolution and test duration.
NR-3 Einstein Toolkit capabilities/McLachlan, https://www.einsteintoolkit.org/capabilities.html. Oracle; pin release and parameter file.
Further source needs (before implementation): moving-puncture gauge primary papers, KO stencil, radiative boundaries, apparent horizon solver, ψ4/tetrad and AMR papers. Do not mark read until reviewed.

## 9. v1.1 additions
- **NR-V08** (invalid input) was defined but no backlog task referenced it; v1.1 attaches it to NR02 (ghost width,
  grid shape) and NR05 (CFL, non-SPD metric).
- **Memory working set** (checked, `plan/archive/2026-12-20_expansion-v1.0/REVIEW_v1.0_to_v1.1.md` Appendix A): 24 BSSN variables × 8 bytes × n³ is 6 MiB at 32³,
  48 MiB at 64³, 384 MiB at 128³. With RK4 stages and scratch (≈6 copies) and three first derivatives per variable
  (≈9 copies) the working set is ≈288–432 MiB at 64³ and ≈2.3–3.4 GiB at 128³. Measure before 128³.
- **Shared numerics**: the repository roadmap still lists `core/numerical/` (ODE solvers, interpolation, root
  finding) as remaining Phase 1 work. Decide by ADR whether RK4/MoL and stencils live there or in
  `numerical_relativity/`, so WP01, WP03 and WP06 do not grow three private integrator layers.
- **Existing code**: `relativity.curvature` (Ricci, Riemann, Einstein, Kretschmann) for static 4-metrics; NR01 can
  compare its 3+1 decomposition on static metrics, as an internal consistency check, not an independent oracle.
- **Published-result acceptance**: the Apples-with-Apples linear and gauge wave results of Babiuc et al. 2007.
