# WP06 — Galaxy formation and hydrodynamic simulations

## 1. Scope
Existing `stars`, `star_formation`, `mechanics.integrators` provide formula and particle dynamics foundations, not gas PDE solver. Target controlled astrophysical hydro in stages: ideal Euler finite volume, self-gravity, N-body particle mesh, cosmological expansion/initial conditions, cooling and subgrid experiments. Production galaxy formation (Illustris/TNG/EAGLE-equivalent) requires huge simulations, calibration and model validation; do not claim with toy disk. Compare AREPO/GADGET/other pinned reference outputs rather than promising replacement.

## 2. Physics
Conservative ideal gas: U=(ρ,m,E), m=ρv, E=ρe+ρ|v|²/2, p=(γ−1)(E−ρ|v|²/2). ∂t U+∇·F(U)=S, F in direction n=(ρv_n, m v_n+p n, (E+p)v_n). Source gravity S=(0,-ρ∇Φ,-ρ v·∇Φ); cooling/heating separate energy term. ∇²Φ=4πGρ isolated; periodic cosmological perturbation solve mean-subtracted source. Units explicit. Gas γ=5/3 for monatomic ideal gas except test γ fixed by problem. Sound speed sqrt(γp/ρ). No silent positivity clamp; if needed positivity preserving reconstruction, fallback first order and tracked floors.
Cosmology choose physical peculiar v=a dx/dt, physical ρ, comoving x, and physical gravitational peculiar potential Φ: dx/dt=v/a, dv/dt+Hv=−(1/a)∇xΦ for particles; ∇x²Φ=4πG a²(ρ−ρbar). Gas continuity ∂tρ+3Hρ+(1/a)∇x·(ρ v)=0. Momentum/energy comoving equations derive consistently for chosen variable scaling (e.g. comoving density a³ρ); do not insert Hubble drag twice or apply static energy conservation in expanding domain. Test homogeneous expansion density a^-3, adiabatic temperature a^-2 for homogeneous monoatomic nonrelativistic gas. Layzer–Irvine relation for collisionless only when convention reviewed; cosmology units Mpc, solar mass, velocity; convert h units explicitly.
Jeans linear dispersion ω²=c_s² k²−4πGρ in static uniform idealized medium; finite periodic box with mean subtraction. Jeans resolution/Truelove criterion when collapse studies; source-specific threshold scope. Cooling source volumetric n_e n_i Λ(T,Z) plus heating Γ; consistent unit conversion and positive internal energy, stiff implicit/subcycling if t_cool ≪ dt. Star formation subgrid e.g. ρdot_* = ε_ff ρ/t_ff with t_ff=sqrt(3π/(32Gρ)) only above stated conditions; never treat empirical formula as first principles. Feedback energy/mass/metal budget, stochastic seed and calibration provenance; stellar yield/IMF/cooling table licenses. Gas mass transformed to stellar particles and energy/momentum source accounting.

## 3. Numerical architecture
- Uniform Cartesian 1D then 2D finite volumes. Conservative fluxes HLL/Rusanov first, HLLC contact resolution next, official exact Riemann solution independent fixture. MUSCL limited linear reconstruction (minmod or MC), SSP RK2/RK3 or MUSCL-Hancock once chosen; spatial/time order documented. CFL dt = C * min Δx/signal speed with multi-d conservative bound. Reflection reverses normal velocity; outflow/inflow explicit and measured flux; periodic ghosts. Vacuum near density floors stress.
- Shock/contact tests: exact Sod, strong shock, rarefaction, contact advection, interacting shocks. Sod setup ρL=1,pL=1,v=0 vs ρR=.125,pR=.1,v=0, γ=1.4, x∈[0,1], x0=.5, t=.2 (non-dimensional), outflow; compare cell averages to exact solver, not point values at shock. Sedov blast: finite deposited energy into selected cells, choose dimensions d, analytic shock scaling R∝(Et²/ρ)^(1/(d+2)), factor from actual γ/d reference. Test shock radius and cumulative conserved energy. Kelvin–Helmholtz convergence uses smooth shear initial condition and controlled perturbation; sharp discontinuity chaotic regimes not simple convergence benchmark.
- Gravity: FFT periodic Poisson mean subtraction k=0; matched CIC particle deposit/interpolation, optional force deconvolution with controlled noise, discrete Laplacian/gradient convention. Direct summation for small N independent oracle with softening length explicit. For isolated: tree/isolated FFT with padding and multipole later; never use periodic solver for isolated without explicit boundary. Kick-drift-kick and time-centered gas gravity coupling, measure gas+particle+field energy. For cosmological PM use expansion-aware drift/kick integrals derived from a/H and physical peculiar velocity. Initial conditions from independent reference transfer P(k), seeded Gaussian fields, real FFT conjugate symmetry, Zel'dovich first order then 2LPT optional; normalization P(k), box and FFT factors verified, density/momentum.
- Hydro+gravity: Jeans wave, hydrostatic equilibrium, self-gravitating collapse, isolated rotating toy disk with centrifugal balance; avoid artificial fragmentation due to unresolved Jeans length. Operator splitting error measured, RK source consistent. Gravity source exact momentum balance for periodic pair tests.
- Cooling: interpolate cooling table logarithmic T/Z domain with failure flags, test isochoric analytic cooling and equilibrium, energy floor event counts. Subgrid modules separate physics settings; compare no cooling/cooling/feedback model under controlled scenarios; report sensitivity to resolution and parameters. No automatic tuning on same output that is validation.
- Performance: CPU NumPy reference and fused kernels if warranted; small 32³ PM/2D hydro first. FFT memory multiple arrays; parallel batches optional. AMR/moving mesh/SPH only later with ADR selecting formulation and validation. Magnetohydrodynamics, radiative transfer, chemistry and full baryonic feedback not MVP. GPU acceleration needs conservative deterministic comparison.

## 4. API
`UniformGrid`, `HydroState(conserved, eos)`, `primitive_from_conserved`, `conserved_from_primitive`, `riemann_flux(left,right,normal,eos,method)`, `reconstruct(state, limiter)`, `compute_dt`, `advance_flux`, `solve_euler`, `PoissonPeriodic`, `deposit_cic`, `interpolate_cic`, `particle_acceleration`, `advance_particles`, `advance_cosmological`, `CoolingTable`, `SubgridConfig`, `simulate_box`. Return conservation budgets, boundary flux, floor events, source energy/mass, timestep history, diagnostics. Existing `mechanics` integrators referenced for small-N comparison, not expanded blindly. WP03 provider imports linear spectrum; verify units.
Output snapshots and optional interoperability HDF5 extra (existing dependency only if added ADR); small NumPy .npz + JSON manifest reference.

## 5. Tasks
HY01 EOS and conservative state, flux/analytic invariances. HY02 1D finite volume Rusanov/HLL + RK/CFL boundaries. HY03 exact Riemann oracle fixture HLLC/MUSCL and convergence. HY04 2D Euler tests Sedov, smooth KH, vortex/transport. HY05 periodic FFT Poisson and CIC with direct oracle. HY06 PM and particle integrator + isolated/periodic tests. HY07 gas+gravity coupling/Jeans instability/rotating equilibrium. HY08 cosmological expansion and seeded Gaussian IC, linear/Zel'dovich growth, power spectrum comparison. HY09 cooling/heating table and stiff integration. HY10 star formation mass conversion and feedback energy/metal ledger; comparison suite. HY11 optional 3D larger box, AMR/moving mesh/2LPT, multi-resolution subgrid calibration; HPC not default.

## 6. V&V matrix
| ID | Check | Initial gate |
|---|---|---|
| HY-V01 | uniform periodic state and primitive↔conserved | scaled residual <1e-12, no spurious acceleration; near-cancellation/internal-energy diagnostics |
| HY-V02 | smooth acoustic wave/advection or isentropic vortex (source-defined exact) at 3 h | second-order smooth L1 p≥1.8 for chosen 2nd scheme; CFL stability |
| HY-V03 | Sod N=100,200,400, exact reference cell averages | density/pressure L1 decreases; mass/energy flux-corrected residual <1e-10 periodic closed test; shock near first-order |
| HY-V04 | Sedov energy conservation + radius scaling | radius error <5% on resolved grid, improves; injected energy balance record |
| HY-V05 | smooth KH and contact advection | growth rate/transport, limiter dependence, no negative states; no arbitrary visual pass |
| HY-V06 | Poisson single Fourier density mode | gradient/force error convergence consistent with discrete scheme; mean mode separately zero |
| HY-V07 | particle PM vs reference direct for scales above cell size | target <2% normalized force error resolved modes; measure near-cell/softening regime separately |
| HY-V08 | static Jeans linear unstable/stable modes + gas gravity | rate/oscillation within 5% when >16 cells per wavelength and linear amplitude; convergence |
| HY-V09 | homogeneous expansion | density a^-3, temperature a^-2 target <0.1%; linear mode growth vs analytic EdS then external transfer |
| HY-V10 | cooling ODE, stiff equilibrium | analytic/pinned solver rel <1e-5 well-conditioned; positive energy, source ledger |
| HY-V11 | subgrid conservation accounting | mass/momentum/energy ledger closes to prescribed injected/removed amounts; report unresolved physical processes and calibration |
A galaxy-looking spiral is not validation. Compare reference runs under identical EOS, IC, force softening, box, parameters; quantify resolution/seed. Real galaxy scaling relations reserved for calibrated research with uncertainty and selection.

## 7. Products
Shock profiles and convergence, energy/flux table, Sedov density and shock radius, Jeans growth, PM P(k), cosmological growth and gas+DM density maps, cooling history, isolated disk tests. For subgrid document model parameters and stochastic uncertainty. Focus 1D/2D/M1 CPU and 32³–64³ PM; before 3D production estimate memory/time. References: Springel moving mesh primary https://arxiv.org/abs/0901.4107 (official page https://wwwmpa.mpa-garching.mpg.de/~volker/arepo/), cosmological solver comparison https://arxiv.org/abs/1109.1281. Required primary references for HLL/HLLC/MUSCL, Sod/Sedov, PM/CIC, cosmological IC, cooling and feedback: full text verify before implementation.

## 8. v1.1 additions
- **HY08 dependency**: cosmological initial conditions need a linear P(k). v1.0 listed only HY07. v1.1 adds
  `depends_on_any: [[BL06, LK12]]`: either the native WP03 transfer (BL06) or the pinned reference backend (LK12),
  with the backend label recorded in the run manifest.
- **Existing code**: `star_formation.clouds` (`jeans_length_m`, `jeans_mass_kg`, `free_fall_time_s`,
  `sound_speed_m_s`) and `mechanics.integrators.leapfrog_kdk_step`. HY06/HY07 must agree with them (consistency, not
  independent oracle).
- **Keys**: `Springel2005` in `references.bib` is the GADGET-2 paper (TreePM/SPH; relevant for HY06 PM), not AREPO.
  The AREPO paper (arXiv 0901.4107) needs its own key.
- **Published-result acceptance**: Sod/Sedov configurations and convergence behaviour from the AREPO paper's test
  section, read from the paper.
- **Subgrid priority**: HY10 (star formation and feedback ledger) is G4 in v1.1 (roadmap G4 lists "subgrid").
