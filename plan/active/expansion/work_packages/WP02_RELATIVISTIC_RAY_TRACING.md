# WP02 — Relativistic ray tracing, black-hole imaging and radiative transfer

## 1. Goal
Make use of the existing analytic Schwarzschild/Kerr metrics, geodesics, ISCO and weak-field code. The first product is a black-hole shadow mask, a lensing map and a thin-disk redshift map via backward ray tracing. Then invariant radiative transfer, optical depth, thermal/synchrotron emissivity, polarization and a GRMHD snapshot. Producing an image is not proof of correct physics; validate it through the shadow boundary, redshift and invariants.
The shadow, the photon ring and the observed bright ring are not the same object. Do not copy the EHT photograph one-to-one; test the model parameters in a controlled way.

## 2. Basic physics
Metric (-,+,+,+), geometric units. Hamiltonian H=1/2 g^{μν} p_μ p_ν=0 for null. dx^μ/dλ=g^{μν}p_ν; dp_μ/dλ= -1/2 (∂_μ g^{αβ})p_α p_β. In the special stationarity/axisymmetry case E=-p_t, L_z=p_φ are conserved; verify the Kerr Carter Q convention against the source. Alternative geodesic ODE: d²x^μ/dλ²=-Γ^μ_{αβ}u^αu^β. The Hamiltonian and the existing Christoffel integrator give an independent comparison.
Observer tetrad e_(a)^μ, g(e_a,e_b)=η_ab, e_0 future-directed observer; local screen x,y and direction normalized to null: p^(a)=ν_obs(1,n^i), |n|=1 (c=1). Map camera plane to ray direction using exact perspective; backward integration sign explicit. Frequency ν∝-p·u; g_redshift=ν_obs/ν_em positive for future null. I_ν/ν³ invariant; emissivity j_ν/ν² and absorption α_ν ν invariant under frame conversion. For physical path orientation dI_ν/ds=j_ν-α_ν I_ν, constant coefficient exact solution I_out=I_in e^{-τ}+S(1-e^{-τ}); use expm1 for τ small. In affine formulation define photon momentum normalization and invariant coefficients d𝓘/dλ=𝓙-𝓐𝓘 with factors from source; do not mix geometric path length and affine units. For thin disk surface with emitted monochromatic intensity, I_obs(νobs)=g³ I_em(νobs/g); bolometric factor g⁴ only integrated under proper assumptions.
Schwarzschild critical impact b_crit=3√3 M for observer at infinity; photon sphere r=3M. Finite observer exact angular relation derived in local tetrad, not simply b/D close to hole. Kerr analytic critical curve from null radial/polar potentials, derive ξ=Lz/E, η=Q/E² then observer inclination screen mapping from primary source; axis singular inclination handled separately. Avoid s=0 divisions.

## 3. Pipeline
1. Camera: location, tetrad orthonormalization (Gram-Schmidt or analytic); right-handed screen; FoV, angular resolution, distance. Validate local null initial data.
2. Metric provider: existing analytic metrics, analytic derivatives where available, general fallback with documented precision errors. Schwarzschild/Kerr horizon-penetrating coordinates for robust crossing where supported. Boyer-Lindquist horizon singularity: stop outside using validated horizon event, not integrate through singular coordinate. Stop reasons capture, escape, disk hit, max affine/time, invalid; bracketing events and interpolated hit positions.
3. Adaptive integrator: scipy solve_ivp DOP853 reference, event detection; near photon sphere long dwell, tolerance budget and step limits. Critical rays classify as unresolved not arbitrarily captured; bracket boundary. Reverse rays with correct future momentum. Integration batches; vectorization only after accuracy reference.
4. Thin disk: inner ISCO, outer radius, velocity field from verified circular orbit formula, emissivity profile with units, optional limb darkening. Include occultation/intersection count; don't assume every pixel intersects one disk. Redshift, ray delay, deflection, impact coordinate maps; null invariant diagnostics.
5. Volume transfer: optically thin slab analytic; stable expm1 transfer; stiff absorption step via exact local coefficient, adapt optical depth. Model electron density, temperature, B and emissivity coefficients with domain and units. Thermal synchrotron formula sourced before use. Parallel transport basis; Stokes I,Q,U,V with polarized emission/absorption/Faraday matrix; verify sign and basis rotation. Enforce physical polarization norm only via diagnosed numerical handling, not silently clip.
6. Observables: flux density integration sum Iν ΔΩ, image centroid, moments, ring radius/diameter with specified estimator, normalized visibility V(u,v) Fourier convention, closure quantities only if instrument modelling present. Image orientation convention and Jy/unit conversion explicit.
7. Optional GRMHD snapshot: field interpolation, metric coordinate transformations, fluid four-velocity normalization, units from simulation, absorption/emission approximations, snapshot vs slow-light. Test interpolation and nearest-boundary policy. No independent evolution claimed.
8. Adaptive camera refinement near critical curve; compare same image resolution/error; GPU or JIT backend optional. Reference CPU floats, ensure deterministic event ordering.

## 4. APIs
`Camera(observer_position, tetrad, fov, nx, ny, frequency)`, `initial_null_rays(camera, metric)`, `trace_ray(metric, x, p, config, events)`, `trace_image(...)->RayImage`, `disk_intersections(ray, disk)`, `frequency_shift(ray, u_emit,u_obs)`, `transfer_segment(I, j, alpha, ds)`, `render_transfer(rays, plasma, frequencies)`, `shadow_boundary(...)`, `visibility(image, uv)`, `RayImage` contains intensity, screen coords, status, null error, redshift, affine length, events, config.
Metric adapter interoperable WP01. Coordinate transformations implemented and tested explicitly: position/p cov transformed via Jacobian; invariants unchanged.

## 5. Tasks
RT01 camera/tetrad + null momentum; flat-space map. RT02 Hamiltonian ray solver with explicit capture/escape/unresolved events and symmetry tests. RT03 Schwarzschild shadow boundary by b bisection and finite-observer tetrad. RT04 Kerr critical curve numerical vs analytic and inclination/spin grid. RT05 disk hit, g factor, images, bolometric/monochromatic conventions; test emitter velocities. RT06 affine invariant transfer and slab tests. RT07 thermal synchrotron and simple spherical accretion emissivity benchmark with oracle. RT08 observer quantities/visibility and pixel convergence. RT09 polarized transfer, Faraday and parallel transport after source review. RT10 GRMHD snapshot and optional accelerator.

## 6. Gates
| ID | Check | Target (proposed) |
|---|---|---|
| RT-V01 | Minkowski rays straight, tetrad null, reversibility | scaled residual |g(p,p)|/E² <1e-11; position error <1e-9 relative on regular test domain |
| RT-V02 | Schwarzschild bcrit (observer large radius or exact finite correction) | relative boundary error <1e-3 initial, <1e-4 refinement; unresolved brackets accounted |
| RT-V03 | Schwarzschild weak-field angle 4M/b and exact quadrature | convergence to exact reference; weak-field asymptotic scaling separate |
| RT-V04 | Kerr E,Lz,Q and null over path, spin 0, ±0.5, ±0.9 and generic inclinations | drift <1e-7 on non-extremal regular orbits; near-critical/extremal report separately |
| RT-V05 | shadow analytic curve vs numerical | Hausdorff distance normalized by M <1e-2 at selected regular spins/inclinations, refine screen and integrator separately |
| RT-V06 | slab exact emission/absorption from τ=1e-8 to 1e3 | scaled error <1e-10 for exact segment; thick-limit and vacuum correct; no negative I |
| RT-V07 | g factors for static emitter and circular orbit | rel <1e-8 vs analytic regular test; valid future momentum |
| RT-V08 | image 64²→128²→256² + tolerance ladder | integrated flux differences <1% for simple resolved model; shadow geometry and pixel error reported separately |
| RT-V09 | EHT inter-code synthetic test, identical model/units | image normalized L1, centroid, integrated flux; choose gate from fixture/reference after source read, target ≤2% smooth model; document differences |
| RT-V10 | polarized slab/field, basis rotation, Stokes physical constraints | analytic comparisons, no negative I, |P|≤I within tolerance |
Run every ray under time cap; report fraction unresolved. Never exclude difficult rays silently. Compare backends at equal errors rather than fixed steps.

## 7. Demonstrations
A: shadow grid spin/inclination; overlay analytic curve, residual vs screen pixel and paths; no real-EHT claim. B: thin-disk image + frequency shift, photon trajectories, intensity and time delay, observer inclination sweep. C: synthetic polarized image with intensity/linear polarization vectors + validation. D: dynamic-spacetime image only after WP01 and metric interpolation verified.
Potential paper: coordinate-invariant convergence audit of shadow observables and adaptive pixels, or uncertainty propagation of spin/inclination through specific synthetic observables. Novelty not established: research comparison required.

## 8. References
- EHT polarized transfer comparison: https://doi.org/10.3847/1538-4357/acc586; benchmark geometry and tolerance from methods/full text.
- Mościbrodzka & Gammie, ipole description: https://horizon.astro.illinois.edu/2019/07/09/ipole-semi-analytic-scheme-for-relativistic-polarized-radiative-transport/; follow primary publication, coordinate and transfer scheme.
- Existing Kozmos references in `references_black_holes.bib`, `references_kerr.bib`, `references_relativity.bib`; verify original equations. Need primary Kerr critical curve, transfer and emissivity references, tetrad/parallel transport and GRMHD data conventions before marking read.

## 9. v1.1 additions: reuse and independence
- Existing code to connect, not rewrite (`architecture/REPO_ALIGNMENT.md` §3): `relativity.geodesics.integrate_geodesic`
  (the "existing Christoffel integrator" of §2), `stationary_axisymmetric_constants`, `normalize_tangent`;
  horizon-penetrating `kerr_eddington_finkelstein_metric` and `schwarzschild_eddington_finkelstein_metric` already exist;
  `black_holes.basics.critical_impact_parameter_m`, `photon_sphere_radius_m`, `shadow_angular_diameter_uas`,
  `kerr_photon_orbit_radius_rg`; `black_holes.kerr` circular-orbit energy, angular momentum and frequency for RT05.
- These are **same-repository** functions: agreement with them is a consistency check (V1/V2), not an independent
  oracle (V3). RT-V02/RT-V05 need an analytic reference written from the primary source (`Bardeen1972` is already in
  `references_black_holes.bib`) and, for V3, an external code.
- Priority note: RT06 (scalar slab transport) stays G1; the roadmap's G3 item "WP02 invariant transfer" means RT07–RT08
  (volume emission, observables). v1.1 backlog splits all former "G3/G4" values.
