# Symmetry and topology

Register id: `PLAN-SYMMETRY`. Tracker: [ROADMAP.md](ROADMAP.md). What others have done: [FIELD_SURVEY.md](FIELD_SURVEY.md).

## The line

A symmetry of a Lagrangian gives a quantity that is conserved. A topological number is conserved for a different reason: it is an integer and cannot change a little. This plan follows both from their definitions to something that a telescope can measure.

| Step | Module | What it answers |
|---|---|---|
| Find the symmetries of a Lagrangian, do not guess them | `mechanics.symmetry` | How many symmetries does this system have, and is the list complete? |
| Find the hidden ones too | `core.taylor`, `relativity.killing`, `mechanics.hidden_symmetry` | How many Killing tensors does a spacetime have, how many polynomial integrals of motion a mechanical system? |
| Prove that there are no others | `core.finite_field`, `relativity.killing_exact`, `mechanics.integrability` | Up to which degree in the momenta can a further conserved quantity be excluded, for matter and for light? |
| And their square roots | `relativity.killing_yano` | Which Killing tensors are squares of antisymmetric ones? |
| Keep what is conserved in a computation | `mechanics.variational` | Which integrators have a Noether theorem of their own? |
| From symmetry to charge | `geometry.forms`, `geometry.cartan`, `relativity.charges` | What mass, spin and charge does a surface enclose, and which integer does its curvature add up to? |
| Planets and galaxies | `mechanics.axisymmetric`, `galaxies.potentials` | Which fields have an exact third integral of motion? |
| Count what cannot change a little | `topology.degree`, `topology.cubical`, `topology.minkowski`, `topology.persistence` | How often does a field wind, how many components, tunnels and cavities does a region have, and at which density does each of them appear and vanish? |
| Waves that an integer protects | `topology.berry`, `waves.shallow_water`, `waves.stellar` | Why do waves along the equator run eastwards only, and which oscillation of a star crosses between two families? |
| Dark energy | `cosmology.noether_dark_energy`, `cmb_likelihood`, `growth_likelihood` | Which potential has the most symmetries, and do the data accept it? |
| Black holes | `relativity.light_rings`, `relativity.kerr_alternatives`, `relativity.prolate_metrics`, `black_holes.thermodynamic_topology` | Must an object without a horizon have a second light ring? Which alternatives to the Kerr metric keep Carter's constant? To which integer do all black holes of one temperature add up? |
| Cosmic web | `cosmology.random_field`, `topology` | What does gravity do to the topology of the density? |
| Galaxies | `galaxies.angular_momentum`, `galaxies.halo`, `cosmology.particle_mesh`, `galaxies.halo_finder`, `galaxies.spherical_halo`, `statistics.scatter` | Where does the spin come from when the rotation symmetry is broken, how well is it measured, and how large is the disc? |

The habit of returning evidence next to every answer (a rank with the gap that supports it, a check at states that were not used, a refusal when the numbers do not decide) follows Uncertis.

## Order: claims, theories, evidence

The statements are kept with [YKN](https://github.com/ayberkdt/YKN), on three levels:

1. `theories/` (15 files): a piece of physics as assumptions and results. YKN checks in exact algebra that the results follow, which assumption each of them needs, and that 47 functions of the library compute what the theory says.
2. `claims/` (31 claims on 24 functions): what a function gets right, for which cases, against which published number. Every claim has exactly one test in `tests/claims/`; `ykn test` records the evidence, and `ykn check` fails if a claim is not shown.
3. Docstrings: `ykn docs` compares the formulas in them with the code. It finds a formula in 268 docstrings, can compare 39 of them, and none differs; most of the others use letters for constants or arguments that the code does not have.

The workflow `.github/workflows/claims.yml` runs the first two. What this does not do: whether a test is a good test for its claim must still be read by a person.

## Results, and what they do not say

Records: `projects/dark_energy/symmetric_result.json`, `spectra_result.json`, `posterior.json` and `cobaya_comparison.json`; `projects/galaxies/third_integral.json`, `web_and_spin.json`, `halo_spin.json`, `spin_comparison.json` and `percolation.json`; `projects/black_holes/carter_constant_survey.json`; `projects/hidden_symmetry/proofs.json`.

**Hidden symmetries.** The search returns the numbers of Killing vectors and tensors in Table 1 of [Houri2017] and Table 1 of [KruglikovSteneker2022] (linear and quadratic cases of four plane waves, two cubic and one quartic case), and the rank-three and rank-four tensors of [Gibbons2011]. For mechanical systems it returns the degrees of the second integral of all seven integrable Hénon-Heiles systems in [Conte2005], of the Toda chain, and the special frequencies of a charge in a trap in [Cariglia2014]. Six printed integrals lie in the spaces found, to rounding: [Houri2017] Eq. (52), [Cariglia2014] Eq. (72), (78), (100) and (101)-(104), [Markakis2014] Eq. (36).

The search works in floating point: where it finds nothing, that is evidence. `projects/hidden_symmetry/proofs.py` counts again in exact arithmetic. The equations are expanded around a point with rational coordinates and their solutions counted modulo a prime number, which can only give too many. Where the number equals that of the products of the known quantities, there are no others: a proof, up to an error in the program, for the parameters given.

| Field | New integrals | Search in floating point, up to degree | Proof, up to degree | Published proof |
|---|---|---|---|---|
| Kerr black hole | one, quadratic | 7 (a = 0.7 M) | 12 (a = 9/10) | 4 [Vollmer2016] |
| Zipoy-Voorhees spacetime, δ = 2 | none | 8 | 17 | 11 [Vollmer2016] |
| the same, δ = 3 | none | | 12 | |
| Tomimatsu-Sato spacetime, δ = 2, p = 3/5 | none | | 12 | 7 [Vollmer2016] |
| Isochrone sphere, Kuzmin-Kutuzov disc, two fixed centres, Vinti's planet | one each, quadratic | 7 | 10 | |
| Planet with J₂ alone | none | 6 | 10 | vacuum fields: 2 and 4 |
| Miyamoto-Nagai disc | none | 7 (b/a = 0.3), 5 (0.04) | 16 (b/a = 3/7), 10 (1/25) | |
| Flattened logarithmic halo | none | 8 (q = 0.6) | 10 (q = 3/4) | |
| Milky Way of [Helmi2004], halo flattening 1 and 0.8 | none | 8 | 10 | |
| Hénon-Heiles potential | none | | 16 | |

The first proof of degree 6 for the Zipoy-Voorhees spacetime, [KruglikovMatveev2012], prints the ranks of its linear systems order by order; the numbers here are the same. Degree 11 takes 2 s. A wrong equation would push the count below the number of products that are known to exist (140 for Kerr at degree 12), which never happens; a missing one could only raise it.

**Their square roots.** The Killing-Yano forms of all ranks were counted for the sixteen spacetimes in Tables 1 to 3 of [HouriYasui2015], four- and five-dimensional: 51 of the 52 numbers are the published ones. The exception is the self-dual Kerr-bolt metric without cosmological constant, two Killing vectors in the table and four here, by this search and by the one for Killing tensors. [Crawley2022] shows that the rotation of this space can be removed by a change of coordinates, so that it is Taub-NUT, for which the table itself gives four. The form that the source reports as new, its Eq. (92), is the one found, to rounding; so is the form behind Carter's constant. The three hidden Killing tensors of Taub-NUT are products of its four forms. As the source notes, the curvature and its first derivative decide nearly all cases; its self-dual spaces with two Killing vectors need the second derivative.

**Black holes that are not Kerr's.** Both counts for metrics used to test general relativity, at three places each:

| Metric | New conserved quantities | Search, up to degree | Proof, up to degree | The same for light | Killing-Yano forms of rank 2 |
|---|---|---|---|---|---|
| Kerr, Kerr-Newman | one, quadratic | 7 | 12 | one, quadratic | 1 |
| Kerr with a mass function m(r) | one, quadratic | 7 | | | 1 |
| Johannsen with its four lowest deviations, together or one at a time | one, quadratic | 7 | 12 (together) | one, quadratic | 0 |
| Kerr-Sen, in the string frame and in the Einstein frame | one, quadratic | 7 | 12 (Einstein frame) | one, quadratic | 0 |
| Rotating Simpson-Visser metric | one, quadratic | 7 (l = 0.8 M) | 12 (l = 3 M) | one, quadratic | 0 |
| Johannsen-Psaltis | none | 6 (ε₃ = 0.9), 4 (0.01) | 12 (ε₃ = 1/4) | none | 0 |
| Kerr with an acceleration | none | 7 (0.02 / M) | 12 (0.1 / M) | one, quadratic | 0 |

Light conserves more than matter, because its Hamiltonian is zero: what is counted for it are quantities up to multiples of the metric (`conformal_killing_tensor_bound`), and all entries of that column are proofs up to degree 12. The accelerating black hole is the only one of these metrics whose constant exists for light alone, the one of [KubiznakKrtous2007] Eq. (17); Zipoy-Voorhees (δ = 2 and 3) and Tomimatsu-Sato have none for light either.

The printed constant of [Johannsen2013] Eq. (32) and the printed tensor of [Houri2010] Eq. (3.10) lie in the spaces found. That the form vanishes outside the first two lines agrees with the theorem quoted in [HouriYasui2015] page 13, that a metric with a non-degenerate form of rank 2 belongs to Carter's family; the constant alone does not need it. In the Kerr-Sen spacetime a form with torsion takes its place ([Houri2010]).

Notes:

- The search in floating point uses three places per field, and every condition is at least 1000 times stronger than the rounding errors that are followed through the elimination. A field that is closer to a more symmetric one than the resolution of the search (4e-11 to 2e-7, in the record) is counted like that one. The proofs have no such limit. Each holds for its parameters and, because the rank of a linear system falls only at special values, for almost all others of the same family.
- The count is an upper bound at special places and exact at almost all others.
- Nothing is said about integrals that are not polynomials, except for the logarithmic halo, where chaotic orbits (exponents 0.03 and 0.08 per unit of time, against less than 0.001 for the others) exclude any.
- A surface of section can mislead: with steps of 0.02 a regular orbit looked chaotic, because the error of the energy (4e-3) smeared its curve. The steps now used keep it below 1e-4.

**Dark energy.** The search finds six symmetries for the potential V ~ exp(−√(3/2) φ) and two for any other slope of an exponential. The pure exponential has as many free parameters as the cosmological constant. Differences of χ² from the cosmological constant (negative: better):

| Data | Pure exponential | Constant + exponential (1 parameter more) | w0-wa (2 more) |
|---|---|---|---|
| DESI DR2 | −1.1 | −1.7 | −4.7 |
| DESI DR2 + Pantheon+ | +4.8 | −4.9 | −4.9 |
| DESI DR2 + Union3 | −7.4 | −8.1 | −10.0 |
| DESI DR2 + DES-Dovekie | +3.1 | −6.5 | −7.2 |
| DESI DR2 + CMB prior | +9.1 | 0.0 | −8.1 |
| DESI DR2 + CMB prior + Pantheon+ | +19.9 | −2.5 | −7.6 |
| DESI DR2 + CMB prior + Union3 | +3.9 | −3.5 | −13.8 |
| DESI DR2 + CMB prior + DES-Dovekie | +19.8 | −3.8 | −10.8 |

- The data speak against the most symmetric potential: with the microwave background it is worse than the best member of the family by 7 to 24 in χ² (2.7σ to 4.9σ), whichever supernova sample is used.
- With supernovae and without the microwave background, the family with one more parameter does almost as well as w0-wa with two. With the microwave background it does not: its gain falls to 0 to 3.8 (8.7 with the older DES-SN5YR sample). The best w0-wa fits then cross w = −1, which a field of this kind cannot do.
- DES-SN5YR is not in the table: DES-Dovekie is the same survey with a new calibration. All ten combinations are in the record.
- The pipeline is not the reason. It returns the published DESI numbers (Ωm = 0.2975, h r_d = 101.54 Mpc, and the w0-wa gains of five data sets within 0.1), and its χ² agrees with the code Cobaya to 1e-8.

The three numbers of the prior are a compression. With 613 bandpowers of the Planck 2018 spectra, two bins at low multipoles and a prior on the optical depth instead (theory from CAMB):

| Data | Pure exponential | Constant + exponential | w0-wa |
|---|---|---|---|
| Planck + DESI DR2 | +10.3 | 0.0 | −9.1 |
| Planck + DESI DR2 + Pantheon+ | +21.0 | −2.3 | −8.3 |
| Planck + DESI DR2 + Union3 | +5.0 | −3.1 | −14.9 |
| Planck + DESI DR2 + DES-SN5YR | +5.4 | −8.3 | −19.0 |
| Planck + DESI DR2 + DES-Dovekie | +20.9 | −3.5 | −12.0 |
| the last with the growth of structure (SDSS, six redshifts) | +24.4 | −3.0 | −12.3 |

- The conclusion does not depend on the compression: no entry changes by more than 1.2.
- Added on 29 December 2026: the fits of w0-wa in this table stopped 0.1 to 0.3 above their minimum. Started from the solutions of `projects/cosmic_limits/spectra.py`, the same program gains 9.3, 8.7 and 12.1 in the first, second and fifth row. The other rows were not repeated.
- The growth measurements count against the pure exponential as well: it predicts f σ₈ 7 % below the cosmological constant at redshifts 0.4 to 0.85.
- Checks: the likelihood returns the four reference values of [PrinceDunkley2019]'s code to 2e-11; the fit to the microwave background alone returns the eight parameters of [Planck2020] Table 2 within 0.2σ and their errors within 8 %; w0-wa with Planck and DESI gains 9.1 where [DESI2025DR2] Table VI has 9.7 with another Planck likelihood; higher accuracy settings of CAMB change the difference between two models by 0.12.
- An exponential with a free slope was fitted as well, as in [Akrami2025]. With DES-SN5YR the best fit is 0.83; the mean of the posterior distribution, which is what that paper gives, is below.
- The errors come from the curvature of χ² at the best fit, not from chains. Not tested: the lensing of the microwave background.

A best fit is not a probability. `posterior.py` integrates over the other three parameters, with a flat prior for f, the share of the exponential in the potential (0 to 1), or for the slope of a pure exponential (0 to 2). DESI DR2 with the compressed prior and

| Supernovae | f: median, 68 % | f: 95 % limits, one at a time | Cosmological constant : pure exponential | Cosmological constant : family | Slope: mean, 68 % |
|---|---|---|---|---|---|
| Pantheon+ | 0.45 (0.21–0.63) | > 0.08, < 0.71 | 26 000 : 1 | 0.64 : 1 | 0.51 (0.26–0.74) |
| Union3 | 0.59 (0.32–0.77) | > 0.13, < 0.85 | 9 : 1 | 0.38 : 1 | 0.67 (0.40–0.92) |
| DES-SN5YR | 0.67 (0.52–0.78) | > 0.39, < 0.84 | 11 : 1 | 0.05 : 1 | 0.77 (0.62–0.93) |
| DES-Dovekie | 0.50 (0.29–0.65) | > 0.12, < 0.73 | 24 000 : 1 | 0.39 : 1 | 0.57 (0.35–0.78) |

- The odds in the fourth column do not depend on the prior for f. Two samples exclude the pure exponential, the other two only disfavour it.
- The odds in the fifth column do. A mixture is preferred to the cosmological constant by less than 3 to 1, except with the older calibration of the Dark Energy Survey.

**Light rings.** Closed forms and theorems of the literature are reproduced; nothing new is claimed.

**Further blocks.** The same holds for them: each returns published numbers or closed forms, and `claims/` lists the cases.

- Charges: the mass and the angular momentum of a rotating black hole within 1e-8 on spheres of any size and on a dented surface; M − Q²/r inside a sphere around a charged one. Euler numbers of four closed spaces and of a black hole in imaginary time within 1e-6.
- Waves: the bands of rotating shallow water carry −2, 0 and 2, and two waves more run eastwards than westwards along the equator for four profiles of the Coriolis parameter, counted without the integer. For five polytropes exactly one mode crosses the gap between buoyancy and sound.
- Integrators from a discrete action: the error of a Kepler orbit falls with the power 2s of the step for s stages, and the angular momentum stays constant within 1e-12, for accurate and for coarse steps.
- Persistence: the diagrams of 180 random fields equal those of GUDHI. The density of maxima, saddles and minima of Gaussian fields follows [GayPichonPogosyan2012] and agrees with averages over random matrices within 2 %.
- Black holes of one temperature: their winding numbers add up to −1 (Schwarzschild), 0 (charge or rotation) and 1 (charge in anti-de Sitter space), as in [WeiLiuMann2022] and [Wu2023].

**Cosmic web.** In a Gaussian field the densest 9 % of the volume connect through the whole box, and so do the emptiest 10 %. After the matter has moved, 2 % of the volume are enough for the dense regions, and the empty ones need 33 %. The thresholds of scale-free Gaussian fields are below. The matter was moved with the Zel'dovich approximation, not with an N-body code.

**Spin, from tides alone.** The formula for the tidal torque agrees with the direct sum over the displaced matter to 5° (median) for 1651 regions that hold the mass of a galaxy, and the spin prefers the middle axis of the tide (mean cos² 0.50; 0.18 and 0.33 for the other two). The spin parameter at turnaround has the median 0.065, almost twice the 0.035 of simulated haloes, with twice their scatter: linear theory up to turnaround is an estimate, and connected regions around low peaks are more elongated than what really collapses. For the highest peaks (above 3.5σ) the median is 0.031.

**Spin, with the collapse.** Nine simulations (`halo_spin.json`): 128³ particles, forces on 384³ cells, from redshift 50 to today, three boxes for each of three cosmologies.

- The spin parameter of 379 haloes with more than 1000 particles in the cosmology of [Bullock2001] has the median 0.0350 ± 0.0014 (published 0.035 ± 0.005). The scatter of its logarithm is 0.64 ± 0.02, wider than the published 0.50 ± 0.03, with a longer tail to small spins.
- The numbers of haloes agree with [Jenkins2001] Eq. (9), which claims 20 %, within 11 % below 1000 particles; above, most bins have 10 to 33 % too many.
- The history of the particles of 2710 and 2625 haloes against [Porciani2002] (medians of ratios, with errors below 0.02, and mean angles, with errors of about 0.5°):

| Quantity | σ₈ = 0.51 | σ₈ = 0.60 | Published |
|---|---|---|---|
| 100 L(z = 50) / L(today) | 0.70 | 0.87 | 0.96 |
| L(3) / L(today) | 0.31 | 0.37 | 0.41 |
| L(1.2) / L(today) | 0.70 | 0.79 | 0.90 |
| L(0.6) / L(today) | 0.90 | 0.96 | 1.08 |
| L(0.2) / L(today) | 1.00 | 1.01 | 1.04 |
| linear growth from z = 50 to 3, against the simulation | 1.01 | 1.04 | 1.05 |
| angle between the spins at z = 50 and today | 38° | 40° | 41° |
| angle between theory and the spin at z = 50 | 32° | 32° | 37°, 33° above 1000 particles |
| size of the prediction against the spin at z = 50 | 1.02 | 1.02 | 0.83 |

- The definition of a halo matters: with a linking length of 0.16 in place of 0.2 mean separations the median of L(3) / L(today) is 0.38 for σ₈ = 0.51, because the outermost shells gain their spin last. Particles that are not bound carry 2 to 5 % of the mass, depending on that of the halo (published 2 to 5.5 %); keeping them changes the medians by 1 to 4 %.

## Why some comparisons did not agree

Six numbers of the first two stages did not agree with published ones, most of them by more than the errors. Every suspected cause was changed alone (`percolation.py`, `spin_comparison.py`, `posterior.py`).

| What differed | Published | Before | Cause | After |
|---|---|---|---|---|
| Percolation thresholds, n = −2, −1, 0 | 1.6, 1.4, 1.3 (± 0.1) | 1.40, 1.29, 1.21 | definition in a finite box | 1.54, 1.37, 1.26 |
| Growth of the angular momentum, five medians | 0.96, 0.41, 0.90, 1.08, 1.04 | 0.70, 0.31, 0.70, 0.90, 1.00 | two together: forces too weak at small distances, and σ₈ = 0.51 in place of 0.60 | 0.94, 0.41, 0.87, 1.08, 1.05 |
| Scatter of ln λ′ | 0.50 ± 0.03, 0.55 ± 0.01 | 0.64 ± 0.02 | unbound particles, noise of the particle number, mergers | 0.54 ± 0.01, without mergers 0.49 ± 0.01 |
| Tidal torque theory at z = 50, median | 0.83 | 1.02 | shape of the window; not decided | 0.84 |
| Haloes above 1000 particles, found / expected | 1, within 20 % | 1.19 ± 0.06 | in part the formula ([Warren2006]); not decided | 1.12 ± 0.05 |
| Slope of a pure exponential | 0.70 (+0.17, −0.20) | 0.83 | best fit in place of a mean | 0.77 (+0.16, −0.15) |

**Percolation.** In an infinite box there is one threshold. In a periodic box of 100 smoothing lengths, the size used by [Colombi2000], there are four:

| The region | n = −2 | n = −1 | n = 0 |
|---|---|---|---|
| is as long as the box | 1.544 ± 0.022 | 1.374 ± 0.017 | 1.256 ± 0.010 |
| winds around it in one direction | 1.425 ± 0.013 | 1.292 ± 0.006 | 1.209 ± 0.005 |
| in two | 1.338 ± 0.014 | 1.255 ± 0.004 | 1.201 ± 0.004 |
| in three | 1.256 ± 0.009 | 1.221 ± 0.007 | 1.187 ± 0.006 |
| [Colombi2000] | 1.6 ± 0.1 | 1.4 ± 0.1 | 1.3 ± 0.1 |

The first definition gives the published numbers within their errors. The paper defines the threshold for an infinite box and does not print what it used for a finite one. With growing box the four come together: for n = 0 the first and the last differ by 0.35 in a box of 25 smoothing lengths, by 0.17 in one of 50 and by 0.07 here.

**Growth of the angular momentum.** The same initial conditions were followed with a second code, written for this purpose (`projects/galaxies/tree_code/`, in C): a tree for the near forces, a mesh for the far ones, and the softening of the paper (36 kpc/h). Its forces agree with a direct sum over 400 clustered particles and all their images to 0.4 % (median; 95 % of them to 1.1 %).

| Median | mesh, σ₈ = 0.51 | tree, 0.51 | mesh, 0.60 | tree, 0.60 | Published |
|---|---|---|---|---|---|
| 100 L(z = 50) / L(today) | 0.70 | 0.76 | 0.87 | 0.94 | 0.96 |
| L(3) / L(today) | 0.31 | 0.34 | 0.37 | 0.41 | 0.41 |
| L(1.2) / L(today) | 0.70 | 0.76 | 0.79 | 0.87 | 0.90 |
| L(0.6) / L(today) | 0.90 | 1.01 | 0.96 | 1.08 | 1.08 |
| L(0.2) / L(today) | 1.00 | 1.04 | 1.00 | 1.05 | 1.04 |
| largest difference from the paper | 27 % | 21 % | 13 % | 4 % | |

Neither change is enough alone. [Porciani2002] prints σ₈ = 0.51; [Kauffmann1999] Table 1 gives 0.60 for a simulation with the same cosmology, box (85 Mpc/h), number and mass of particles. The number of haloes above 3000 particles, about 200 in the paper, fits 0.51 better (212 expected, against 271), so the question is not closed.

**Scatter of the spin.** The box of [Bullock2001] was repeated with the tree code, with 128³ particles and with the 256³ of the paper:

| Median of λ′, width of ln λ′ | particle mesh (453 haloes) | tree code (470) | tree code, 256³ particles (913) |
|---|---|---|---|
| all particles within the virial radius | 0.0380, 0.68 ± 0.02 | 0.0354, 0.69 ± 0.02 | 0.0359, 0.65 ± 0.02 |
| bound particles | 0.0364, 0.66 ± 0.02 | 0.0338, 0.64 ± 0.02 | 0.0326, 0.59 ± 0.01 |
| the same, noise of the particle number removed | 0.0356, 0.59 ± 0.02 | 0.0331, 0.59 ± 0.02 | 0.0331, 0.54 ± 0.01 |
| the same, centre of mass within 0.07 virial radii of the densest point (146, 316, 669 haloes) | 0.0287, 0.49 ± 0.03 | 0.0284, 0.52 ± 0.02 | 0.0297, 0.49 ± 0.01 |
| [Bullock2001] | | | 0.035 ± 0.005, 0.50 ± 0.03 |
| [Maccio2007], noise removed | | | 0.034 ± 0.001, 0.55 ± 0.01 |

Finer forces do not narrow the distribution. What does: to leave out particles that pass through the halo, to remove the noise that a finite number of particles adds to a small vector ([Maccio2007] Eq. (6), (7)), and to leave out haloes that have just merged, which are not in equilibrium. How [Bullock2001] fitted the width is not known in every detail, so the last step need not be theirs.

**Size of the theory.** Tidal torque theory takes the tide at the place of the halo, averaged over its size. With σ₈ = 0.60 and the tree code:

| Window of the tide | mean | 16, 50, 84 % | angle | above 1000 particles: mean, median, angle |
|---|---|---|---|---|
| top hat with the mass of the halo (method 1 of the paper) | 1.16 | 0.69, 1.01, 1.53 | 32° | 1.18, 0.98, 32° |
| Gaussian with the mass of the halo | 0.96 | 0.57, 0.84, 1.30 | 33° | 0.97, 0.80, 31° |
| top hat, 1.25 times as wide | 0.97 | 0.56, 0.85, 1.34 | 35° | 0.98, 0.81, 33° |
| published | 0.95 | 0.53, 0.83, 1.28 | 37° | 0.90, 0.79, 33° |

The text of the paper describes the first window. The published distribution fits the other two better, but the angles do not decide between them. The derivatives of the potential on a grid, another suspect, change little (tested, not in the record). Method 2 of the paper, which fits the tide to the motion of the particles and needs no window, agrees: a mean ratio of 1.06 and a mean angle of 26° in an earlier check, against 1.05 and 26°. So the haloes and their spins are the same, and only the window is in question. What was used cannot be found out from here.

**Numbers of haloes.** With [Jenkins2001] Eq. (9) there were too few haloes below 1000 particles and too many above. [Warren2006] measured the function again with more particles, found that formula wrong by about 10 % at such masses, and corrects the size of groups for their finite number of particles:

| Found / expected | mesh | tree code | tree code, 256³ particles |
|---|---|---|---|
| 8.8e11 to 8.8e12, [Jenkins2001] | 0.88 ± 0.02 | 0.92 ± 0.02 | 0.90 ± 0.03 |
| 8.8e11 to 8.8e12, sizes corrected, [Warren2006] | 0.90 ± 0.02 | 0.94 ± 0.02 | 0.96 ± 0.03 |
| 8.8e12 to 1.76e14, [Jenkins2001] | 1.19 ± 0.06 | 1.17 ± 0.06 | 1.13 ± 0.10 |
| 8.8e12 to 1.76e14, sizes corrected, [Warren2006] | 1.15 ± 0.06 | 1.12 ± 0.05 | 1.11 ± 0.09 |

(Masses in solar masses / h; errors from the number of haloes only.) With the later formula the tree code agrees within 6 % below 1000 particles and, with the 256³ particles of the last column, within 4 %; the mesh, whose forces are weaker, has fewer haloes. Above, an excess of 11 to 15 % stays, two standard deviations, with all three. The strength of the random waves in the three boxes is not its reason: it is within 4 % of the average at all scales that matter (tested, not in the record). Three small boxes do not decide more.

## Slips found in the sources

| Source | Printed | Correct | How it was seen |
|---|---|---|---|
| [TsamparlisPaliathanasis2018] Eq. (113), (116) | a² φ̇² | a³ φ̇² | its own field equation and transformation |
| [TsamparlisPaliathanasis2018] page 26 | x ∂y − y ∂x for a constant potential | y ∂x + x ∂y | the symmetry condition |
| [TsamparlisPaliathanasis2018] page 26 | three symmetries for the special slope | six | the search, and the dimension of its algebra |
| [RubanoScudellaro2002] Eq. (39) | d ln ρ / d ln a | −6τ²/(3 + 4τ²) | its Eq. (31) |
| [RubanoScudellaro2002] Eq. (48) | w as a function of (1+z)³ | only for τ₀²(1+τ₀²) = 1 | its Eq. (31), (33) |
| [Pranav2019] Eq. (24) | Euler characteristic of a region | that of its boundary, twice as large | [SchmalzingBuchert1997] Eq. (14), random fields |
| [Schaefer2009] Eq. (21) | dx/dq = 1/det(1 + ∂∂Ψ) | det(1 − ∂∂Ψ) | its Eq. (18) |
| [Schaefer2009] Eq. (29) | L = a² Ḋ ε I Ψ | the opposite sign | its Eq. (24)-(28), sums over particles |
| [Sefusatti2016] Eq. (16) | cloud-in-cell weight for \|s\| < 1/2 | \|s\| < 1 | the weights must add up to 1 |
| [Demianski2004] Eq. (69), (70) | Ω_m = 0.26 and 0.32 for growth rates of 0.51 and 0.58 at z = 0.15 | 0.24 and 0.30 | its Eq. (34), and the growth equation integrated |
| [Helmi2004] page 2 | circular velocity 229 km/s at the Sun | 224 km/s at 8 kpc, 225 km/s at 8.5 kpc | its Eq. (1)-(3) and parameters |
| [Izzo2016] section 3.2, last formula | exp(p) = exp(p₀) Σ p̂ⁱ | exp(p₀) Σ p̂ⁱ / i! | the sum before it |
| [HouriYasui2015] Eq. (85) | 1 + βr², 1 + βp² | 1 − β²r², 1 + β²p² | only then three eigenvalues of the Ricci tensor are equal and the fourth is −μ₀, as for the fluid described |
| [HouriYasui2015] Eq. (97), (98) | minus sign in 𝒬; factor ab/(rp) | minus sign in 𝒫; (ab/(rp))² | only then the metric solves the vacuum equations (to 5e-15) |
| [HouriYasui2015] Eq. (99) | first bracket to the power one | squared | the same |
| [HouriYasui2015] Table 2, Kerr-bolt with λ = 0 | two Killing vectors | four | two independent searches; [Crawley2022] |
| [Porciani2002] page 4 | σ₈ = 0.51 | probably 0.60 | [Kauffmann1999] Table 1; the growth of the spin in simulations here, with two codes |
| [Leclerc2022] Eq. (B9) | 7/3 | 7/2 | its Eq. (3), in exact algebra (`theories/waves_in_stars.theory.toml`) |
| [Leclerc2022] Eq. (B10) | 2/3 | 2/5 | the same |
| [Leclerc2022] Eq. (22) | 2n + 1 | 2n | its Eq. (18), (20), (23) |
| [WeiLiuMann2022] page 4 | τ_a = 25.84 | 25.87 | its Eq. (17) |
| [MoMaoWhite1998] Eq. (32), (34) | "accurate to within 15 %" | 38 % and 26 % at λ′ = m_d = 0.02 | two independent solutions |

One slip was ours: the documentation of `topology.cubical.betti_numbers` said that regions of a periodic box have no torsion. A tube that winds around the box twice before it closes has some outside, so its Betti numbers depend on the coefficients: (1, 3, 2, 0) with rational numbers, (1, 4, 3, 0) modulo two. The comparison with GUDHI showed it. The functions were right; each now says which coefficients it uses.

## Relation to the expansion program

Parts of its tasks exist now; none is closed, because their acceptance criteria ask for more.

- WP04: a parser of the DESI DR2 table (LK03), native BAO distances with a free or a computed sound horizon (LK04), the comparison with Cobaya (LK05; check LK-V05 is met: 40 points, 1e-8 against the target 1e-6), and a sound horizon checked against CAMB (LK12). The compressed Planck 2018 likelihood is native; check LK-V07 is met for it (2e-11 against the target 1e-4). The baseline of LK-V08 agrees within 0.2σ, but with the curvature at the best fit in place of chains.
- WP06: cloud-in-cell assignment, Fourier Poisson solver and a particle-mesh integrator for collisionless matter (HY05, HY06), initial conditions of second order (HY08). Checks HY-V06 (one Fourier mode), HY-V07 (force of a particle, 2 % on average from 4 cells on) and the linear growth of HY-V09 (0.2 %) are in `tests/unit/test_particle_mesh.py`. Haloes are found and cleaned of unbound particles. There is no gas.
- WP00: a separate workflow for the heavy oracles (BASE04), the tests of the source gate (BASE02) and the filled rows of the licence ledger for the tools and data used here (BASE05).
