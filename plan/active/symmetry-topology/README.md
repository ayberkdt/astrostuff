# Symmetry and topology

Register id: `PLAN-SYMMETRY`. Tracker: [ROADMAP.md](ROADMAP.md). What others have done: [FIELD_SURVEY.md](FIELD_SURVEY.md).

## The line

A symmetry of a Lagrangian gives a quantity that is conserved. A topological number is conserved for a different reason: it is an integer and cannot change a little. This plan follows both from their definitions to something that a telescope can measure.

| Step | Module | What it answers |
|---|---|---|
| Find the symmetries of a Lagrangian, do not guess them | `mechanics.symmetry` | How many symmetries does this system have, and is the list complete? |
| Find the hidden ones too | `core.taylor`, `relativity.killing`, `mechanics.hidden_symmetry` | How many Killing tensors does a spacetime have, how many polynomial integrals of motion a mechanical system? |
| And their square roots | `relativity.killing_yano` | Which Killing tensors are squares of antisymmetric ones? |
| Planets and galaxies | `mechanics.axisymmetric`, `galaxies.potentials` | Which fields have an exact third integral of motion? |
| Count what cannot change a little | `topology.degree`, `topology.cubical`, `topology.minkowski` | How often does a field wind, how many components, tunnels and cavities does a region have? |
| Dark energy | `cosmology.noether_dark_energy`, `cmb_likelihood`, `growth_likelihood` | Which potential has the most symmetries, and do the data accept it? |
| Black holes | `relativity.light_rings`, `relativity.kerr_alternatives` | Must an object without a horizon have a second light ring? Which alternatives to the Kerr metric keep Carter's constant? |
| Cosmic web | `cosmology.random_field`, `topology` | What does gravity do to the topology of the density? |
| Galaxies | `galaxies.angular_momentum`, `galaxies.halo`, `cosmology.particle_mesh`, `galaxies.halo_finder` | Where does the spin come from when the rotation symmetry is broken, and how large is the disc? |

The assumptions behind three of the statements are written down in `theories/` and checked in exact algebra by YKN. The habit of returning evidence next to every answer (a rank with the gap that supports it, a check at states that were not used, a refusal when the numbers do not decide) follows Uncertis.

## Results, and what they do not say

Records: `projects/dark_energy/symmetric_result.json`, `spectra_result.json` and `cobaya_comparison.json`; `projects/galaxies/third_integral.json`, `web_and_spin.json` and `halo_spin.json`; `projects/black_holes/carter_constant_survey.json`.

**Hidden symmetries.** The search returns the numbers of Killing vectors and tensors in Table 1 of [Houri2017] and Table 1 of [KruglikovSteneker2022] (linear and quadratic cases of four plane waves, two cubic and one quartic case), and the rank-three and rank-four tensors of [Gibbons2011]. For mechanical systems it returns the degrees of the second integral of all seven integrable Hénon-Heiles systems in [Conte2005], of the Toda chain, and the special frequencies of a charge in a trap in [Cariglia2014]. Six printed integrals lie in the spaces found, to rounding: [Houri2017] Eq. (52), [Cariglia2014] Eq. (72), (78), (100) and (101)-(104), [Markakis2014] Eq. (36).

| Field | New integrals | Decided up to degree |
|---|---|---|
| Kerr black hole, a = 0.7 M | one, quadratic | 7 |
| Zipoy-Voorhees spacetime, δ = 2 | none | 8 (published proof: 11) |
| Isochrone sphere, Kuzmin-Kutuzov disc, two fixed centres, Vinti's planet | one each, quadratic | 7 |
| Planet with J₂ alone | none | 6 (published proof for vacuum fields: 2 and 4) |
| Miyamoto-Nagai disc, b/a = 0.3 (0.04) | none | 7 (5) |
| Flattened logarithmic halo, q = 0.6 | none | 8 |
| Milky Way of [Helmi2004], halo flattening 1 and 0.8 | none | 8 |

**Their square roots.** The Killing-Yano forms of all ranks were counted for the sixteen spacetimes in Tables 1 to 3 of [HouriYasui2015], four- and five-dimensional: 51 of the 52 numbers are the published ones. The exception is the self-dual Kerr-bolt metric without cosmological constant, two Killing vectors in the table and four here, by this search and by the one for Killing tensors. [Crawley2022] shows that the rotation of this space can be removed by a change of coordinates, so that it is Taub-NUT, for which the table itself gives four. The form that the source reports as new, its Eq. (92), is the one found, to rounding; so is the form behind Carter's constant. The three hidden Killing tensors of Taub-NUT are products of its four forms. As the source notes, the curvature and its first derivative decide nearly all cases; its self-dual spaces with two Killing vectors need the second derivative.

**Black holes that are not Kerr's.** Both counts for metrics used to test general relativity, at three places each:

| Metric | New conserved quantities | Decided up to degree | Killing-Yano forms of rank 2 |
|---|---|---|---|
| Kerr, Kerr-Newman, Kerr with a mass function m(r) | one, quadratic | 7 | 1 |
| Johannsen with its four lowest deviations, together or one at a time | one, quadratic | 7 | 0 |
| Kerr-Sen, in the string frame and in the Einstein frame | one, quadratic | 7 | 0 |
| Rotating Simpson-Visser metric, l = 0.8 M | one, quadratic | 7 | 0 |
| Johannsen-Psaltis, ε₃ = 0.9 (0.01) | none | 6 (4) | 0 |
| Kerr with an acceleration of 0.02 / M | none | 7 | 0 |

The printed constant of [Johannsen2013] Eq. (32) and the printed tensor of [Houri2010] Eq. (3.10) lie in the spaces found. That the form vanishes outside the first line agrees with the theorem quoted in [HouriYasui2015] page 13, that a metric with a non-degenerate form of rank 2 belongs to Carter's family; the constant alone does not need it. In the Kerr-Sen spacetime a form with torsion takes its place ([Houri2010]). For light, not for matter, the accelerating black hole keeps a conserved quantity; conformal tensors are not counted here.

Notes on both searches:

- The answers are numerical: three places per field, every condition at least 1000 times stronger than the rounding errors that are followed through the elimination. This is evidence, not a proof. A field that is closer to a more symmetric one than the resolution of the search (4e-11 to 2e-7, in the record) is counted like that one.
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

- The most symmetric potential is not the dark energy of our universe, as far as these data go: with the microwave background it is worse than the best member of the family by 7 to 24 in χ² (2.7σ to 4.9σ), whichever supernova sample is used.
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
- The growth measurements count against the pure exponential as well: it predicts f σ₈ 7 % below the cosmological constant at redshifts 0.4 to 0.85.
- Checks: the likelihood returns the four reference values of [PrinceDunkley2019]'s code to 2e-11; the fit to the microwave background alone returns the eight parameters of [Planck2020] Table 2 within 0.2σ and their errors within 8 %; w0-wa with Planck and DESI gains 9.1 where [DESI2025DR2] Table VI has 9.7 with another Planck likelihood; higher accuracy settings of CAMB change the difference between two models by 0.12.
- An exponential with a free slope was fitted as well, as in [Akrami2025]: with the compressed prior and DES-SN5YR the slope is 0.83 where they find 0.70 (+0.17, −0.20) with another prior.
- The errors come from the curvature of χ² at the best fit, not from chains. Not tested: the lensing of the microwave background.

**Light rings.** Closed forms and theorems of the literature are reproduced; nothing new is claimed.

**Cosmic web.** In a Gaussian field the densest 9 % of the volume connect through the whole box, and so do the emptiest 10 %. After the matter has moved, 2 % of the volume are enough for the dense regions, and the empty ones need 33 %. The percolation thresholds of scale-free Gaussian fields (1.40 ± 0.07, 1.29 ± 0.03, 1.21 ± 0.02 σ for n = −2, −1, 0) follow the trend of [Colombi2000] (1.6, 1.4, 1.3, each ± 0.1) and lie 0.09 to 0.20 lower; the reason was not found. The matter was moved with the Zel'dovich approximation, not with an N-body code.

**Spin, from tides alone.** The formula for the tidal torque agrees with the direct sum over the displaced matter to 5° (median) for 1651 regions that hold the mass of a galaxy, and the spin prefers the middle axis of the tide (mean cos² 0.50; 0.18 and 0.33 for the other two). The spin parameter at turnaround has the median 0.065, almost twice the 0.035 of simulated haloes, with twice their scatter: linear theory up to turnaround is an estimate, and connected regions around low peaks are more elongated than what really collapses. For the highest peaks (above 3.5σ) the median is 0.031.

**Spin, with the collapse.** Nine simulations (`halo_spin.json`): 128³ particles, forces on 384³ cells, from redshift 50 to today, three boxes for each of three cosmologies.

- The spin parameter of 379 haloes with more than 1000 particles in the cosmology of [Bullock2001] has the median 0.0350 ± 0.0014 (published 0.035 ± 0.005). The scatter of its logarithm is 0.64 ± 0.02, wider than the published 0.50 ± 0.03, with a longer tail to small spins. The cause was not found; the smallest of these haloes have virial radii of 2.7 cells.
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

- The normalization is in doubt. [Porciani2002] prints σ₈ = 0.51. [Kauffmann1999] Table 1 gives 0.60 for a simulation with the same cosmology, box (85 Mpc/h), number and mass of particles. The growth and the directions found here fit 0.60 better; the number of haloes above 3000 particles, about 200 in the paper, fits 0.51 better (212 expected, against 271).
- The force resolution explains little: with cells twice as large the median of L(3) / L(today) is 0.28 in place of 0.32 in the same boxes. A particle-particle particle-mesh code written for this check, not part of the repository, with the softening of the paper (36 kpc/h) gives 0.32 for σ₈ = 0.51 and 0.38 for 0.60.
- The definition of a halo matters more: with a linking length of 0.16 in place of 0.2 mean separations it is 0.38 for σ₈ = 0.51, because the outermost shells gain their spin last. Particles that are not bound carry 2 to 5 % of the mass, depending on that of the halo (published 2 to 5.5 %); keeping them changes the medians by 1 to 4 %.
- The size of the prediction depends on how the tide is averaged. The tide that fits the motion of the particles best, method 2 of the paper, gives a mean ratio of 1.06 and a mean angle of 26° in the check with the second code; the paper has 1.05 and 26°.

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
| [Porciani2002] page 4 | σ₈ = 0.51 | perhaps 0.60, not settled | [Kauffmann1999] Table 1; the growth of the spin in simulations here |
| [MoMaoWhite1998] Eq. (32), (34) | "accurate to within 15 %" | 38 % and 26 % at λ′ = m_d = 0.02 | two independent solutions |

## Relation to the expansion program

Parts of its tasks exist now; none is closed, because their acceptance criteria ask for more.

- WP04: a parser of the DESI DR2 table (LK03), native BAO distances with a free or a computed sound horizon (LK04), the comparison with Cobaya (LK05; check LK-V05 is met: 40 points, 1e-8 against the target 1e-6), and a sound horizon checked against CAMB (LK12). The compressed Planck 2018 likelihood is native; check LK-V07 is met for it (2e-11 against the target 1e-4). The baseline of LK-V08 agrees within 0.2σ, but with the curvature at the best fit in place of chains.
- WP06: cloud-in-cell assignment, Fourier Poisson solver and a particle-mesh integrator for collisionless matter (HY05, HY06), initial conditions of second order (HY08). Checks HY-V06 (one Fourier mode), HY-V07 (force of a particle, 2 % on average from 4 cells on) and the linear growth of HY-V09 (0.2 %) are in `tests/unit/test_particle_mesh.py`. Haloes are found and cleaned of unbound particles. There is no gas.
- WP00: a separate workflow for the heavy oracles (BASE04), the tests of the source gate (BASE02) and the filled rows of the licence ledger for the tools and data used here (BASE05).
