# Field survey: symmetry and topology

Written on 28 December 2026. A few web searches per section, no systematic review: "not found" below means not found in these searches. Works that are only linked were seen as search results or abstracts and are not sources of any function; keys in brackets are in the bibliography and were read.

## Finding symmetries by linear algebra

That the infinitesimal symmetries of a model form the null space of a linear operator, and that finitely many samples determine it, is a theorem in [Otto2023]. The classification of scalar-field cosmologies by their Noether symmetries, by hand, is in [TsamparlisPaliathanasis2018]. What `mechanics.symmetry` adds is practical: it takes any Lagrangian written as a Python function, returns the evidence for the rank and refuses when the singular values do not decide. The idea is not new.

## Hidden symmetries: Killing tensors and integrals of motion

- The method, prolongation of the Killing equation at one point until the number of free derivatives no longer falls, is from [KruglikovSteneker2022]; integrability conditions in closed form: [Houri2017]. Both work in exact algebra. Other programs: a symbolic test for Killing vectors and Killing-Yano forms from the curvature and its first derivative by [HouriYasui2015], whose three tables serve as the control here, Maple programs behind [Vollmer2016] and [Kruglikov and Matveev (2011)](https://arxiv.org/abs/1111.4690), an algorithm for three dimensions by [Nozawa and Tomoda (2019)](https://arxiv.org/abs/1902.07899).
- What `relativity.killing` adds is practical: any metric written as a Python function, in any dimension, in floating-point numbers, with the rounding errors followed through the elimination so that a weak condition is resolved or the count is refused. It gives evidence, and decides up to valence 7 or 8.
- Proofs: [KruglikovMatveev2012] and [Vollmer2016] count the solutions of the same linear systems with rational numbers. `relativity.killing_exact` does it modulo a prime number. This step is a standard one of computer algebra ([Dumas2009], [Peraro2016]) and keeps the direction of the inequality: fewer independent equations, never more. It takes seconds where [Vollmer2016] reports days, and so reaches valence 17 where that paper has 11 (Zipoy-Voorhees), 12 where it has 7 (Tomimatsu-Sato), and 12 for an accelerating black hole with rotation, where it has 9 without. Bounds of this kind for Johannsen's, Kerr-Sen's or the Simpson-Visser metric, for light, or for models of galaxies were not found.
- Light: the constant around accelerating black holes is from [KubiznakKrtous2007].
- Black holes that differ from Kerr's: the most general deformations with a Carter constant are known in closed form, [Papadopoulos and Kokkotas (2018)](https://arxiv.org/abs/1807.08594) and [(2020)](https://arxiv.org/abs/2007.12125), and so is the smaller family with a Killing-Yano form, Carter's metric with two free functions, on which [a paper of 2025](https://arxiv.org/abs/2506.09882) on photon rings builds. The survey here agrees with both. It adds a test for a metric whose separating coordinates are not known, and polynomials up to degree 7 in place of 2.
- Mechanical systems as geodesics: [Cariglia2014] reviews it, with most of the systems used as tests here.
- Third integral of an axisymmetric field: quadratic ones by [Markakis2014] for vacuum and by [An (2013)](https://arxiv.org/abs/1307.6933) for any potential, both by hand. That the Miyamoto-Nagai disc and other common models of galaxies have chaotic orbits, and therefore no third integral of any kind, was shown with surfaces of section by [Pascale, Nipoti and Ciotti (2021)](https://arxiv.org/abs/2109.07501). The absence of polynomial ones up to degree 5 to 8 found here agrees with it; a count of this kind for these models was not found. The proofs reach degree 10 to 16.

## Integrators with a Noether theorem

Known since the 1990s and textbook material. `mechanics.variational` follows [LeokShingel2011] for the construction from interpolation and quadrature. What it adds is that the Lagrangian is any Python function.

## Forms, frames and charges

Textbook material: the calculus of forms, Cartan's equations, [Gourgoulhon2007] for the integrals of Komar, [GibbonsKallosh1995] for the Euler number of a black hole. Programs such as SageManifolds and xAct do this in symbols. The modules here are numerical: a metric or a frame is a Python function, a surface is a map from the plane, and the integrals converge exponentially with the number of points.

## Waves protected by an integer

- The equator: [Delplace2017], [TauberDelplaceVenaille2019]; the general theorem behind it, [Faure2023]. Stars: [Leclerc2022].
- What the modules add is a check from both sides: the integer from the Berry curvature of the uniform medium, and the number of waves that cross the gap in the real one, found without it. For stars this was done for polytropes with n = 1.6 to 3.5; [Leclerc2022] shows n = 3.

## Persistence of components, tunnels and cavities

- Programs: GUDHI, which serves as the control here, and [Cubical Ripser](https://arxiv.org/abs/2005.12692) (Kaji, Sudo and Ahara 2020). The construction by a discrete gradient is from the literature on discrete Morse theory: [Reininghaus2012], the duality between the two ways to connect cells from [Bleile2022].
- `topology.persistence` is written in NumPy. It uses a table for the local step, union-find for components and cavities, and duality. The same three ideas were published in June 2026 by [Le Breton, Szustakowski and Piraud](https://arxiv.org/abs/2606.04801) in a compiled program, and [Wang and others (2026)](https://arxiv.org/abs/2610.10959) do the computation on graphics cards. Both should be much faster; they were not compared.
- Not found elsewhere, but not searched for systematically: the levels at which a region begins to wind around a periodic box, returned with the diagram.

## Black holes as defects of the free energy

From [WeiLiuMann2022]; rotating black holes in [Wu2023]. The module returns all black holes of one temperature with their winding numbers and heat capacities, for charge, rotation and a negative cosmological constant together. The classes found are the published ones.

## Dark energy from a Noether symmetry

- The closed solution for the slope √(3/2) is from [RubanoScudellaro2002]. It was compared with the microwave background, supernovae and galaxy survey of that time by [Demianski2004], found consistent, and the growth of structure in it was solved in closed form there.
- Symmetry as the rule that selects the potential: [Basilakos, Tsamparlis and Paliathanasis (2011)](https://arxiv.org/abs/1104.2980); the same idea with dynamical symmetries and a joint fit to data: [Paliathanasis, Tsamparlis and Basilakos (2014)](https://arxiv.org/abs/1410.4930).
- Exponential potentials with free slope against DESI: [Ramadan, Sakstein and Rubin (2024)](https://arxiv.org/abs/2405.18747) used the first data release and found no preference over the cosmological constant; [Akrami2025] used the second with DES-SN5YR. Thawing models against DESI in general: [de Souza, Rodrigues and Alcaniz (2025)](https://arxiv.org/abs/2504.16337).
- Not found: the potential "constant + exponential with slope √(3/2)" against DESI DR2 with the DES-Dovekie sample. The result here (excluded as a pure exponential, a small gain as a family) agrees with what these works report for similar models. It is a check with current data, not a discovery.

## Topological charge of light rings

The definition, the theorem that a black hole has total charge −1 and the pair of rings of a horizonless object are from [CunhaHerdeiro2020] and [CunhaBertiHerdeiro2017]. The library computes the charge for a metric given as a function.

## Topology of the density field

- Betti numbers and Minkowski functionals of Gaussian fields: [Pranav2019], [SchmalzingBuchert1997]. Reference software for persistent homology: [GUDHI](https://gudhi.inria.fr/), used here to check the results.
- Percolation thresholds of Gaussian fields and of simulations: [Colombi2000].
- `wrapping_rank` counts what mathematicians call giant one-dimensional cycles of a torus: [Bobrowski and Skraba (2020)](https://arxiv.org/abs/2005.14011), with experiments on Gaussian fields in [Bobrowski and Skraba (2019)](https://arxiv.org/abs/1910.10146), and [Duncan, Kahle and Schweinhart (2020)](https://arxiv.org/abs/2011.11903). Whether the number has been used as a statistic of the galaxy distribution was not searched for; this has to be done before Phase 6 claims anything.

## Spin and size of galaxies

Tidal torque: review by [Schaefer2009]. Spin of simulated haloes: [Bullock2001]. Discs: [MoMaoWhite1998]. The theory against a simulation, halo by halo: [Porciani2002]; that the theory typically overestimates the spin by a factor of about 3: [Vitvitska and others (2002)](https://arxiv.org/abs/astro-ph/0105349); that heavier haloes gain angular momentum for longer: [López and others (2019)](https://arxiv.org/abs/1811.09487). The simulation here repeats known results at low resolution. The combination with regions selected by persistence was not searched for.
