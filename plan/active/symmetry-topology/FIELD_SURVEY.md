# Field survey: symmetry and topology

Written on 28 December 2026. Three web searches, no systematic review: "not found" below means not found in these searches. Works that are only linked were seen as search results or abstracts and are not sources of any function; keys in brackets are in the bibliography and were read.

## Finding symmetries by linear algebra

That the infinitesimal symmetries of a model form the null space of a linear operator, and that finitely many samples determine it, is a theorem in [Otto2023]. The classification of scalar-field cosmologies by their Noether symmetries, by hand, is in [TsamparlisPaliathanasis2018]. What `mechanics.symmetry` adds is practical: it takes any Lagrangian written as a Python function, returns the evidence for the rank and refuses when the singular values do not decide. The idea is not new.

## Dark energy from a Noether symmetry

- The closed solution for the slope √(3/2) is from [RubanoScudellaro2002]. It was compared with the microwave background, supernovae and galaxy survey of that time by [Demianski and others (2004)](https://arxiv.org/abs/astro-ph/0410445), found consistent, and the growth of structure in it was solved in closed form there.
- Symmetry as the rule that selects the potential: [Basilakos, Tsamparlis and Paliathanasis (2011)](https://arxiv.org/abs/1104.2980); the same idea with dynamical symmetries and a joint fit to data: [Paliathanasis, Tsamparlis and Basilakos (2014)](https://arxiv.org/abs/1410.4930).
- Exponential potentials with free slope against DESI: [Ramadan, Sakstein and Rubin (2024)](https://arxiv.org/abs/2405.18747) used the first data release and found no preference over the cosmological constant. Thawing models against DESI in general: [de Souza, Rodrigues and Alcaniz (2025)](https://arxiv.org/abs/2504.16337).
- Not found: the potential "constant + exponential with slope √(3/2)" against DESI DR2 with the DES-Dovekie sample. The result here (excluded as a pure exponential, a small gain as a family) agrees with what these works report for similar models. It is a check with current data, not a discovery.

## Topological charge of light rings

The definition, the theorem that a black hole has total charge −1 and the pair of rings of a horizonless object are from [CunhaHerdeiro2020] and [CunhaBertiHerdeiro2017]. The library computes the charge for a metric given as a function.

## Topology of the density field

- Betti numbers and Minkowski functionals of Gaussian fields: [Pranav2019], [SchmalzingBuchert1997]. Reference software for persistent homology: [GUDHI](https://gudhi.inria.fr/), used here to check the results.
- Percolation thresholds of Gaussian fields and of simulations: [Colombi2000].
- `wrapping_rank` counts what mathematicians call giant one-dimensional cycles of a torus: [Bobrowski and Skraba (2020)](https://arxiv.org/abs/2005.14011), with experiments on Gaussian fields in [Bobrowski and Skraba (2019)](https://arxiv.org/abs/1910.10146), and [Duncan, Kahle and Schweinhart (2020)](https://arxiv.org/abs/2011.11903). Whether the number has been used as a statistic of the galaxy distribution was not searched for; this has to be done before Phase 6 claims anything.

## Spin and size of galaxies

Tidal torque: review by [Schaefer2009]. Spin of simulated haloes: [Bullock2001]. Discs: [MoMaoWhite1998]. The module reproduces these; the combination with regions selected by persistence was not searched for.
