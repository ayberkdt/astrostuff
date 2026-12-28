# Roadmap

A phase closes when a published result has been reproduced; comparisons between modules of this repository do not count. Overview and results: [README.md](README.md).

## Phase 1: Symmetries and topological charge (done)

Written: `mechanics/symmetry.py`, `topology/degree.py`, `relativity/light_rings.py`, Kottler metric.

Acceptance: the numbers of symmetries of the free particle, the oscillator and the Kepler problem, the Runge-Lenz vector and the classification of exponential potentials ([TsamparlisPaliathanasis2018] page 26); the closed forms of the light rings of Kerr and Kottler black holes ([Perlick2018] Eq. (9)) and the theorems of [CunhaHerdeiro2020]. Tests: `test_symmetry.py`, `test_degree.py`, `test_light_rings.py`, `test_scalar_field_topology.py`.

## Phase 2: Topology of fields (done)

Written: `topology/cubical.py`, `topology/minkowski.py`.

Acceptance: the mean Minkowski functionals of a Gaussian field ([SchmalzingBuchert1997] Eq. (14)); the exact wrapping probability at the percolation threshold of the square lattice ([NewmanZiff2001] Eq. (15)); agreement with GUDHI and scikit-image. Open: the percolation thresholds of [Colombi2000] come out 0.09 to 0.20 σ too low.

## Phase 3: Dark energy with a symmetry (done)

Written: `cosmology/noether_dark_energy.py`, `history.py`, `distance_likelihood.py`, `early_universe.py`, `archives/distance_data.py`, `projects/dark_energy/symmetric_analysis.py`, `compare_with_cobaya.py`.

Acceptance: Eq. (17) and five entries of Table VI of [DESI2025DR2] within 0.1 in χ²; χ² of five likelihoods equal to Cobaya's.

## Phase 4: Spin and size of galaxies (partial)

Written: `galaxies/angular_momentum.py`, `galaxies/halo.py`, `cosmology/power_spectrum.py`, `cosmology/random_field.py`, `projects/galaxies/web_and_spin.py`.

Acceptance: the scale length of [MoMaoWhite1998] Eq. (12) and its fits (32) and (34) are reproduced. Missing: the distribution of the spin parameter does not match simulated haloes ([Bullock2001]) and cannot with linear theory; it needs regions from an N-body or second-order calculation (WP06 HY06, HY08).

## Phase 5: Growth of structure with a symmetric field

The symmetric potential changes the growth of structure as well as the expansion; [Demianski and others (2004)](https://arxiv.org/abs/astro-ph/0410445) give the growth in closed form. Growth factor from the exact background, fσ8 against published measurements, and the compressed microwave background replaced by a likelihood (WP04 LK07, LK09).

Acceptance: fσ8 of the cosmological constant from a published compilation, then the symmetric family.

## Phase 6: Topology of the observed galaxies

Betti numbers, wrapping rank and Minkowski functionals of a galaxy survey, with its mask, selection function and redshift distortions, against mock catalogues of the same volume. First a survey of the literature on giant cycles as a statistic of the galaxy distribution.

Acceptance: a published genus or Betti curve of the same survey.
