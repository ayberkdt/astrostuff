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

## Phase 4: Spin and size of galaxies (done)

Written: `galaxies/angular_momentum.py`, `galaxies/halo.py`, `galaxies/halo_finder.py`, `cosmology/power_spectrum.py`, `cosmology/random_field.py`, `cosmology/particle_mesh.py`, `projects/galaxies/web_and_spin.py`, `projects/galaxies/halo_spin.py`.

Acceptance: the scale length of [MoMaoWhite1998] Eq. (12) and its fits (32) and (34); the median spin parameter of [Bullock2001], 0.0350 ± 0.0014 against 0.035 ± 0.005; the angles of [Porciani2002] Fig. 9 within 2.5° for σ₈ = 0.60. Open: the scatter of the spin parameter is 0.64 where the source has 0.50; the growth of the angular momentum in [Porciani2002] Table 1 comes out 3 to 13 % low for σ₈ = 0.60 and 4 to 27 % low for the printed 0.51.

## Phase 5: Growth of structure and the full spectra (done)

Written: `cosmology/history.py` (growth for any expansion history), `noether_dark_energy.symmetric_growth` (closed form of [Demianski2004]), `growth_likelihood.py`, `cmb_likelihood.py`, `archives/growth_data.py`, `archives/planck_lite.py`, `scalar_field.thawing_history`, `projects/dark_energy/spectra_analysis.py`.

Acceptance: the four reference values of the compressed Planck likelihood; the parameters of [Planck2020] Table 2 within 0.2σ; σ₈ from growth measurements alone, 0.85 (+0.08, −0.06) where [Alam2021] has 0.836 (+0.053, −0.062) with priors that are not used here.

## Phase 6: Topology of the observed galaxies

Betti numbers, wrapping rank and Minkowski functionals of a galaxy survey, with its mask, selection function and redshift distortions, against mock catalogues of the same volume. First a survey of the literature on giant cycles as a statistic of the galaxy distribution.

Acceptance: a published genus or Betti curve of the same survey.

## Phase 7: Hidden symmetries (done)

Written: `core/taylor.py`, `relativity/killing.py`, `relativity/killing_yano.py`, `mechanics/hidden_symmetry.py`, `mechanics/axisymmetric.py`, `galaxies/potentials.py`, `relativity/kerr_alternatives.py`, `projects/galaxies/third_integral.py`, `projects/black_holes/carter_constant_survey.py`. The exact derivatives also serve `relativity/curvature.py` (`method="taylor"`); curvature and geodesics now work in any dimension.

Acceptance: Table 1 of [Houri2017] and Table 1 of [KruglikovSteneker2022]; the tensors of rank three and four of [Gibbons2011]; the seven integrable systems of [Conte2005]; the integrals of [Cariglia2014] and [Markakis2014]; Tables 1 to 3 of [HouriYasui2015] with one number corrected. Open: valence 9 and more needs more than double precision; conformal Killing tensors, which conserve quantities for light only, are not covered.
