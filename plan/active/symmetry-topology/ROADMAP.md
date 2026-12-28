# Roadmap

A phase closes when a published result has been reproduced; comparisons between modules of this repository do not count. Overview and results: [README.md](README.md).

## Phase 1: Symmetries and topological charge (done)

Written: `mechanics/symmetry.py`, `topology/degree.py`, `relativity/light_rings.py`, Kottler metric.

Acceptance: the numbers of symmetries of the free particle, the oscillator and the Kepler problem, the Runge-Lenz vector and the classification of exponential potentials ([TsamparlisPaliathanasis2018] page 26); the closed forms of the light rings of Kerr and Kottler black holes ([Perlick2018] Eq. (9)) and the theorems of [CunhaHerdeiro2020]. Tests: `test_symmetry.py`, `test_degree.py`, `test_light_rings.py`, `test_scalar_field_topology.py`.

## Phase 2: Topology of fields (done)

Written: `topology/cubical.py`, `topology/minkowski.py`.

Acceptance: the mean Minkowski functionals of a Gaussian field ([SchmalzingBuchert1997] Eq. (14)); the exact wrapping probability at the percolation threshold of the square lattice ([NewmanZiff2001] Eq. (15)); agreement with GUDHI and scikit-image. The percolation thresholds of [Colombi2000], which came out too low, are settled in phase 11.

## Phase 3: Dark energy with a symmetry (done)

Written: `cosmology/noether_dark_energy.py`, `history.py`, `distance_likelihood.py`, `early_universe.py`, `archives/distance_data.py`, `projects/dark_energy/symmetric_analysis.py`, `compare_with_cobaya.py`.

Acceptance: Eq. (17) and five entries of Table VI of [DESI2025DR2] within 0.1 in χ²; χ² of five likelihoods equal to Cobaya's.

## Phase 4: Spin and size of galaxies (done)

Written: `galaxies/angular_momentum.py`, `galaxies/halo.py`, `galaxies/halo_finder.py`, `cosmology/power_spectrum.py`, `cosmology/random_field.py`, `cosmology/particle_mesh.py`, `projects/galaxies/web_and_spin.py`, `projects/galaxies/halo_spin.py`.

Acceptance: the scale length of [MoMaoWhite1998] Eq. (12) and its fits (32) and (34); the median spin parameter of [Bullock2001], 0.0350 ± 0.0014 against 0.035 ± 0.005; the angles of [Porciani2002] Fig. 9 within 2.5° for σ₈ = 0.60. The scatter of the spin parameter and the growth of the angular momentum did not agree; phase 11 has the reasons.

## Phase 5: Growth of structure and the full spectra (done)

Written: `cosmology/history.py` (growth for any expansion history), `noether_dark_energy.symmetric_growth` (closed form of [Demianski2004]), `growth_likelihood.py`, `cmb_likelihood.py`, `archives/growth_data.py`, `archives/planck_lite.py`, `scalar_field.thawing_history`, `projects/dark_energy/spectra_analysis.py`.

Acceptance: the four reference values of the compressed Planck likelihood; the parameters of [Planck2020] Table 2 within 0.2σ; σ₈ from growth measurements alone, 0.85 (+0.08, −0.06) where [Alam2021] has 0.836 (+0.053, −0.062) with priors that are not used here.

## Phase 6: Topology of the observed galaxies

Betti numbers, wrapping rank and Minkowski functionals of a galaxy survey, with its mask, selection function and redshift distortions, against mock catalogues of the same volume. First a survey of the literature on giant cycles as a statistic of the galaxy distribution.

Acceptance: a published genus or Betti curve of the same survey.

## Phase 7: Hidden symmetries (done)

Written: `core/taylor.py`, `relativity/killing.py`, `relativity/killing_yano.py`, `mechanics/hidden_symmetry.py`, `mechanics/axisymmetric.py`, `galaxies/potentials.py`, `relativity/kerr_alternatives.py`, `projects/galaxies/third_integral.py`, `projects/black_holes/carter_constant_survey.py`. The exact derivatives also serve `relativity/curvature.py` (`method="taylor"`); curvature and geodesics now work in any dimension.

Acceptance: Table 1 of [Houri2017] and Table 1 of [KruglikovSteneker2022]; the tensors of rank three and four of [Gibbons2011]; the seven integrable systems of [Conte2005]; the integrals of [Cariglia2014] and [Markakis2014]; Tables 1 to 3 of [HouriYasui2015] with one number corrected. Higher degrees and light: phase 8.

## Phase 8: Proofs in exact arithmetic (done)

Written: `core/finite_field.py`, `relativity/killing_exact.py`, `relativity/prolate_metrics.py`, `mechanics/integrability.py`, `projects/hidden_symmetry/proofs.py`.

Acceptance: the ranks printed order by order in [KruglikovMatveev2012] for degree 6; the theorems of [Vollmer2016] up to degree 11, 7 and 4; the seven integrable systems of [Conte2005], each with one integral of the published degree; the quantity that only light conserves around an accelerating black hole, [KubiznakKrtous2007]. Open: a second program for the same bounds. Until then the search in floating point (up to degree 7 or 8) and the published degrees are the only independent checks.

## Phase 9: Forms, charges, waves and integrators (done)

Written: `geometry/forms.py`, `geometry/cartan.py`, `relativity/charges.py`, `topology/berry.py`, `waves/shallow_water.py`, `waves/stellar.py`, `mechanics/variational.py`, `black_holes/thermodynamic_topology.py`.

Acceptance: M − Q²/r inside a sphere around a charged black hole and the mass and spin of Kerr's on any surface; the Euler numbers of four closed spaces and of a black hole in imaginary time ([GibbonsKallosh1995]); the Chern numbers of a lattice in a magnetic field ([OsadchyAvron2001]) and of shallow water ([Delplace2017]); one mode of a polytrope that crosses the gap ([Leclerc2022]); the classes of black holes in [WeiLiuMann2022] and [Wu2023]. Open: magnetic fields and rotation in stars; a comparison of the frequencies with observed ones.

## Phase 10: Persistence in all dimensions (done)

Written: `topology/persistence.py`, `topology.cubical.component_lengths`.

Acceptance: agreement with GUDHI for 180 random fields in two and three dimensions, both ways to connect cells, with and without periodic borders; the density of critical points of a Gaussian field, [GayPichonPogosyan2012]. Open: fields above 256³ cells need a compiled program.

## Phase 11: Why comparisons did not agree (done)

Written: `projects/galaxies/percolation.py`, `projects/galaxies/spin_comparison.py` with a second N-body code in `projects/galaxies/tree_code/`, `projects/dark_energy/posterior.py`, `galaxies/spherical_halo.py`, `statistics/scatter.py`, the mass function and the size correction of [Warren2006] in `galaxies/halo_finder.py`.

Acceptance: every disagreement of phases 2 to 4 has a cause that was changed alone and removes it, or is written down as not decided. Not decided: how the tide was averaged in [Porciani2002]; whether the 11 to 15 % more large haloes in three small boxes are chance.

## Phase 12: Claims and evidence (done, grows with the library)

Written: `claims/`, `tests/claims/`, `theories/`, `.github/workflows/claims.yml`.

Acceptance: `ykn test tests/claims` shows every claim, `ykn check` passes, every claim has one test. Rule for new functions of this plan: a published number to compare with goes into a claim before the function is used in a project.
