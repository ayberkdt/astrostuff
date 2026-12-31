# Roadmap

A stage counts as done when the evidence named under "acceptance" exists, not when the code does. Overview: [README.md](README.md).

## Phase 1: The microwave background from first principles (done)

Written: `kozmos.cmb` (recombination, background, perturbations, line of sight, lensing).

Acceptance: spectra within 0.2 % of CAMB for multipoles from 30 to 2500, also for a dark energy that crosses w = −1 and for a recombination that is moved to redshifts between 1069 and 1125; five columns of table 2 of [Planck2020] within 0.4 of their errors; fourteen peaks and troughs of [PlanckLegacy2020] within 1.5 of their errors; the standard model fitted to the Planck data returns the published parameters within 0.3 of their errors.

## Phase 2: Inverse problems without smoothing (done)

Written: `kozmos.inversion`.

Acceptance: both ends of a range reached by a function of the class and proved by a combination of the data, with a gap of 1e-10; coverage of 95 % at the least favourable function in 20 000 simulated data sets; agreement with a general solver.

## Phase 3: The distance ladder as one system (done)

Written: `kozmos.cosmology.distance_ladder`, `kozmos.archives.sh0es`, calibrated supernovae and given early numbers in `kozmos.limits`.

Acceptance: 73.04 ± 1.01 and four further numbers of [Riess2022] from the published equations; synthetic ladders whose errors are right in 400 repetitions.

## Phase 4: The price of the ladder (done)

Written: `projects/hubble_constant`, `papers/hubble_constant`.

Acceptance: the table of early and late universes with stored parameters for every fit; lower bounds for w ≥ −1 proved by interval arithmetic with uncertis; ACT DR6 and SPT-3G D1 with the χ² of their published test spectra reproduced to ten digits, and with all three telescopes the published Hubble constant within a tenth of its error.

## Phase 5: Stars and haloes (done)

Written: `kozmos.star_formation.cosmic_history`, `kozmos.galaxies.abundance`, `projects/star_formation_history`.

Acceptance: four statements of the abstract of [MadauDickinson2014] from its fit; the mass in haloes adds up to all matter and their mean bias to one; the ratio of stars seen to stars formed for every history, proved with uncertis for functions of a continuous redshift.

## Phase 6: The third way out, and every measurement at once (done)

Written: `kozmos.nucleosynthesis`, `kozmos.cmb.with_scalar_field`, `kozmos.cosmology.nonlinear_power`, the lensing map of ACT DR6 in `kozmos.archives.ground_cmb` and `kozmos.cosmology.cmb_likelihood`; in `projects/hubble_constant` early scalar fields, deuterium, lenses that see the distances between the nodes of a history, `who_pays.py` and `check_camb.py`.

Acceptance: helium and deuterium within 0.1 % of [Pitrou2021]; spectra with an oscillating scalar field within 0.25 % of CAMB, which solves for the field itself; the nonlinear lensing within 0.7 % of CAMB up to multipole 2000; the amplitude of the lensing map within an eighth of its error of [Qu2024]; for the axion-like field the tension that [Khalife2025] find with nearly the same data, within 0.3 standard deviations; the table with every measurement at once.

## Phase 7: Is it right? (done)

Written: `verification/` (predictions against measurements, orders of convergence, planted errors, other units, careless callers, comparisons that cannot fail), `worlds.py` and `calibration.py` in `projects/hubble_constant`.

Acceptance: sixteen predictions next to measurements, with both errors, and no row left out; all sixteen solvers converge as promised; at least nine of ten planted errors noticed in a lot that was drawn after the tests were written, with Wilson's interval; the programs behind the table of the Hubble constant find the universe that was put into made-up data, with a chi-square below that of the truth plus 0.02; the chance of the gains and prices from 20 000 simulated data sets for the standard and for a free ionization history.

## Phase 8: Next

1. A certificate for the joint fits. The part of the primordial spectrum is convex; those of the ionization and of the scalar field are not.
2. Two changes at once before recombination, a scalar field and another ionization, and more relativistic particles. The price can only fall; the question is by how much more than the new numbers explain.
3. Simulated data with noise for an early scalar field. Its predictions are far from linear, so each set needs full fits, or an emulator.
4. The newer Planck maps, and the lensing of SPT-3G when its likelihood is repaired.
5. Star formation rates from the James Webb Space Telescope, and errors with their correlations from the authors of the surveys.
6. Curvature and gravitational waves in `kozmos.cmb`.
