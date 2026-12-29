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

## Phase 6: Next

1. The combination that Planck accepts, an earlier recombination with a dark energy that was denser in the past: add the light elements, the lensing maps of the three telescopes and the newer Planck maps, and ask again.
2. A class for the expansion before recombination: any positive extra energy with the pressure of a scalar field. The equations for its perturbations have to be tested against an independent code first.
3. A certificate for the joint fits. The part of the primordial spectrum is convex; that of the ionization is not.
4. Star formation rates from the James Webb Space Telescope, and errors with their correlations from the authors of the surveys.
5. Curvature and gravitational waves in `kozmos.cmb`.
