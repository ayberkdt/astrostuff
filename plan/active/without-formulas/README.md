# The universe without formulas

Register id: `PLAN-WITHOUT-FORMULAS`. Tracker: [ROADMAP.md](ROADMAP.md). Code: `kozmos.cmb`, `kozmos.inversion`, `kozmos.cosmology.distance_ladder`, `kozmos.star_formation.cosmic_history`, `kozmos.galaxies.abundance`. Projects: `hubble_constant`, `star_formation_history`. Text: `papers/hubble_constant`.

## The question

[Cosmic limits](../cosmic-limits/README.md) asked what measured distances say about dark energy if w(z) has no form. The same question stands behind most of observational cosmology: a function is seen through blurred and incomplete numbers, and a formula with a few parameters fills the gaps. How much of the answer is the formula? Here it is asked for the primordial spectrum, the ionization history, the late expansion, the relation of the Cepheids and the history of star formation.

## What was needed

| Block | Why it did not exist | How it was checked |
|---|---|---|
| `kozmos.cmb` | A given function for the free electrons or the primordial spectrum has to reach the spectra of the microwave background, thousands of times | CAMB within 0.2 %, also after a much earlier or later recombination; table 2 of [Planck2020]; 14 peaks and troughs of [PlanckLegacy2020] |
| `kozmos.inversion` | The largest and the smallest value of a property over all positive, monotone or single-peaked functions, with a proof | Bounds reached from both sides within 1e-10; coverage in 20 000 simulated data sets |
| `kozmos.cosmology.distance_ladder` | The ladder as one set of equations, so that a link can be replaced | 73.04 ± 1.01 and four more numbers of [Riess2022] |
| `kozmos.limits` (extended) | Calibrated supernovae; an early universe given by its sound horizon, matter density and distance | Against fits with a formula, and by lower bounds |
| `kozmos.star_formation.cosmic_history`, `kozmos.galaxies.abundance` | From a history of star formation to stars, neutrinos and ionized gas; from a power spectrum to haloes and galaxies | Statements of [MadauDickinson2014]; exact sums over all masses |

## Findings

@@FINDINGS@@

## Documents

| Document | Content |
|---|---|
| [ROADMAP.md](ROADMAP.md) | Stages with their evidence, and what comes next |
| [LITERATURE_AND_NOVELTY.md](LITERATURE_AND_NOVELTY.md) | Earlier work, who was first, what may be new |
| [LIMITATIONS.md](LIMITATIONS.md) | What the results do not say, and what failed on the way |

Statements that can be checked by a program are in `claims/` (46 records in the whole repository, 10 of them from this plan), the way from the assumptions to the conclusions in `theories/hubble_constant.theory.toml`.
