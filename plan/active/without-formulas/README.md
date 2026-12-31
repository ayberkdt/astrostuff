# The universe without formulas

Register id: `PLAN-WITHOUT-FORMULAS`. Tracker: [ROADMAP.md](ROADMAP.md). Code: `kozmos.cmb`, `kozmos.nucleosynthesis`, `kozmos.inversion`, `kozmos.cosmology.distance_ladder`, `kozmos.star_formation.cosmic_history`, `kozmos.galaxies.abundance`. Projects: `hubble_constant`, `star_formation_history`. Text: `papers/hubble_constant`.

## The question

[Cosmic limits](../cosmic-limits/README.md) asked what measured distances say about dark energy if w(z) has no form. The same question stands behind most of observational cosmology: a function is seen through blurred and incomplete numbers, and a formula with a few parameters fills the gaps. How much of the answer is the formula? Here it is asked for the primordial spectrum, the ionization history, the potential of a scalar field before recombination, the late expansion, the relation of the Cepheids and the history of star formation.

## What was needed

| Block | Why it did not exist | How it was checked |
|---|---|---|
| `kozmos.cmb` | A given function for the free electrons or the primordial spectrum has to reach the spectra of the microwave background, thousands of times | CAMB within 0.2 %, also after a much earlier or later recombination; table 2 of [Planck2020]; 14 peaks and troughs of [PlanckLegacy2020] |
| `kozmos.cmb.with_scalar_field` | A field in a potential that is any function, from the first seconds on, also one that swings | CAMB, which solves for the same field with other equations, within 0.2 %; a fluid with the same history; energy conservation |
| `kozmos.nucleosynthesis` | The first minutes say how many baryons there are; an expansion rate of any shape has to fit in | The published values of PRIMAT within 0.1 % for helium and deuterium, its tables over a range of densities |
| `kozmos.cosmology.nonlinear_power`, the lensing map of ACT DR6 | How strongly the light is bent was measured directly, on scales where structure is no longer linear | CAMB with the same formula; the published amplitude of the map |
| `kozmos.inversion` | The largest and the smallest value of a property over all positive, monotone or single-peaked functions, with a proof | Bounds reached from both sides within 1e-10; coverage in 20 000 simulated data sets |
| `kozmos.archives.ground_cmb` and window functions in `kozmos.cosmology.cmb_likelihood` | ACT DR6 and SPT-3G D1, which see finer detail than Planck | The χ² of the test spectra that are published with both, to ten digits |
| `kozmos.cosmology.distance_ladder` | The ladder as one set of equations, so that a link can be replaced | 73.04 ± 1.01 and four more numbers of [Riess2022] |
| `kozmos.limits` (extended) | Calibrated supernovae; an early universe given by its sound horizon, matter density and distance | Against fits with a formula, and by lower bounds |
| `kozmos.star_formation.cosmic_history`, `kozmos.galaxies.abundance` | From a history of star formation to stars, neutrinos and ionized gas; from a power spectrum to haloes and galaxies | Statements of [MadauDickinson2014]; exact sums over all masses |

## Findings

**W1. No dark energy and no primordial spectrum removes the disagreement between the ladder and the microwave background.** For four kinds of late universe the price of the ladder is 5.1 to 5.7 standard deviations with the standard early universe and 4.9 to 5.6 with any positive primordial spectrum. *Status:* convex minima for the late part, a local search for the rest; for w ≥ −1 a proved lower bound of 5.95 with the compressed microwave background. *New?* The conclusion is known for families of models; the classes and the proof are new as far as the search went.

**W2. An earlier recombination and a late expansion without a formula remove the disagreement together, but only for Planck and only on paper.** Any monotone ionization history lowers the price to 3.7 with a cosmological constant and 4.1 with w₀ and wₐ. Together with any late history with −1 ≤ w ≤ 1 it falls to 0.7, with −3 < w < 1 to 1.5, for a last scattering near z = 1181. Three measurements that were not used for the first of these universes speak against it. It holds 32 % dark energy at z = 3.9, beyond all measured distances, and its lenses are too weak by a factor of 1.32; with lenses made by the history the price is 2.5 and 2.6. Its baryon density leaves too little deuterium by 7 standard deviations; with deuterium in the fit the price is 3.3 and 3.4. The spectra of ACT and SPT-3G are worse by 76 in chi-square; with them the price is 3.2 and 3.4. *Status:* local searches from two starting points; the best universes were computed again with their real late history. *Weak point:* a better universe may have been missed; the price would then be lower. *New?* The need for both changes is known ([Poulin2024]); the three tests were not found.

**W7. With every measurement at once, a scalar field before recombination is the cheapest way out.** Three telescopes, the map of the lenses, deuterium, oscillations and supernovae, with lenses made by the history: 5.1 to 6.0 standard deviations for the standard early universe, 3.3 to 3.8 for any ionization history, and with a cosmological constant at late times 2.2 for an axion-like field, 2.0 for a field in any potential that falls to a minimum, 3.3 for a field that never turns round. With the other late universes the axion-like field leaves 2.6 to 2.9. *Status:* local searches from two to five starting points; the axion-like universes were computed again with CAMB, chi-square within 0.6. *Weak point:* the data ask for the field only weakly without the ladder: 7.9 in chi-square for three numbers. *New?* Early dark energy and its success are known ([Poulin2019], [Smith2020], [Khalife2025]); a potential without a formula and the comparison with the other ways out on one scale were not found.

**W8. Neither a wrong ladder alone nor an early field alone looks like the data, and neither is excluded.** The same programs were run on made-up measurements from three known universes. They find what was put in: chi-square returns to 0.01 or less, for a free ionization history to 0.5, where the weak limits charge 1.4 for the truth itself. If only the Cepheids were wrong, an axion-like field would pay 14.8 for the ladder and gain nothing without it; if the field had been there, the standard universe would pay 17 and the field would gain 19 without any ladder. The data say 5.0, 33 and 7.9. With noise, "only the ladder" is 2.0 and "only the field" 2.2 standard deviations away from the best universe with both; for a changed recombination the same numbers are 2.7 and 3.3. *Status:* full fits without noise; 20 000 noisy sets for each world with predictions that are linear in the parameters, for the field in its share of the energy. *Weak point:* each probability belongs to one truth and was computed after the data had been seen. *New?* Such tests are ordinary practice; this table was not found.

**W3. The late universe measures the sound horizon.** 135 to 137 ± 2 Mpc for four kinds of late universe, against 147.1 ± 0.3. *New?* Known with other data ([Bernal2016]).

**W4. The straight line of the Cepheids is worth half a unit.** Any decreasing period-luminosity relation gives 72.4 ± 1.1 in place of 73.0 ± 1.0. *New?* No: [Hogas2025].

**W5. The gap between stars formed and stars seen does not depend on the shape of the history.** If every star that was formed were seen, chi-square would be higher by at least 22.6, 9.7, 25.0 and 7.5 for four surveys. *Status:* proved for every non-negative function of redshift. *Weak point:* the published errors, which are larger than the scatter of the points and correlated in a way that is not published. *New?* A small step beyond [MadauDickinson2014].

**W6. The library agrees with the collaborations.** Hubble constants of 67.10 ± 0.62 from Planck (67.27 ± 0.60), 67.42 ± 0.51 from Planck and ACT (67.62 ± 0.50), 67.18 ± 0.46 from all three telescopes (67.19 ± 0.38 with maps of the lensing), 73.04 ± 1.01 from the ladder (73.04 ± 1.01).

## Documents

| Document | Content |
|---|---|
| [ROADMAP.md](ROADMAP.md) | Stages with their evidence, and what comes next |
| [LITERATURE_AND_NOVELTY.md](LITERATURE_AND_NOVELTY.md) | Earlier work, who was first, what may be new |
| [LIMITATIONS.md](LIMITATIONS.md) | What the results do not say, and what failed on the way |

Statements that can be checked by a program are in `claims/` (54 records in the whole repository, 14 of them from this plan), the way from the assumptions to the conclusions in `theories/hubble_constant.theory.toml`.
