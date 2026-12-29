# The Hubble constant in universes without formulas

The distance ladder says 73, the microwave background says 67. If both are right, an assumption between them is wrong. Which one? Usually candidates are tried one model at a time. Here each assumption is replaced by the weakest one of its kind, *a class of functions*, and the question is what the ladder costs in the best universe of the class.

![Tension with the distance ladder for early and late universes, and the sound horizon measured without the microwave background](../../figures/hubble_constant.png)

## What was found

1. **No dark energy lowers the price.** With the standard early universe the ladder costs 5.1 to 5.7 standard deviations, whatever the late expansion did. A scalar field (−1 ≤ w ≤ 1) makes it worse. For w ≥ −1 this is proved for every expansion history and all densities, with the compressed microwave background: at least 5.95.
2. **The ladder measures the sound horizon, not a late history.** Supernovae with known luminosity and acoustic oscillations at the same redshift give the length of the ruler: 135 to 137 Mpc in all four late universes, where Planck and the standard early universe say 147.1 ± 0.3.
3. **No primordial spectrum helps**: 4.9 to 5.6 for any positive function.
4. **An earlier recombination alone is not enough**: 3.7 with a cosmological constant, 4.1 with w₀ + wₐ z/(1 + z).
5. **For Planck the two together are enough**: an earlier recombination *and* a late expansion without a formula. The price falls to 0.7 for −1 ≤ w ≤ 1 and to 1.5 for −3 < w < 1. In the first case the last scattering is at z = 1181 and the ruler 136.4 Mpc long. The dark energy was denser in the past, 1.3 times at z = 1 and 2.2 times at z = 2.3; it stands in for matter that the peaks do not allow. It need not cross w = −1. That one needs both was argued before ([Poulin2024]).
6. **The telescopes on the ground speak against it.** This universe was fitted without ACT DR6 and SPT-3G D1. In their spectra it is worse than the standard one by 76 in χ², with only calibrations adjusted. If everything is fitted together, the price of the ladder rises to 3.2 and 3.4 standard deviations in the two late classes. With a cosmological constant it is 3.5.
7. **The ladder itself** does not need the straight period-luminosity relation of the Cepheids. For any decreasing relation H₀ = 72.4 ± 1.1 in place of 73.0 ± 1.0, and the tension with Planck in ΛCDM falls from 5.1 to 4.3 ([Hogas2025] found this first, with a broken line).

![Left: the ionization history of the universe that reconciles Planck with the ladder. Right: measurements of ACT and SPT-3G and the same universe, as differences from the standard one](../../figures/changed_recombination.png)

*Left: the ionization history and the dark energy of point 5. Right: bands of 100 multipoles of ACT and SPT-3G together (points) and the universe of point 5 (blue), as differences from the best standard universe in units of the error.*

## The table

Rise of χ² when the ladder is added; in brackets its square root, the tension in standard deviations, because the ladder adds one measured number. Without the ladder the supernovae are the same, but all Cepheid distances may be wrong by one common factor.

<!-- table from tables.py -->
| early universe | ΛCDM | w₀ + wₐ z/(1 + z) | every −1 ≤ w ≤ 1 | every −3 < w < 1 |
|---|---|---|---|---|
| *Planck 2018* | | | | |
| standard | 26.2 (5.1) | 27.7 (5.3) | 32.8 (5.7) | 26.7 (5.2) |
| any positive primordial spectrum | 23.9 (4.9) | 27.0 (5.2) | 30.8 (5.6) | 26.4 (5.1) |
| any monotone ionization history | 14.0 (3.7) | 16.8 (4.1) | 0.4 (0.7) | 2.3 (1.5) |
| *Planck 2018, ACT DR6 and SPT-3G D1* | | | | |
| standard | 28.3 (5.3) | — | 34.2 (5.8) | 26.6 (5.2) |
| any monotone ionization history | 12.4 (3.5) | — | 10.6 (3.2) | 11.5 (3.4) |
<!-- end of the table -->

Data: DESI DR2, Pantheon+ (1580 supernovae above z = 0.01 and the 77 in galaxies with Cepheid distances), and the microwave background: either the 613 bandpowers of Planck 2018 above ℓ = 30, or Planck up to ℓ = 1000 (TT) and 600 (TE, EE) with ACT DR6 and SPT-3G D1 up to ℓ = 3000, 516 bandpowers. The strength of the lensing is free in all fits.

A free ionization history has eleven numbers, and directions that no datum sees are held by a weak limit of 50 % on each step. It adds up to 2.8 to χ². For Planck alone with a late universe without a formula it makes up almost all of the small price that is left; elsewhere it changes the price by 0.3 at most.

## The pieces

| Script | Question | Time |
|---|---|---|
| `ladder.py` | What does the ladder say, which anchor carries it, and does it need the straight line of the Cepheids? | seconds |
| `horizon.py` | How long is the sound horizon if only the late universe is asked? | 3 minutes |
| `certificate.py` | A proof that no dark energy with w ≥ −1 lowers the price | seconds; the check needs [uncertis](https://github.com/ayberkdt/uncertis) |
| `joint.py` | The table | about eight hours on two processors; continues where it stopped |
| `where_to_look.py` | What do ACT and SPT-3G say about the universes that were fitted to Planck, and what will a better survey say? | 3 minutes |
| `figures.py`, `tables.py` | The figures; the table above and the numbers of the paper | seconds |

`late.py` and `early.py` hold the two halves of the universe. The library does the work: `kozmos.cmb` (spectra for any ionization history and any primordial spectrum), `kozmos.limits` (the best of all expansion histories, with a proof), `kozmos.cosmology.distance_ladder`.

```python
from late import LateUniverse

late = LateUniverse("every -3 < w < 1", calibrated=True)
late([9.5376, 0.1424, 147.1])  # smallest chi-square of all histories for this distance to last scattering [ln Mpc],
late([9.4738, 0.1618, 138.0])  # matter density and sound horizon [Mpc]
```

## How it was checked

* The ladder: 73.04 ± 1.01, the luminosity of the supernovae, the distance of each anchor from the other two and the limit at five standard deviations agree with [Riess2022] (page 36, figures 15 and 19).
* The spectra: against CAMB in `tests/oracle/test_cmb_oracle.py`, for the standard universe, an exotic one, and universes whose recombination was moved to z = 1069 and 1125 (by hand also 1173): within 0.25 % everywhere.
* The new spectra: the χ² of the test spectra that are published with ACT DR6 and SPT-3G D1 is reproduced to ten digits. The standard model fitted to Planck, ACT and SPT-3G gives H₀ = 67.18 ± 0.46 (`examples/three_telescopes.py`); published is 67.19 ± 0.38 with maps of the lensing.
* The late universe: against least-squares fits for the models with a formula, against the compressed microwave background in `tests/unit/test_early_numbers.py`, and by the lower bounds.
* The joint fits: a first version of the program with another treatment of the late universe gave the same χ² within 0.07 for the standard early universe. The derivatives come from coarser spectra (0.5 % accuracy); the reported χ² is always that of the full calculation.
* Fits with a free ionization history and the ladder were started from two points, and the better one counts. The fit without the ladder was then repeated from the solution with it, because a good universe that was missed there would make the price too low.

## What can go wrong

* **A kind of early universe is missing.** More energy before recombination (early dark energy, dark radiation) is in none of the classes. [KnoxMillea2020] call a faster expansion just before recombination the least unlikely way out, and nothing here speaks against it.
* **Most minima are not proved.** The joint fits are local searches. A better universe may have been missed, which would lower a number of the table. Only the bounds for w ≥ −1 are certain.
* **"Any function" means any function on a grid**: eleven redshifts for the ionization, 102 wavenumbers for the spectrum.
* **The widest late class is very wide.** Its best histories jump between w = −3 and 1 to follow the scatter of the data. That does not matter for a lower limit of the price, but it is no proposal for a dark energy.
* **One luminosity** for supernovae with and without Cepheids, and no light lost on the way, are assumed throughout.
* **Not used**: the abundance of the light elements, which gives a baryon density of 0.02218 ± 0.00055 ([Schoneberg2024]) where the universe of point 5 has 0.0243; the reconstructed lensing; multipoles below 30.
* The square root of a difference in χ² is a tension in standard deviations for a linear model with Gaussian errors. With bounds on the parameters it is an approximation, and nobody has simulated it here.

The same as a short paper: [papers/hubble_constant](../../papers/hubble_constant/README.md). Earlier work and what may be new: [literature](../../plan/active/without-formulas/LITERATURE_AND_NOVELTY.md).
