# Is it right?

Three questions, in the order in which they are asked here:

1. Do the predictions of the library agree with what was measured?
2. Do the numerical solutions approach the exact ones as fast as the methods promise?
3. Would a mistake be noticed? The tests themselves are put to the test: with errors planted by lot, with other units, with careless callers, and with a search for comparisons that can never fail.

Every table on this page is written by `report.py` from the records in `results/`, and `tests/test_verification.py` fails if the two differ. Rows that disagree stay in the tables. The words are used as in the [verification standard](../plan/active/expansion/verification/VERIFICATION_STANDARD.md) of the plan: only the first question is about nature, and agreement with another program is not an answer to it.

```
python verification/measurements.py     # two minutes; needs the data that the projects download into data/raw
python verification/convergence.py      # eight minutes
python verification/reach.py            # twenty minutes: which test runs which function, and with which numbers
python verification/planted.py --lot 2 --each 1    # an hour and a half on two processors
python verification/planted.py --lot 3 --each 1 --sample 450    # half an hour; and once more with --again for the slow tests
python verification/units.py            # one minute
python verification/careless.py         # ten minutes
python verification/report.py           # writes the tables below
python verification/figures.py
```

`planted.py`, `units.py` and `careless.py` need Linux or macOS; the tables and their test do not.

## What was measured

![Sixteen predictions and measurements](../figures/agreement.png)

None of these measurements entered the calculation of its row. The errors of both sides count: that of the measurement, and those of the measured quantities from which the prediction is computed.

<!-- begin predictions -->
| Quantity | measured | predicted | unit | deviation / σ | measured by |
| --- | ---: | ---: | --- | ---: | --- |
| Mercury: advance of the perihelion beyond the pull of the planets | 42.9812 ± 0.0050 | 42.98 | ″ per century | −0.1 | [Will2014] |
| Gravity Probe B: drift of a gyroscope in orbit around the Earth | −6602 ± 18 | −6603.88 ± 0.12 | mas/yr | −0.1 | [Everitt2011] |
| Pulsar J1738+0333 and a white dwarf: change of the orbital period | −25.9 ± 3.2 | −27.5 +1.2 −1.4 | 10⁻¹⁵ | −0.5 | [Freire2012] |
| Pulsar J0348+0432 and a white dwarf: change of the orbital period | −0.273 ± 0.045 | −0.2591 ± 0.0057 | 10⁻¹² | +0.3 | [Antoniadis2013] |
| Two white dwarfs, J0651+2844: change of the orbital period | −9.8 ± 2.8 | −8.2 ± 1.2 | 10⁻¹² | +0.5 | [Hermes2012] |
| Star S2 around the black hole of the Milky Way: advance per orbit | 13.2 ± 2.3 | 12.156 ± 0.038 | arcmin | −0.5 | [GRAVITY2020] |
| Ring around the black hole of the Milky Way: diameter | 51.8 ± 2.3 | 53.27 ± 0.16 | µas | +0.6 | [EHT2022] |
| Ring in the galaxy M87: diameter | 42.0 ± 3.0 | 37.9 +7.0 −4.0 | µas | −0.5 | [EHT2019] |
| Age of the universe, from the oldest star clusters | 13.50 ± 0.28 | 13.802 ± 0.021 | Gyr | +1.1 | [Valcin2021] |
| Helium made in the first minutes, from the gas of small galaxies | 0.2449 ± 0.0040 | 0.24706 ± 0.00012 | of the mass | +0.5 | [Fields2020] |
| Deuterium made in the first minutes, from clouds in front of quasars | 2.527 ± 0.030 | 2.448 ± 0.046 | 10⁻⁵ of H | −1.4 | [Cooke2018] |
| Lithium made in the first minutes, from old stars | 1.60 ± 0.30 | 5.520 ± 0.077 | 10⁻¹⁰ of H | **+12.7** | [Fields2020] |
| Hubble constant, from Cepheids and supernovae | 73.0 ± 1.0 | 67.36 ± 0.54 | km/s/Mpc | **−5.0** | [Riess2022] |
| Supernovae of heavy stars in the universe today | 9.1 +1.6 −1.3 | 10.96 | 10⁻⁵ /Mpc³/yr | +1.2 | [Frohmaier2021] |
| Mass of all stars of the Milky Way | 5.43 ± 0.57 | 4.0 +1.7 −1.3 | 10¹⁰ M⊙ | −0.8 | [McMillan2017] |
| Milky Way: speed of a circular orbit at the Sun | 229.0 ± 8.0 | 223.988 ± 0.064 | km/s | −0.6 | [Eilers2019] |
<!-- end predictions -->

Two rows disagree, and neither is news. The lithium of old stars is a third of what the first minutes should have made; whether the stars have burnt the rest is open. The Hubble constant is the subject of [projects/hubble_constant](../projects/hubble_constant/README.md). The other rows scatter about zero a little less than their errors allow, which is what cautious errors look like. For three rows the agreement says less than it seems: the source for the star S2 measures the ratio to the theory, the rings around the black holes are somewhat larger than the shadows that are computed here, and the source for the supernova rate gives no error of the star formation behind it.

The same universe, that of Planck, against whole data sets, with nothing adjusted but what the data leave open:

<!-- begin data sets -->
| Data | χ² | degrees of freedom | probability | source | what is left free |
| --- | ---: | ---: | ---: | --- | --- |
| Acoustic oscillations in the distribution of galaxies, DESI DR2 | 14.3 | 12 | 0.28 | [DESI2025DR2] | the length of the sound horizon is left free |
| The same with the sound horizon of this universe | 29.9 | 13 | 0.0049 | [DESI2025DR2] | the errors of the universe of Planck are not counted; with them the source finds 2.3 standard deviations |
| Brightness of supernovae, Pantheon+ | 1403.7 | 1589 | 0.9997 | [Brout2022] | the luminosity is left free |
| Brightness of supernovae, Union3 | 26.4 | 21 | 0.19 | [Rubin2023] | the luminosity is left free |
| Brightness of supernovae, Union3.1 | 23.8 | 21 | 0.31 | [Hoyt2026] | the luminosity is left free |
| Brightness of supernovae, DES, five years | 1645.1 | 1828 | 0.9991 | [DES2024SN5YR] | the luminosity is left free |
| Brightness of supernovae, DES, Dovekie calibration | 1632.4 | 1819 | 0.9993 | [Popovic2025] | the luminosity is left free |
| Speed at which structure grows, SDSS | 6.6 | 6 | 0.36 | [Alam2021] |  |
| Matter seen by its gravity in front of the microwave background, ACT | 14.2 | 10 | 0.17 | [Qu2024] |  |
| Microwave background, Planck | 583.7 | 612 | 0.79 | [PrinceDunkley2019] | the calibration of the maps is left free |
| Microwave background, ACT | 118.2 | 106 | 0.20 | [Louis2025] | the calibration of the maps is left free |
| Microwave background, SPT-3G | 135.5 | 154 | 0.86 | [Camphuis2025] | the calibration of the maps is left free |
<!-- end data sets -->

A probability close to one means that the scatter of the data is smaller than their covariance matrix says. That is so for the three large samples of supernovae, whatever the model.

And published analyses, repeated with the same data. This says nothing about nature; it says that reading, errors and fitting are those of the authors.

<!-- begin repeated -->
| Analysis | printed | found here | source |
| --- | ---: | ---: | --- |
| Hubble constant from the distance ladder [km/s/Mpc] | 73.04 ± 1.01 | 73.04 ± 1.01 | [Riess2022] |
| Matter density from acoustic oscillations | 0.2975 ± 0.0086 | 0.2975 ± 0.0086 | [DESI2025DR2] |
| Sound horizon times h [Mpc], same fit | 101.54 ± 0.73 | 101.54 | [DESI2025DR2] |
| Matter density from supernovae, Pantheon+ | 0.334 ± 0.018 | 0.332 ± 0.018 | [Brout2022] |
| Matter density from supernovae, DES, Dovekie calibration | 0.330 ± 0.015 | 0.330 ± 0.015 | [Popovic2025] |
<!-- end repeated -->

## How fast the errors fall

![Errors of sixteen solvers](../figures/convergence.png)

<!-- begin convergence -->
| Solver | compared with | promised | observed | smallest error |
| --- | --- | --- | ---: | ---: |
| leapfrog, kick first | Kepler's equation | order 2 | 2.00 | 3e-04 |
| leapfrog, drift first | Kepler's equation | order 2 | 2.00 | 2e-04 |
| Forest and Ruth | Kepler's equation | order 4 | 4.00 | 3e-08 |
| variational, one stage | Kepler's equation | order 2 | 2.00 | 8e-03 |
| variational, two stages | Kepler's equation | order 4 | 4.00 | 3e-07 |
| variational, three stages | Kepler's equation | order 6 | 6.00 | 7e-10 |
| geodesic around a black hole | integral over the orbit | error follows the tolerance | 1.17 | 2e-10 |
| gravity on a mesh | displacement in one dimension | order 2 | 1.99 | 3e-03 |
| growth of structure | hypergeometric function | error follows the tolerance | 0.88 | 5e-10 |
| perturbations of the early universe | tolerance 1e-8 | error follows the tolerance | 0.89 | 5e-05 |
| spectrum of the microwave background | accuracy 4 | order 2 | 3.55 | 5e-05 |
| lensing of the spectra | 4000 nodes | exponential | 0.0056 digits per node | 2e-11 |
| recombination | tolerance 1e-11 | error follows the tolerance | 0.92 | 2e-08 |
| waves on the equator | Matsuno's cubic equation | order 2 | 2.00 | 2e-03 |
| pulsations of a star | extrapolation | order 2 | 2.00 | 2e-06 |
| light of a star in a pixel | scipy.integrate.dblquad | exponential | 1.8 digits per node | 5e-11 |
<!-- end convergence -->

A solver that chooses its own steps is told a tolerance; its error should be proportional to it, a slope of one. The slope of the microwave background is steeper than promised because several resolutions are refined together.

## Would a mistake be noticed?

`planted.py` draws errors by lot, one or two for every function of the library: an operation exchanged, two terms in the wrong order, a sign or a term forgotten, a digit wrong, `sin` for `cos`, one variable for another, one entry of a table one per cent too large. Then the tests that run this function are repeated, the quick ones first, for 40 seconds. Nobody chooses the errors, and nobody knows them while the tests are written. After each lot, tests were written for what had been missed, so only a lot that is drawn later says how good the tests are. For the third one, a sample of 450 errors, the slow tests were run too.

![Share of the planted errors that were found](../figures/planted_errors.png)

*Lot 2, for each package of the library, with intervals of 95 %.*

<!-- begin planted -->
| Errors | found in the code | found in tables of numbers | change nothing |
| --- | --- | --- | ---: |
| lot 1, when it was drawn | 2159 of 2346, 92.0 % (90.9 to 93.1) | 19 of 28, 67.9 % (49.3 to 82.1) |  |
| lot 1, after tests had been written for what was missed | 2301 of 2346, 98.1 % (97.4 to 98.6) | 26 of 28, 92.9 % (77.3 to 98.0) | 125 |
| **lot 2, drawn afterwards** | 1137 of 1196, 95.1 % (93.7 to 96.2) | 121 of 153, 79.1 % (72.0 to 84.8) | 110 |
| **lot 3, a sample, drawn after more tests had been written** | 356 of 368, 96.7 % (94.4 to 98.1) | 42 of 44, 95.5 % (84.9 to 98.7) | 38 |

| Kind of error, lot 2 | found |
| --- | --- |
| a comparison turned round | 125 of 127, 98.4 % (94.4 to 99.6) |
| a term forgotten | 189 of 200, 94.5 % (90.4 to 96.9) |
| a wrong function, `sin` for `cos` | 96 of 105, 91.4 % (84.5 to 95.4) |
| one variable for another | 154 of 160, 96.2 % (92.1 to 98.3) |
| a digit wrong | 194 of 211, 91.9 % (87.5 to 94.9) |
| `+` for `−`, `*` for `/` | 183 of 193, 94.8 % (90.7 to 97.2) |
| the order of a difference or a quotient | 133 of 135, 98.5 % (94.8 to 99.6) |
| a sign lost | 63 of 65, 96.9 % (89.5 to 99.2) |
<!-- end planted -->

Behind a share is Wilson's interval of 95 %. An error that changes nothing, such as another first guess of an iteration, cannot be found; those that were read and judged to be of this kind are listed with the reason in [no_difference.json](no_difference.json) and count neither way. What a lot did not find is named in its record, for the last one in [results/planted_3.json](results/planted_3.json); most of that has a test now, and no later lot has measured those.

**Other units.** Laws of nature do not know the metre. `units.py` repeats the calls of the tests with lengths, times, masses and temperatures in other units and looks at the powers with which the results change. A wrong power is a wrong formula or a wrong name.

<!-- begin units -->
| Outcome | functions |
| --- | ---: |
| the result changes as its unit says | 189 |
| it changes as the documentation says, the name carries no unit | 17 |
| it does not scale, for a known reason (`units_expected.json`) | 15 |
| only numbers without a unit go in and come out | 257 |
| not examined: takes files, functions or objects | 98 |
<!-- end units -->

**Careless callers.** The same calls once more, with integers for floating-point numbers, with lists, with arrays that are not contiguous or must not be written to, element by element, and with one number missing. The result must not change, and a missing number must be refused or stay missing. The exceptions and their reasons are in [careless_expected.json](careless_expected.json); most of them count a missing value as "no value", as documented.

<!-- begin careless -->
| What the caller does (557 functions) | exceptions |
| --- | ---: |
| repeated | 9 |
| untouched | 0 |
| integers | 0 |
| lists | 5 |
| strided | 1 |
| read-only | 0 |
| one by one | 2 |
| missing | 38 |
<!-- end careless -->

**Comparisons that cannot fail.** `pytest.approx(x, rel=1e-4)` also allows an absolute difference of 10⁻¹², which nobody writes and few know. For the density of a halo, 10⁻²⁴ kg/m³, such a test passes whatever the function returns. The first search found 36 of these places. A second one, after hundreds of tests had been written for this page, found 72 more: knowing about the trap does not help. Five of all of them were always true. They have an explicit `abs=0` now, and all still pass: the tests had been blind, the functions right. Since then [tests/conftest.py](../tests/conftest.py) refuses a comparison in which the tolerance that nobody wrote decides.

**A whole analysis.** A mistake can also hide between parts that are right. The longest analysis in this repository, the [price of the distance ladder](../projects/hubble_constant/README.md), was therefore run on made-up measurements from three known universes. Where the truth belongs to the class that is fitted, χ² returns to 0.01 or less, for a free ionization history with its weak limits to 0.5, and the Hubble constant comes back within 0.1. With twice the accuracy of the spectra the χ² of the real fits changes by 0.19 at most. And a second search, with linear predictions for 2193 masses and angles of an early field, ends at the same field as the full fits.

## What this has found

The checks were made for the library, not for this page, and they paid for themselves:

- **Functions with one maximum.** `strict_range` and `smallest_chi_square` offer the class of all functions that rise to one maximum and fall after it. The class was too small: it demanded that the maximum be at least as high as its two neighbours together. The series 1, 2, 4, 5, 3, 2, 1 has one maximum and got a χ² of 1.33 where it should have fitted itself. A planted error in the choice of the best maximum had not been noticed; the test that was to notice it compared with a second method, and the two disagreed before any error was planted. The [limits for the star formation history](../projects/star_formation_history/README.md) were computed again. The measurements there average over wide ranges of redshift, so the integrals change by 0.2 % at most and no number in the text does; but the highest rate that is possible at redshift 1.8 and 1.9 had been too low by 29 and 15 %.
- **Dark energy that appears suddenly.** The microwave background solver accepts any density of the dark energy that is not negative. For one that vanishes before a certain redshift it returned potentials of 10⁴ in place of 0.4, without a word. The derivative of ln X does not exist where X is zero; that of X does. The integration now also stops where the expansion changes its pace. The growth of the matter then agrees with its own differential equation within 0.02 %, however sudden the change.
- A scalar field whose density jumps between two points of the grid is impossible, and is refused now. The test of its equation of state had looked at the points only.
- `variational_path` could not start from rest. The accuracy was measured in units of the momentum, which is zero for a body that is released, so the most ordinary beginning of a motion ended in an error message. An error planted next to that line had not been noticed, and reading why led to it.
- `find_zeros` gave the index 1 to a double zero that Newton's method had met a little beside its place. The sum over all zeros did not match the boundary, and the function said so; now it uses that to find the right index.
- `with_units` read Ω_m as metres and refused correct quantities; five names are now known to be pure numbers.
- The second derivative of the potential of an early scalar field was taken over a fixed distance, too long for potentials that change quickly.
- `find_shift` counted votes from the opposite end of the search window.
- The mass of a halo close to its centre was off by 1.6 · 10⁻⁹ where a series takes over.
- A day of the month with a fraction, 30.5, lost its hours without a word; it is refused now.
- One missing pixel made a detection with smoothing blind for all of its neighbours, and `combine` counted missing pixels as exposures.
- Several functions answered a missing number with an ordinary one, or never returned.
- In the exact search for conserved quantities of light, two signs could have been wrong without a test failing. They were right, but a wrong one would have made the bounds too small, and so a proof of absence false. Now flat space in oblique coordinates tests them.

## What it does not say

- The errors are planted in the code, not in the choice of the formula. A wrong equation, copied faithfully from its source, is found only by the comparison with nature or with another program (`tests/oracle`).
- One or two errors per function estimate a share for the library and for a package, not for a function.
- For the first two lots only 40 seconds of tests were spent on each error. The slow tests would have found a few more; `--again` runs them.
- Downloads, pictures and the tests that need the network are left out.
- The deviations in the first table are not independent of each other: several rows use the same universe, and two rings the same formula.
