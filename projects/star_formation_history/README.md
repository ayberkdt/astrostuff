# The star formation history of the universe, without a fitting formula

The rate at which the universe turns gas into stars is usually given by a formula with four parameters
([MadauDickinson2014] Eq. 15). Everything that depends on the past is then computed from the formula: how many stars there
should be, how many neutrinos from old supernovae cross the Earth, how much light was there to ionize the gas between the
galaxies. This project asks the same questions without the formula. The history may be **any function that is not
negative**, or, as a stronger assumption, any function that rises to one maximum and falls after it.

![Rates and the gap between stars formed and stars seen](../../figures/star_formation_history.png)

*Left: the measured rates and the range of all histories with one maximum. Right: mass of the stars that surveys see,
divided by the mass that was formed according to the rates, for histories of any shape on 160 cells of redshift. Bars:
chi-square + 4.*

## Results

1. **The gap between stars formed and stars seen is not an artefact of the formula.** The review finds that the
   integrated formula predicts about 60 % more stars than many surveys see (page 52). With the infrared rates and any
   history that is not negative, the best ratio *seen / formed* is 0.61 for the surveys of Pérez-González, Ilbert and
   Muzzin. It lies below 0.77, 0.90 and 0.77 (chi-square + 4), and below 0.94 for the survey of Moustakas, which sees only
   the last five billion years. If all formed stars were seen, chi-square would be higher by at least 22.6, 9.7, 25.0 and
   7.5. These limits hold for every function, narrow bursts between the measurements included, and also if the rates have
   missed some stars. `certificate.py` proves them with interval arithmetic. The survey of Arnouts is compatible with 1.
   So either masses or rates carry a common error of about 40 %, or the surveys disagree with each other; the shape of the
   history is no way out.
   With the ultraviolet rates the picture is the same, but one combination (Moustakas) allows a ratio of 1 for a history
   with narrow bursts.
   *The weak point:* these are differences of chi-square, and they take the published errors at their word. A test that
   only asks whether chi-square is acceptable for all data together (95 %) does not exclude a ratio of 1, because the
   points scatter much less than their errors allow (point 4).
2. **Upper limits need an assumption about the shape.** Without one, any number of stars can hide in a redshift that no
   survey covers: a positive function has no upper limit. With one maximum, all rates together give 5.4 to 8.1 x 10^8 solar
   masses per Mpc^3 today (all properties at once, 95 %), and 6.3 to 7.2 for this property alone.
3. **Neutrinos from all supernovae.** With 5 x 10^52 erg for each kind of neutrino, a temperature of 6 MeV and stars of 8
   to 50 solar masses that explode, the flux above 17.3 MeV lies between 0.79 and 1.35 per cm^2 and second; for 4 MeV between
   0.26 and 0.52. The search in pure water at Super-Kamiokande reached 2.7 (90 %, abstract of [Abe2021]). The history of star
   formation is therefore known well enough for this purpose; the temperature is not.
4. **The scatter of the published points is far smaller than their errors**: chi-square is 0.4 for 18 ultraviolet and 3.1
   for 17 infrared points with one maximum. The errors contain what is common to all points of a survey, but the tables do not
   say how much, so the ranges above are on the safe side for scatter and say nothing about a common factor.

## Method

Every rate is a mean over a range of redshift, weighted with the comoving volume. The unknown function has 160 cells
between z = 0 and 20. For a linear property of the history, `kozmos.inversion.strict_range` returns the smallest and the
largest value among all functions of the class whose chi-square is below a bound. Each limit comes with a combination of
the data that proves it and a function that attains it. The idea is that of [Stark1990]; nothing in this project is a new
method. For the ratio *seen / formed* the rates and the masses are fitted together with one common factor between them.

The cells are a limitation: a burst that is shorter than a cell can do a little better, and the limits on 160 cells are
too narrow by 0.02 to 0.07. For the first result the argument was therefore repeated for functions of a continuous
redshift. One vector of numbers, one for each measurement, proves each limit, and the condition on it is checked on 70 000
pieces of the redshift axis with the interval arithmetic of [uncertis](https://github.com/ayberkdt/uncertis).

The errors, published in log10, are applied to the value of the formula and not to the measured value, so that low points
do not get smaller errors. With the larger or the smaller of the two published errors the first result of point 2 changes to
3.9 to 15.5 and 4.1 to 8.8 (ultraviolet alone, where the mean of the two gives 3.9 to 12.0).

## What was left out, and what can go wrong

* From each table one measurement was taken for each part of the sky and range of wavelength; `tables.py` names those that
  were left out. Counting two surveys of the same field twice would narrow every range without new information.
* The ranges in redshift of the galaxies that were selected by their colour (Bouwens) and of the masses of Arnouts are not
  in the table. They were set half-way between the central redshifts.
* Correlated errors within a survey are not published in the tables, so they are not used.
* The tables end in 2013. The observations of the James Webb Space Telescope are not included. They change the rates above
  a redshift of 8, where fewer than 1 % of the stars formed, and do not touch point 1.
* All numbers belong to the initial mass function of Salpeter, with 27 % of the mass returned to the gas. A different
  function between 0.1 and 1 solar mass moves masses and rates together.

## Files

| File | Content |
|---|---|
| `tables.py` | the measurements, with the source of every number |
| `limits.py` | all calculations; twenty minutes |
| `certificate.py export`, `check` | the first result as files, and its proof; the check needs uncertis and 15 seconds |
| `figures.py` | the figure |
| `results/limits.json` | every number of this text |

Equations and tables were read in the arXiv version of [MadauDickinson2014] (pages 46 to 53 and 74 to 76), and those of
the neutrinos in [Horiuchi2009] (pages 3 and 7).
