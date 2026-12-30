# Verification

What was checked by which other means, how well it agreed, and what the check does not cover. Records in `projects/cosmic_limits/results/`; tests in `tests/`.

## Against published results

| Quantity | Here | Published | Source |
|---|---|---|---|
| Posterior means of $\Omega_m$, $w_0$, $w_a$ for four combinations of data (12 numbers) | | within 0.13 of their errors | [DESI2025DR2] Table V |
| Widths of the same (12 numbers) | | within 6 % | the same |
| Gain of $w_0w_a$: Pantheon+, Union3, DES-SN5YR, microwave background | −4.86, −10.03, −13.54, −8.09 | −4.9, −10.1, −13.6, −8.0 | [DESI2025DR2] Table VI |
| Best field, no supernovae, Pantheon+, Union3.1, DES-Dovekie | −0.70, −7.14, −7.21, −8.82 | −0.7, −7.2, −7.2, −8.9 | [Hauptmann2026], grids |
| The same without an upper limit on $w$ | −0.71, −7.59, −7.30, −8.86 | −0.7, −7.6, −7.3, −8.9 | the same |
| Best $w_0w_a$ | −6.65, −6.92, −9.58, −10.04 | −6.6, −6.9, −9.5, −10.0 | the same |

| Strength of the smoothing of the peaks, ΛCDM, spectra alone | 1.167 ± 0.057 | 1.180 ± 0.065 | [Planck2020] |
| Gain of $w_0w_a$ with the spectra and DESI, without reconstructed lensing | 9.3 (release of 2018) | 9.7 (newer release) | [DESI2025DR2] Table VI |
| Chance of the phantom statistic with the full spectra | 0.007 to 0.042 (ΛCDM as the truth, simulated) | 0.009 to 0.07 | [Hauptmann2026] |

The comparison with [Hauptmann2026] is between two independent programs, one of which was not known to exist when the other was planned. The published gain with the microwave background is recovered with its third mean as printed ([DATA_PROVENANCE.md](DATA_PROVENANCE.md)).

## Against other methods

| What | How | Agreement |
|---|---|---|
| Lower bounds for two classes and four samples, all densities | A separate program in interval arithmetic (uncertis) on exported files | Proved with a margin of 0.001 in all eight cases |
| Certified minima | Conic solver (Clarabel) on a grid of 600 steps with trapezoidal distances, own forward model | 0.0004, 0.0007, 0.0002, 0.0040 in chi-square. On 1200 steps the solver failed for one of the four |
| The same | Ordinary least squares with 1 to 32 parameters of $w$ in four families | Always above the certified minimum, approaching it |
| Distances and expansion rate of the best fields | CAMB with a table of $w(a)$ | $D_M$ to $1.6 \times 10^{-4}$, $1/H$ to $3.3 \times 10^{-4}$, $r_d$ to $2.5 \times 10^{-5}$, $\theta_*$ to $1.0 \times 10^{-5}$ |
| Scalar field potentials of the best histories | Integration of the equation of motion | $H(z)$ to $4 \times 10^{-4}$ |
| Derivatives of all observables with respect to $w(z)$ | Finite differences of fourth order | $4 \times 10^{-11}$ |
| Uniqueness of the minimum over the two densities | Scan of 17 × 17 values within four standard deviations | One minimum for every sample |
| Reduction of the supernovae to 30 nodes | 60 nodes; a node for every supernova redshift (1412 and 1786) | 0.07 and 0.01; 0.05 and 0.08 in chi-square |
| Replacement of five functions by tangents | Exact values at the border of $\Delta\chi^2 = 9$ | At most 0.44 |
| Resolution of the linear analysis | 50 to 800 steps | Errors of the first six modes to 0.4 % between the last two |
| Objective with the spectra | Finite differences; twelve starting points | $3 \times 10^{-7}$; the same minimum to $10^{-9}$ |
| Linearized spectra against CAMB at the final solutions, all data | Both chi-squares | 0.02 for ΛCDM and $w_0w_a$, 0.16 for the best fields |
| Perturbations of the best field: PPF against the equations of a fluid | CAMB, no supernovae | 0.06 in chi-square |
| Fits of $w_0w_a$ to the spectra by the older program of this repository (`projects/dark_energy`), started from the new solutions | Separate code for the likelihood, every supernova at its redshift; no supernovae, Pantheon+, DES-Dovekie | Gains 9.3, 8.7, 12.1 against 9.3, 8.6, 12.0 |
| The final solutions with all data, evaluated by the same older code with distances from CAMB; Pantheon+, DES-Dovekie | $w_0w_a$; best field with steps smoothed over 0.012 and 0.004 in $\ln(1 + z)$ | Gains 9.09, 12.41 against 9.09, 12.42; 4.28 and 4.84, 7.43 and 7.71 against 5.29, 7.75 for sharp steps |
| Limit for the power of any test | Simulated tests in the unit tests; blind universes | As expected |

## Simulated data

* 8000 universes for the test with the spectra: two truths, 1000 data sets each for four combinations of data, in the linear approximation. No fit failed.
* 11 000 universes: five truths, 1000 data sets each without supernovae and 400 with each of three samples. No fit failed. Another 800 for the gain of the free class by chance.
* Coverage of the ranges of the mean $w$ for $-3 \le w \le 1$, 200 data sets: 70 to 92 % at $\Delta\chi^2 = 1$ and 93 to 100 % at 3.84.
* Blind test, 48 universes: no false claim of a phantom phase in the 24 universes that obey the assumptions and have none; three false claims in 12 universes with a deliberately broken assumption. Ranges of the class contain the truth in 138 of 144 cases, those of the form in 114.
* First and second run of the simulations with different seeds agree: shares of 0.609 and 0.605 for the evolution, 0.015 and 0.017 for the phantom statistic (no supernovae, ΛCDM).

## In the library

61 tests for the four modules and the new loader, run with the current and with the oldest supported versions of NumPy and SciPy; five claims with their cases for YKN; one map of assumptions checked in exact algebra; the source rule of the library (every public function names the equation it rests on, and the page was read).

## Not verified

* The proofs have not been checked independently. They were written and tested together.
* The compression of the microwave background is taken over as published apart from the third mean.
* The covariances of all data are taken as published.
* The bound with three degrees of freedom for the phantom statistic is a linear approximation, tested with four truths.
