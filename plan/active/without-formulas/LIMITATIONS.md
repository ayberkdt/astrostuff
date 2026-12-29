# Limitations and failed attempts

## The Hubble constant

* **"Any ionization history" means any monotone one between the usual limits, linear in the stretched redshift between eleven nodes.** Histories with several clumps along the line of sight, or a different ionization at different places, are outside. So is a different matter temperature: it follows the standard calculation.
* **Extra energy before recombination is not among the classes.** Early dark energy, dark radiation, other neutrinos and a changed expansion before last scattering are the third way out, and the literature on them is large. `kozmos.cmb` can compute a universe with a dark energy that matters early (`dark_energy(z)`), but its equations for the perturbations were tested only for late ones.
* **The minimum is not certified for the early universe.** The late part has a lower bound for given early numbers; the spectra are not convex in the parameters of the ionization, so the joint minimum is the best that a local search from one or two starting points finds. Where two were used the better one counts. Good universes can lie far apart: for −1 ≤ w ≤ 1 without the ladder, one with a sound horizon of 143 Mpc and one with 136 Mpc have the same chi-square within 0.2, and on the straight line between them it is higher by 16.
* **The widest late class follows the scatter of the data.** Its best histories jump between w = −3 and 1. A price that is small in this class says that no contradiction is left, not that such a dark energy exists.
* The weak limit on the steps of the ionization history (50 % each) is part of chi-square, up to 2.8.
* The late universe enters the spectra through the distance to last scattering alone. The late integrated Sachs-Wolfe effect at multipoles above 30 is that of a cosmological constant; the lensing has a free strength but a fixed shape.
* The tension is the square root of a difference in chi-square. That is exact for one more Gaussian measurement if the model is linear, and nobody simulated how good it is here.
* The multipoles below 30, the lensing reconstruction, the newer Planck maps and the abundance of the light elements are not used. ACT and SPT-3G are used up to multipole 3000. A free primordial spectrum was fitted to Planck only.
* The calibrated supernovae contain the published Cepheid distances, which use the straight period-luminosity relation. With a free relation the ladder gives 72.4 in place of 73.0.

## Star formation

See `projects/star_formation_history/README.md`: the tables end in 2013, and correlated errors within a survey are not published in them.

## The microwave background

* Flat universes and scalar perturbations only: no curvature, no gravitational waves, no isocurvature modes.
* The lensing potential is linear and uses Limber's approximation: 1 % too low at L = 8, 10 % at L = 2.
* 9 seconds for a lensed spectrum on one processor. CAMB and CLASS are faster and do more.

## What failed on the way

| Attempt | What happened | What was done |
|---|---|---|
| Free electrons as ln x at fixed redshifts | A small change of the parameters moved the peaks far; steps of the fit made chi-square jump from 575 to 614 | A stretched redshift, x(z) = x_standard(g(z)), with the acoustic angle as a parameter |
| The same without the condition that x falls | Chi-square 636.4 where every monotone history gives 640.4 | The steps of g are bounded from below; the lower number is not used |
| A power spectrum with 40 multipoles between the computed ones | Narrow features of the primordial spectrum were off by a quarter of their height | A grid of 14 for these fits |
| Derivatives of the late chi-square inside the step of the fit by a general minimizer | 40 seconds for each step | A quadratic model from ten values, renewed at each step |
| The lower limit of an integral for a function that no datum sees everywhere | The search for a proof failed because a rounding margin was asked where nothing can be proved | Such cells are left out; an end without a limit is returned as infinite |
| Wigner functions with exchanged orders | A wrong sign for odd differences of the orders, found by a test with rotations | Corrected before the first use |
| The curvature of the late chi-square from a wide parabola through ten values | For histories with −1 ≤ w ≤ 1 the second derivative jumps, the step was wrong and a search stopped at its start | The exact derivative of the minimum from its Lagrange function |
| The search for a late history with −1 ≤ w ≤ 1 from one starting point | It stopped too early, and the texts said for some hours that the way out for Planck needs a dark energy that crosses w = −1. It does not | Exact derivatives (the row above) and more starting points; the sentence is gone |
| "Without the ladder" as the fit without the 77 supernovae in galaxies with Cepheids | They share errors with the others, so chi-square changed by 1.2 for a reason that has nothing to do with the ladder; small prices came out too low by that much | The same supernovae in both fits; without the ladder all Cepheid distances may be wrong by one common factor (`with_unknown_luminosity`) |
| The public repository of the ACT likelihood as a source of data | Its file fitted the standard model but not the reference value in the tests of the same repository; the README calls it a simulated test set | The bandpowers in the repository of candl, whose reference value is reproduced to ten digits |
| Limits for star formation histories on 160 cells taken for limits of every history | Short bursts between the cells do a little better: the price of "all stars are seen" fell from 27.7 − 2.2 to 24.7 − 1.8 | A proof for functions of a continuous redshift |
| Drag redshift by a cumulative sum from early times | Cancellation of large numbers | Summed from today |
| Matter power with 8 multipoles for the massive neutrinos | 1 to 4 % too high beyond 0.1 / Mpc | 24 multipoles |
