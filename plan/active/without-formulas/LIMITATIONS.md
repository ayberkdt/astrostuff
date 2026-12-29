# Limitations and failed attempts

## The Hubble constant

* **"Any ionization history" means any monotone one between the usual limits, linear in the stretched redshift between eleven nodes.** Histories with several clumps along the line of sight, or a different ionization at different places, are outside. So is a different matter temperature: it follows the standard calculation.
* **Extra energy before recombination is not among the classes.** Early dark energy, dark radiation, other neutrinos and a changed expansion before last scattering are the third way out, and the literature on them is large. `kozmos.cmb` can compute a universe with a dark energy that matters early (`dark_energy(z)`), but its equations for the perturbations were tested only for late ones.
* **The minimum is not certified for the early universe.** The late part has a lower bound for given early numbers; the spectra are not convex in the parameters of the ionization, so the joint minimum is the best that a local search from one or two starting points finds.
* The late universe enters the spectra through the distance to last scattering alone. The late integrated Sachs-Wolfe effect at multipoles above 30 is that of a cosmological constant; the lensing has a free strength but a fixed shape.
* The tension is the square root of a difference in chi-square. That is exact for one more Gaussian measurement if the model is linear, and nobody simulated how good it is here.
* The multipoles below 30, the lensing reconstruction, the newer Planck maps and the measurements of ACT and SPT are not used.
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
| Drag redshift by a cumulative sum from early times | Cancellation of large numbers | Summed from today |
| Matter power with 8 multipoles for the massive neutrinos | 1 to 4 % too high beyond 0.1 / Mpc | 24 multipoles |
