# Limitations and failed attempts

## The Hubble constant

* **"Any ionization history" means any monotone one between the usual limits, linear in the stretched redshift between eleven nodes.** Histories with several clumps along the line of sight, or a different ionization at different places, are outside. So is a different matter temperature: it follows the standard calculation.
* **Extra energy before recombination is a canonical scalar field here, in a potential that falls to a minimum; its sixth root has a free slope at thirteen places.** Dark radiation, other neutrinos, energy that decays into light, a field with another kinetic term, magnetic fields and changed constants of nature are outside. The potential has the minimum of an axion-like field, V ∝ φ⁶ on scales below 0.065 reduced Planck masses; a parabolic minimum, in which the field would go on like dark matter, is met only as closely as thirteen slopes allow.
* **The reaction rates decide what deuterium says.** Two evaluations of the same laboratory measurements differ by 5.6 % in deuterium, more than their errors and more than that of the astronomical measurement. Every value between the two is accepted.
* **The map of the lenses is that of ACT alone.** The lensing likelihood of SPT-3G D1 was withdrawn by its authors, and the newer Planck map was not read. Nonlinear structure follows a fitting formula that was made for ΛCDM.
* **The minimum is not certified for the early universe.** The late part has a lower bound for given early numbers; the spectra are not convex in the parameters of the ionization, nor in those of a potential, so the joint minimum is the best that a local search finds. With a free ionization history and the ladder it had two starting points, with an early field up to five; the better one counts, and the fit without the ladder was repeated from the solution with it. The fits for a field in any potential creep: the last steps gained a few hundredths each, so a little more may be there. Good universes can lie far apart: for −1 ≤ w ≤ 1 without the ladder, one with a sound horizon of 143 Mpc and one with 136 Mpc have the same chi-square within 0.2, and on the straight line between them it is higher by 16.
* **The widest late class follows the scatter of the data.** Its best histories jump between w = −3 and 1. A price that is small in this class says that no contradiction is left, not that such a dark energy exists.
* The weak limit on the steps of the ionization history (50 % each) is part of chi-square, up to 3.8.
* The late universe enters the spectra through the distance to last scattering and the strength of the lensing. The late integrated Sachs-Wolfe effect at multipoles above 30 and the shape of the lenses are those of a cosmological constant. For the best universes with a free ionization history the real late history changes chi-square by 1.9 at most (`projects/hubble_constant/whole.py`).
* **The strength of the lensing is a free number in the fits to Planck alone and to the three telescopes**, which is too generous: in general relativity a smooth dark energy decides it. The fits in the groups "lensing as strong as the history makes it" and "everything" demand that. A dark energy that clumps, or another law of gravity, could make stronger lenses.
* The tension is the square root of a difference in chi-square. That is exact for one more Gaussian measurement if the model is linear. In 1000 simulated data sets from a universe with a cosmological constant (`projects/hubble_constant/simulate.py`: standard early universe, compressed microwave background) the root has mean −0.05 and standard deviation 1.02 in the class −3 < w < 1, as it should. In the class −1 ≤ w ≤ 1 the mean is +0.35, because a cosmological constant lies on the edge of the class, so its tensions are too high by a third of a standard deviation. Free ionization histories were not simulated.
* The multipoles below 30 and the newer Planck maps are not used. ACT and SPT-3G are used up to multipole 3000. A free primordial spectrum was fitted to Planck only.
* The calibrated supernovae contain the published Cepheid distances, which use the straight period-luminosity relation. With a free relation the ladder gives 72.4 in place of 73.0.

## Star formation

See `projects/star_formation_history/README.md`: the tables end in 2013, and correlated errors within a survey are not published in them.

## The microwave background

* Flat universes and scalar perturbations only: no curvature, no gravitational waves, no isocurvature modes.
* The lensing potential uses Limber's approximation: 1 % too low at L = 8, 10 % at L = 2. It is linear unless `nonlinear=True`, which uses the formula of [Takahashi2012].
* 9 seconds for a lensed spectrum on one processor. CAMB and CLASS are faster and do more.
* A scalar field is taken as smooth deep inside the horizon after recombination. If it had a tenth of the energy then, the spectra are good to 0.3 % above multipole 30 and to 3 % below.

## The light elements

* Twelve reactions and eight nuclei. Lithium is off by 2 %, the others by less than 0.1 %, compared with the code that follows hundreds of reactions.
* The neutrinos decouple at once. That the electrons still heat them a little enters through N_eff alone.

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
| An explicit history from the best distances (`ramp_history`) | It had the right distances up to the last node but not the one to last scattering, so the dark energy that the best universe needs beyond redshift 2.3 went unnoticed | One more ramp beyond the last node; then the lenses of the history could be computed |
| "Without the ladder" as the fit without the 77 supernovae in galaxies with Cepheids | They share errors with the others, so chi-square changed by 1.2 for a reason that has nothing to do with the ladder; small prices came out too low by that much | The same supernovae in both fits; without the ladder all Cepheid distances may be wrong by one common factor (`with_unknown_luminosity`) |
| The public repository of the ACT likelihood as a source of data | Its file fitted the standard model but not the reference value in the tests of the same repository; the README calls it a simulated test set | The bandpowers in the repository of candl, whose reference value is reproduced to ten digits |
| Limits for star formation histories on 160 cells taken for limits of every history | Short bursts between the cells do a little better: the price of "all stars are seen" fell from 27.7 − 2.2 to 24.7 − 1.8 | A proof for functions of a continuous redshift |
| The strength of the lenses from the dark energy at the nodes alone | Short episodes of dark energy between two nodes went unseen; the lenses came out one per cent too strong and two prices too low by 1.6 and 2.7 | A parabola between the nodes that gives the right distance |
| "Any scalar field" as any w(z) between −1 and 1, linear between eleven redshifts | A field that starts with a corner in w needs an infinite force, and chi-square was wrong by 2; with a limit w ≥ −0.983 the best universes were worse than those of the known axion-like model by 3 and 9. That field swings through its minimum, where it stands still twice in each swing | The class kept its fits under an honest name, "a field that does not turn round"; the field got its own equation of motion, and the class is now any potential |
| Derivatives for a scalar field from coarse spectra | Wrong by half their size and more; the searches crept and stopped too early | Accurate spectra for these derivatives and all steps |
| The lensing likelihood of SPT-3G D1 | Its authors had switched it off three months before because of an error | Only the map of ACT is used |
| All tests once more as if the processor had no wide registers (`OPENBLAS_CORETYPE=Prescott`, `NPY_DISABLE_CPU_FEATURES`), with the oldest SciPy that is allowed | Three tests failed, two for one reason: the non-negative least squares of SciPy 1.13 solve normal equations and gave up on columns that depend on each other | Every solution is checked against the conditions of an optimum and, if it fails them, found again with singular values (`kozmos.inversion`) |
| The third of them: a step in the density of the dark energy exactly at a node, which `ramp_history` makes if w has no upper limit | The last bit of the redshift decided on which side of the step the density was read, and two of the seven CI jobs failed for that. No recorded result uses such a history | Steps keep 1e-12 in ln(1 + z) away from the nodes |
| Drag redshift by a cumulative sum from early times | Cancellation of large numbers | Summed from today |
| Matter power with 8 multipoles for the massive neutrinos | 1 to 4 % too high beyond 0.1 / Mpc | 24 multipoles |
