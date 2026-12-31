<p align="center">
  <img src="figures/banner.png" width="100%" alt="kozmos: light rays bending around a black hole, computed as null geodesics of the Schwarzschild metric with this library">
</p>

# astrostuff

`kozmos` is a Python library for astronomy and astrophysics, written from scratch: from reducing a raw telescope frame to integrating the orbit of light around a black hole. It follows one rule:

> **Every function cites the published source of the equation it implements and is tested against an independent calculation. A function without a source cannot pass the tests.**

The banner above is an example. The rays are null geodesics of the Schwarzschild metric, integrated by the library; the rule ties the metric and the geodesic equation to the pages they were read from, and the tests check the integration against the conservation laws it has to obey.

At run time the library uses only NumPy and SciPy. Astropy and ERFA are used to check results, not to compute them.

| | |
|---|---|
| **655** functions, **35** constants | every one with a source record; in all 743 records the equation was read from the text of the source |
| **7931** tests | run on every push ([CI](.github/workflows/ci.yml): Linux, Windows and macOS, Python 3.12 and 3.13; once more with the oldest NumPy and SciPy allowed) |
| **54** claims, **18** maps of assumptions | what the functions get right, against which published number, and which assumption each result needs; checked with [YKN](https://github.com/ayberkdt/YKN) |
| **29** packages | from FITS files and photometry to Lagrangians, geodesics, topology, dark energy, the microwave background and the first nuclei |

Current numbers, generated from the code: [plan/STATUS.md](plan/STATUS.md).

## Try it on a real question

```
pip install -e .
python examples/start_here.py            # half a minute, no data: spectra, light elements, haloes, stars, an inverse problem
python examples/planck_parameters.py     # one minute: from the Planck data to the parameters of the universe
python examples/three_telescopes.py      # three minutes: the same from Planck, ACT DR6 and SPT-3G together
python examples/start_here.py --ladder   # the Hubble constant from the 3492 equations of the distance ladder
python examples/early_dark_energy.py     # ten seconds: a field before recombination and a larger Hubble constant
```

There is nothing to compile. The second script returns H₀ = 67.10 ± 0.62 km/s/Mpc from the measured spectra of the microwave background (the Planck collaboration: 67.27 ± 0.60), the third one 67.18 ± 0.46 from three telescopes (their collaborations: 67.19 ± 0.38, with maps of the lensing that are not used here), the fourth one 73.04 ± 1.01 from Cepheids and supernovae (the SH0ES team: 73.04 ± 1.01). Why the two numbers differ is [one of the questions below](#two-values-of-the-hubble-constant).

A new idea is a Python function: a dark energy, an ionization history, a primordial spectrum, a spacetime, a Lagrangian. For example, six numbers and the oldest light of the universe:

```python
from kozmos.cmb import Universe, cmb_spectra

universe = Universe(h=0.6736, omega_b=0.02237, omega_c=0.1200, optical_depth=0.0544)
sky = cmb_spectra(universe)
sky.tt.argmax()  # 220: the first acoustic peak
universe.sound_horizon(universe.drag_redshift)  # 147.1 Mpc
universe.age_gyr()  # 13.80

wilder = Universe(dark_energy=lambda z: 1.0 + 0.1 * z / (1.0 + z))  # any density, also one that crosses w = -1
```

## A first look

```python
import numpy as np
from kozmos.cosmology.distances import Cosmology, luminosity_distance_mpc
from kozmos.cosmology.dark_energy import acceleration_onset_redshift, age_gyr
from kozmos.relativity.weak_field import light_deflection_angle_rad
from kozmos.black_holes.basics import isco_radiative_efficiency
from kozmos import bibliography_report

universe = Cosmology.flat(h0=70.0, omega_m=0.3)
luminosity_distance_mpc(np.array([0.1, 1.0]), universe)  # [460.30, 6607.66] Mpc
age_gyr(0.0, universe)  # 13.47 Gyr
acceleration_onset_redshift(universe)  # 0.671: the expansion has been speeding up since then

np.degrees(light_deflection_angle_rad(1.98841e30, 6.957e8)) * 3600  # 1.751 arcsec at the limb of the Sun
isco_radiative_efficiency(0.0)  # 0.0572 for a non-rotating black hole

print(bibliography_report(isco_radiative_efficiency))  # which publication it rests on, whether it was read
```

The foundations are written the same way. A Lagrangian is an ordinary Python function; the library differentiates it, and Noether's theorem becomes something you can compute:

```python
from kozmos.mechanics import lagrangian, noether


def kepler(q, v, t):  # polar coordinates (r, phi), GM = 1
    return 0.5 * (v[0] ** 2 + q[0] ** 2 * v[1] ** 2) + 1.0 / q[0]


q, v = np.array([1.0, 0.0]), np.array([0.0, 1.2])
turn = lambda q, v, t: np.array([0.0, 1.0])  # shift phi
push = lambda q, v, t: np.array([1.0, 0.0])  # shift r

lagrangian.jacobi_function(kepler, q, v)  # -0.28: the energy
noether.symmetry_defect(kepler, q, v, 0.0, turn)  # 0.0: a symmetry, so its charge is conserved
noether.noether_charge(kepler, q, v, 0.0, turn)  # -1.2: minus the angular momentum (sign of the source)
noether.symmetry_defect(kepler, q, v, 0.0, push)  # 0.44: not a symmetry
```

## What the library computes

All the figures below were produced with the code in this repository, from open data or directly from function output. The scripts are in [examples/](examples/) and [projects/](projects/).

### Foundations: conservation laws that hold

![Largest relative energy error per orbit over 1000 orbits of a Kepler ellipse: constant for the leapfrog and the fourth-order symplectic integrator, growing for a Runge-Kutta solver](figures/energy_conservation.png)

A planet on an ellipse of eccentricity 0.5, followed for 1000 orbits with 200 steps per orbit. The energy error of the two symplectic integrators does not grow: it stays at 2.7 × 10⁻³ for the leapfrog and at 9.2 × 10⁻⁶ for the fourth-order scheme, the same in the first orbit and in the last. A general-purpose Runge-Kutta solver (SciPy RK45 at a relative tolerance of 10⁻⁶, 280 force evaluations per orbit) starts lower, at 5 × 10⁻⁶, and ends at 3.4 × 10⁻³, because its error accumulates. Record: [energy_conservation.json](figures/energy_conservation.json).

The `mechanics` package holds the layer under everything else: Euler-Lagrange equations, the Legendre transform, Poisson brackets, Noether charges and the symplectic integrators. The advanced modules are checked against it. For the Kerr metric, the geodesic equation computed from Christoffel symbols equals the Euler-Lagrange equation of ½ g u u to 1.9 × 10⁻¹¹; the constants of motion that follow from the Killing vectors equal the Noether charges of the same Lagrangian; the Klein-Gordon equation of the scalar-field module follows from the Lagrangian a³(φ̇²/2 − V) ([test_foundations_cross_check.py](tests/unit/test_foundations_cross_check.py)).

### Gravity: orbits and light near a black hole

![Left: a bound orbit around a non-rotating black hole that does not close, its periapsis advancing by 169 degrees per orbit. Right: deflection of light against impact parameter, integrated geodesics compared with the weak-field formula](figures/relativity_orbits.png)

Left: an orbit between 7 and 30 gravitational radii of a non-rotating black hole. In Newtonian gravity it would be a closed ellipse; here the periapsis advances by 169° on every turn. The energy of the orbit is conserved to 1.2 × 10⁻¹¹ over the integration. Right: the bending of light. Far from the hole the integrated geodesics follow the weak-field formula 4GM/(c²b) (0.577° against 0.573° at an impact parameter of 400 gravitational radii); close to it the formula fails, and at 5.4 radii the ray is turned by 167° where the formula gives 42°. The same formula gives 1.751 arcseconds at the limb of the Sun, and the perihelion formula gives 42.98 arcseconds per century for Mercury. Record: [relativity_orbits.json](figures/relativity_orbits.json).

The metric is a Python function, so the same code integrates geodesics of Schwarzschild, Kerr, Reissner-Nordström and FLRW metrics, or of one you write yourself, and computes its Riemann, Ricci and Einstein tensors, from exact second derivatives if you ask for them.

![Radius of the innermost stable orbit and accretion efficiency in a rotating black hole, against the spin parameter](figures/black_hole_spin.png)

As the black hole spins, the innermost stable orbit falls from 6 to 1.24 gravitational radii, and the fraction of the accreting matter converted to radiation rises from 5.7% to 32% (a* = 0.998).

### The expanding universe: supernovae and dark energy

![Pantheon+ Hubble diagram: distance modulus of 1580 Type Ia supernovae, best-fit curve and residuals](figures/hubble_diagram.png)

The code downloads the open [Pantheon+SH0ES data](https://github.com/PantheonPlusSH0ES/DataRelease), builds the likelihood with the 1701 × 1701 covariance matrix, and estimates the parameters with an MCMC sampler we wrote ourselves. The values it finds reproduce the published ones:

- Matter density: **Ωm = 0.332 ± 0.018** (published 0.334 ± 0.018)
- Hubble constant: **H0 = 73.54 ± 1.02 km s⁻¹ Mpc⁻¹** (published 73.6 ± 1.1)

The published values were read from the arXiv source of Brout et al. (2022). Record: [projects/hubble/result.json](projects/hubble/result.json). The chain is extended until the rank-normalized R̂ of every parameter is below 1.01 (the threshold of Vehtari et al. 2021) and the chain is longer than 50 autocorrelation times; it stopped at 5000 steps of 32 walkers with R̂ ≤ 1.007. An earlier 2000-step chain had R̂ up to 1.027 and gave ± 1.00.

<details>
<summary>Why our uncertainty is ± 1.0 while the paper quotes ± 1.1</summary>

The H0 uncertainty we find is smaller than the published one. Three independent checks support our value ([h0_uncertainty_check.py](projects/hubble/h0_uncertainty_check.py)):

- A closed-form solution that does not use a chain gives 73.52 ± 1.02 from the same data; with no redshift cut at all it gives 73.41 ± 1.01, with the cut raised to 0.023 it gives 73.70 ± 1.03; with the distance definition of the likelihood code in the data release (d_L = (1 + z_HEL) D_M) it gives 73.53 ± 1.02.
- All four chains (emcee) in the data release give a scatter between ± 1.01 and ± 1.04 after the first 10% is discarded; if the initial part is not discarded they give between ± 1.03 and ± 1.07. The flat ΛCDM chain gives 73.53 ± 1.01.
- The baseline result of Riess et al. (2022) is ± 1.01; the abstract of the same paper gives 73.30 ± 1.04 when high-redshift supernovae are added.

The paper quotes ± 1.1 for all four models; none of the published chains gives this value (to one decimal place they all round to ± 1.0). The paper names PolyChord as the sampler, while the chains in the data release are emcee. The configuration shown in the header of the published chain says this: the chain is an emcee run with 16 walkers, and all walkers start from the same point (this is where the wide scatter of the initial part comes from); a separate PolyChord output with 250 live points is defined for the same configuration (`122221_poly_P+SH0ES`), and the paper also says 250 live points. This output is not in the data release. The published data and the published likelihood code give ± 1.0, with or without a chain; the run that produces ± 1.1 has not been published, so the value cannot be reproduced from open data. The repository of the data release has an open record that asks the same question ([PantheonPlusSH0ES/DataRelease#16](https://github.com/PantheonPlusSH0ES/DataRelease/issues/16), 27 October 2026; unanswered on 25 November 2026).

</details>

![68% and 95% regions of the matter density and the dark energy equation of state from Pantheon+ supernovae, with the published value and the cosmological constant line](figures/dark_energy_w.png)

Is dark energy a cosmological constant? With its equation of state left free (flat wCDM, supernovae only, absolute magnitude marginalized), a grid over (Ωm, w) gives:

- **w = −0.91 (+0.14, −0.16)** (published −0.90 ± 0.14)
- **Ωm = 0.298 (+0.063, −0.076)** (published 0.309 +0.063 −0.069)

The numbers are the median and the 16th and 84th percentiles of the marginal posteriors, with flat priors 0.02 < Ωm < 0.60 and −2.5 < w < −0.3; the published values were read from the arXiv source of Brout et al. (2022). A cosmological constant lies 0.5σ from the median, and the extra parameter lowers χ² by 0.34. Record: [projects/dark_energy/wcdm_result.json](projects/dark_energy/wcdm_result.json). The w0-wa model is fitted further down, together with newer data.

![Phase plane of a scalar field with an exponential potential: twelve trajectories from different starting points spiral into the same fixed point](figures/quintessence.png)

Dark energy need not be a constant. For a scalar field with an exponential potential (slope λ = 2) in a universe that also holds matter, twelve different starting states all flow to the same point: the field ends up holding 75% of the density whatever it started with (the trajectories end within 2 × 10⁻¹² of the fixed point). The fixed points and their stability are computed from the table of Copeland, Sami & Tsujikawa (2006). Record: [quintessence.json](figures/quintessence.json).

### The first minutes

![Left: how the light elements form while the universe cools from twenty billion to sixty million kelvin; at three to four minutes nearly all neutrons end in helium. Right: the abundances of helium and deuterium against the density of the atoms, with the measured values and the density that the microwave background gives](figures/first_minutes.png)

`kozmos.nucleosynthesis` begins when the universe is a hundredth of a second old. Weak reactions decide how many neutrons there are; when it is cold enough, twelve nuclear reactions build deuterium, helium and a trace of lithium. The only unknown is how dense the atoms are:

```python
from kozmos.nucleosynthesis import light_elements

made = light_elements(0.02237)  # the density that Planck finds in the microwave background, times h²
made.helium_fraction, made.deuterium  # 0.2471 and 2.448e-05
light_elements(0.02237, n_eff=4.0).deuterium  # 2.76e-05: a fourth neutrino would have been seen
```

Old clouds of gas, which keep the deuterium of the first minutes, and the picture of the sky 380 000 years later agree on that density. Helium, deuterium and helium-3 come out within 0.1% of the [code PRIMAT](https://arxiv.org/abs/2011.11320), which follows hundreds of reactions, lithium within 2%. The rates of the reactions are measured ones; another evaluation of the same experiments gives 5.6% more deuterium, which is more than the error of the astronomical measurement. The expansion of the universe can be any function of the temperature.

### The oldest light, from first principles

![Spectra of the temperature and the polarization of the microwave background, computed with the library, on top of the Planck 2018 measurements; dashed, the same universe with an earlier recombination](figures/microwave_background.png)

`kozmos.cmb` follows the waves in the plasma of the young universe: recombination of hydrogen and helium, photons, baryons, dark matter, massless and massive neutrinos and any dark energy, the anisotropy along the line of sight, and the deflection of the light by the matter in front of it. With the published parameters of Planck and nothing adjusted, χ² is 585 for the 613 measured numbers. The dashed curve is the same universe with a recombination that happens 5% earlier: the measurements would notice a tenth of that.

It is written in NumPy, so it is slower than the compiled codes (9 seconds for a lensed spectrum up to ℓ = 2500 on one processor), and it is easy to change. Against [CAMB](https://camb.info) the spectra agree within 0.2% for ℓ from 30 to 2500, the matter power spectrum within 0.2%, σ₈ within 2 × 10⁻⁵, the sound horizon within 5 × 10⁻⁴ Mpc, also for a dark energy that crosses w = −1 and for a recombination that happens much earlier or later. The equations need no approximation for the tight coupling of light and matter, because the solver treats the scattering implicitly.

A scalar field may take part from the beginning. Its potential is one more function that you write:

```python
import numpy as np
from kozmos.cmb import Universe, with_scalar_field

hill = lambda phi: 4.56e8 * (1.0 - np.cos(phi / 0.153)) ** 3  # density Omega h², phi in reduced Planck masses
early = with_scalar_field(Universe(h=0.72, omega_b=0.0226, omega_c=0.130), hill, start=0.43)
early.sound_horizon(early.drag_redshift)  # 141.5 Mpc in place of 144.3 without the field
```

This one stands still at first, holds a tenth of all energy at redshift 3700, swings through its minimum and fades. The spectra agree with those of CAMB, which solves for the same field with other equations, within 0.2%. `python examples/early_dark_energy.py` shows what it does to the Hubble constant.

### Two values of the Hubble constant

![Left: tension between the distance ladder and the rest of the data in standard deviations, for early universes in three groups and four late universes each; near five for most, 0.7 and 1.5 for any ionization history with a late expansion that follows no formula and Planck alone, more if deuterium, lenses made by the history or ACT and SPT-3G are added; with everything together near two only for a scalar field before recombination. Right: the sound horizon measured without the microwave background, 135 to 137 Mpc, against 147 from Planck](figures/hubble_constant.png)

The distance ladder of Cepheids and supernovae says 73, the microwave background says 67. If both are right, an assumption between them is wrong. Which one? Usually candidates are tried one model at a time. Here every assumption is replaced by the weakest one of its kind: *any* dark energy whose w stays between two limits, *any* positive spectrum of the first density waves, *any* history in which the electrons are captured one after the other, a scalar field before that time in *any* potential that falls to a minimum. For each combination the program finds the best universe without and with the ladder. The rise of χ² is the price, its square root the tension.

- **No dark energy helps on its own**: 5.1 to 5.7 standard deviations. For w ≥ −1 that is proved: at least 5.95, for every expansion history and all densities.
- **No spectrum of the first waves helps**: 4.9 to 5.6.
- **An earlier recombination is not enough**: 3.7 with a cosmological constant, 4.1 with w₀ and wₐ. Together with a late expansion that follows no formula it leaves only 0.7, for Planck. (That it takes both was [argued before](https://arxiv.org/abs/2407.18292).) But that universe hides 32% dark energy at redshift 3.9, where no distance is measured, so that its lenses are too weak by a factor of 1.32; its first minutes leave too little deuterium, by 7 standard deviations; and it fails the finer measurements from the ground:

![Left: free electrons against redshift, in the standard universe and in the one that reconciles Planck with the ladder, where they are captured earlier; below, the share of dark energy in that universe, with a second peak of 32% at redshift 3.9, beyond the last measured distance. Right: three spectra measured by ACT and SPT-3G and the prediction of that universe, as differences from the standard one; beyond multipole 1500 the prediction leaves the measurements](figures/changed_recombination.png)

- **With every measurement at once, a field before recombination is the cheapest way out.** Spectra from three telescopes, the map of the lenses, deuterium, oscillations and supernovae: the standard early universe pays 5.1 to 6.0 standard deviations, any ionization history 3.3 to 3.8, an axion-like field 2.2 (2.6 to 2.9 if the late expansion is free too), a field in any potential 2.0. This is the [early dark energy](https://arxiv.org/abs/1811.04083) that others have proposed, found again without its formula, and next to its competitors on one scale. It is no discovery: without the ladder the data ask for the field only at the level of one chance in twenty.

![Left: the potential in which the best early scalar field rolls down, and its share in all energy, which reaches 13% near redshift 3500 and falls to a third of that until last scattering. Right: which measurement pays for the ladder in three early universes](figures/everything_together.png)

What the table does not contain: more kinds of light particles, a supernova luminosity that changes with distance, and errors in the data.

Would the table look like this if only the ladder were wrong, or if the field had really been there? The same programs, run on made-up measurements from known universes, find what was put in, and neither world gives the numbers above. With noise the data are 2.0 standard deviations away from a world in which only the ladder is wrong and 2.2 from one with the field and a ladder that is right; for a changed recombination it is 2.7 and 3.3.

The ladder itself was asked too. It assumes that brightness and period of the Cepheids follow a straight line. For *any* falling relation it gives 72.4 ± 1.1, and the tension with Planck in the standard model shrinks from 5.1 to 4.3, as [Högås and Mörtsell](https://arxiv.org/abs/2412.07840) found with a bent line. Project: [projects/hubble_constant](projects/hubble_constant/README.md). Short paper: [papers/hubble_constant](papers/hubble_constant/README.md). Who did what before: [literature](plan/active/without-formulas/LITERATURE_AND_NOVELTY.md).

### Where the stars come from, and how many are missing

![Left: measured star formation rate of the universe against redshift with the range of all histories that rise once and fall. Right: ratio of the mass in stars that surveys see to the mass that was formed; four of five surveys lie near 0.6](figures/star_formation_history.png)

`star_formation` turns any history of star formation into what it leaves behind: the mass of stars, supernovae and their neutrinos, the light that ionized the gas between the galaxies. The history itself is not known, only measured in ranges of redshift. A fitting formula hides that. Here the question is asked for *every* history that is not negative and fits the measured rates: could the stars that surveys see be all the stars that were formed? With the infrared rates three surveys say no at 3 to 5 standard deviations and a fourth at 2.7, whatever the history looks like; a fifth is compatible with it. The best ratio is about 0.6. The review from which the numbers are taken found the same gap for its formula, so the shape of the formula is not the reason. Either the rates or the masses carry a common error of about 40%. The limits are proved for every function with interval arithmetic by [uncertis](https://github.com/ayberkdt/uncertis). Project: [projects/star_formation_history](projects/star_formation_history/README.md).

`galaxies` gives the number of dark haloes of any mass for any power spectrum, how strongly they cluster, and how many stars they hold.

### A function that nobody can measure directly

Most of astronomy is like that: blurred, indirect, incomplete numbers about a function. The usual way out is to smooth. `kozmos.inversion` offers that too (`tikhonov`, `backus_gilbert`), but first it answers the question that needs no smoothing: if the function is only known to be positive, or to fall, or to have one maximum, how large can a property of it be?

```python
import numpy as np
from kozmos.inversion import linear_data, strict_range

t = np.linspace(0.0, 10.0, 200)
centres = np.array([1.0, 3.5, 6.0, 8.5])  # four measurements, each blurred over 1.5 units
blur = lambda t: np.exp(-0.5 * ((t - centres[:, None]) / 1.5) ** 2)
data = linear_data(t, blur, [1.75, 1.27, 0.60, 0.22], [0.05] * 4)
low, high = strict_range(data, np.gradient(t), chi2_limit=9.49)  # the integral of the function, 95%
low.value, high.value  # 2.46 and 6.59: every positive function that fits lies between
high.extreme  # one that reaches the upper end
high.coefficients  # the combination of the four numbers that proves it
```

Both ends are proved and both are reached. The theory is that of [Stark (1992)](https://doi.org/10.1029/92JB00739); `confidence_limit` gives limits with a guaranteed coverage. The same program finds the range of the star formation histories above, and a close relative of it the range of the Hubble constant when the Cepheids follow no formula.

### Symmetry and topology: from conserved quantities to the sky

A symmetry of a Lagrangian gives a conserved quantity. A topological number is conserved for another reason: it is an integer, so it cannot change a little. The library computes both and follows them to dark energy, black holes and the birth of galaxies. The methods are known; who has done what with them is in the [field survey](plan/active/symmetry-topology/FIELD_SURVEY.md).

#### Finding symmetries instead of guessing them

The condition for a symmetry is linear in the transformation, so all symmetries up to a chosen polynomial order are the null space of one matrix. `point_symmetries` returns them, with the evidence that there are no more:

```python
import numpy as np
from kozmos.cosmology.noether_dark_energy import flat_minisuperspace_lagrangian
from kozmos.mechanics.symmetry import point_symmetries


def search(slope):  # matter and a scalar field with the potential V ~ exp(-slope * phi)
    universe = flat_minisuperspace_lagrangian(lambda phi: np.exp(-slope * phi))
    region = [(1.0, 2.0), (-0.6, 0.6)]  # where the two coordinates are sampled
    return point_symmetries(universe, 2, order=3, q_range=region, rng=np.random.default_rng(1))


len(search(1.0).symmetries)  # 2
found = search(np.sqrt(1.5))
len(found.symmetries)  # 6
found.separation  # 1e12: gap between symmetries and the rest; below 1e3 the function refuses to answer
```

![Singular values of the symmetry condition against the slope of an exponential potential: two are zero at every slope, four more fall to zero at the slope square root of 3/2](figures/symmetry_search.png)

A universe with matter and a scalar field in an exponential potential has two symmetries at any slope and six at one slope, √(3/2). At that slope the equations of motion have a closed solution. Symmetry singles out this potential, so it is the one to test.

#### Hidden symmetries

Some conserved quantities have no picture. Light around a rotating black hole conserves four numbers, but the shape of the spacetime explains only three of them. The fourth, Carter's constant, comes from a hidden symmetry, a Killing tensor. `killing_tensors` counts all of them for a metric that you write as a Python function, and returns them:

```python
from functools import partial
from kozmos.relativity.killing import killing_tensors
from kozmos.relativity.metrics import kerr_metric

hole = partial(kerr_metric, mass_geometric_m=1.0, spin_a_m=0.7)
found = killing_tensors(hole, [0.0, 5.0, 1.1, 0.4], valence=2)  # quadratic in the momentum
found.dimension, found.irreducible  # (5, 1): one that energy, angular momentum and the metric do not explain
found.tensor(4, [0.0, 5.0, 1.1, 0.4])  # its components
```

Many hidden symmetries are squares. The root of Carter's constant is an antisymmetric tensor, a Killing-Yano form: it turns the velocity of a particle into a vector that is carried along the path unchanged. `killing_yano_forms` finds these too, in any dimension:

```python
from kozmos.relativity.killing_yano import killing_yano_forms

root = killing_yano_forms(hole, [0.0, 5.0, 1.1, 0.4], rank=2)
root.dimension  # 1
root.killing_tensor(0, 0, [0.0, 5.0, 1.1, 0.4])  # its square: a Killing tensor that contains Carter's constant
```

[Houri and Yasui (2015)](https://arxiv.org/abs/1410.1023) count these forms for sixteen black holes, universes and other spaces of four and five dimensions. The search returns 51 of their 52 numbers. The last one is two in the paper and four here; [Crawley and others (2022)](https://arxiv.org/abs/2112.03954) show that this space is another one of the list in different coordinates, and that one has four.

This matters for the test whether the dark objects in galaxies are the black holes of general relativity. Observations are compared with metrics that differ from Kerr's, and Carter's constant decides whether orbits around them stay regular. Counted here:

| Rotating black hole | Carter's constant | Its root |
|---|---|---|
| Kerr; charged (Kerr-Newman); regular, with a mass that depends on the radius | yes | yes |
| Johannsen (2013), built to have the constant | yes | no |
| Kerr-Sen, from string theory | yes | no |
| Rotating Simpson-Visser, a black hole or wormhole without a singularity | yes | no |
| Johannsen and Psaltis (2011) | none up to degree 12 | no |
| Accelerating black hole | for light only | no |

The root is lost in every alternative outside the first line, even where the constant survives. Record: [carter_constant_survey.json](projects/black_holes/carter_constant_survey.json).

A trajectory in a gravitational field is a geodesic of a space with one more dimension, so the search for tensors answers an old question about planets and galaxies: do satellites and stars conserve a third quantity besides the energy and the angular momentum about the axis?

| Field | Third integral, polynomial in the momenta | Nothing else, proved up to degree |
|---|---|---|
| Rotating black hole (Kerr) | yes, quadratic | 12 |
| Deformed black hole (Zipoy-Voorhees, δ = 2) | none | 17 |
| Planet: Vinti's field | yes, quadratic | 10 |
| Planet: flattening J₂ alone | none | 10 |
| Disc galaxy of Kuzmin and Kutuzov | yes, quadratic | 10 |
| Disc galaxy of Miyamoto and Nagai (b/a = 3/7) | none | 16 |
| Milky Way model of Helmi (2004) | none | 10 |

![Where stars of one energy cross the plane of two model galaxies: closed curves in the Kuzmin-Kutuzov disc, and in the logarithmic halo curves and a scattered band from two chaotic stars](figures/third_integral.png)

Each point is a star crossing the plane of its galaxy. With a third integral every star stays on a curve. In a flattened halo without one, two of fifteen stars wander through an area: neighbouring orbits separate exponentially.

"None" is a proof here. The search in floating point finds the quantities and gives evidence that there are no more. The same count can be made in exact arithmetic: the equations are expanded around a point with rational coordinates, and their solutions are counted modulo a prime number. That can only give too many. If the number equals that of the products of the known quantities, there is nothing else:

```python
from fractions import Fraction
from kozmos.relativity import killing_tensor_bound, zipoy_voorhees_metric

deformed = partial(zipoy_voorhees_metric, delta=2)
found = killing_tensor_bound(deformed, [0, Fraction(1, 2), 2, 0], valence=11, ignorable=(0, 3))
found.bound, found.known  # (42, 42): only products of the energy, the angular momentum and the metric
```

This took 3 seconds. [Vollmer (2016)](https://arxiv.org/abs/1602.08968) proved it first, up to the same degree, with days of computer algebra. The proofs hold for the parameters given and for almost all others of the same family, and they say nothing about quantities that are not polynomials. The search was tested on the published counts for black holes, spaces of constant curvature and plane waves, on the published degrees for all seven integrable Hénon-Heiles systems and for the Toda chain; eight conserved quantities printed in the literature lie in the spaces it finds. For a black hole that turns too slowly to be told from one at rest it refuses to answer. Records: [proofs.json](projects/hidden_symmetry/proofs.json), [third_integral.json](projects/galaxies/third_integral.json).

#### From symmetry to charge

For a symmetry of a spacetime, Noether's theorem gives a charge that any closed surface around the source measures. The surface is a function, and so is the metric:

```python
from kozmos.relativity import komar_angular_momentum, komar_mass


def dented(u):  # a closed surface around the hole, not a sphere
    theta, phi = u
    return [0.0, 6.0 + np.cos(theta) ** 2 + 0.5 * np.sin(theta) * np.cos(phi), theta, phi]


komar_mass(hole, dented).value  # 1.0 (error estimate 2e-11)
komar_angular_momentum(hole, dented).value  # 0.7
```

The same differential forms lead to integers: the curvature of a closed space, integrated over it, is its Euler number, whatever its shape. It comes out as 2 for a sphere of two or four dimensions, 0 for a torus, 3 for the complex projective plane, and 2 for a black hole in imaginary time ([Gibbons & Kallosh 1995](https://arxiv.org/abs/hep-th/9407118) connect this number with its entropy).

#### Waves that an integer protects

![Left: frequencies of waves along the equator against their wavenumber; two of them cross the gap between the fast and the slow ones, and both run eastward. Right: frequencies of the oscillations of a star against their degree; one of them leaves the gravity modes and joins the pressure modes](figures/topological_waves.png)

Two waves carry their energy along the equator of the Earth in one direction only, eastward. One of them, the Kelvin wave, plays a part in El Niño. No small change can remove them, because their number is an integer: the Coriolis force changes its sign at the equator, and the bands of ordinary waves on both sides carry Chern numbers that differ by two ([Delplace and others 2017](https://arxiv.org/abs/1702.07583)). In a star the same happens between waves driven by buoyancy and by pressure: one mode changes sides ([Leclerc and others 2022](https://arxiv.org/abs/2210.02783)). `monopole_charges` computes the integer from the waves of a uniform medium; `waves_at_frequency` and `topological_mode` count the waves in the real one, without using it. The two agree for the four profiles and the five model stars that were tried.

#### Testing the symmetric dark energy

![Difference of chi-square from the cosmological constant against the share of the symmetric exponential in the potential, for three supernova samples, without and with the microwave background](figures/symmetric_dark_energy.png)

The horizontal axis goes from a cosmological constant (f = 0) to the pure symmetric potential (f = 1); below zero the fit is better than that of the cosmological constant. With DESI DR2 distances and supernovae alone (left) the answer depends on the supernova sample. A prior on three numbers of the microwave background (right) decides it: the pure symmetric potential has as many free parameters as the cosmological constant and fits worse with every sample, by 4 to 20 in χ². **The data speak against the most symmetric potential**, how strongly depends on the sample. The best mixture gains 2.5 to 3.8 for one more parameter, or 8.7 with the Dark Energy Survey sample before its new calibration (DES-SN5YR, not in the figure); the w0-wa model gains 7.6 to 18.0, for two. (One of the three numbers is printed with the neutrinos in it, which was noticed later. Without them the mixture gains 2.9 to 4.2, or 9.4, and w0-wa 6.9 to 17.3; [details](plan/active/cosmic-limits/DATA_PROVENANCE.md).)

Three numbers are a compression, and dark energy also slows the growth of structure. Both were tested:

![Left: difference of chi-square from the cosmological constant for three models with the full Planck spectra. Right: measured growth of structure at six redshifts, with the curves of the cosmological constant and of the pure exponential, which lies lower](figures/dark_energy_growth.png)

With 613 numbers from the Planck 2018 spectra in place of three, the pure exponential is worse than the cosmological constant by 5 to 21 in χ². It also predicts 7% less growth (f σ₈ at redshift 0.5) than the cosmological constant does, and six measurements of the Sloan Digital Sky Survey prefer the latter: with them the gap widens from 21 to 24. The best mixture gains 2.3 to 3.5 (8.3 with DES-SN5YR), w0-wa 9 to 15 (19).

A best fit is not a probability. Integrated over the other parameters, the data prefer the cosmological constant to the pure exponential by 9 to 1 (Union3), 11 to 1 (DES-SN5YR) and more than 24 000 to 1 (Pantheon+, DES-Dovekie). So two of the four samples exclude it and two only disfavour it. The mixture is preferred to the cosmological constant by less than 3 to 1, or 21 to 1 with DES-SN5YR. Record: [posterior.json](projects/dark_energy/posterior.json).

The calculation was checked from outside. For the DESI data alone it returns the published Ωm = 0.2975 and h r_d = 101.54 Mpc; its gains for w0-wa agree with five published values within 0.1; its χ² agrees with the code Cobaya within 10⁻⁸ at 40 points. The Planck likelihood returns four published reference values to 10⁻¹⁰, and a fit to the microwave background alone returns the published parameters within 0.2σ. Records: [symmetric_result.json](projects/dark_energy/symmetric_result.json), [spectra_result.json](projects/dark_energy/spectra_result.json), [cobaya_comparison.json](projects/dark_energy/cobaya_comparison.json).

#### All dark energies at once

![Improvement of the fit over a cosmological constant against the lowest equation of state that is allowed, for four combinations of data; stars mark where the usual formula with two parameters is reached](figures/dark_energy_floor.png)

Every fit above assumes a formula for the dark energy. `kozmos.limits` does without one: it searches over *all* expansion histories whose equation of state w stays between two limits, and returns the best one together with a proof that none is better. That is possible because these histories form a convex set in the variable 1/H, exactly if matter and radiation keep to the same limits, and because finitely many data reduce the set to finitely many numbers without loss. Neither statement was found in the literature; both are short, and nobody has refereed them yet.

The figure shows what the freedom to go below w = −1 buys. At w = −1, the limit for a canonical scalar field, no history gains more than 0.7 in χ² over the cosmological constant with DESI and the microwave background, and 7.1 to 8.8 with supernovae. [Hauptmann (2026)](https://www.researchgate.net/publication/416480466) had found the same numbers on ever finer grids. The stars mark the usual formula w₀ + wₐ z/(1+z). It needs w ≈ −1.5 at high redshift; with supernovae a dark energy that never falls below −1.03 does as well.

![Mean equation of state in four ranges of redshift for three supernova samples: wide ranges for all histories, nearly as wide limits for any method, and the much smaller errors of the usual formula](figures/dark_energy_atlas.png)

Because the set is convex, one can also compute what *no* analysis of these data can know. The errors that the formula quotes for the mean of w in a range of redshift (orange) are three to eight times smaller than any method can reach that is right for all histories (green). The difference is supplied by the formula, not by the data. And if the universe were the one that the formula prefers, its closest twin with a scalar field would lie only 1.3 to 1.8 standard deviations away. Better supernovae would hardly change that. An expansion rate near redshift 1.7 would, if it were known to a quarter of a per cent.

What speaks for w < −1 was tested by taking the data apart:

![Difference of chi-square between the best scalar field and the best fit with the usual formula, for eight variations of the data: with three numbers of the microwave background it is small and vanishes in a slightly open universe; with the Planck spectra it grows, and shrinks again if the smoothing of the peaks is free](figures/dark_energy_preference.png)

With three numbers for the microwave background it needs the matter density, the galaxies at redshift 0.71 and a flat space. With the full Planck 2018 spectra, the lensing and the growth of structure the case gets stronger: chance does this in 1 to 4% of the cases in a universe with a cosmological constant, and in at most 4% (without supernovae) or 10 to 28% (with them) in any universe without a phantom phase. Most of the increase comes with an old puzzle: the peaks in the 2018 spectra are smoother than they should be. If the strength of the smoothing is left free, it goes away again. For the usual formula this was known ([Park and others 2025](https://arxiv.org/abs/2410.13627), [Peng & Piao 2025](https://arxiv.org/abs/2502.04641)); here it holds against every scalar field.

A dark energy that changes at all needs the supernovae below redshift 0.1: with the Dark Energy Survey sample its gain falls from 8.8 to 0.5 in χ² without them.

The symmetric potential above is a special case, and distances cannot see its symmetry: the closest symmetric universe to a potential of the same shape without it is a tenth of a standard deviation away. Paper, supplement and a critical report on both: [papers/cosmic_limits](papers/cosmic_limits/README.md). Proofs, failed attempts and limits of the study: [plan/active/cosmic-limits](plan/active/cosmic-limits/README.md).

#### Counting light rings

![A vector field around a rotating black hole with one light ring of charge minus one, and around a horizonless star with two light rings of charges plus one and minus one](figures/light_ring_charge.png)

Light can circle a compact object on a closed orbit, a light ring. Each ring has a topological charge: the number of turns that a vector field makes around it. In a stationary, axisymmetric, asymptotically flat spacetime the total is −1 for a non-extremal black hole and 0 for a star without a horizon, counted for one direction of travel ([Cunha & Herdeiro 2020](https://arxiv.org/abs/2003.06445), [Cunha, Berti & Herdeiro 2017](https://arxiv.org/abs/1708.04211)). A star that is compact enough to have one ring therefore has a second one, and one of the two is stable if the matter obeys the null energy condition. `find_light_rings` finds the rings and their charges for a metric that you write as a function.

Black holes themselves can be counted like this. All black holes of one temperature are zeros of a vector field, and their winding numbers add up to −1 without charge and rotation, to 0 with either of them, and to 1 with charge in a universe with a negative cosmological constant, at every temperature ([Wei, Liu & Mann 2022](https://arxiv.org/abs/2208.01932)). `thermodynamic_states` returns them all, stable ones and unstable ones.

#### The cosmic web in integers

![Slices through the density before and after gravity has moved the matter, and the numbers of islands, tunnels and cavities against the filled part of the volume](figures/cosmic_web.png)

Islands, tunnels and cavities of the densest part of the volume, before and after gravity has moved the matter (Zel'dovich approximation, eight boxes of 256 Mpc). Before, dense and empty regions are alike: each connects through the whole box when it fills 9 to 10% of the volume. After, 2% is enough for the dense regions, and the empty ones need 33%: filaments connect, voids are walled off. The Betti numbers agree with GUDHI on 240 random regions.

`persistence_diagram` follows every island, tunnel and cavity through all densities at once and returns where it appears and where it vanishes, and the levels at which the region begins to wind around the box. It agrees with GUDHI on 180 random fields and takes 5 seconds for 128³ cells.

Our percolation thresholds of Gaussian fields first came out 0.09 to 0.20 σ below the published ones. The cause is a definition. In a finite box a region can be as long as the box, or wind around it in one, two or three directions, and these four thresholds differ by up to 0.3 σ. The first one gives the published numbers (the paper does not say which it uses): 1.54, 1.37, 1.26 against 1.6, 1.4, 1.3, each ± 0.1, for spectra kⁿ with n = −2, −1, 0. Record: [percolation.json](projects/galaxies/percolation.json).

#### Why galaxies spin

![Distribution of the spin parameter of 1651 proto-galaxies compared with haloes in simulations, and the preference of the spin for the middle axis of the tide](figures/galaxy_spin.png)

A force that is the same in all directions cannot turn anything; the tide of the surroundings is not the same in all directions. For 1651 regions that hold the mass of a galaxy with its halo, the tidal formula gives the direction of the directly summed angular momentum to 5° (median), and the spin prefers the middle axis of the tide. The amount is too large: the median spin parameter is 0.065 where simulated haloes have 0.035, with twice their scatter. Linear theory is stretched to its limit here, and the regions around low peaks are more elongated than what really collapses. Record: [web_and_spin.json](projects/galaxies/web_and_spin.json).

So the collapse itself was computed: nine boxes of the universe, each with two million particles that move under their own gravity from redshift 50 to today.

![Left: angular momentum of the matter of a halo against the age of the universe, growing in proportion to time at first and constant later, for two simulations here and a published one. Right: distribution of the spin parameter of 379 haloes, with the published distribution and the wider one from tides alone](figures/halo_spin.png)

Now the amount is right: 379 haloes have the median spin 0.0350 ± 0.0014, the published value is 0.035 ± 0.005. Left: the matter that forms a halo today gains its spin in proportion to time, as the tidal formula says, until about a third of the present age of the universe. Then it collapses, the tide has less to hold on to, and the growth ends.

Two things did not agree at first. The spins scattered more than the published ones, with more slow haloes (0.64 ± 0.02 in ln λ against 0.50 ± 0.03), and the angular momenta grew too little. To find out why, the same boxes were followed with a second program, whose forces are fine down to the resolution of the papers, and every suspected cause was changed alone:

![Left: angular momentum of the matter of a halo against the age of the universe for two strengths of the fluctuations and two force resolutions; only the combination of fine forces with the higher strength meets the published points. Right: the scatter of the spin falls from 0.65 to 0.49 when unbound particles, particle noise and recent mergers are left out, into the range of two published values](figures/spin_comparison.png)

Left: the growth needs two changes at once, fine forces and a higher strength of the density fluctuations, σ₈. The paper with the diamonds, [Porciani and others (2002)](https://arxiv.org/abs/astro-ph/0105123), prints 0.51; [papers on a simulation](https://arxiv.org/abs/astro-ph/9805283) with the same box and particles give 0.60. With 0.60 and fine forces the medians lie within 4% of the diamonds; with the higher strength alone they are up to 13% off, with the finer forces alone up to 21%. Right: the scatter of 913 haloes with eight times more particles. The forces make no difference to it. It shrinks when one leaves out particles that only pass through, removes the noise that a finite number of particles adds, and leaves out haloes that have just swallowed another. After the second step it is 0.54 ± 0.01, where [Macciò and others (2007)](https://arxiv.org/abs/astro-ph/0608157), who remove the noise too, have 0.55 ± 0.01. Record: [spin_comparison.json](projects/galaxies/spin_comparison.json); all six comparisons that failed at first, and what became of them, are in the [plan document](plan/active/symmetry-topology/README.md#why-some-comparisons-did-not-agree).

The size of a disc follows from the spin: with 5% of the mass of a halo of 163 km/s in the disc, a spin of 0.035 gives a scale length of 3.3 kpc. Record: [halo_spin.json](projects/galaxies/halo_spin.json).


### Stars and gas

<p>
<img src="figures/lane_emden.png" width="49%" alt="Solutions of the Lane-Emden equation for polytropic indices n = 0, 1, 1.5 and 3">
<img src="figures/mass_functions.png" width="49%" alt="Salpeter, Kroupa and Chabrier initial mass functions">
</p>

On the left, polytropic stellar models: the larger the index, the more the star is concentrated at the center (for n = 3 the central density is 54 times the mean). On the right, three initial mass functions, normalized to the same total number over the range 0.1-50 solar masses: above 1 solar mass their slopes are the same; below it Salpeter predicts many more small stars.

<img src="figures/jeans_mass.png" width="62%" alt="Dependence of the Jeans mass on gas density, for 10, 20 and 50 kelvin">

The smallest mass a gas cloud needs to collapse under its own gravity. At a temperature of 10 K and a particle density of 10⁴ per cubic centimeter it is about 3 solar masses.

## From real observations

The same rule covers the observing side: archive access, FITS files, image reduction, photometry and astrometry, each tested on real data.

### Star catalog: the Sun's neighborhood with Gaia

![Gaia DR3 Hertzsprung-Russell diagram: 31,298 stars within 50 parsecs; main sequence, white dwarf sequence and giant branch](figures/hr_diagram.png)

The 31,298 stars within 50 parsecs of the Sun gather on the main sequence, the white dwarf sequence and the giant branch. The catalog is downloaded from Gaia DR3 with a TAP client we wrote ourselves (parallax signal-to-noise ratio > 20, RUWE < 1.4). Gaia saturates on very bright stars, so the brightest stars are missing from the sample.

### The same field, three wavelengths: optical and infrared

![Optical, near-infrared and mid-infrared images of the Flame Nebula; detected source counts 17, 132 and 15](figures/optical_infrared.png)

In the Flame Nebula (NGC 2024), dust hides the stars in visible light; at 2 µm the number of sources detected in the same field rises from 17 to 132. At 12 µm the emission of the heated dust itself is visible; in the brick-colored region in the middle, 10,247 pixels carry no data (NaN in the FITS file). The WISE Explanatory Supplement (section I.4.c.vii) gives the reason: saturated pixels are masked in single exposures and do not enter the Atlas image; bright regions above the saturation limit become NaN, and these gaps are typically seen at the peak of the emission. The gap here is also in the middle of the brightest emission. The images are downloaded from NASA SkyView and read with our own FITS reader; the background map and source detection are done with `kozmos.photometry`.

<img src="figures/flame_nebula_jhk.png" width="360" alt="Color composite of the Flame Nebula from the 2MASS J, H and K bands; young star cluster reddened inside the dust lane">

A color-preserving composite of the same field from the 2MASS J, H and K bands (Lupton et al. 2004 stretch). The red stars inside the dust lane are much brighter in the K band than in the J band; this is consistent with the reddening of light that comes through the dust.

### Validation on a real image: against the 2MASS catalog

![Left: fraction of sources detected as a function of K magnitude, for catalog stars and artificial stars; right: difference between detected positions and catalog positions](figures/real_image_validation.png)

Source detection, the WCS transform and catalog matching were tested against the 2MASS Point Source Catalog on the 2MASS K image of the same field (1 arcsec/pixel) ([real_image_validation.py](examples/real_image_validation.py), record: [real_image_validation.json](figures/real_image_validation.json)):

- Of the 61 catalog stars in the range K = 7-11, 59 were found; of the artificial stars added to the image, at least 94% were recovered for K ≤ 12 and 51% at K = 14.
- 85% of the 281 detected sources have a catalog counterpart within 2 arcseconds; some of the rest are bright knots of the nebula.
- The median position difference is 0.16 arcsec in right ascension and 0.03 arcsec in declination; the scatter is 0.14 and 0.13 arcsec on the two axes. The residuals gather in two clumps; the cause was not investigated (resampling by SkyView is likely).
- The scatter of the zero point between the aperture magnitude and the catalog K magnitude is 0.021 mag over 40 isolated stars.

The step that separates overlapping sources was added during this test: without deblending, 84% of the bright artificial stars were found. On the same image, the WCS in the header was deliberately corrupted (0.4° rotation, 0.4% scale, shifts of 18 and 14 pixels) and re-solved from the catalog using only the detected sources: the largest position error fell from 25.8 arcsec to 0.43 arcsec (246 stars). Because the catalog was produced from the data of the same survey, this test measures the code, not 2MASS itself. A blind solution by triangle matching, with no use of the header at all, reached the same result: 24 pairs were assigned, the solution with 246 stars differed from the header WCS by at most 0.43 arcsec; the scale found was 0.9998 arcsec/pixel (1 in the header).

### Reduction with real raw data

![Cosmic-ray cleaning on a Hubble STIS frame: first exposure, cleaned first exposure and second exposure](figures/cosmic_rays_real_data.png)

Cosmic-ray cleaning was tested on two Hubble STIS observations; each file holds two consecutive exposures with the same orientation. Because cosmic rays fall on different pixels in the two exposures, the difference of the exposures gives an independent criterion ([cosmic_rays_real_data.py](examples/cosmic_rays_real_data.py)):

| Field | Pixels above 6σ in the difference | Found | Found above 20σ | Purity | Deviation before and after cleaning |
|---|---|---|---|---|---|
| M5 globular cluster (crowded with stars) | 7081 | 77% | 97% | 91% | 29σ, 1.0σ |
| Abell 1795 galaxy cluster (sparse, diffuse sources) | 14059 | 84% | 98% | 97% | 39σ, 0.8σ |

Purity is the fraction of flagged pixels that are adjacent to a real cosmic ray. The step that applies a low threshold to the neighbors of flagged pixels was added during this test; without it, completeness was 60% and 66%. The f_lim = 5 that the source paper recommends for undersampled data gave lower completeness than f_lim = 2 in these two fields (64% and 72%).

![Reduction of ESO SOFI Ks frames: raw frame, sky-subtracted frame and stack of 16 frames](figures/infrared_reduction.png)

The infrared reduction was run end to end on two raw Ks sequences from ESO NTT/SOFI, with the dome flat of the same night ([infrared_reduction.py](examples/infrared_reduction.py)):

<details>
<summary>Numbers of the infrared reduction: two fields, astrometry, zero points</summary>

| | SN 2011bm field (sparse) | SN 2005at field (rich, the galaxy fills the field) |
|---|---|---|
| Number of frames and duration | 16 frames, 28 minutes | 32 frames, 53 minutes |
| Large-scale residual (ADU) | 156 → 0.8 | 159 → 4.6 |
| Pixel noise (ADU) | 251 → 7.2 | 260 → 9.9 |
| Offset vs. header command difference (pixels) | 0.7 | 3.1 |
| 2MASS stars in the field, detected | 5, 5 | 48, 33 |
| Astrometry residual (arcsec) | 0.45 | 0.47 |
| Zero point (point sources) | 1 star: 24.02 | 10 stars: 24.23, scatter 0.065 mag |
| Blind solution, with the 2MASS catalog | rejected (few common stars) | same as the solution started from the header |
| Astrometry with Gaia DR3 | 10 stars, 0.17″ residual | 123 stars, 0.29″ residual |
| Blind solution, with Gaia DR3 | 8 stars, 0.16″; at most 0.81″ from the solution started from the header | 122 stars; at most 0.004″ from the solution started from the header |

In the rich field, the zero-point scatter (0.065 mag) is below the median catalog uncertainty of the 2MASS stars used (0.10 mag). Only point sources enter the zero point: the 2MASS Point Source Catalog also contains compact galaxies, and a fixed aperture underestimates their flux; in the rich field, 4 of 14 candidates were rejected for this reason (the scatter without the filter was 0.094 mag).

The flat field was built with the dome flat recipe of the SOFI User Manual (section 5.2.5: shading correction with masked frames). The flux scatter of the same star across frames is 3.1% without a flat, 2.7% with a simple flat, and 2.9% with the special flat (15 stars; 1.8% expected from background noise alone). By this measure the special flat did not do better than the simple flat; the ratio of the two differs by only 0.3% between the two halves of the sequence. In these sequences the static sky model gave less noise than the dynamic model. When the galaxy fills the field, the large-scale residual stays higher (4.5 ADU): an object larger than the dither step leaks into the model.

In the sparse field, 2MASS is not enough: the fully covered region holds only 5 catalog stars. The astrometry was set up with Gaia DR3 (positions were moved to the epoch of observation with proper motion); the blind solution also succeeded with Gaia, while with 2MASS it produced a wrong solution that was rejected in the verification step. In photometry there were two candidates, and their zero points were 0.77 mag apart. The deviant candidate is not a point source: the flux ratio of its narrow aperture to its wide aperture is 0.27, against a median of 0.78 for the Gaia stars in the field; that is, it is a galaxy, and the aperture misses most of its flux. Because a calibration cannot be made with the single remaining star, the standard star sequences of the same nights were also downloaded from the archive and reduced (fields FS14 and FS24; the calibrators are the 2MASS stars in the frames). The four independent zero points, reduced to per second and to a 10-pixel aperture:

| Field | Night | Airmass | Stars | Zero point (mag) |
|---|---|---|---|---|
| FS14 standard field | 13/14 March | 1.19 | 17 | 22.16 (scatter 0.051) |
| SN 2005at | 13/14 March | 1.45 | 10 | 22.18 |
| FS24 standard field | 14/15 March | 1.44 | 2 | 22.10 |
| SN 2011bm (sparse field) | 14/15 March | 1.70 | 1 | 22.13 |

The four values fit in a range of 0.08 mag. The single star of the sparse field differs by 0.04 mag from the standard field of the same night and by 0.03 mag from the 17-star standard field of the other night; the catalog uncertainty of the star is 0.06 mag. The rule that the per-second reduction rests on was read from the manual: the counts in the raw file correspond to a single DIT (NDIT is the mean of the sub-exposures). Extinction was measured within the sequence: in the SN 2005at sequence, the relative magnitude of 15 bright stars changes with airmass (1.33-1.45) with a slope of 0.10 ± 0.04 mag/airmass (32 frames, residual 0.008 mag per frame). This slope cannot separate extinction from a drift in transparency, and the range is narrow. When the four zero points are reduced to airmass 1 with this slope, the range changes from 0.08 mag to 0.09 mag; that is, the correction does not improve the agreement of the values. The slope could not be measured in the sparse sequence (a single star of sufficient brightness). The zero point recommended for the sparse field is therefore not its own single star but the common level of the four values; the FS24 field has only 2 calibrator stars; when the threshold on the 2MASS uncertainty is relaxed to 0.10 mag the number rises to 7, but the scatter grows to 0.15 mag and the value drops by 0.11 mag (faint stars are noisy in the 6-second total exposure), so the strict selection was kept. In the ESO archive, no Ks standard sequence other than these two exists in the two weeks around the observation epoch.

Of the reduction steps in the manual, the cross talk correction and the illumination correction were not applied. Cross-hatched residual patterns remain in a single sky-subtracted frame; the cause was not investigated.

</details>

### Bright stars: sky map

![Sky map in galactic coordinates of the 9096 stars in the Bright Star Catalogue; concentration along the Milky Way plane](figures/sky_map.png)

The 9096 stars of the Bright Star Catalogue (5th edition) that carry a position and a magnitude, in galactic coordinates. 47% of the stars lie in the band of ±20° of galactic latitude; for a uniform distribution this fraction would be 34%. The naked-eye stars on which Gaia saturates come from this catalog.

## What is included

**Observing and data**

- `archives`: TAP client, Gaia DR3 star samples and cone search (epoch transfer with proper motion), 2MASS point source cone search, Bright Star Catalogue, SkyView image cutouts (DSS2, 2MASS, WISE), Pantheon+ data, the equations of the SH0ES distance ladder, the spectra of the microwave background from Planck 2018, ACT DR6 and SPT-3G, DESI DR2 distances and the supernova samples Union3, DES-SN5YR and DES-Dovekie; every download is recorded with a SHA-256 digest, and transient network errors are retried
- `io`: FITS reader and writer (from the FITS 4.0 standard); primary unit, image extensions, binary table extensions (all column types, variable-length arrays, scaling and nulls) and ESO HIERARCH header cards
- `observing`: target visibility and airmass (with precession and atmospheric refraction), CCD signal model, synthetic raw frame, signal-to-noise ratio
- `reduction`: frame combining with sigma clipping, bias/dark/flat-field correction, gain and read-noise measurement, single-frame cosmic-ray cleaning (L.A.Cosmic), sky subtraction from dithered infrared frames
- `photometry`: background map, source detection and deblending of overlapping sources, aperture photometry, PSF-fitting photometry (Gaussian and Moffat profiles, simultaneous fits of blended groups)
- `astrometry`: FITS WCS pixel-to-sky transform (TAN projection with SIP distortion polynomials, reading and fitting), catalog cross-matching, astrometric solution from an approximate WCS (with outlier rejection) and without an initial WCS (triangle matching)
- `spectroscopy`: air and vacuum wavelengths, equivalent widths and line fits (Gaussian, Voigt), box and optimal (Horne) extraction, radial velocities by cross-correlation (Tonry & Davis)
- `visualization`: asinh stretch and color-preserving RGB composite
- `radiation`: magnitude systems, Planck function, 2MASS and WISE zero points
- `timeseries`: Lomb-Scargle periodogram

**Astrophysics**

- `black_holes`: Schwarzschild and Kerr radii, shadow size, accretion (Eddington, Bondi, thin disk), Hawking radiation, gravitational-wave frequency of merging binaries; Kerr circular orbits at any radius (energy, angular momentum, angular velocity), epicyclic and precession frequencies, frame dragging, horizon area, irreducible mass, surface gravity, temperature and entropy of a rotating hole, the area theorem for mergers; all black holes of one temperature with their heat capacities and winding numbers, with rotation, charge and a negative cosmological constant
- `relativity`: special relativity (boosts, velocity addition, Doppler shift and aberration, four-momentum); metrics (Minkowski, Schwarzschild, Schwarzschild-de Sitter, Reissner-Nordström, Kerr, FLRW, two horizon-penetrating forms); light rings and their topological charge for any stationary, axisymmetric metric; all Killing vectors, Killing tensors and Killing-Yano forms of a metric, and proofs in exact arithmetic that there are no others, for matter and for light; metrics that differ from Kerr's (Johannsen, Johannsen-Psaltis, Kerr-Sen, Simpson-Visser, Zipoy-Voorhees, Tomimatsu-Sato); mass and angular momentum inside any closed surface; Christoffel symbols and geodesic integration for any metric given as a function, Killing constants and a Killing-equation check; Riemann, Ricci and Einstein tensors and the Kretschmann scalar; perihelion advance, light deflection, Shapiro delay, geodetic precession
- `stars`: Lane-Emden polytropes, stellar scaling relations, Chandrasekhar mass, initial mass functions
- `star_formation`: Jeans and Bonnor-Ebert masses, free-fall time, virial parameter, Kennicutt-Schmidt law, Toomre Q; from any history of star formation to the mass of stars, the neutrinos of all supernovae and the reionization of the gas between the galaxies
- `cmb`: the spectra of the microwave background from the equations of the young universe, for any ionization history, primordial spectrum and dark energy; transfer functions, matter power spectrum, lensing potential, lensed spectra; sound horizon and redshifts of last scattering and drag
- `cosmology`: distance measures for w0-wa dark energy with curvature and radiation, Hubble diagram likelihood; equation of state, density parameters, deceleration parameter, onset of acceleration, age, big-rip time; linear growth factor, growth rate and growth index; quintessence (the autonomous system of the exponential potential with its fixed points, and a scalar field with any potential); the dark energy potential with the most Noether symmetries, in closed form; likelihoods for acoustic-scale and supernova distances and a microwave-background prior; sound horizon, drag and decoupling redshifts; likelihoods for the spectra of the microwave background and the growth of structure; linear power spectrum without oscillations; the distance ladder of Cepheids and supernovae as one system of equations, with a period-luminosity relation that is a line or any falling function; Gaussian random fields, tidal fields and Zel'dovich displacements; a particle-mesh N-body code
- `limits`: the set of all expansion histories with limits on the equation of state of dark energy, the best of them for given distances with a proof, the range of any property among those that fit, and what no analysis of the data can know; also for supernovae with a calibrated luminosity and for an early universe that is given by its sound horizon and matter density
- `galaxies`: number and clustering of dark haloes of any mass, Schechter functions and the stellar mass of a halo; angular momentum from tidal torques, spin parameters with their errors, haloes found by linking or by overdensity and cleaned of unbound particles, NFW haloes, potentials of galaxies, and the size and rotation curve of a disc that pulls its halo inwards
- `waves`: waves in rotating shallow water and along an equator; adiabatic oscillations of a star, with the mode that topology demands
- `ephemeris`: Kepler's equation and orbit relations

**Foundations**

- `mechanics`: for a Lagrangian given as a Python function: momenta, the Euler-Lagrange equations and their integration, the energy function, the action of a path; the Legendre transform to a Hamiltonian, Hamilton's equations and Poisson brackets; Noether charges, with a number that says by how much a transformation fails to be a symmetry (translations, rotations, boosts, time translation and scale transformations are built in); all point symmetries of a Lagrangian up to a polynomial order, velocity-dependent symmetries within a family you write down, and the Lie algebra they form; all integrals of motion that are polynomials in the momenta, and proofs that there are no others; integrators of any order derived from a discrete action, which conserve its Noether charges to rounding; leapfrog and fourth-order symplectic integrators; kinetic, potential and total energy, momentum, angular momentum and virial ratio of a particle system
- `geometry`: differential forms on any space (wedge product, exterior derivative, Hodge star, integrals over surfaces); connection and curvature from a moving frame, Euler and Pontryagin numbers
- `topology`: winding number, index of a zero and a census of the zeros of a vector field; Betti numbers, Euler characteristic and percolation through a periodic box for a region on a grid; persistence diagrams in one to three dimensions and the distances between them; Minkowski functionals and the density of critical points of a Gaussian field; Berry curvature, Chern numbers and the charge of a point where two bands touch

**Infrastructure**

- `core`: exact Taylor series of Python functions, in floating point and modulo a prime number, with linear algebra there; CODATA 2022 constants, IAU nominal values, angle arithmetic, quantities with dimension checking (`core.units`: `with_units` reads the unit from the suffix of each argument name, converts quantities given in other units and rejects a wrong dimension)
- `time`, `coordinates`: Julian date, leap seconds, sidereal time, galactic and horizontal transforms, IAU 2006 precession
- `statistics`: scatter of a sample without the errors of its values, linear fitting, MCMC with a convergence-driven stopping rule, convergence diagnostics, robust estimators
- `inversion`: a function from blurred and incomplete numbers about it: the largest and the smallest value of any linear property over all positive, monotone or single-peaked functions that fit, with a proof; limits with a guaranteed coverage; Tikhonov regularization, the method of Backus and Gilbert, resolution and degrees of freedom

## How the source rule works

```python
@source("Hogg1999", where="Eq. 15", status="read")
def comoving_distance_mpc(z, cosmology):
    """Compute the line-of-sight comoving distance.

    References
    ----------
    [Hogg1999] Eq. 15.

    Verification
    ------------
    tests/oracle/test_cosmology_oracle.py
    """
```

- `status="read"`: the equation was taken from the text of the source while the code was written (arXiv TeX file, standard document, source code).
- `status="pending"`: the equation was written in its known form and tested, but the text of the source has not yet been opened.

For every public function, a test checks that the record exists, that the key is defined in the [bibliography](bibliography/), that the docstring cites the same source, and that the test file it points to exists. The entries in the bibliography are also tested: [bibliography/verify.py](bibliography/verify.py) queries every DOI at Crossref and every arXiv identifier at arXiv.

A source says where an equation comes from, not that the function gets it right. That is the second layer: [claims/](claims/README.md) holds 54 statements of the kind "this function returns the published numbers, for these cases", each with one test, and [theories/](theories/README.md) holds 18 maps of assumptions. [YKN](https://github.com/ayberkdt/YKN) records the evidence for the claims and checks the maps in exact algebra: whether a result follows, which assumptions it needs, and whether the code computes it (47 functions). A [workflow](.github/workflows/claims.yml) runs it.

Opening the text of a source changed results. Nine of the things found while reading:

- The Kerr photon orbit formula in a review article, as printed, gives the retrograde orbit, not the prograde one.
- The two common definitions of the Jeans mass differ by a factor of 4π/3; the function offers both by name.
- The mass coefficient column of the polytrope table in one source agrees with the standard definition only for n = 3.
- A set of lecture notes prints the curvature invariant of the Schwarzschild metric as 12 G²M²/r⁶; the value is 48 G²M²/r⁶, which the curvature module computes from the metric and a second source confirms.
- A review of galaxy spin prints the formula for the tidal torque with the wrong sign; direct sums over the displaced matter show it.
- A review of symmetries in cosmology lists three symmetries for the special exponential potential; there are six.
- A paper that tests spacetimes for symmetries prints two of its metrics with a wrong sign, power or factor; only the corrected ones solve the field equations it names. One of the 52 numbers in its tables is two where it should be four.
- A paper on the oscillations of stars prints two coefficients of its example wrongly, 7/3 for 7/2 and 2/3 for 2/5; its own definitions give the right ones, checked in exact algebra.
- A paper on the halo of the Milky Way states a circular velocity of 229 km/s at the Sun; its formula and parameters give 224.

The details are in [plan/active/library/04_physics/08_black_holes_stars_and_star_formation.md](plan/active/library/04_physics/08_black_holes_stars_and_star_formation.md) and [plan/active/symmetry-topology/README.md](plan/active/symmetry-topology/README.md).

## Is it right?

![Sixteen predictions of the library next to the measurements, as differences in standard deviations: fourteen lie within two; the lithium of old stars at 12.7 and the Hubble constant at 5 do not](figures/agreement.png)

Tests are written by the people who wrote the code, and they can be wrong in the same way. So three questions are put to the library from outside, by programs, with the answers in numbers: [verification/](verification/README.md).

- **Does it agree with nature?** Sixteen predictions, from the perihelion of Mercury to the speed of the Sun around the Milky Way, next to what was measured, with nothing adjusted. Fourteen agree within two standard deviations. The other two are open questions of physics: the lithium of old stars and the Hubble constant.
- **Do the errors fall as fast as the methods promise?** For all sixteen solvers, from the leapfrog to the spectra of the microwave background.
- **Would a mistake be noticed?** A program planted errors in the code by lot, one at a time: a sign lost, a digit changed, `sin` in place of `cos`. After two rounds of improvement the tests noticed 356 of 368 that were drawn afterwards, 97 %. What they missed got a test, and reading why it was missed led to real defects: a class of functions that was too small, a motion that could not start from rest, a dark energy that turned the microwave background into nonsense if it appeared suddenly. They are listed there.

## Installation and usage

Python 3.12 or later is required.

```
pip install -e ".[verification,dev,plotting]"
pytest -m "not network"
```

`ykn test tests/claims` shows the claims and `ykn check --offline` checks them and the theories, if YKN is installed: `pip install git+https://github.com/ayberkdt/YKN`. The tests against CAMB, GUDHI and scikit-image need `pip install -e ".[oracles]"` and run with `pytest -m oracle_heavy`; without these codes they are skipped. On GitHub they are a separate workflow that is started by hand.

To reproduce the figures (the scripts download the data themselves):

```
python projects/hubble/hubble_analysis.py     # about 30 minutes; runs until the chain has converged
python projects/hubble/hubble_figure.py
python examples/hr_diagram.py
python examples/optical_infrared.py
python examples/physics_gallery.py
python examples/relativity_gallery.py      # banner, orbits, energy conservation, quintessence, dark energy; about 3 minutes
python examples/microwave_background.py    # about 1 minute
python examples/three_telescopes.py        # about 3 minutes, no figure
python projects/dark_energy/wcdm_analysis.py   # about 3 minutes
python projects/dark_energy/symmetric_analysis.py    # about 6 minutes
python projects/dark_energy/spectra_analysis.py      # about 20 minutes; needs CAMB: pip install -e ".[oracles]"
python projects/dark_energy/posterior.py             # about 15 minutes; after symmetric_analysis.py
python projects/hubble_constant/joint.py             # about half a day on two processors; the other scripts take minutes, simulate.py half an hour
python projects/star_formation_history/limits.py     # about 20 minutes
python projects/galaxies/web_and_spin.py             # about 5 minutes
python projects/galaxies/percolation.py              # about 40 minutes
python projects/galaxies/third_integral.py           # about 6 minutes
python projects/galaxies/halo_spin.py                # about an hour: nine N-body simulations, 3 GB of memory
python projects/galaxies/spin_comparison.py data/interim/halo_spin   # about two hours, 6 GB of memory; needs a C compiler
python projects/black_holes/carter_constant_survey.py    # about 1 minute
python projects/hidden_symmetry/proofs.py            # about 10 minutes
python examples/symmetry_topology_gallery.py         # reads the records of the scripts above
python examples/sky_map.py
python examples/real_image_validation.py
python examples/cosmic_rays_real_data.py
python examples/infrared_reduction.py      # the SOFI frames must be downloaded and unpacked first: examples/eso_sofi_frames.txt
python projects/hubble/h0_uncertainty_check.py
```

The figures in the repository were produced with a local figure-audit tool (`datawiz`); the tool is not in this repository. If the tool is not installed, the scripts draw the same data with plain matplotlib ([examples/_plotting.py](examples/_plotting.py)); the appearance then differs from the figures in the repository. The figures of the sections on the microwave background, the Hubble constant, star formation, and symmetry and topology were drawn this way.

## Limits

- The newly written physics modules were tested with their own tests, closed-form solutions and the numbers in the sources. A comparison with an independent library exists in the time, coordinates, cosmology, statistics, FITS, periodogram and topology modules, for the sound horizon and the power spectrum (CAMB) and for the distance likelihoods (Cobaya).
- The N-body module is a particle mesh for matter without pressure: gravity is too weak inside two cells, all particles take the same steps, and there is no gas. Haloes are resolved inside from about a thousand particles on. The program with finer forces ([projects/galaxies/tree_code/](projects/galaxies/tree_code/)) is written in C, belongs to one project and is not part of the library.
- Observation planning includes frame bias, precession and optional refraction; it has no nutation, aberration or UT1 − UTC difference. On 30 random targets the largest direction difference from astropy is 0.45 arcmin (26 arcmin in the calculation without precession). The refraction model is invalid below an altitude of about 5°.
- The FITS reader reads the primary unit, image extensions and binary tables. ASCII tables are not read and tile-compressed images are not decompressed. The binary-table reader was tested against astropy on written files and against hand-made files; no archive file with a binary table was at hand, so it has not been run on one.
- Source deblending separates pairs with a clear saddle between them: at a separation of 2 FWHM, 92-98% of the pairs with a flux ratio up to 2 are separated, and 14% at a ratio of 3 with the default setting. Aperture photometry underestimates by a few percent in narrow apertures.
- The WCS covers only the TAN projection, with optional SIP polynomials (agreement with astropy 5e-14 degrees; `fit_sip` holds the linear terms fixed and was tested on synthetic stars only). `fit_wcs` and `refine_wcs` return a linear solution and drop any SIP terms of the input. The blind astrometric solution works without knowing the scale, orientation or mirror image, but it asks for the catalog of the region the image covers (approximate sky position and field width); it is not an indexed solver that searches the whole sky, and it rejects the solution if it cannot find at least 8 common stars.
- The tests on real raw data rest on two STIS observations and two SOFI sequences; all are a single instrument and a single filter. The SOFI frames download as `.fits.Z` and our reader does not decompress them (`gzip -d` is needed). A separate dark is not subtracted (the sky model also contains the dark); the flat field is the special dome flat of the manual.
- Cosmic-ray cleaning against Astro-SCRAPPY 1.3.0 on the two STIS frames, same parameters and same truth ([figures/cosmic_rays_real_data.json](figures/cosmic_rays_real_data.json)): ours finds 77% and 84% of the true pixels, Astro-SCRAPPY 95% and 97% (both 97-98% above 20σ); ours takes 10-15 s per 1024 × 1024 frame, Astro-SCRAPPY 1-3 s. In the crowded M5 field ours flags 545 pixels that show no excess between the two exposures, Astro-SCRAPPY about 22,000; in the sparse field 353 against 1,424.
- PSF photometry uses analytic profiles only: on a real 2MASS image the Gaussian recovers the 1-FWHM aperture flux to 0.6% but the reduced χ² is 9, because the real PSF has wider wings. There is no empirical PSF and no comparison with another PSF-fitting code.
- The spectroscopy functions were tested on synthetic spectra and on the numbers printed in their sources, not on observed spectra. The cross-correlation error estimate of Tonry & Davis holds at a signal-to-noise ratio of about 20-50 and is 2-3 times too small above 100.
- Unit checking is opt-in (`with_units`); the library functions themselves still take plain numbers in the unit named by the suffix.
- The mechanics and relativity packages differentiate the user's function numerically. The default complex-step derivative is exact to rounding whatever the units, but needs a function that accepts complex numbers; one that does not (`abs`, `norm`, comparisons) is detected and refused. Second derivatives and `method="finite"` use finite differences that carry an error estimate and search the step over twenty-one decades; a result that the estimate does not support is refused (`DerivativePrecisionError`, `CurvaturePrecisionError`) rather than returned. Measured in SI units: a planet at 7.8e11 m 1e-16, an electron in a Coulomb field 1e-13, the curvature of a 1e9 solar mass black hole in metres 2e-13 at 4 M and 3e-10 at 1e4 M. Not detected: a non-analytic part whose derivative is below 2e-11 of the function value per unit of its argument, and structure a hundred times finer than the first step with an amplitude below 1e-10 of the function value. A curvature more than about twelve orders of magnitude below the connection terms is returned as zero with a warning. Lagrangians with a singular mass matrix (constraints) are not handled. The cost grows with the square of the number of coordinates (measured for two coordinates inside an integration: about 66 evaluations of the Lagrangian per acceleration with the complex step, about 860 with `method="finite"`), so the Lagrangian integrator is for a few degrees of freedom; N-body runs use the symplectic integrators. How these limits were found: [plan/archive/2026-11-26_library-audit/AUDIT_2026-11-26.md](plan/archive/2026-11-26_library-audit/AUDIT_2026-11-26.md).
- The advanced modules are tied to the foundations in [tests/unit/test_foundations_cross_check.py](tests/unit/test_foundations_cross_check.py): the geodesic equation equals the Euler-Lagrange equation of ½ g u u for the Kerr metric (1.9e-11), Killing constants equal Noether charges, the Kerr circular-orbit formulas satisfy the geodesic equation (residual 3e-17), the Klein-Gordon equation follows from the scalar-field Lagrangian, and a null geodesic of the FLRW metric reproduces the cosmological redshift (2e-12).
- Relativity: the geodesic integrator has no stopping condition at a horizon, and curvature loses accuracy far from the source (Ricci residual 1e-7 of the curvature scale at 30 gravitational radii). There is no Lense-Thirring precession formula, no ray tracing of images, and nothing beyond test particles (no perturbation theory, no numerical relativity). The angular momentum of Kerr circular orbits follows a printed closed form (Pugliese, Quevedo & Ruffini 2011); the energy is derived in this project from it and from the metric, and agrees with the energy printed in the same paper to 1.4e-14 on a grid of radii and spins. The epicyclic frequencies agree with the oscillations of an integrated, slightly perturbed geodesic to 4e-9 (radial) and 7e-6 (vertical); the precession frequencies are differences of the printed frequencies.
- Dark energy: growth assumes smooth dark energy and matter-dominated initial conditions (error 1e-6 when radiation is included). The growth-index approximation reproduces the growth factor to the accuracy Linder states (0.05% for ΛCDM) but the growth rate only to 0.6-1.1%. The big-rip formula of the source holds for a universe of dark energy alone and is 14% short for Ωm = 0.3, w = −1.5. Against astropy, distances agree to 8e-12 up to z = 10 and to 3e-12 at z = 1100 with radiation.
- Symmetry search: "no symmetry" means none that is a polynomial of the chosen order in the chosen coordinates. The harmonic oscillator has five point symmetries, and four of them contain sin and cos of the time and are not found. Close to a special parameter value the singular values do not separate and the function refuses to answer.
- Proofs in exact arithmetic: they exclude polynomials in the momenta up to the degree given, nothing else, and rest on the program being right. Checks from outside are the search in floating point (up to degree 7 or 8), the published proofs (up to 11) and the ranks printed in one of them; there is no second program for the higher degrees. A check from inside: a wrong equation would push the count below the number of products that are known to exist, 140 for a Kerr black hole at degree 12, and that never happens; a missing one could only raise it.
- Symmetric dark energy: the odds rest on the compressed prior for the microwave background, the fits also on its spectra; its lensing is not used. The field starts at rest. The four supernova samples share many supernovae, so their results must not be multiplied. `sound_horizon_mpc` agrees with CAMB to 2e-6; the power spectrum has no acoustic oscillations and differs from CAMB by up to 7%.
- Limits over all histories: background only, a flat universe, a dark energy that exchanges nothing with matter, and three numbers in place of the microwave background; the fits with its spectra are not proved to be the best. For the two main classes, w ≥ −1 and −1 ≤ w ≤ 1, the bounds are proved for all densities of baryons and matter; elsewhere the proof is for given densities, and the search over them is local. The theorems have not been refereed. More in [LIMITATIONS.md](plan/active/cosmic-limits/LIMITATIONS.md).
- Microwave background: flat universes and scalar perturbations only, so no curvature and no gravitational waves; linear lensing potential with Limber's approximation (1% low at L = 8, 10% at L = 2). The recombination follows the three-level equations with the usual corrections, not a multi-level atom. One lensed spectrum takes 9 seconds on one processor; the compiled codes are faster.
- Hubble constant without formulas: the best fits with a free ionization history or primordial spectrum come from a local search with one or two starting points and have no proof; only the bound for w ≥ −1 has one. Extra energy before recombination is not among the classes. "Any function" means any function on a grid. The strength of the lensing is a free number except where it says otherwise. The abundance of the light elements is not used; it speaks against an earlier recombination as well. More in [LIMITATIONS.md](plan/active/without-formulas/LIMITATIONS.md).
- Inverse problems: the unknown function is taken as constant within the cells of a grid that the user gives; `uncovered` tests a limit against functions with finer structure. The measurement must be linear in the function and its errors Gaussian.
- Star formation and haloes: the tables of rates and masses end in 2013. The number of haloes follows published fits to simulations, the best of them with an accuracy of 5%; the stellar mass of a halo has no scatter.
- Cosmic web and spin: the web is made with the Zel'dovich approximation; haloes come from boxes of 42 and 60 Mpc/h without gas, three per cosmology. The published fits for disc sizes are reproduced within the 15% their authors state, except for the lowest spin and disc mass together, where two independent solutions of ours differ from the fit by up to 38%.
- Waves: a star is a polytrope that does not rotate and has no magnetic field, its own gravity is held fixed (Cowling's approximation), and the ocean is one layer of water. No frequency was compared with an observed one.
- Persistence: homology modulo two; the program is NumPy and needs 5 seconds for a smooth field of 128³ cells, a minute and 2 GB for one of 256³; compiled programs are faster.
- Claims and theories: YKN shows that a test passes and that the algebra is right; it does not judge whether a test is a good one. It can compare 40 of the 282 formulas in docstrings with the code (none differs); most of the others use letters that the code does not have.
- SkyView cutouts are resampled images; photometric calibration needs the original archive data.

## Plan

The [plan/](plan/00_README.md) folder holds the design of the project: field survey, mathematics, physics, data science, architecture, roadmap and function inventory. The equations in the plan documents are at planning level; when a function is written, the equation is taken from its source.

## License

Copyright © 2026 Ayberk. All rights reserved; see the [LICENSE](LICENSE) file for details. The notice for the ERFA algorithms that some functions follow is in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). The data used by the analyses is not put in the repository; it is downloaded from its source at run time. Some of the figures are derived from DSS2, 2MASS, WISE, Gaia, Bright Star Catalogue, Pantheon+, SH0ES, Planck, ACT, SPT-3G, Union3, Union3.1, Dark Energy Survey, DESI, Hubble STIS and ESO SOFI data; the reservation of rights does not cover these figures. `optical_infrared.png`, which contains DSS data, is shared under CC BY-NC-SA 4.0, and Gaia data is licensed under CC BY-NC 3.0 IGO. The terms of each survey and the requested acknowledgement texts are in the same notice file.

This publication makes use of data products from the Two Micron All Sky Survey, which is a joint project of the University of Massachusetts and the Infrared Processing and Analysis Center/California Institute of Technology, funded by the National Aeronautics and Space Administration and the National Science Foundation. This publication makes use of data products from the Wide-field Infrared Survey Explorer, which is a joint project of the University of California, Los Angeles, and the Jet Propulsion Laboratory/California Institute of Technology, funded by the National Aeronautics and Space Administration. This research has made use of the NASA/IPAC Infrared Science Archive, which is funded by the National Aeronautics and Space Administration and operated by the California Institute of Technology. This research is based on observations made with the NASA/ESA Hubble Space Telescope obtained from the Space Telescope Science Institute, which is operated by the Association of Universities for Research in Astronomy, Inc., under NASA contract NAS5-26555. These observations are associated with programs 8310 and 7245. Based on observations collected at the European Southern Observatory under ESO programme 184.D-1152(F).
