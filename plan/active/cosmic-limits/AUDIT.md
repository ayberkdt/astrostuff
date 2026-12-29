# Audit of the three repositories

What was there on 29 December 2026, what was used, and what was missing for the question at hand.

## astrostuff (`kozmos`), main at 6f8b7c0

**Used as it was.** Loaders of DESI DR2 and four supernova samples with checksums (`archives.distance_data`, `archives.pantheon`); sound horizon, drag epoch, radiation and neutrinos (`cosmology.early_universe`); distances for any expansion history (`cosmology.history`); the scalar field integrator (`cosmology.scalar_field`); the potential selected by Noether symmetries (`cosmology.noether_dark_energy`); the ensemble sampler (`statistics`). The earlier fits had been checked against Cobaya to $10^{-8}$ in chi-square and against five published values.

**Found on the way.** The third mean of the compressed microwave background is not what its label says ([DATA_PROVENANCE.md](DATA_PROVENANCE.md)). One test failed on macOS because the arithmetic of the processor rounds differently; it was repaired in a commit of its own.

**Missing.** All fits needed a formula for $w(z)$. There was no way to search over functions, no lower bound for a chi-square, nothing on limits that hold for every method. No Union3.1.

## uncertis, version 0.27.0 at 6016d1d

**Used.** Interval arithmetic with outward rounding (`numerics.verified`): the program that confirms the lower bounds rests on it. It is no dependency of `kozmos`, which keeps to NumPy and SciPy.

**Considered and not used.** `certify_minimum` proves global minima by dividing boxes; its own documentation says that two to five variables are typical, and there are about 70 here. This is why convexity had to be found first. The conic solver (`numerics.optimize.convex`) has linear, second-order and semidefinite cones; the conditions here need the power cone. The synthetic benchmark for dark energy (`inverse.benchmarks.cosmology`, experimental) has steps of $w$ in bins and neglects radiation: a good test of inversion methods, but a form.

**What uncertis could take over from here.** The limits of [Armstrong2018] for a convex class (`limits.information_limits`), and power cones.

## YKN at 3e4a728

**Used.** Five claims about the new functions with their cases and tests (`claims/limits.*`), and a map of the assumptions behind the lower limit of $w$ (`theories/phantom_phase.theory.toml`). The map says in exact algebra what is easily forgotten: if matter gives energy to dark energy, the density of the latter obeys $\dot\rho = -3H\dot\phi^2 + Q$ and may rise without a phantom.

**Not possible.** A claim in YKN is shown by a test for stated cases. The theorems of this project are statements for all histories; the claims cover their consequences for cases, not the theorems.

## Rules that were kept

Existing functions keep their behaviour. The new code is one package, `kozmos.limits` (four modules), one loader and one folder of scripts. Every public function has a source record, a page or an equation that was read, and tests against independent calculations. Nothing was pushed or merged.
