# Experiments

All scripts are in `projects/cosmic_limits/`, run from the root of the repository, and write one file in `results/` with the versions and the checksums of the library modules they used. Times are for two cores. The library itself is `kozmos.limits`.

| Nr | Script | Question | Fixed beforehand | Time | Record |
|---|---|---|---|---|---|
| E1 | `baseline.py` | Are the published fits of DESI DR2 recovered, posteriors included? | Priors of the source; seed 20261229 | 4 min | `baseline.json` |
| E2 | `price.py` | How much better than ΛCDM can a dark energy with $w \ge w_-$ be, for thirteen floors $w_-$ and six samples? With the proof for every number | Class, floors | 5 min | `price.json` |
| E3 | `atlas.py` | What is known about the mean of $w$ in six ranges, about $H$, the share of dark energy and the acceleration; how much could any method know? | Ranges at the DESI redshifts; levels 1 and 4 in chi-square | 20 min | `atlas.json` |
| E4 | `twins.py` | How far apart are a universe with a phantom phase and the closest one without? Is the twin a possible scalar field? | The preferred $w_0w_a$ universe of every sample, and the published ones | 5 min | `twins.json` |
| E5 | `design.py` | Which new measurement separates the twins best, and how precise must it be? | Error 0.5 %; 18 redshifts | 1 min | `design.json` |
| E6 | `calibration.py`, `calibration.py wide` | How often does chance produce the two statistics? Do the ranges cover the truth? How much does a free class gain by chance? | Five truths; seeds from 20261229 | 35 min | `calibration.json`, `calibration_wide.json` |
| E7 | `systematics.py` | Which assumption or data set carries the results? | List of variations in the script | 7 min | `systematics.json` |
| E8 | `blind.py` | Do the rules hold for 48 universes that nobody has seen? | Thresholds, before the first draw; truths sealed by a checksum | 3 min | `blind*.json`, `blind_data.npz` |
| E9 | `verify.py` | Do a conic solver on a grid, CAMB, a scan of the two densities and twice as many supernova nodes agree? How much do the tangents change? | Four grids | 2 min | `verify.json` |
| E10 | `representations.py` | How many parameters do steps, lines, splines and polynomials need? | 1 to 32 parameters | 2 min | `representations.json` |
| E11 | `spectrum.py` | How many combinations of $w(z)$ are measured, are they the same for all samples, which carry the evidence? | Measure $\int \delta w^2\, d\ln(1+z)$ | seconds | `spectrum.json` |
| E12 | `symmetry.py` | Can distances see the Noether symmetries of a potential? | Seven slopes | 1 min | `symmetry.json` |
| E13 | `certificate.py` | Does an independent program confirm the lower bounds with interval arithmetic, for all densities of baryons and matter at once? | Margin 0.001 in chi-square | 1 min | `certificates/*.json` |
| E14 | `spectra.py` | Do the answers survive if the Planck 2018 spectra, the reconstructed lensing and the growth rate take the place of the three numbers? Does the excess smoothing of the peaks matter? | Class of scalar fields; five combinations of data; 1000 simulations for two truths | 45 min | `spectra.json` |

`figures.py` draws the figures of the paper from these records and nothing else.

## Checkpoints

Each entry: question, hypothesis, method, evidence, result, uncertainty, limitation, next step.

**C1, after E1.** *Question:* can the published baseline be reproduced? *Hypothesis:* yes, within the rounding. *Method:* own forward model, ensemble sampler. *Evidence:* twelve means and twelve widths. *Result:* means within 0.13 of the published error, widths within 6 %, $\Delta\chi^2$ within 0.1. *Uncertainty:* the chains have about 40 autocorrelation times. *Limitation:* the microwave background enters as three numbers only. *Next:* the same data with the class.

**C2, after E2 and E13.** *Question:* what is the best that any scalar field can do? *Hypothesis:* a convex program finds it with a proof. *Method:* theorems 1, 2, 7. *Evidence:* gap below $10^{-7}$ for given densities; independent check with intervals for all densities, margin 0.001. *Result:* 0.70, 7.14, 7.21, 8.82 better than ΛCDM. *Uncertainty:* the bend of five functions that the proof replaces by tangents, a few hundredths. *Limitation:* background only. *Next:* what do these numbers say about the nature of dark energy?

**C3, after E4.** *Question:* could the data show a phantom phase if there was one? *Hypothesis:* unclear. *Method:* distance to the closest scalar field, theorem 6. *Result:* 1.3 to 1.8 standard deviations with supernovae, 2.6 without. *Uncertainty:* it depends on the universe that is assumed to be true; the published best fits give 1.9 to 2.4. *Limitation:* limits for tests that must be valid for every scalar field. *Next:* which measurement would change this (E5), and how much of the known accuracy survives without a form (E3)?

**C4, after E9 to E11.** *Question:* do the numbers depend on the method? *Method:* another solver, another grid, another code for the background, ordinary fits with up to 32 parameters. *Result:* agreement to 0.002 in chi-square; every form stays above the bound. *Next:* attempts to break the conclusions (E6, E7, E8).

**C5, after E6 and E7.** *Question:* what carries the preferences for evolution and for a phantom phase? *Hypothesis:* the matter density and one redshift; for evolution the supernovae. *Method:* simulated data; removal of every tracer; curvature; neutrinos; steps and drifts of the magnitudes. *Result:* the phantom phase rests on the matter density, on the galaxies at redshift 0.71 and on flatness, evolution on the supernovae below redshift 0.1. *Uncertainty:* shares from 400 to 1000 simulations, a few per cent of themselves near 0.05. *Limitation:* Union3.1 cannot be cut in redshift. *Next:* a test with sealed truths.

**C6, after E8.** *Question:* do the rules hold for unseen universes? *Hypothesis:* no false claim where the assumptions hold, and detections only where the distance from the closest field is large. *Result:* as expected; three false claims in twelve universes with a broken assumption, which refuted the expectation that errors of supernovae cannot imitate a phantom phase. *Limitation:* six universes per family. *Next:* the strongest objection of the critical report, the three numbers.

**C7, after E14.** *Question:* is the negative result on a phantom phase a statement about the data or about their compression? *Hypothesis:* the spectra add little. *Method:* CAMB with perturbations, linearized around every solution, the class solver on top. *Evidence:* the strength of the smoothing and the gain of $w_0w_a$ agree with published values; the linear approximation and CAMB agree at the solutions. *Result:* the hypothesis is wrong. The difference between $w_0w_a$ and every field grows to 8.3, 3.8, 6.2, 4.7, and falls to 5.2, 1.4, 3.4, 2.2 with a free smoothing. *Uncertainty:* a better field may exist; simulations in the linear approximation. *Limitation:* the release of 2018. *Next:* [NEXT_ACTIONS.md](NEXT_ACTIONS.md).
