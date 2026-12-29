# Rejected hypotheses

What was expected or tried and turned out wrong, including claims of novelty that had to be given up. Nothing here is deleted when a better version follows.

| Nr | Hypothesis | What refuted it | Consequence |
|---|---|---|---|
| R1 | An upper limit on $w$ always makes the set of histories non-convex, so that only $w \ge w_-$ can be treated with proofs | The second derivative: the limit is harmless as long as matter and radiation keep to it. Checked with averages of random histories | Theorem 1 (b); the class of scalar fields, $-1 \le w \le 1$, became the main one |
| R2 | The histories with $w \le -1$, $w \le -1/3$, and with radiation $-1 \le w \le 0$ are convex too | Theorem 1 (b), and explicit pairs whose average leaves the set, for $-1 \le w \le -0.2$ with matter and $-1 \le w \le 0$ with matter and radiation (`test_limits_that_exclude_a_known_component_are_not_convex`) | No certificate for "dark energy was always phantom" or "always accelerating" |
| R3 | The test of a phantom phase without a form of $w(z)$ is new | [Hauptmann2026] has it, with p-values | Not claimed; the comparison is part of the verification |
| R4 | The bound for scalar fields, 7 to 9 in chi-square, is new | The same preprint gives it from refined grids | Claimed is only the proof |
| R5 | Acoustic oscillations and supernovae without the microwave background can show $w < -1$ | Theorem 5: any matter density can be traded for dark energy with $w \ge -1$; the test is empty unless $H$ falls with redshift | All evidence for a phantom phase is evidence about the matter density |
| R6 | A class without a lower limit on $w$ is a sensible "model-independent" class | The mean of $w$ over a range is then unbounded wherever $1/H$ itself is not measured, and the certificate becomes loose | Classes have an explicit floor; $-3$ stands for "nearly free" |
| R7 | Better supernovae will decide whether dark energy was phantom | All supernova errors halved: the distance between the twins grows from 1.63 to 1.67 (DES-Dovekie) | Finding F8 |
| R8 | Four to six bins of $w$ are enough to let the data speak | With six parameters the best field gains 3.8 to 4.3 (Pantheon+), against 7.1 for all functions | Finding F2 |
| R9 | Distances can tell whether the potential has the Noether symmetries of [TsamparlisPaliathanasis2018] | The symmetric universe closest to a potential without the symmetry is at most 0.11 standard deviations away (slopes 0.3 to 3, DES-Dovekie) | Finding F9: symmetry is not visible in distances |
| R10 | $\omega_{bc}$ in the compressed prior of DESI is baryons plus dark matter, as printed | Table I of [Lemos2023]; noticed by [Hauptmann2026] | All fits were repeated with 0.14144; earlier numbers of this project (improvement of $w_0w_a$ by 8.1 without supernovae) belong to the printed value |
| R11 | An error in the magnitudes of nearby supernovae can imitate evolution, but not a phantom phase | The blind test: with a step of $-0.04$ to $-0.05$ mag below redshift 0.1 the phantom statistic was 7.2, 7.4, 7.6, 8.6 and 16.9, against a threshold of 7.8 | The false-alarm rate holds only as long as the errors are those of the covariance |
| R12 | The spectra of the microwave background add little to the three numbers as far as a phantom phase is concerned | `spectra.py`: $w_0w_a$ is better than every field by 8.5, 3.0, 6.3, 4.8 instead of 6.0, −0.2, 2.4, 1.2 | Finding F5; the statement that a phantom phase cannot be shown is limited to distances |
| R13 | The earlier fits of $w_0w_a$ to the spectra (`projects/dark_energy/spectra_analysis.py`) had reached their minimum | Started from the new solutions, the same program goes down by another 0.1 to 0.3 | Its gains of 9.1, 8.3 and 12.0 should be 9.5, 8.7 and 12.1; noted beside the table there |

## Failed calculations

* **Barrier method.** The first solver needed about 275 Newton steps for one minimum. Replaced by a primal-dual method (18 to 26 steps).
* **Slack variables** for the class with an upper limit: did not converge, dropped.
* **Rounding.** The lower bound of an early version lay $4\times10^{-15}$ *above* the known minimum of a test problem. A lower bound must not do that by any amount; an allowance for rounding was added, and `certificate.py` repeats the bound with interval arithmetic.
* **A wrong derivative at the edge.** Conditions violated by $10^{-9}$ returned nothing instead of a number; one fit then stopped at $+9.8$ instead of $-0.7$. Found because the result contradicted a member of the class that was known to be better.
* **Range of a property** by a search over a multiplier: minutes for one limit. The limit of chi-square became a condition of the convex problem (one second).
* **Conic solver** on 1200 steps without supernovae: Clarabel stopped without a solution in two of two versions of the problem; it works for 150, 300 and 600 steps, and for all grids with supernovae (`verify.json` records the failure).
* **A Boltzmann code and staircases.** With the equations of a fluid, CAMB returned a chi-square of 27 886 for the best field with Pantheon+: a sudden change of $w$ close to $-1$ makes them unstable. The PPF prescription is stable; where both work they differ by 0.05. The default correction for nonlinear growth did not finish for some histories and was replaced.
* **Like with like.** The first shares for the spectra compared a statistic for $-1 \le w \le 1$ with simulations for $w \ge -1$. Noticed before they were used; the simulations were repeated with the same class on both sides.
* **Simulations.** The first run (1000 universes for every truth) was stopped after six of twenty truths because it would have taken two hours more; the counts for the samples with supernovae were reduced to 400 before their results were looked at, except for one truth of Pantheon+. Its result, a share of 0.091 for the evolution and 0.416 for the phantom statistic, agrees with the second run.
