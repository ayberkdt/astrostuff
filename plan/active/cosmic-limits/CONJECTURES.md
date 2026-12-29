# Conjectures

Every proposition that was tried, with its fate. Proofs are in [PROOFS_AND_COUNTEREXAMPLES.md](PROOFS_AND_COUNTEREXAMPLES.md), refuted ones also in [REJECTED_HYPOTHESES.md](REJECTED_HYPOTHESES.md). T1 to T7 are the directions named in the program.

| Direction | Conjecture | Status | Known before? |
|---|---|---|---|
| T7 | The histories with $w \ge -1$ form a convex set in $1/H$ | **proved** (theorem 1) | The pointwise inequality is [Sahni2008] and [Lewis2025]; its convexity was not found in the literature |
| T7 | An upper limit on $w$ always destroys convexity | **refuted**; it does so only if a known component exceeds the limit (theorem 1 b) | not found |
| T1 | For data at finitely many redshifts the class reduces to finitely many numbers without loss | **proved** (theorem 2) | Shape-restricted bands on a grid: [Genovese2009]. A reduction without a grid was not found |
| T1 | The bound on how alike two different histories can be is a convex minimum, hence certified | **proved** (theorems 1, 2, 7) | Certificates by duality are textbook knowledge [Boyd2004] |
| T2 | No estimator recovers $w$ at one redshift | **proved** (theorem 4 a) | That distances smear $w$ out is known since [Maor2001]; the statement for every estimator and every accuracy was not found, but its proof is short |
| T2 | The mean of $w$ over a range is limited by the square root of the error of the distances | **proved** (theorem 4 b) | An instance of Landau's inequality |
| T2 | Limits for the length of any valid confidence interval | **proved** (theorem 6 b) | Yes: [Armstrong2018] theorem 3.2. New is only the exact modulus for this class |
| T3 | The four supernova samples measure the same combinations of $w(z)$ | **supported numerically**: cosines of the principal angles between the best three modes at least 0.82 | The method is [Huterer2003] |
| T4 | Without the matter density from the early universe, distances cannot show that dark energy is phantom, unless $H$ falls with redshift | **proved** (theorem 5) | The dark degeneracy is [Kunz2009]; the empty test is noted by [Hauptmann2026]. The monotone chi-square for the class was not found |
| T5 | A step of the magnitudes at low redshift can imitate evolution, but not a phantom phase | **refuted** by the blind test: nearby supernovae that are brighter by 0.04 to 0.05 mag led to a wrong claim of a phantom phase in two of five universes | Calibration as the origin of the preference for evolution: [Efstathiou2025] |
| T5 | The excess smoothing of the Planck 2018 peaks works against every scalar field, not only against those written as $w_0w_a$ | **supported numerically**: a free strength of the smoothing lowers the difference between the best field and the best $w_0w_a$ by 2.4 to 3.1 with all data and by 5.0 to 6.9 with the spectra alone | For $w_0w_a$: [Park2025], [Peng2025], [RoyChoudhury2025] |
| T6 | Statements of the linear analysis hold for finite changes | **not needed**: convexity makes the bounds global for given densities | |
| T6 | The bounds hold for all densities of baryons and matter, not only for the best ones | **proved** for the classes $w \ge -1$ and $-1 \le w \le 1$ with tangents (theorem 8); for the full likelihood supported by a grid of 289 pairs of densities for every sample | not found |
| new | The probability that chance makes $w_0w_a$ better than *every* scalar field is bounded by a chi-square law with three degrees of freedom | **supported numerically**; proved in the linear approximation | not found |

Two mathematical questions are open: the step from "three degrees of freedom" to a proof beyond the linear approximation, and a bound for the bend of the functions that the proofs replace by tangents.
