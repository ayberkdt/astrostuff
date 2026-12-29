# Findings

Data: 13 distances of DESI DR2, three numbers from the microwave background, one supernova sample at a time; in F5 the spectra of the microwave background in place of the three numbers. "Field" means every canonical scalar field with a potential that is nowhere negative, $-1 \le w \le 1$; "free" means $-3 \le w \le 1$. Numbers in one line are for no supernovae, Pantheon+, Union3.1, DES-Dovekie unless said otherwise. The records are in `projects/cosmic_limits/results/`.

## F1. The best of all dark energies can be found with a proof

The histories with $w_- \le w \le w_+$ form a convex set in $1/H$, jointly with the densities, exactly if matter and radiation keep to the limits; data at finitely many redshifts reduce it to finitely many numbers without loss.

*Status:* theorems 1, 2 and 8. *Evidence:* proofs, tests in both directions, a separate check in interval arithmetic. *New?* Not found in the literature that was searched. *Weak point:* elementary, not refereed.

## F2. No scalar field gains more than 0.70, 7.14, 7.21, 8.82

In chi-square over a cosmological constant. *Status:* proved for all histories and all densities of baryons and matter, up to tangents of five slightly bent functions. *New?* The numbers were found on grids by [Hauptmann2026] (0.7, 7.2, 7.2, 8.9); the proof is new. Forms for $w(z)$ stay far above this limit: with six parameters the best field gains 3.8 to 4.3 instead of 7.1 (Pantheon+), and with 32 it is still short by about one.

## F3. A phantom phase need not be deep

$w \ge -1.14, -1.00, -1.03, -1.02$ is enough to do as well as the best $w_0w_a$, which goes down to $w_0 + w_a \approx -2.0, -1.3, -1.5, -1.4$. *Status:* proved minima for given densities, a search for the floor to 0.001. *New?* Not found.

## F4. These data cannot show the phantom phase of the universe that they prefer

The $w_0w_a$ universe that fits best lies 2.55, 1.31, 1.82, 1.63 standard deviations from the closest field. No test that is right for every field in 95 % of the cases can find its phantom phase with a probability above 82, 37, 57, 50 %. The test used here reaches 70, 14, 32, 23 %. For the published best fits with the full microwave background the distances are 1.95, 2.36, 2.25.

*Status:* the limit is a theorem; its numbers are convex minima. *Depends on:* the assumed truth. *Confirmed by* the blind test: of twelve phantom universes the four at 3.4 to 4.6 were found and none of the eight at 0.6 to 2.4.

## F5. The spectra strengthen the case for a phantom phase, in part through an anomaly

With the Planck 2018 spectra, the reconstructed lensing and six growth rates in place of three numbers, $w_0w_a$ is better than the best field by 8.5, 3.0, 6.3, 4.8 instead of 6.0, −0.2, 2.4, 1.2. For every field as the truth chance does this with a probability of at most 0.04, 0.39, 0.10, 0.19; for the two that were simulated (ΛCDM and the best field) at most 0.008, 0.078, 0.008 and 0.026. [Hauptmann2026] has 0.009 to 0.07 with the full likelihood of another release. The floors move to −1.12, −1.03, −1.07, −1.06, the twins to 2.70, 1.91, 2.43, 2.24 standard deviations.

The peaks of the 2018 spectra are smoother than ΛCDM allows ($A_L = 1.17 \pm 0.06$ here, $1.18 \pm 0.065$ published). If the strength of the smoothing is a free parameter, the differences are 5.3, 0.9, 3.5, 2.3 with all data and 2.1, −2.9, −0.9, −1.5 with the spectra alone.

*Status:* explicit histories, evaluated with CAMB. A better scalar field may have been missed, so the true differences can be smaller. No proof. *New?* That the smoothing helps $w_0w_a$ is known ([Park2025], [Peng2025]), and that dark energies above −1 make it worse ([RoyChoudhury2025], for $w_0w_a$). That it holds against every scalar field was not found.

## F6. Nine tenths of what $w_0w_a$ says about the mean of $w$ is the form

| Redshift | Error within $w_0w_a$ | Smallest error for any method, free | The same for $-1.2 \le w \le 1$ | The same for fields |
|---|---|---|---|---|
| 0.1 to 0.51 | 0.024 to 0.035 | 0.18 to 0.20 | 0.10 | 0.03 |
| 0.51 to 0.93 | 0.050 to 0.054 | 0.17 | 0.12 | 0.05 |
| 0.93 to 1.32 | 0.073 to 0.083 | 0.43 | 0.22 | 0.12 |
| 1.32 to 2.33 | 0.096 to 0.114 | 0.54 to 0.57 | 0.21 | 0.12 |

*Reading:* information goes with the inverse square of the error. At least 90 % of it comes from the form if the class is free, at least 69 % for $w \ge -1.2$. If one assumes a scalar field the accuracy of the form is matched, but then it comes from that assumption. The value of $w$ *at* a redshift cannot be known at all (theorem 4).

## F7. Where the preferences come from

*For a phantom phase* ($w_0w_a$ better than every field by 5.95, −0.22, 2.37, 1.22):

* the matter density: with an error of 0.01 in place of the prior on $\omega_{bc}$ the difference is 0.7 without supernovae and turns around with them;
* the galaxies at redshift 0.71: without them $w_0w_a$ gains 2.9 instead of 6.7 over ΛCDM (no supernovae);
* flatness: with $\Omega_k h^2 = 0.001$, the curvature that DESI and the microwave background prefer within ΛCDM, it gains 2.5, and with supernovae fields do better;
* the smoothing of the peaks, if the spectra are used (F5);
* chance: at most 0.017 without supernovae for four universes without a phantom phase, at most 0.11 for all of them; 0.43, 0.10, 0.21 with supernovae.

*For evolution* within scalar fields (chance 0.60, 0.09, 0.04, 0.04): the supernovae below redshift 0.1. Without them the gain falls from 7.1 to 3.0 (Pantheon+) and from 8.8 to 0.5 (DES-Dovekie). A common shift of the nearby supernovae by 0.03 mag does the same. Offsets of this size have been found between samples ([Efstathiou2025], [Hoyt2026]).

*Against ΛCDM without any form:* the free class gains 12.7, 23.3, 25.1, 24.3; chance does at least as well with probabilities of 0.24, 0.21, 0.08, 0.11.

## F8. What would decide

For the distance between the preferred universe and its closest field, with Pantheon+, Union3.1, DES-Dovekie (now 1.31, 1.82, 1.63):

| Change | Distance |
|---|---|
| All supernova errors halved | 1.33, 1.86, 1.67 |
| Error of the matter density halved | 1.69, 2.32, 2.09 |
| All acoustic oscillations halved | 1.84, 2.58, 2.32 |
| New expansion rate at redshift 1.7, 1 % | 1.49, 2.02, 1.82 |
| The same, 0.5 % | 1.91, 2.54, 2.29 |
| The same, 0.25 % | 2.86, 3.71, 3.37 |

*Reading:* redshift 1.7 is the best place because the field has adapted there least; the precision that is needed is six times better than what DESI DR2 has at redshift 1.3. [ChevallierPolarski2001] concluded the same from a toy model: precise distances between redshift 1 and 2 and an independent matter density.

## F9. Distances do not see the symmetry of the potential

The potential with the most Noether symmetries reaches 40, 36, 48 % of the gain that is possible for fields. For the same shape with slopes from 0.3 to 3, which lack the symmetries, the closest symmetric universe is at most 0.11 standard deviations away (0.21 with DES-SN5YR). The best possible test would find the difference in 5 to 8 % of the cases at 5 % false alarms. A null result with a limit for every method.

## F10. How many numbers are measured

In the linear approximation 2, 5, 4, 4 combinations of $w(z)$ have an error below 0.1 and 5, 10, 9, 9 below 0.3 (root mean square over redshift 0 to 2.33). The three best are nearly the same for the three supernova samples (cosines of the principal angles 0.82 to 1). The evidence sits in two of them: $w$ at low redshift, and the one that depends on the matter density. The method is that of [Huterer2003].

## F11. A mislabelled number

The third mean of the compressed microwave background in the DESI paper contains the neutrinos. Noticed by [Hauptmann2026], confirmed here. It changes the gain of $w_0w_a$ without supernovae from 8.1 to 6.7.

## In one sentence

What distances say about the *evolution* of dark energy without a formula is little more than its mean equation of state in three or four wide ranges, and about its *nature*, field or phantom, they say nothing reliable yet; the spectra of the microwave background say more, to a level that chance reaches in 1 to 8 % of the cases in a ΛCDM universe and in at most 4 % (no supernovae) or 10 to 39 % (with them) in any universe without a phantom phase.
