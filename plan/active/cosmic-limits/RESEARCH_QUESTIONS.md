# Research questions

The program that was set asks for the largest amount of physically meaningful information about the evolution and the nature of dark energy that existing observations contain, and for a separation of what comes from the data, from the form of the model, from regularization, from priors and from calibration. This file narrows that down to questions that a calculation can answer.

## The question that was chosen

> Give up every form of $w(z)$ and keep only a physical statement about it: a lower and an upper limit. What do the distances measured so far say then, for certain, and what can no analysis of them ever say?

The class is $w_- \le w(z) \le w_+$ with any time dependence. Its members with $-1 \le w \le 1$ are the canonical scalar fields with a potential that is not negative (theorem 3). Four sub-questions follow.

| | Question | Hypothesis when it was asked | Answer |
|---|---|---|---|
| Q1 | Can the best history of the class be found *with a proof* that no other is better? | Only for the lower limit on $w$; the upper limit was expected to destroy convexity | Yes, for both limits. The set is convex exactly if matter and radiation keep to the limits themselves (theorem 1). The expectation was wrong |
| Q2 | How large is the part of the accuracy of $w_0w_a$ that comes from the form? | Large above redshift 1 | Large everywhere: a factor 3 to 8 in the error of the mean $w$ |
| Q3 | Do the data show that dark energy was phantom, whatever its form? | Unclear | They cannot. If the universe were the one with $w_0w_a$ that the data prefer, no test that keeps false alarms at 5 % would find a phantom phase in more than 37 to 57 % of the cases (82 % without supernovae) |
| Q4 | Which measurement would decide it? | More and better supernovae | Not supernovae. The expansion rate at redshift 1.7, or the matter density from the microwave background |

## Questions of the program that are answered on the way

* Which combinations of $w(z)$ are measured, and do the supernova samples measure the same ones? (`spectrum.py`)
* How many parameters does a form need before it stops deciding the answer? (`representations.py`)
* Does the preference for evolution survive other data, other physics, documented errors of calibration? (`systematics.py`)
* Can distances tell whether the potential has the Noether symmetries that this repository looked for? (`symmetry.py`)
* Do the rules hold for universes that the analyst has not seen? (`blind.py`)
* Do the answers survive if the spectra of the microwave background, its lensing and the growth of structures are used in place of three numbers? This was left out at first and taken up because the critical report named it as the strongest objection. (`spectra.py`)

## Questions that were left out, and why

* **Proofs with the spectra.** A class of histories does not fix the perturbations: a fluid needs a sound speed, a field with $w < -1$ is unstable. The fits with spectra assume a sound speed equal to that of light and have no certificate.
* **Modified gravity, interacting dark energy.** Theorem 1 assumes a dark energy that is conserved by itself. [Hauptmann2026] and the papers it cites discuss how an interaction can look like a phantom phase.
* **Local measurements of $H_0$.** They disagree with the data used here; combining them would mix a different problem into this one.
