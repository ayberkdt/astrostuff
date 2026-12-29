# Limitations

What the results do not say, in order of weight.

1. **Three numbers stand for the microwave background.** Its full spectra and its lensing know more, in particular about the matter density, on which everything here depends. [Hauptmann2026] finds the evidence against the null energy condition growing from $p = 0.08$ to 0.44 with these three numbers to 0.009 to 0.07 with the full likelihood in an asymptotic treatment. Statements such as "present distances cannot show a phantom phase" hold for the three numbers.
2. **Background only.** No growth of structure, no perturbations of the dark energy. A history with $w < -1$ needs a statement about them, and the class makes none.
3. **The classes are assumptions.** General relativity, flat space, a dark energy that is conserved by itself, and limits on $w$. With an exchange of energy between matter and dark energy $w$ is an effective quantity (`theories/phantom_phase.theory.toml`).
4. **The classes contain sudden changes.** The best histories are staircases. As a bound that is right, because it holds for every history; as a description of a likely scalar field it is not. Fields with one to six parameters gain between a third and four fifths as much (`symmetry.json`, `representations.json`).
5. **Limits for "any method" are limits for methods that must be right for the whole class.** A Bayesian analysis with a prior on smooth histories can quote smaller errors. The prior then supplies the difference.
6. **The largest possible power refers to one assumed truth**, the preferred universe with $w_0w_a$. A deeper phantom phase would be easier to see.
7. **The proofs are for tangents** of the functions that bend slightly ($D_V$, the magnitudes, $\theta_*$, the two densities), and for Gauss sums. For the main bounds (classes $w \ge -1$ and $-1 \le w \le 1$) they cover all densities of baryons and matter. The other minima, for other floors and for ranges of a property, are proved for given densities only; there the search over the two densities is local.
8. **Gaussian errors with known covariance** everywhere, as published. Errors of the covariances are not considered beyond the variations in `systematics.py`.
9. **Pantheon+ in its original version.** [Hoyt2026] corrects host masses at low redshift; the corrected sample is not used.
10. **The blind test is blind in the sense of a sealed file**, not of two teams. The same program wrote the universes and the analysis.
11. **Literature.** NASA ADS and Google Scholar were not searched; about half of the cited works were read as abstracts only ([list](LITERATURE_AND_NOVELTY.md)).
12. **No human has checked the proofs.** They are short; that should be the first thing to do.
