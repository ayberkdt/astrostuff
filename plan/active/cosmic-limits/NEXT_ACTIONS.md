# Next actions

## Only the author can do these

1. Read theorem 1 and its proof with pencil and paper. It is one page, and the paper stands or falls with it.
2. Search NASA ADS for "convex" together with "expansion history", "Hubble distance", "equation of state", and ask someone who works on shape-restricted inference. If theorem 1 is known, the paper has to say so; the results stay.
3. Read [Hauptmann2026] completely and decide whether to write to its author. The two works overlap in the question and in two numbers, and complement each other in method.
4. Read the works marked "abstract" in the [literature review](LITERATURE_AND_NOVELTY.md) before citing them.

## Calculations, most useful first

1. **Full microwave background.** Replace the three numbers by the compressed Planck likelihood of `cosmology.cmb_likelihood`, with a stated rule for the perturbations (a smooth fluid with sound speed one for $w \ge -1$). The search stays convex for given primary parameters if the late integrated Sachs-Wolfe effect is linearized; that has to be checked first.
2. **A bound for the bend.** The proofs replace five slightly bent functions by tangents. Bound the difference over the histories that fit (their distances are known to a few per cent), so that the statement holds for the published likelihood itself.
3. **Smooth histories.** Add a limit on $|dw/d\ln a|$. The set is then no longer covered by theorem 1. Either find the variables in which it is convex, or show a counterexample.
4. **DESI data release 3** and the final Dark Energy Survey analysis, when they are public: `common.py` is the only file that has to change.
5. **Curvature** as a free parameter. The distances are then bent, and the certificate needs a bound for the bend.

## Not worth doing now

* More forms of $w(z)$: figure 3 of the paper shows what they add.
* More supernova samples of the same kind: they do not move the distance between the twins.
