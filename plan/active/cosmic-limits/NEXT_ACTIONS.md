# Next actions

## Only the author can do these

1. Read theorem 1 and its proof with pencil and paper. It is one page, and the paper stands or falls with it.
2. Search NASA ADS for "convex" together with "expansion history", "Hubble distance", "equation of state", and ask someone who works on shape-restricted inference. If theorem 1 is known, the paper has to say so; the results stay.
3. Read [Hauptmann2026] completely and decide whether to write to its author. The two works overlap in the question and in two numbers, and complement each other in method.
4. Read the works marked "abstract" in the [literature review](LITERATURE_AND_NOVELTY.md) before citing them.

## Calculations, most useful first

1. **Newer microwave background.** `spectra.py` uses the release of 2018, whose peaks are smoother than they should be, and the result depends on that. Repeat it with a likelihood for the newer Planck maps (CamSpec or HiLLiPoP) and with the Atacama Cosmology Telescope. Only `Residuals` in that script has to change. This decides how much of finding F5 is real.
2. **A certificate for the spectra.** The linearized problem is convex if the logarithm of the dark energy density is replaced by its tangent in $1/H$; the bound then holds for the linearized likelihood, and what is missing is a bound for the rest.
3. **A bound for the bend.** The proofs replace five slightly bent functions by tangents. Bound the difference over the histories that fit (their distances are known to a few per cent), so that the statement holds for the published likelihood itself.
4. **Smooth histories.** Add a limit on $|dw/d\ln a|$. The set is then no longer covered by theorem 1. Either find the variables in which it is convex, or show a counterexample.
5. **DESI data release 3** and the final Dark Energy Survey analysis, when they are public: `common.py` is the only file that has to change.
6. **Curvature** as a free parameter. The distances are then bent, and the certificate needs a bound for the bend.

## Not worth doing now

* More forms of $w(z)$: figure 3 of the paper shows what they add.
* More supernova samples of the same kind: they do not move the distance between the twins.
