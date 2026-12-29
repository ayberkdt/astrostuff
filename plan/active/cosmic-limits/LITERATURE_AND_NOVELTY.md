# Literature and novelty

State of 29 December 2026. Searched: the web and the interface of arXiv, in several rounds, with queries on each building block (convexity of expansion histories, certified or global fits over functions, null energy condition and acoustic oscillations, minimax limits for $w(z)$, least phantom dark energy, observational twins, discrimination designs), and the works cited by the closest paper. **Not searched:** NASA ADS, Google Scholar and INSPIRE by their own interfaces. "Not found" below means: not found in this search. It is not a proof of priority, and a referee may know better.

## The closest work

**[Hauptmann2026]**, a preprint of October 2026 that is not on arXiv and not refereed, asks almost the same question. It was found after the program had been set and before any result was written down, and it takes away two results that this project would otherwise have claimed:

* the test of the null energy condition without a form for $w(z)$ (six nodes, an order-restricted likelihood ratio, p-values), and that its verdict is weak;
* the bound for scalar fields: no dark energy with $-1 \le w \le 1$ improves on a constant by more than 0.7, 7.2, 7.2 and 8.9 in chi-square (acoustic oscillations and microwave background alone, with Pantheon+, Union3.1, DES-Dovekie). There it is a numerical limit of ever finer grids. This project finds 0.700, 7.140, 7.211 and 8.819 by another method and proves them, for all densities. Its probabilities with the full spectra, 0.009 to 0.07, are met here with other data (Planck 2018) and by simulation: 0.008, 0.078, 0.008 and 0.026.

The same paper found that a mean of the compressed prior of DESI includes the neutrinos where the text says baryons and dark matter. That was checked here against table I of [Lemos2023] and is right.

## Novelty matrix

"Read": the pages that were read as text or page images; "abstract": nothing more was read, and the entry says no more than the abstract does.

| Previous work | Mathematical method | Data | Assumptions | Established result | Remaining limitation | Candidate contribution here |
|---|---|---|---|---|---|---|
| [Maor2001] (abstract) | Sensitivity of an integral | Simulated supernovae | Forms of $w$ | Luminosity distances smear $w$ and its change out | For particular forms | Theorem 4: no estimator, no accuracy |
| [Huterer2003], [LinderHuterer2005], [Crittenden2009] (abstracts) | Principal components of a Fisher matrix, smoothness priors | Forecasts | Local, linear; a grid of $w$ | Two to a few numbers are measurable | The number depends on the prior amplitude and is local | None: repeated in `spectrum.py` with converged kernels |
| [Genovese2009] (parts) | Shape-restricted confidence bands, linear programs | 192 supernovae | Grid of redshifts; $H_0$ and $\Omega_m$ on a grid | Simultaneous bands for $w$ from monotone and concave distances | Needs a grid; no joint treatment of the matter density | Exact reduction, joint convexity with the densities |
| [Holsclaw2010], [Seikel2012] (abstracts) | Gaussian processes | Supernovae | Kernel | Reconstructions with error bands | The bands depend on the kernel | None; motive for a class without a kernel |
| [Sahni2008] (Eq. 2.5 to 2.8) | $Om$ from two redshifts | Supernovae, oscillations | Flat | $w \ge -1$ orders $Om$ | One pair at a time, no likelihood | The same inequality for all pairs is the class |
| [Kunz2009] (abstract) | Only the total stress tensor gravitates | | Any dark component | $\Omega_m$ cannot be measured without assumptions on dark energy | No statement for a class | Theorem 5 |
| [Lewis2025] (parts) | Inequalities for $D_H$, $D_M$, $D_V$ | DESI DR2, angle of the microwave background | $w \ge -1$; other parameters fixed | Deviations from ΛCDM are possible to one side only | Compared one at a time, not a fit | All of them at once, with all parameters free |
| [Lodha2025] (abstract), DESI collaboration | Bins, Gaussian processes, model classes | DESI DR2, Planck, supernovae | | Models without a phantom phase are disfavored but not ruled out | Depends on the representation | The limit for all representations |
| [Nesseris2026] (abstract) | Higher orders of the expansion of $w$ | DESI DR1 | | Fixing them to zero adds information that is not in the data | How much is lost depends on the orders kept | The amount, for every method (Q2) |
| [Keeley2025] (abstract) | 1000 simulations of one quintessence model | DESI DR2, Planck, supernovae | One truth | In 3.2 % of the cases $w_0w_a$ with a crossing fits better by as much as in the data | One truth, one competitor | Every field as competitor, a bound for every truth |
| [Shlivko2024], [WolfFerreira2023] (abstracts) | Families of potentials | | | Fields without a phantom phase can look as if they had one; the potential is underdetermined | Families | Twins closest to a given universe over all fields |
| [Shlivko2026] (abstract) | Matter densities preferred by each data set | DESI, microwave background, supernovae | | Oscillations and microwave background drive the preference for a crossing, supernovae do not | Models with a form | The same conclusion without a form, and what to measure |
| [Hauptmann2026] (pages 1 to 17) | Order-restricted likelihood ratio, refined grids | As here | $w \ge -1$, six nodes; grid for the bound | See above | No proof, no reduction, no limits for other methods, no intermediate floors | Convexity, certificate, limits, floor |
| [Park2025], [Peng2025] (abstracts) | Fits with a free strength of the smoothing | Planck, oscillations, supernovae, growth | $w_0w_a$ and polynomials | Part of the evidence for evolution comes from the excess smoothing of the Planck peaks | Models with a form | The same against every scalar field |
| [RoyChoudhury2025] (abstract) | The same | DESI DR2, Planck PR4, lensing, supernovae | $w_0w_a$ kept above $-1$ | The smoothing excess grows beyond three standard deviations | One form of non-phantom dark energy | The same for all of them |
| [Armstrong2018] (theorem 3.2), Donoho, Low | Modulus of continuity of a convex class | Regression | Gaussian errors, convex class | Shortest confidence intervals | Needs the modulus for the class at hand | The modulus for dark energy, computed exactly |
| [Dette2009] (Eq. 2.4) | T-optimal designs | | Two competing models | Choose the design that separates the truth from the best refitted rival | Families with a few parameters | The rival is a whole class |
| [Sapone2026], [Mishra2026] (abstracts) | Coupled dark energy; meaning of effective quantities | DESI DR2 | Interaction | An effective phantom phase need not be a fundamental one | | None: marks the limit of what the class means |

Fisher matrices, principal components, Gaussian processes, Bayesian reconstruction, regularization, interior-point methods and optimal designs are established methods. None of them is claimed here.

## What is claimed as possibly new

1. The set of expansion histories with limits on $w$ is convex exactly when the known components keep to the same limits (theorem 1, both directions).
2. For finitely many data the class reduces without loss to finitely many numbers (theorem 2). Together with 1 this turns "the best of all functions" into a convex program with a certificate.
3. The deepest value of $w$ that is needed to do as well as $w_0w_a$: $-1.14$ without supernovae, $-1.00$ to $-1.03$ with them.
4. The distance between a universe and the closest member of the class as a limit for every analysis, and from it: the largest possible power of any test for a phantom phase, and the smallest possible error of the mean $w$ in a range of redshift.
5. The best next measurement against a rival that may be any function.

Numbers 1 and 2 are elementary once stated. If they are in the literature under another name, the rest stands without a claim to them.
