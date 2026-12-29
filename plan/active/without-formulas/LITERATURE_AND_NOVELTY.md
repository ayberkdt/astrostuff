# Literature and novelty

State of 29 December 2026. Searched: the web and the interface of arXiv, with queries on each part (late-time solutions of the Hubble tension, free recombination, free primordial spectrum, the period-luminosity relation without a straight line, strict bounds of inverse problems, star formation against stellar mass). **Not searched:** NASA ADS and INSPIRE, which could not be reached from here, theses, and anything behind a paywall. A statement "not found" below means no more than that.

"Read": the pages that were read as page images or text; "abstract": nothing more was read.

## The Hubble constant

| Previous work | What it does | What it finds | What is different here |
|---|---|---|---|
| [Riess2022] (pages 9 to 13, 35 to 41; data release) | The distance ladder as one linear system | 73.04 ± 1.01; nearly 70 variants | The same equations; the straight line of the Cepheids replaced by every decreasing function |
| [Hogas2025] (abstract) | Lets the slope of the period-luminosity relation change with the period | 72.35 ± 0.91, tension 4.4 σ, the break preferred with p < 0.001 | **They were first with this result.** Here no place or number of breaks is chosen; the value, 72.4 ± 1.1, and the tension, 4.3 σ, are the same |
| [Perivolaropoulos2022] (abstract) | Adds a transition of one parameter of the ladder at a distance or time | A transition of the supernova luminosity near 50 Mpc removes the tension | Not repeated; one luminosity is an assumption here |
| [Bansal2026] (abstract) | A few simple models of the late expansion with DESI and calibrated supernovae | Only a step in the supernova luminosity at very low redshift or a broken relation between the two distances helps | The same conclusion for *every* late history with limits on w, with a proof for w ≥ −1 |
| [Zhou2026] (abstract) | Rescales the sound horizon and deforms w(z) | The matter densities preferred by oscillations and supernovae stay apart; H₀ = 70.3 ± 0.3 | The early universe is computed, not rescaled |
| [Lee2023] (abstract) | Smallest change of recombination that removes the tension, with a linear expansion | Possible for Planck alone, not with oscillations and supernovae | Every monotone ionization history between eleven nodes, full spectra at every step, every late history |
| [Reeves2026] (abstract) | Seven numbers for the free electrons and w₀, wₐ | The hint of an early recombination goes away with a changing dark energy | The ladder is added, and the late universe has no formula |
| [Hazra2022] (abstract), [Lee2025] (abstract) | Primordial spectra found by deconvolution or a linear expansion | Planck alone can be brought to a high H₀; with oscillations and supernovae such solutions overfit | Every positive spectrum (102 numbers), the same conclusion |

## Inverse problems

[Stark1990] (the technical report, read; published 1992) holds the theory of strict bounds: the limits of a linear property over all models of a convex class that fit the data, by duality. `kozmos.inversion` is an implementation with exact active-set steps in place of a general solver. The choice of the coefficients before looking at the data, which gives a guaranteed coverage, follows from his Eq. (25); the way they are chosen is that of [Armstrong2018]. Regularization and the method of Backus and Gilbert are standard ([Hansen2008], [HansenLupo2019]). **Nothing here is claimed as a new method.**

## Star formation

[MadauDickinson2014] (pages 5 to 7, 46 to 53 and 74 to 76) finds that the integrated rates exceed the stellar masses by about 60 % and discusses the causes. That this holds for every history and not only for the fitted formula was not found stated; it is a small step.

## The microwave background

The equations of `kozmos.cmb` are those of [MaBertschinger1995], [SeljakZaldarriaga1996], [ZaldarriagaSeljak1997], [ChallinorLewis2005], [Seager1999] and [Wong2008]. The integration is implicit in the scattering terms, with variables that make them diagonal; implicit solvers for this problem are not new ([Blas2011] uses one), and the arrangement was not looked for in the literature.

## What may be new

1. The table of the project `hubble_constant`: the price of the distance ladder for three kinds of early universe that are each *a class of functions* (standard, any monotone ionization, any positive primordial spectrum) times late universes that are classes of functions too.
2. The proved lower bound for that price over every expansion history with w ≥ −1 and all densities, with the standard early universe.
3. The sound horizon from oscillations and calibrated supernovae for every late history with limits on w.

All three combine known parts. The physical conclusions agree with the papers in the table above.
