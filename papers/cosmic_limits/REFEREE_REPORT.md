# Referee report

**Manuscript:** What distances can and cannot say about dark energy: limits with proofs over all expansion histories
**Written against the draft of 29 December 2026, to find reasons for rejecting it.** It was written together with the paper, so it does not replace a referee. Each objection is followed by what was calculated about it and what is left of it.

## Summary

The paper observes that expansion histories with limits on the equation of state of dark energy form a convex set in 1/H, and uses this for certified fits and for limits that hold for every analysis. It finds that present distances, with the microwave background reduced to three numbers, cannot show a phantom phase, and that most of the accuracy usually quoted for w(z) comes from the parametrization. The mathematics is sound but elementary. The numerical bounds for scalar fields were known. The value of the paper rests on the limits for any method and on the design study.

**Recommendation:** major revision. Points 1 and 2 decide.

## Major points

**1. The microwave background is reduced to three numbers, and the main negative result may not survive the rest.** The preprint that the authors cite as the closest work finds p between 0.009 and 0.07 with the full likelihood, against 0.08 to 0.44 with three numbers. "Present distances cannot show a phantom phase" is then a statement about a compression, not about present data.

*What was done.* The comparison was repeated with the Planck 2018 spectra, the reconstructed lensing and six growth rates (section 5.3). The difference between the best field and the best w0wa rises from 6.0, −0.2, 2.4 and 1.2 (no supernovae, Pantheon+, Union3.1, DES-Dovekie) to 8.5, 3.0, 6.3 and 4.8. Chance does this with probabilities of at most 0.04, 0.39, 0.10 and 0.19 for every field, and at most 0.008, 0.078, 0.008 and 0.026 for the two that were simulated. The twins move from 2.55, 1.31, 1.82 and 1.63 to 2.70, 1.91, 2.43 and 2.24 standard deviations. With a free strength of the smoothing of the peaks, which is anomalous in the 2018 release, the differences fall back to 5.3, 0.9, 3.5 and 2.3. *What is left.* The objection was right: the negative result is one about distances and three numbers, and all data together say more. Abstract, text and conclusions now say so. The new fits have no certificate, and the newer Planck maps, in which the anomaly is small, were not used. That is the first thing to do next.

**2. The limits hold for a class that contains histories nobody would propose.** The best fields are staircases with w = 1 for a moment. A method that must be right for these is bound to be bad. The factor 3 to 8 measures the size of the class, not the poverty of the data.

*What was done.* (a) The class was narrowed to −1.2 ≤ w ≤ 1: the smallest errors are 0.10 to 0.22, and at least 69 % of the information that w0wa quotes still comes from the form. (b) Smooth families were fitted: with six parameters they gain 3.8 to 4.3 where all functions gain 7.1 (Pantheon+), 6.5 to 7.2 of 8.8 (DES-Dovekie). (c) The staircases were smoothed over 0.012 in ln(1 + z) and turned into potentials; chi-square rises by 0.3 to 1.1. *What is left.* A limit on the rate of change of w would be the natural next class. Its convexity is open, and the paper does not say what happens in it.

**3. The power refers to one assumed truth.** Taking the best w0wa universe as the truth and then saying that its phantom phase is hard to find is a statement about this universe. Within wider classes the data prefer deeper phantom phases.

*What was done.* The published posterior means were used as well: 1.95 to 2.36 standard deviations. In the blind test the phantom universes that lie 3.4 standard deviations or more from the closest field were found, and none of the nearer ones. *What is left.* The abstract, table 2 and the discussion name the universe to which the numbers belong.

**4. Theorem 1 is elementary.** In the density the conditions are linear. That they remain convex in 1/H is a property of power means that takes half a page.

*Answer.* Yes. The paper claims the statement, its converse, and what follows from it, not depth. If it is in the literature on shape-restricted inference under another name, the claim has to go; the search that was made did not include NASA ADS.

**5. The certificates stop where it matters.** The proof is for given densities of baryons and matter. These two are found by a local search, and the matter density is the parameter on which everything depends.

*What was done.* The proof was extended. Theorem 1 holds for the histories and the two densities together, and in units of the sound horizon the whole problem is one convex program. For the two main classes and four combinations of data a separate program proves, in interval arithmetic, that no history with any densities is more than 0.001 below the values in table 1. *What is left.* Five slightly bent functions are replaced by tangents. At the border of Δχ² = 9 this changes chi-square by at most 0.44, which is measured and not proved. The other minima (figure 2, the ranges in table 3) are proved for given densities only; the paper says so.

**6. The correction of the prior.** The authors change a published number of a large collaboration by half a standard deviation and thereby weaken the signal that they call weak.

*What was done.* The source of the number (table I of Lemos and Lewis) was read; the sum of its two entries is 0.1414. All bounds were calculated both ways: with the printed value the best field gains 0.51, 6.71, 6.87 and 8.47 instead of 0.70, 7.14, 7.21 and 8.82, and w0wa 8.1, 7.6, 10.6 and 10.8 instead of 6.7, 6.9, 9.6 and 10.0. No conclusion depends on it. *What is left.* The authors should write to the collaboration.

**7. Is it one data point?** The distance at redshift 0.7 is known to pull.

*What was done.* Every tracer was left out in turn. The bound for scalar fields changes by at most 1.7. The improvement of w0wa without supernovae falls from 6.7 to 2.9 without the galaxies at redshift 0.71, and stays between 5.9 and 7.9 without any other tracer. *What is left.* The preference for a phantom phase does lean on this tracer. The paper says so.

**8. Averages over broad bins of redshift.** The measurements of 1/H belong to ranges of redshift as wide as 0.2 to 1.3, but the fits use the value at one redshift, which staircases can exploit.

*What was done.* With averages over the bins the best field gains 0.69, 7.16, 7.01 and 8.67. The objection falls.

**9. Thirty nodes for 1600 supernovae.** The reduction assumes smooth distances, but the best histories are not smooth.

*What was done.* The nodes were doubled, and one fit was made with a node for every redshift at which there is a supernova, 1412 for Pantheon+ and 1786 for DES-Dovekie, with proof. The improvement for w ≥ −1 becomes 7.64 instead of 7.59 and 8.93 instead of 8.86. The objection is worth less than 0.1.

## Minor points

10. Flatness is assumed and matters. *Answer:* an open universe with the curvature that DESI prefers within ΛCDM removes most of the preference for a phantom phase. This is now one of the three points in section 5.2.
11. The evidence for evolution comes from nearby supernovae. *Answer:* yes, 8.8 becomes 0.5 without the supernovae below redshift 0.1 (DES-Dovekie). Also in section 5.2.
12. The blind test was made and analysed by the same program. *Answer:* it is called what it is; the truths were sealed with a checksum, and the thresholds were fixed before.
13. Goodness of fit is not discussed. *Answer:* the best field histories have chi-square values of 12.9 for 16 data without supernovae; the supernova samples are described by their authors.
14. A measurement of the expansion rate at redshift 1.7 to 0.5 % is far away. *Answer:* the paper says so and gives 1 % and 0.25 % as well.
15. The three samples are quoted side by side, which invites the reader to count them as three confirmations. *Answer:* the text says that they share supernovae; no combined number is given.
16. The simulations use four truths. The least favourable field is not known. *Answer:* the chi-square bound with three degrees of freedom covers all of them in the linear approximation; none of the four truths exceeds it.

17. Without a form ΛCDM is not even rejected. *Answer:* the free class gains 12.7 to 25.1, and chance does as well with probabilities of 0.08 to 0.24. Section 5.1 says so, and that such a test is weaker than one against a form.

## Verdict on the claims

| Claim | Survives? |
|---|---|
| The set is convex exactly if the known components keep to the limits | Yes, as mathematics; priority to be confirmed |
| No scalar field gains more than 0.7, 7.1, 7.2, 8.8 | Yes, for the three-number microwave background; the numbers were known, the proof is new and covers all densities |
| w ≥ −1.03 is enough to do as well as w0wa | Yes, with supernovae |
| The phantom phase cannot be shown with these data | For the three-number microwave background and the universes named. With the spectra it could be, in 61 to 78 % of the cases at 5 % false alarms; what is seen has a probability of chance of up to 0.04 without supernovae and 0.10 to 0.39 with them |
| The smoothing anomaly helps w0wa against every scalar field | Yes, for the release of 2018 |
| Most of the information on the mean of w comes from the form | Yes, also for a narrower class |
| The expansion rate at redshift 1.7 separates best | Yes; the necessary precision is far from present surveys |
