# Roadmap

Stages of the program that was set. A stage counts as done when the evidence named under "acceptance" exists, not when the code does. Overview: [README.md](README.md).

## Phase 1: Reliable cosmology (done)

Stage A. Written: `projects/cosmic_limits/baseline.py`, `verify.py`, Union3.1 in `archives.distance_data`.

Acceptance: twelve posterior means of [DESI2025DR2] Table V within 0.13 of their errors, twelve widths within 6 %, four improvements in chi-square within 0.1; distances of a scalar field history to $2\times10^{-4}$ against CAMB.

## Phase 2: Mathematical foundations (done)

Stage B. Written: `limits/expansion_set.py`, `limits/convex_minimum.py`, `projects/cosmic_limits/spectrum.py`.

Acceptance: derivatives against finite differences to $4\times10^{-11}$; singular values that do not depend on the grid (0.4 % between 400 and 800 steps); a reduction to finitely many numbers that needs no grid at all (theorem 2), tested both ways.

## Phase 3: An original result (done, novelty to be confirmed)

Stage C. Written: `limits/distance_limits.py`, `limits/information_limits.py`, [PROOFS_AND_COUNTEREXAMPLES.md](PROOFS_AND_COUNTEREXAMPLES.md).

Acceptance: theorems 1 and 2 with proofs and counterexamples; not found in the literature that was searched. Two other candidates were given up because they exist ([REJECTED_HYPOTHESES.md](REJECTED_HYPOTHESES.md)).

## Phase 4: Real observations (done)

Stage D. Written: `price.py`, `atlas.py`, `twins.py`, `design.py`, `symmetry.py`, `representations.py`.

Acceptance: proved bounds for four combinations of data that agree with the numerical ones of [Hauptmann2026]; limits for any method.

## Phase 5: Attempts to refute (done)

Stage E. Written: `calibration.py`, `systematics.py`, `blind.py`, `certificate.py`, a referee report against the paper (`papers/cosmic_limits/REFEREE_REPORT.md`).

Acceptance: simulated data for five truths; variations of data and physics; 48 sealed universes; lower bounds repeated in interval arithmetic by a separate program, for all densities at once.

## Phase 6: Package for others (done)

Stage F. Written: paper, supplement, figures, records, certificates, instructions.

Acceptance: a fresh clone runs the tests and rebuilds the figures and tables from the records.

## Phase 7: Beyond three numbers of the microwave background

Full spectra, a bound for the bend, smooth classes: see [NEXT_ACTIONS.md](NEXT_ACTIONS.md).

Acceptance: a bound for all scalar fields with the compressed Planck likelihood.
