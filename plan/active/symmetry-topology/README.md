# Symmetry and topology

Register id: `PLAN-SYMMETRY`. Tracker: [ROADMAP.md](ROADMAP.md). What others have done: [FIELD_SURVEY.md](FIELD_SURVEY.md).

## The line

A symmetry of a Lagrangian gives a quantity that is conserved. A topological number is conserved for a different reason: it is an integer and cannot change a little. This plan follows both from their definitions to something that a telescope can measure.

| Step | Module | What it answers |
|---|---|---|
| Find the symmetries of a Lagrangian, do not guess them | `mechanics.symmetry` | How many symmetries does this system have, and is the list complete? |
| Count what cannot change a little | `topology.degree`, `topology.cubical`, `topology.minkowski` | How often does a field wind, how many components, tunnels and cavities does a region have? |
| Dark energy | `cosmology.noether_dark_energy` | Which potential has the most symmetries, and do the data accept it? |
| Black holes | `relativity.light_rings` | Must an object without a horizon have a second light ring? |
| Cosmic web | `cosmology.random_field`, `topology` | What does gravity do to the topology of the density? |
| Galaxies | `galaxies.angular_momentum`, `galaxies.halo` | Where does the spin come from when the rotation symmetry is broken, and how large is the disc? |

The assumptions behind three of the statements are written down in `theories/` and checked in exact algebra by YKN. The habit of returning evidence next to every answer (a rank with the gap that supports it, a check at states that were not used, a refusal when the numbers do not decide) follows Uncertis.

## Results, and what they do not say

Records: `projects/dark_energy/symmetric_result.json`, `projects/dark_energy/cobaya_comparison.json`, `projects/galaxies/web_and_spin.json`.

**Dark energy.** The search finds six symmetries for the potential V ~ exp(−√(3/2) φ) and two for any other slope of an exponential. The pure exponential has as many free parameters as the cosmological constant. Differences of χ² from the cosmological constant (negative: better):

| Data | Pure exponential | Constant + exponential (1 parameter more) | w0-wa (2 more) |
|---|---|---|---|
| DESI DR2 | −1.1 | −1.7 | −4.7 |
| DESI DR2 + Pantheon+ | +4.8 | −4.9 | −4.9 |
| DESI DR2 + Union3 | −7.4 | −8.1 | −10.0 |
| DESI DR2 + DES-Dovekie | +3.1 | −6.5 | −7.2 |
| DESI DR2 + CMB prior | +9.1 | 0.0 | −8.1 |
| DESI DR2 + CMB prior + Pantheon+ | +19.9 | −2.5 | −7.6 |
| DESI DR2 + CMB prior + Union3 | +3.9 | −3.5 | −13.8 |
| DESI DR2 + CMB prior + DES-Dovekie | +19.8 | −3.8 | −10.8 |

- The most symmetric potential is not the dark energy of our universe, as far as these data go: with the microwave background it is worse than the best member of the family by 7 to 24 in χ² (2.7σ to 4.9σ), whichever supernova sample is used.
- With supernovae and without the microwave background, the family with one more parameter does almost as well as w0-wa with two. With the microwave background it does not: its gain falls to 0 to 3.8 (8.7 with the older DES-SN5YR sample). The best w0-wa fits then cross w = −1, which a field of this kind cannot do.
- DES-SN5YR is not in the table: DES-Dovekie is the same survey with a new calibration. All ten combinations are in the record.
- The pipeline is not the reason. It returns the published DESI numbers (Ωm = 0.2975, h r_d = 101.54 Mpc, and the w0-wa gains of five data sets within 0.1), and its χ² agrees with the code Cobaya to 1e-8.
- Not tested: the growth of structure, the full spectra and the lensing of the microwave background. The three numbers used here are a compression.

**Light rings.** Closed forms and theorems of the literature are reproduced; nothing new is claimed.

**Cosmic web.** In a Gaussian field the densest 9 % of the volume connect through the whole box, and so do the emptiest 10 %. After the matter has moved, 2 % of the volume are enough for the dense regions, and the empty ones need 33 %. The percolation thresholds of scale-free Gaussian fields (1.40 ± 0.07, 1.29 ± 0.03, 1.21 ± 0.02 σ for n = −2, −1, 0) follow the trend of [Colombi2000] (1.6, 1.4, 1.3, each ± 0.1) and lie 0.09 to 0.20 lower; the reason was not found. The matter was moved with the Zel'dovich approximation, not with an N-body code.

**Spin.** The formula for the tidal torque agrees with the direct sum over the displaced matter to 5° (median) for 1651 regions that hold the mass of a galaxy, and the spin prefers the middle axis of the tide (mean cos² 0.50; 0.18 and 0.33 for the other two). The spin parameter at turnaround has the median 0.065, almost twice the 0.035 of simulated haloes, with twice their scatter: linear theory up to turnaround is an estimate, and connected regions around low peaks are more elongated than what really collapses. For the highest peaks (above 3.5σ) the median is 0.031.

## Slips found in the sources

| Source | Printed | Correct | How it was seen |
|---|---|---|---|
| [TsamparlisPaliathanasis2018] Eq. (113), (116) | a² φ̇² | a³ φ̇² | its own field equation and transformation |
| [TsamparlisPaliathanasis2018] page 26 | x ∂y − y ∂x for a constant potential | y ∂x + x ∂y | the symmetry condition |
| [TsamparlisPaliathanasis2018] page 26 | three symmetries for the special slope | six | the search, and the dimension of its algebra |
| [RubanoScudellaro2002] Eq. (39) | d ln ρ / d ln a | −6τ²/(3 + 4τ²) | its Eq. (31) |
| [RubanoScudellaro2002] Eq. (48) | w as a function of (1+z)³ | only for τ₀²(1+τ₀²) = 1 | its Eq. (31), (33) |
| [Pranav2019] Eq. (24) | Euler characteristic of a region | that of its boundary, twice as large | [SchmalzingBuchert1997] Eq. (14), random fields |
| [Schaefer2009] Eq. (21) | dx/dq = 1/det(1 + ∂∂Ψ) | det(1 − ∂∂Ψ) | its Eq. (18) |
| [Schaefer2009] Eq. (29) | L = a² Ḋ ε I Ψ | the opposite sign | its Eq. (24)-(28), sums over particles |
| [Sefusatti2016] Eq. (16) | cloud-in-cell weight for \|s\| < 1/2 | \|s\| < 1 | the weights must add up to 1 |
| [MoMaoWhite1998] Eq. (32), (34) | "accurate to within 15 %" | 38 % and 26 % at λ′ = m_d = 0.02 | two independent solutions |

## Relation to the expansion program

Parts of its tasks exist now; none is closed, because their acceptance criteria ask for more. WP04: a parser of the DESI DR2 table (LK03), native BAO distances with a free or a computed sound horizon (LK04), the comparison with Cobaya (LK05; check LK-V05 is met: 40 points, 1e-8 against the target 1e-6), and a sound horizon checked against CAMB (LK12). The microwave background enters as a prior on three numbers; WP04 section 1 rightly says that this is not the Planck likelihood. WP06: cloud-in-cell assignment and Zel'dovich displacements (HY05, HY08). WP00: a separate workflow for the heavy oracles (BASE04), the tests of the source gate (BASE02) and the filled rows of the licence ledger for the tools and data used here (BASE05).
