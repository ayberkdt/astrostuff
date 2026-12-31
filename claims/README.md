# Claims

A claim says what a function gets right, for which cases, and against which published number. The files are read by [YKN](https://github.com/ayberkdt/YKN); the tests that show the claims are in `tests/claims/`. They take their expected values from the publications, or from an independent calculation that the test describes, never from the function itself.

```
python -m pip install git+https://github.com/ayberkdt/YKN
ykn test tests/claims      # runs the tests and says which claims are shown, for which cases
ykn check --offline        # claims, evidence and the maps of assumptions in theories/
ykn graph                  # what rests on what
```

Without YKN the tests are ordinary tests: `python -m pytest tests/claims`.

<!-- claims: begin -->
| Function | Claim | Statement | Cases |
|---|---|---|---|
| `black_holes.basics.gw_frequency_derivative_hz_s` | binaries | the orbital periods of three double stars fall as measured, within one joint standard deviation: J1738+0333 (Freire et al. 2012), J0348+0432 (Antoniadis et al. 2013) and J0651+2844 (Hermes et al. 2012) | 3 |
| `black_holes.thermodynamic_topology.thermodynamic_number` | classes | -1 for Schwarzschild, 0 with charge or rotation, 1 with charge in anti-de Sitter space, at every temperature (Wei, Liu and Mann 2022, table I; Wu 2023, table I) | 15 |
| `black_holes.thermodynamic_topology.thermodynamic_states` | reissner_nordstrom | for the inverse temperature 34.48 and the charge 1 two states, stable at the radius 1.46 and unstable at 2.15, with heat capacities of 18.01 and -64.81 (Wei, Liu and Mann 2022, page 3) | 2 |
| `cmb.recombination.ionization_history` | planck | with the densities of five columns of Table 2 of Planck 2018 (VI) the redshifts of last scattering and of the end of the drag, the two sound horizons and the acoustic angle are those of the table within 0.4 of their errors | 5 |
| `cmb.spectra.cmb_spectra` | extrema | the first five peaks and troughs of TT and all nine of EE that Planck 2018 (I), table 5, measures have the heights of the spectra for the parameters of Planck within 1.5 of their errors | 2 |
| `cosmology.distance_ladder.hubble_constant_range` | bent | a bend in the luminosity of the Cepheids, which biases the usual straight line by more than 0.5 km/s/Mpc, biases the free decreasing relation by less than a tenth of that | 2 |
| `cosmology.distance_ladder.solve_ladder` | coverage | in 400 simulated ladders the Hubble constant scatters around the true one with the stated error, within 10 per cent | 1 |
| `cosmology.early_universe.sound_horizon_mpc` | scaling | the scaling with the densities used by DESI (2025), 147.05 Mpc at their reference values, within 0.5 per cent | 9 |
| `galaxies.abundance.halo_bias` | all_matter | weighted with the mass that they contain, haloes of all masses cluster like the matter: the mean bias is one within 3e-5 | 2 |
| `galaxies.halo_finder.friends_of_friends` | chains | a chain of points is one group up to the linking length and breaks into its points beyond, also across the border of the box | 2 |
| `galaxies.halo_finder.halo_multiplicity` | two_fits | for the cosmology of Warren et al. (2006) the fit of Jenkins et al. (2001) lies 23 per cent below theirs at 1e10 solar masses / h, 11 per cent above at 3e11 and within 4 per cent at 1e13 and 1e14 (their figure 2) | 4 |
| `galaxies.spherical_halo.halo_spin` | error | over 300 realizations of a rotating sphere of this many particles the spin scatters by the stated error, within 15 per cent | 3 |
| `geometry.cartan.euler_form` | closed_spaces | 2 for spheres of two and four dimensions, 0 for a torus, 3 for the complex projective plane, 2 for a Euclidean black hole (Gibbons and Kallosh 1995), within 1e-6 | 5 |
| `inversion.strict_limits.confidence_limit` | coverage | in 20 000 simulated data sets from the least favourable function of the class the limit holds in 95 per cent, within 0.6 | 4 |
| `inversion.strict_limits.strict_range` | attained | both ends belong to a function of the class with the allowed chi-square, and a general search over all positive functions finds nothing beyond them | 3 |
| `inversion.strict_limits.strict_range` | one_maximum | for functions that rise to one maximum and fall after it both ends are those of a general program for convex problems, solved for every place of the maximum | 3 |
| `limits.convex_minimum.minimize_convex` | enclosed | the square of the distance from a point to a ball, known exactly, lies between the lower bound and the value found, and the two are closer than the gap that was asked for, 1e-9 of the value | 3 |
| `limits.distance_limits.calibrated_supernova_nodes` | distances | from supernovae without noise the distances of a universe with this Hubble constant come back within 0.1 per cent | 2 |
| `limits.expansion_set.later_hubble_distances` | constant_w | for w >= -1 the largest 1 / H is the one for which the diagnostic Om of Sahni, Shafieloo and Starobinsky (2008), Eq. (2.5), is the matter density; a dark energy with a constant w between -1 and 1 lies between the two limits | 6 |
| `limits.expansion_set.ramp_history` | exists | for Hubble distances and comoving distances anywhere within the conditions of the set there is a history with exactly these distances whose equation of state keeps to the limits everywhere | 3 |
| `limits.information_limits.largest_power` | simulated | the likelihood ratio, which no test can beat (Neyman and Pearson), rejects with this probability in 200 000 simulated data sets, within 0.005 | 6 |
| `limits.information_limits.smallest_expected_length` | direct | for a number that is measured with an error of one and has no limits it is 2 (z c + phi(z)) with Phi(z) = c, 3.33 for c = 95 per cent, and the usual interval is longer (Armstrong and Kolesar 2018, theorem 3.2) | 3 |
| `mechanics.integrability.polynomial_integral_bound` | henon_heiles | each of the seven integrable potentials of Conte et al. (2005) allows one further integral, of the degree they give | 7 |
| `mechanics.integrability.polynomial_integral_bound` | nothing_else | the original Henon-Heiles potential has no further integral that is a polynomial of this degree | 5 |
| `mechanics.variational.variational_path` | order | the error of a Kepler orbit falls with the power 2 s of the step, within 0.12 | 6 |
| `mechanics.variational.variational_path` | noether | the angular momentum stays constant within 1e-12 on an orbit with e = 0.6, for steps from accurate to coarse | 3 |
| `mechanics.variational.variational_path` | rest | a pendulum that is released from rest at 2 rad follows the exact solution with elliptic functions over two and a half periods, turning points included | 3 |
| `nucleosynthesis.light_elements.light_elements` | abundances | helium, deuterium and helium-3 agree within 0.1 per cent and lithium-7 within 2 per cent with table 2 of Pitrou et al. (2021), whose network has hundreds of reactions | 4 |
| `nucleosynthesis.light_elements.light_elements` | sensitivities | the changes of the abundances with the density of the baryons, the number of neutrinos and the lifetime of the neutron are those of table VI of Pitrou et al. (2018) | 3 |
| `nucleosynthesis.light_elements.light_elements` | observed | for the density of baryons that Planck measured, helium (Fields et al. 2020) and deuterium (Cooke et al. 2018) agree with observation within two joint standard deviations, and lithium does not agree within five (the lithium problem) | 3 |
| `relativity.charges.komar_mass` | kerr | M within 1e-8 for a rotating black hole on spheres of any size and on a dented surface | 3 |
| `relativity.charges.komar_mass` | charged | M - Q^2 / r for a charged black hole on a sphere of radius r, within 1e-8 | 3 |
| `relativity.killing.killing_tensors` | table_1 | the numbers of Houri et al. (2017), table 1: 50 in flat space, 11 for Schwarzschild and Reissner-Nordstrom, 5 for Kerr | 4 |
| `relativity.killing_exact.conformal_killing_tensor_bound` | accelerated | light around an accelerated rotating black hole keeps Carter's constant (Kubiznak and Krtous 2007) and nothing else of this degree | 5 |
| `relativity.killing_exact.conformal_killing_tensor_bound` | deformed | light around these deformed black holes conserves nothing of this degree besides products of its energy and angular momentum | 9 |
| `relativity.killing_exact.conformal_killing_tensor_bound` | coordinates | for light in flat space the bound is the number of Killing tensors of the space of one dimension less, 6 + 1 and 20 + 6, also in oblique coordinates, in which the square of the last momentum has to be removed at every order | 4 |
| `relativity.killing_exact.killing_tensor_bound` | zipoy_voorhees | a deformed black hole (Zipoy-Voorhees, delta = 2) has no Killing tensor of this valence besides the products of the metric and its two Killing vectors, as proved up to valence 11 by Vollmer (2016) | 11 |
| `relativity.killing_exact.killing_tensor_bound` | tomimatsu_sato | a deformed rotating black hole (Tomimatsu-Sato, delta = 2, p = 3/5) has none either; proved up to valence 7 by Vollmer (2016), here one valence further | 8 |
| `relativity.killing_exact.killing_tensor_bound` | kerr | a rotating black hole has 2, 5, 8 and 14 Killing tensors of valence 1 to 4 that commute with the energy and the angular momentum, the numbers of Vollmer (2016) | 4 |
| `relativity.killing_yano.killing_yano_forms` | kerr | a rotating black hole has exactly one Killing-Yano form of degree 2, whatever its spin | 2 |
| `relativity.light_rings.light_ring_charge` | black_holes | -1 for each sense of rotation outside a black hole (Cunha and Herdeiro 2020), whatever its spin | 6 |
| `relativity.weak_field.geodetic_precession_circular_rad_s` | gravity_probe_b | for the orbit of Gravity Probe B the drift agrees with the measured 6601.8 +- 18.3 mas per year (Everitt et al. 2011) | 1 |
| `star_formation.cosmic_history.core_collapse_efficiency` | salpeter | 0.0068 for stars of 8 to 40 solar masses (Madau and Dickinson 2014) and 0.0070 for 8 to 50 (Horiuchi, Beacom and Dwek 2009), for the initial mass function of Salpeter | 2 |
| `star_formation.cosmic_history.stellar_mass_density` | review | for the published fit half of the stars formed before z = 1.3, a quarter before the maximum, a quarter after z = 0.7 and about one per cent before z = 6 (abstract of Madau and Dickinson 2014) | 4 |
| `statistics.scatter.intrinsic_scatter` | recovered | a scatter of 0.5 is found within 0.01, on average over 200 samples, when the values have errors of up to this size | 3 |
| `topology.berry.chern_numbers` | hofstadter | the numbers below gap j of a lattice with flux p / q solve p k = j (mod q), |k| < q / 2 (Osadchy and Avron 2001) | 7 |
| `topology.berry.monopole_charges` | shallow_water | the three bands of waves in rotating shallow water carry -2, 0 and 2 (Delplace, Marston and Venaille 2017), whatever the speed of the waves | 3 |
| `topology.cubical.betti_numbers` | solids | (1,0,0) for a ball, (1,1,0) for a ring, (1,0,1) for a shell, (1,3,3) for a periodic box | 4 |
| `topology.persistence.gaussian_critical_points` | random_matrices | the formulas of Gay, Pichon and Pogosyan (2012) agree with the average over random matrices of second derivatives within 2 per cent | 2 |
| `topology.persistence.persistence_diagram` | solids | a ball, a ring and a shell of density 3 in a space of density 1 give one feature of dimension 0, 1 and 2, born at 3 and gone at 1 | 3 |
| `topology.persistence.persistence_diagram` | double_winding | outside a tube that winds twice around a periodic box, homology modulo two has the Betti numbers 1, 4, 3, 0 (by duality; the rational ones are 1, 3, 2, 0) | 1 |
| `waves.shallow_water.waves_at_frequency` | equator | two waves more run eastwards than westwards along the line where the Coriolis parameter changes its sign, whatever its profile | 4 |
| `waves.stellar.oscillation_frequencies` | f_mode | for the polytrope n = 3 and l = 2 the squares of the frequencies of the modes g_1, f and p_1 are 5.3258, 9.4837 and 17.3729 G M / R^3 within 4e-4, the values from an integration of the differential equations | 3 |
| `waves.stellar.topological_mode` | polytropes | exactly one mode of a polytrope with gamma = 5/3 crosses the gap (Leclerc et al. 2022 show it for n = 3) | 5 |
<!-- claims: end -->

## A new claim

1. Look for the number in the literature first and read the place where it stands.
2. `ykn start NAME --says "..." --for x=1..4 --within 1e-9 --name short_name` writes a first claim and its test, or copy one of the files here.
3. The test calls `observe_scenario(...)` with the case, compares with the number from the source, and carries the mark `ykn_claim("function#name")`.
4. `python claims/make_table.py --write` brings the table above up to date; `tests/test_claims.py` checks it, and that every claim has a test.

A claim holds for the cases that it lists and for nothing between them.
