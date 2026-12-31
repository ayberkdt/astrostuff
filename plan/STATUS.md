# Implementation status

This file is generated from the source registry by `python bibliography/registry_report.py`; do not edit it by hand.

- Public functions tied to a source: 655
- Functions whose records were all read from the source text: 655
- Source records: 743 (read: 743, pending: 0)
- Constants with a source: 35 (awaiting verification: 0)
- Test functions: 1842 (parametrized and property tests count as one)
- Infrastructure functions exempt from the source rule: 4

`read`: the equation was read from the text of the source while the code was written. `pending`: the equation
was written as remembered and tested, but the text of the source has not been opened yet.

## Functions

### `kozmos.archives.distance_data`

- `load_desi_bao`: [DESI2025DR2] Table IV (arXiv:2503.14738 page 14) and the machine-readable file desi_gaussian_bao_ALL_GCcomb (read)
- `load_supernovae`: [DESI2025DR2] Section IV.C: the samples Pantheon+, Union3 and DESY5 (arXiv:2503.14738 page 18) (read)
- `read_bao_table`: [DESI2025DR2] file format of desi_gaussian_bao_ALL_GCcomb_mean.txt (read)
- `read_des_dovekie`: [Popovic2025] files DES-Dovekie_HD.csv and covtot_inv_000.npz of the sample (read)
- `read_des_y5`: [DES2024SN5YR] files DESY5/DES-SN5YR_HD.csv and covsys_000.txt of the sample (read)
- `read_union3`: [Rubin2023] files Union3/lcparam_full.txt and mag_covmat.txt of the sample (read)
- `read_union3_1`: [Hoyt2026] file mu_mat_union3.1_UNITY1.7_template_cosmo=2_0_mu.fits; its layout is described in the README of the repository rubind/union3_release (read)

### `kozmos.archives.gaia`

- `absolute_magnitude`: [Babusiaux2018] Section 2: M_G = G + 5 + 5 log10(ϖ/1000), ϖ in milliarcseconds (read)
- `cone_search`: [ADQL2023] Section 4.2.11 (CIRCLE), 4.2.12 (CONTAINS), 4.2.18 (POINT) (read); [IRSA2026] TAP_SCHEMA.columns, table_name = 'gaia_dr3_source' (read)
- `nearby_stars`: [IRSA2026] TAP_SCHEMA.columns, table_name = 'gaia_dr3_source' (read); [Babusiaux2018] Appendix B: archive query and filters; Section 2 (read)

### `kozmos.archives.ground_cmb`

- `load_act_dr6`: [Louis2025] section 6.2: 45 bandpowers in each of TT, TE and EE (arXiv:2503.14452 page 26); the files and the prior A = 1 +- 0.003 from ACT_DR6_CMB_only.yaml in the repository Lbalkenhol/candl_data (MIT licence) (read)
- `load_act_dr6_lensing`: [Qu2024] table 4: ten bandpowers between the multipoles 40 and 763 (arXiv:2304.05202 page 36); section 9.1: the errors include those of the spectra that calibrate the map (page 37) (read)
- `load_spt3g_d1`: [Camphuis2025] section V.D: the CMB-only likelihood with 196 bandpowers; Eq. (42): beta = -0.0004826 (arXiv:2506.20707 pages 26, 28); the files and the prior T = 1 +- 0.0036 from SPT3G_D1_TnE_lite.yaml in the repository SouthPoleTelescope/spt_candl_data (read)

### `kozmos.archives.growth_data`

- `load_sdss_growth`: [Alam2021] Table III, BAO+RSD measurements (arXiv:2007.08991 page 13) (read)
- `read_growth_table`: [Alam2021] files sdss_DR16_BAOplus_*_FSBAO_DMDHfs8 of the release: redshift, value, name of the quantity (read)

### `kozmos.archives.heasarc`

- `bright_stars`: [HoffleitWarren1991] HEASARC bsc5p table page: Overview, References, Provenance (read)
- `read_pipe_text`: [TAP2019] Section 2.7.3 (FORMAT) (read)

### `kozmos.archives.pantheon`

- `download`: [Scolnic2022] data repository, 4_DISTANCES_AND_COVAR (read)
- `load`: [Brout2022] data repository README (read)
- `read_covariance`: [Brout2022] data repository README: .cov format (read)
- `read_table`: [Brout2022] data repository README: column definitions (read)

### `kozmos.archives.planck_lite`

- `load_planck_lite`: [PrinceDunkley2019] text after Eq. (1): the plik-lite spectra are estimates of the CMB bandpowers with the foregrounds already marginalized (arXiv:1909.05869 page 2), and the data directory of the authors' repository (read)
- `read_planck_lite`: [PrinceDunkley2019] Section II.A: two low-l temperature bins, 2 <= l <= 15 and 16 <= l <= 29 (arXiv:1909.05869 page 2); file layout from planck_lite_py.py of the same authors (read)

### `kozmos.archives.sh0es`

- `load_sh0es_ladder`: [Riess2022] section 2.1: the vector q (arXiv:2112.04510 page 12); README.md in the directory SH0ES_Data of the release: the three files, and the slope of -3.285 that was subtracted (read)

### `kozmos.archives.skyview`

- `download_cutout`: [SkyView2026] Batch Page: runquery.pl examples (Position, Survey, Pixels, Size, Return) (read)

### `kozmos.archives.tap`

- `query`: [TAP2019] Section 2.1 (TAP-sync), 2.7.1 (LANG), 2.7.2 (QUERY), 2.7.3 (FORMAT) (read)
- `read_csv`: [TAP2019] Section 2.7.3 (FORMAT): text/csv output (read)

### `kozmos.archives.twomass`

- `point_sources`: [ADQL2023] Section 4.2.11 (CIRCLE), 4.2.12 (CONTAINS), 4.2.18 (POINT) (read); [IRSA2026] TAP_SCHEMA.columns, table_name = 'fp_psc' (read)

### `kozmos.astrometry.matching`

- `cross_match`: [ERFA2023] sepp.c, s2c.c (read)

### `kozmos.astrometry.solve`

- `find_shift`: [CalabrettaGreisen2002] TeX label eq:px: CRPIX is the pixel position of the reference point (read)
- `fit_wcs`: [CalabrettaGreisen2002] TeX label eq:px (linear pixel → intermediate coordinate relation) (read)
- `refine_wcs`: [CalabrettaGreisen2002] TeX label eq:px (read)

### `kozmos.astrometry.triangles`

- `blind_solve`: [Groth1986] Section II (algorithm) and Section III (example of matching a catalog and a plate list) (read)
- `build_triangles`: [Groth1986] Section II.b: vertex ordering; Eq. 1-3 (R) and Eq. 5 (C); ratio limit (read)
- `match_triangles`: [Groth1986] Section II.c (triangle matching, orientation), II.d (removing false matches), II.e (voting and assignment) (read)

### `kozmos.astrometry.wcs`

- `fit_sip`: [Shupe2005] Eq. 1 with Eqs. 2, 3 (definition of the polynomial) (read)
- `pixel_to_sky`: [Shupe2005] Eq. 1 with Eqs. 2, 3 (read); [CalabrettaGreisen2002] TeX labels eq:px, eq:azphi, eq:azrt, eq:TANtheta, eq:nat2std (read)
- `sky_to_pixel`: [Shupe2005] Eqs. 4, 5, 6 (reverse polynomials); Eq. 1 for the numerical inverse (read); [CalabrettaGreisen2002] TeX labels eq:std2nat, eq:TANRt, eq:azx, eq:azy, eq:px (inverse) (read)
- `wcs_from_header`: [Shupe2005] Section 2, Eqs. 2, 3 (A_p_q, B_p_q, A_ORDER, B_ORDER), Eqs. 5, 6 (AP_p_q, BP_p_q), '-SIP' suffix of CTYPE (read); [CalabrettaGreisen2002] TeX label eq:px and the definition of the LONPOLE keyword (read)

### `kozmos.black_holes.accretion`

- `accretion_luminosity_w`: [Abramowicz2013] §1 (Introduction), efficiency definition η ≡ L/(Ṁ c²) (read)
- `bondi_accretion_rate_kg_s`: [Inayoshi2020] Table 3, Ṁ_B ≡ π e^{3/2} ρ G² M² / c_s³ (read)
- `bondi_radius_m`: [Inayoshi2020] §'Inflow from large scales' (R_B ≡ G M / c_s²) and Table 3 (TeX label tab:phys) (read)
- `eddington_accretion_rate_kg_s`: [Inayoshi2020] §'Growing BHs by Accretion' and Table 3, Ṁ_Edd ≡ L_Edd / (0.1 c²) (a footnote also mentions the L_Edd/c² definition) (read)
- `eddington_luminosity_w`: [Inayoshi2020] §'Growing BHs by Accretion: Is There an Eddington Limit?', L_Edd = 4π c G M / κ_es (read)
- `hills_mass_kg`: [Komossa2015] §1, the r_t equation and the sentence after it: Sun-like stars are swallowed whole above ≳ 10⁸ M☉, white dwarfs are disrupted below ≲ 10⁵ M☉ (read)
- `salpeter_time_s`: [Inayoshi2020] §'Growing BHs by Accretion', t_grow ≈ 0.45 ε/(1−ε) f_duty^{-1} ln(M/M_seed) Gyr; §1 t_Edd ≈ 50 Myr (ε = 0.1) (read)
- `thin_disk_effective_temperature_k`: [Armitage2011] §2 'Accretion Disk Evolution', T_eff⁴ = 3 G M Ṁ / (8π σ r³) [1 − √(r_in/r)] (same eqnarray as TeX label eq:2_nusigma, second line) (read)
- `thin_disk_peak_temperature_k`: [Armitage2011] §2 'Accretion Disk Evolution', T_eff profile; the maximum value was derived by this project (read)
- `thin_disk_peak_temperature_radius_m`: [Armitage2011] §2 'Accretion Disk Evolution', T_eff profile; the location of the maximum was derived by this project (read)
- `tidal_disruption_radius_m`: [Komossa2015] §1 (Introduction), tidal radius equation for r_t (no label): r_t ≃ 7e12 (M/10⁶ M☉)^{1/3} (m*/M☉)^{-1/3} (r*/R☉) cm (read)

### `kozmos.black_holes.basics`

- `bekenstein_hawking_entropy`: [Page2005] TeX label eq:2, S_bh = S_BH ≡ A/4 (Planck units); A = 16π M² (Schwarzschild, paragraph after eq:3) (read)
- `chirp_mass_kg`: [Sathyaprakash2009] TeX label eqn:chirpmassdef, 𝓜 = μ^{3/5} M^{2/5} = ν^{3/5} M (read)
- `critical_impact_parameter_m`: [EHT2019] §1 (Introduction), 'photon capture radius' R_c = √27 r_g, page L1 (read)
- `gravitational_radius_m`: [EHT2019] §1 (Introduction), definition r_g ≡ GM/c², page L1 (read)
- `gravitational_redshift`: [Carroll1997] Section 7, Eq. 7.58-7.61 (read)
- `gw_frequency_at_isco_hz`: [Sathyaprakash2009] text after the paragraph 'Waveform polarizations.': at lowest order the radiation is emitted at twice the orbital frequency (read); [Abramowicz2013] 'Summary: characteristic radii and frequencies' (TeX label schwarzschild-frequencies), Ω_K² = GM/r³, x_ms = 6 (read)
- `gw_frequency_derivative_hz_s`: [Sathyaprakash2009] TeX label eqn:circularPM (Ṗ_b, attributed to Peters-Mathews 1963), f_gw = 2/P_b (read)
- `gw_frequency_from_time_to_merger_hz`: [Sathyaprakash2009] §'Coalescing binaries' paragraph, τ0 (equation without a label); its inverse was taken by this project (read)
- `hawking_evaporation_time_blackbody_s`: [Page2005] TeX label eq:3 (A, κ) and §1 (T = κ/2π) (read)
- `hawking_evaporation_time_s`: [Page2005] TeX label eq:15 (read)
- `hawking_mass_loss_rate_kg_s`: [Page2005] TeX label eq:15 (read)
- `hawking_temperature_k`: [Page2005] §1; T = κ/(2π) and TeX label eq:3 (Schwarzschild: κ = 1/(4M), in Planck units) (read); [Abramowicz2013] §1 (Introduction), Hawking temperature footnote: T_H = ħc³/(8π G M k_B) (read)
- `horizon_angular_velocity_rad_s`: [Page2005] TeX label eq:3, Ω = 4π a / A (Q = 0) (read)
- `isco_orbital_frequency_hz`: [Abramowicz2013] 'Summary: characteristic radii and frequencies', Ω_K² = GM/r³ (TeX label schwarzschild-frequencies), x_ms = 6 (read)
- `isco_radiative_efficiency`: [Reynolds2021] subsection 'Radiative efficiency' (TeX labels efficiency and eqn:eta, Spin2020.tex lines 470-476): η = 1 − e_isco/c² for a Novikov-Thorne disk (read); [Abramowicz2013] §1 (Introduction), efficiency definition η ≡ L/(Ṁ c²) (read)
- `kerr_ergosphere_radius_rg`: [Abramowicz2013] 'Summary: characteristic radii and frequencies', r_0 (ergosphere; same eqnarray, line without a label) (read)
- `kerr_horizon_radius_rg`: [Page2005] TeX label eq:3, r_+ (Q = 0) (read); [Abramowicz2013] 'Summary: characteristic radii and frequencies', r_H (same eqnarray, line without a label) (read)
- `kerr_isco_radius_rg`: [Reynolds2021] Section 2: r_isco equation and the definitions of Z1, Z2 (read); [Abramowicz2013] 'Summary: characteristic radii and frequencies', TeX label stable-radius-kerr (formula of Bardeen et al.) (read)
- `kerr_isco_specific_energy`: [Bardeen1972] Eq. 2.20: stability condition 1 − (E/μ)² ≥ (2/3)(M/r), equality at r = r_ms (read)
- `kerr_photon_orbit_radius_rg`: [Abramowicz2013] 'Summary: characteristic radii and frequencies', TeX label photon-radius-kerr (read)
- `photon_sphere_radius_m`: [Abramowicz2013] 'Summary: characteristic radii and frequencies' (TeX label schwarzschild-frequencies), x_ph = 3 (read)
- `schwarzschild_isco_radius_m`: [Abramowicz2013] 'Summary: characteristic radii and frequencies' (TeX label schwarzschild-frequencies), x_ms = 6 (read)
- `schwarzschild_radius_m`: [EHT2019] §1 (Introduction), R_S = 2 r_g, page L1 (read)
- `shadow_angular_diameter_uas`: [EHT2019] §1 R_c = √27 r_g; §7 'Model Comparison and Parameter Estimation' θ_g ≡ GM/(c² D) (read)
- `time_to_merger_s`: [Sathyaprakash2009] §'Coalescing binaries' paragraph, Newtonian-order chirp time τ0 (equation without a label) (read)

### `kozmos.black_holes.kerr`

- `frame_dragging_angular_velocity_rad_s`: [Abramowicz2013] 'Summary: characteristic radii and frequencies', omega (TeX label dragg-velocity-kerr) (read)
- `kerr_area_theorem_margin_m2`: [Page2005] Section 1, second law of black hole mechanics (Hawking's area theorem), no TeX label (read); [Sathyaprakash2009] Section 'Tests of general relativity' (no TeX label, article.tex line 5867): 'the final area must exceed the sum of the areas of the initial holes' (read)
- `kerr_bekenstein_hawking_entropy`: [Page2005] TeX label eq:2, S_bh = S_BH = A / 4 (Planck units), with A of TeX label eq:3 (read)
- `kerr_circular_orbit_angular_velocity_rad_s`: [Abramowicz2013] 'Summary: characteristic radii and frequencies', Omega_K^2 (TeX label keplerian-velocity-kerr, line 1095 of article.tex; the label sits on the following empty row, line 1096) (read)
- `kerr_circular_orbit_frequency_hz`: [Abramowicz2013] 'Summary: characteristic radii and frequencies', Omega_K^2 (TeX label keplerian-velocity-kerr) (read)
- `kerr_circular_orbit_specific_angular_momentum_rg`: [Pugliese2011] Eq. LPM (Kerr_A.tex lines 284-288) (read); [Abramowicz2013] 'Subsection: ISCO' (TeX labels circular-geodesic, redshift-factor, omega-covariant) and the Kerr metric (TeX label kerr-metric), with Omega_K (TeX label keplerian-velocity-kerr) (read)
- `kerr_circular_orbit_specific_energy`: [Pugliese2011] Eq. LPM (Kerr_A.tex lines 284-288) and the energies E(L) printed after it (lines 299-303, 312-316) (read); [Abramowicz2013] 'Subsection: ISCO' (TeX labels circular-geodesic, redshift-factor, omega-covariant) and the Kerr metric (TeX label kerr-metric), with Omega_K (TeX label keplerian-velocity-kerr) (read)
- `kerr_hawking_temperature_k`: [Page2005] Introduction (text before TeX label eq:2) and section 'Hawking Emission Formulae': T_bh = kappa / (2 pi), kappa of TeX label eq:3 (read)
- `kerr_horizon_area_m2`: [Visser2007] section 'Horizons', area of the horizons A_H = 4 pi (r_+^2 + a^2) = 8 pi (m^2 + sqrt(m^4 - m^2 a^2)) (equation without a label, Survey-grqc-3.tex line 1242) (read); [Page2005] TeX label eq:3, A = 4 pi (r_+^2 + a^2) = 4 pi M^2 [2 - Q_*^2 + 2 (1 - a_*^2 - Q_*^2)^{1/2}] (Q = 0) (read)
- `kerr_irreducible_mass_kg`: [Carroll1997] Section 7, Eq. 7.149 (TeX label 7.149): M_irr^2 = A / (16 pi G^2) (read)
- `kerr_marginally_bound_radius_rg`: [Abramowicz2013] 'Summary: characteristic radii and frequencies', r_mb (TeX label bound-radius-kerr) (read)
- `kerr_newman_horizon_radius_rg`: [Carroll1997] Section 7, Eq. 7.113 (TeX label 7.113): r_+- for Reissner-Nordstrom (read); [Page2005] TeX label eq:3, r_+ = M + (M^2 - a^2 - Q^2)^{1/2} = M [1 + (1 - a_*^2 - Q_*^2)^{1/2}] (read)
- `kerr_nodal_precession_frequency_hz`: [Reynolds2021] 'Spin from quasi-periodic oscillations' (TeX label qpos), relativistic precession model paragraph, Spin2020.tex line 465: test-particle Lense-Thirring precession frequency (the source spells it Lens-Thirring) (read); [Abramowicz2013] 'Summary: characteristic radii and frequencies', Omega_K and (omega_theta*)^2 (TeX labels keplerian-velocity-kerr, epicyclic-vertical) (read)
- `kerr_penrose_extractable_fraction`: [Carroll1997] Section 7, Eq. 7.152 (TeX label 7.152) and the sentence after it: about 29% of the energy of an extreme Kerr black hole (read)
- `kerr_periastron_precession_frequency_hz`: [Reynolds2021] 'Spin from quasi-periodic oscillations' (TeX label qpos), relativistic precession model paragraph, Spin2020.tex line 465: test-particle periastron precession frequency (read); [Abramowicz2013] 'Summary: characteristic radii and frequencies', Omega_K and (omega_r*)^2 (TeX labels keplerian-velocity-kerr, epicyclic-radial) (read)
- `kerr_radial_epicyclic_frequency_hz`: [Abramowicz2013] 'Summary: characteristic radii and frequencies', (omega_r*)^2 (TeX label epicyclic-radial) (read)
- `kerr_surface_gravity_m_s2`: [Carroll1997] Section 7, Eq. 7.155 (TeX label 7.155) (read); [Page2005] TeX label eq:3, kappa = 4 pi (r_+ - M) / A = (1/2) M^{-1} [1 + (1 - Q_*^2/2)(1 - a_*^2 - Q_*^2)^{-1/2}]^{-1} (Q = 0) (read)
- `kerr_vertical_epicyclic_frequency_hz`: [Abramowicz2013] 'Summary: characteristic radii and frequencies', (omega_theta*)^2 (TeX label epicyclic-vertical) (read)
- `merger_radiated_fraction_bound`: [Carroll1997] Section 7, Eq. 7.149 (M_irr) and Eq. 7.152 (M >= M_irr) (read); [Sathyaprakash2009] Section 'Tests of general relativity' (no TeX label, article.tex line 5867): the area theorem for a merger (read)

### `kozmos.black_holes.thermodynamic_topology`

- `kerr_newman_ads_mass`: [Caldarelli1999] Eq. (43): generalized Smarr formula (arXiv:hep-th/9908022 page 11) (read)
- `kerr_newman_ads_temperature`: [Caldarelli1999] Eq. (44) (arXiv:hep-th/9908022 page 11) (read)
- `thermodynamic_number`: [WeiLiuMann2022] Eq. (6), (10): total winding number of the whole plane (arXiv:2208.01932 pages 2-3) (read)
- `thermodynamic_states`: [WeiLiuMann2022] Eq. (4)-(6), (10), (14)-(17), table I (arXiv:2208.01932 pages 2-4) (read)

### `kozmos.cmb.lensing`

- `lens_spectra`: [ChallinorLewis2005] Eq. (35), (38)-(40) temperature, (54)-(60) polarization (arXiv:astro-ph/0502425 sections III.B, III.B.1) (read)
- `reduced_wigner_d`: [PrezeauReinecke2010] Eq. (8), the recursion in l, and Eq. (27) for l = m (arXiv:1002.1050 pages 1, 3) (read)

### `kozmos.cmb.perturbations`

- `mode_functions`: [MaBertschinger1995] Eq. (18), (21a), (21b), (23d), (27) metric; (49), (51) massless and (55), (56), (58) massive neutrinos; (63), (65) photons; (66) baryons; (96), (97) initial conditions (arXiv:astro-ph/9506072 pages 9-30) (read); [SUNDIALS2026] files src/arkode/arkode_butcher_erk.def and arkode_butcher_dirk.def, tables ARKODE_ARK436L2SA, commit 312fc0f (read); [Fang2008] Eq. (8)-(10), (14)-(16) with f_zeta = 0 and c_Gamma = 0.4 (arXiv:0808.3125 pages 3, 4) (read); [Blas2011] Eq. (4.2)-(4.4): photons and massless neutrinos far inside the horizon follow the metric (arXiv:1104.2933 page 22) (read); [Smith2020] Eq. (9): the change of a field in a known potential, in the synchronous gauge (arXiv:1908.06995v1 page 4) (read); [Hu1998] Eq. (4), (5), (8)-(10): a fluid with a sound speed of 1 in its rest frame (arXiv:astro-ph/9801234 page 3) (read)

### `kozmos.cmb.recombination`

- `helium_recombination_coefficient`: [Seager1999] Eq. (4) and the text after Eq. (5): p = 0.711, q = 10^-16.744 (arXiv:astro-ph/9909275 pages 3, 4) (read); [Wong2008] text after Eq. (5): p = 0.761, q = 10^-16.306, T1 = 10^5.114 K, T2 = 3 K for the triplets (arXiv:0711.1357 page 3) (read)
- `hydrogen_recombination_coefficient`: [Seager1999] Eq. (3) and the text after Eq. (5): a = 4.309, b = -0.6166, c = 0.6703, d = 0.5300 (arXiv:astro-ph/9909275 pages 3, 4) (read)
- `ionization_history`: [Seager1999] Eq. (1), (2), (5) for x_p, x_HeII and T_M; Eq. (6), (7) for the Saha equilibrium of helium (arXiv:astro-ph/9909275 pages 3, 4) (read); [CAMB2026] file fortran/recfast.f90 at commit 7f73680, header and subroutine ION: atomic constants, the corrections that reproduce CosmoRec, and the photoionization by the triplet line (read); [Wong2008] Eq. (2), (5), (7)-(11): triplet states and continuum opacity of hydrogen for helium (arXiv:0711.1357 pages 2, 3) (read)
- `reionization_fraction`: [Lewis2008] Eq. (B3) with Delta_y = 1.5 sqrt(1 + z_re) Delta_z and f = 1 + f_He; the second step for helium at z = 3.5 (arXiv:0804.3865 page 11) (read)

### `kozmos.cmb.scalar_field`

- `with_scalar_field`: [Smith2020] Eq. (1)-(3), (5) the background, (4) the example (arXiv:1908.06995v1 page 3) (read)

### `kozmos.cmb.spectra`

- `cmb_spectra`: [ZaldarriagaSeljak1997] Eq. (19): C_l = (4 pi)^2 integral k^2 dk P(k) Delta_X(k) Delta_Y(k) (arXiv:astro-ph/9609170 page 6) (read)
- `lensing_potential`: [ChallinorLewis2005] Eq. (5): C_l^psi = 16 pi integral dk/k P_R [integral dchi T_Psi j_l(k chi) (chi_* - chi)/(chi_* chi)]^2 (arXiv:astro-ph/0502425 section II) (read); [Takahashi2012] appendix, Eq. (A1)-(A14): the correction for nonlinear structure (arXiv:1208.2701 page 10) (read)
- `matter_power`: [MaBertschinger1995] Eq. (89), (90) and section 7: the spectrum is that of the primordial perturbation times the squared transfer function (arXiv:astro-ph/9506072 pages 28-30) (read)
- `primordial_power`: [Planck2020] section 2.1: a power law with the amplitude A_s at k = 0.05 / Mpc and the index n_s; Table 2 for their values (arXiv:1807.06209 pages 4, 16) (read)
- `transfer_functions`: [SeljakZaldarriaga1996] Eq. (11)-(13): the anisotropy as an integral along the line of sight (arXiv:astro-ph/9603033 pages 7, 8) (read); [ZaldarriagaSeljak1997] Eq. (18): Delta_E = sqrt((l+2)!/(l-2)!) times the integral of 3 g Pi / (4 x^2) j_l(x) (arXiv:astro-ph/9609170 page 6) (read)

### `kozmos.cmb.universe`

- `fermi_dirac_nodes`: [MaBertschinger1995] Eq. (52): the density of massive neutrinos is an integral over q^2 f_0(q) (arXiv:astro-ph/9506072 page 19) (read)

### `kozmos.coordinates.precession`

- `bias_precession_matrix`: [ERFA2023] pmat06.c, fw2m.c (read)
- `fukushima_williams_angles`: [ERFA2023] pfw06.c (read)
- `icrs_to_mean_of_date`: [ERFA2023] pmat06.c (matrix), s2c.c and c2s.c (spherical ↔ unit vector) (read)

### `kozmos.coordinates.transforms`

- `airmass_plane_parallel`: [ERFA2023] hd2ae.c (z component) (read)
- `galactic_to_icrs`: [ERFA2023] icrs2g.c (read)
- `horizontal_to_hour_angle`: [ERFA2023] ae2hd.c (read)
- `hour_angle_to_horizontal`: [ERFA2023] hd2ae.c (read)
- `icrs_to_galactic`: [ERFA2023] icrs2g.c (read)

### `kozmos.core.angles`

- `angular_separation`: [ERFA2023] sepp.c (read)
- `arcsec_to_rad`: [ERFA2023] erfam.h ERFA_DAS2R (read)
- `deg_to_rad`: [ERFA2023] erfam.h ERFA_DD2R (read)
- `rad_to_deg`: [ERFA2023] erfam.h ERFA_DD2R (read)
- `spherical_to_unit_vector`: [ERFA2023] s2c.c (read)
- `unit_vector_to_spherical`: [ERFA2023] c2s.c (read)
- `wrap_0_2pi`: [ERFA2023] anp.c (read)
- `wrap_pm_pi`: [ERFA2023] anpm.c (read)

### `kozmos.core.finite_field`

- `modular_echelon`: [Dumas2009] Section 5.1: triangular form of a singular matrix on top of the matrix product (arXiv:cs/0601133 page 24) (read)
- `modular_null_space`: [Dumas2009] Section 5: rank and null space from a triangular form (arXiv:cs/0601133 page 24) (read)
- `modular_product`: [Dumas2009] Eq. (1) and section 2.1: products in double precision with delayed reduction (arXiv:cs/0601133 page 7) (read)
- `modular_variables`: [Izzo2016] Section 3 (truncated power series as an algebra), here with coefficients in a finite field (read)
- `rational_from_residue`: [Peraro2016] Eq. (A.5)-(A.8): rational reconstruction by the extended Euclidean algorithm (arXiv:1608.01902 page 36) (read)
- `residue`: [Peraro2016] Eq. (2.2), (2.3): the image of a rational number in a prime field (arXiv:1608.01902 page 6) (read)

### `kozmos.core.taylor`

- `partial_derivatives`: [Izzo2016] Eq. (2): the coefficient of (x - a)^alpha is (partial^alpha f)(a) / alpha! (arXiv:1611.04766 page 4) (read)
- `taylor_coefficients`: [Izzo2016] Section 3: the algebra of truncated polynomials, Eq. (1) for the inverse and Eq. (2) for the link to derivatives; section 3.2 for functions that are not rational (arXiv:1611.04766 pages 3-5) (read)
- `taylor_variables`: [Izzo2016] Section 3.1, Eq. (2) and the example after it: the variables are x_i = a_i + dx_i (arXiv:1611.04766 page 4) (read)

### `kozmos.core.units`

- `unit_from_suffix`: [SIBrochure9] Table 7 (SI prefixes, p. 138), Table 8 (non-SI units, pp. 140-141), Section 5.2 (unit symbols, p. 142) (read)
- `with_units`: [SIBrochure9] Section 2.3.3 and Table 3 (dimensions of quantities, p. 132), Section 5.2 (p. 142) (read)

### `kozmos.cosmology.cmb_likelihood`

- `bandpower_residuals`: [PrinceDunkley2019] Eq. (1) (arXiv:1909.05869 page 2); the code of the paper (planck_lite_py.py, commit 2c0d0f6) divides the theory by the square of the calibration (read)
- `bandpowers`: [PrinceDunkley2019] Eq. (1): -2 ln L = (C_th - C_data)^T Q^-1 (C_th - C_data) for the binned spectra (arXiv:1909.05869 page 2) (read)
- `bin_spectrum`: [PrinceDunkley2019] Eq. (4), Eq. (5): C_b = sum_l w_l C_l with w_l = l (l + 1) / sum_l l (l + 1) (arXiv:1909.05869 page 3) (read)
- `lensing_bandpowers`: [Qu2024] Eq. (48): a Gaussian likelihood for the bandpowers of the lensing spectrum (arXiv:2304.05202 page 37) (read)
- `lensing_residuals`: [Qu2024] Eq. (48) for the likelihood and table 4 for C^kappa = [L (L + 1)]^2 C^phi / 4 (arXiv:2304.05202 pages 36, 37) (read)
- `windowed_bandpowers`: [Louis2025] section 6.2, Eq. (33): -2 ln L = (D_th - D_data) Sigma^-1 (D_th - D_data) for the bandpowers of the microwave background without foregrounds (arXiv:2503.14452 page 26) (read)
- `windowed_residuals`: [Camphuis2025] Eq. (42): C_l - beta l dC_l/dl for the aberration, and section V.D: the same two calibrations (arXiv:2506.20707 pages 26, 28) (read); [Louis2025] section 6.2, the sentence after Eq. (33): a single overall calibration and a single polarization efficiency (arXiv:2503.14452 page 26) (read)

### `kozmos.cosmology.dark_energy`

- `acceleration_onset_redshift`: [Frieman2008] Eq. q (sec2.tex line 136-141): q = -a_ddot/(a H^2); acceleration for q < 0 (read)
- `age_gyr`: [ChevallierPolarski2001] age integral t(z) = ∫_0^{1/(1+z)} dx / (x H(x)) (age.tex line 343) (read); [Frieman2008] Eq. cosmic_time (sec2.tex lines 244-247): t(z) = ∫_z^∞ dz'/[(1+z') H(z')] (read)
- `big_rip_time_gyr`: [Frieman2008] sec9.tex lines 51-58: for w<-1, rho_DE ∝ a^beta, beta = -3(1+w); (t_inf - t_0) ≃ 2/(beta H0) (read)
- `cosmological_constant_lambda`: [Frieman2008] sec2.tex lines 59-62: Lambda = 8 pi G rho_VAC = -8 pi G p_VAC (read)
- `critical_density_kg_m3`: [Frieman2008] sec2.tex line 93: rho_crit = 3 H0^2 / 8 pi G (read); [Copeland2006] text after Eq. (conteq) and Eq. (acceleq): rho_c(t) = 3 H^2(t) / 8 pi G (hepthv3.tex line 632) (read)
- `de_eos`: [Linder2003] TeX label wa (expprl2.tex lines 147-150): w(a) = w0 + wa (1-a) = w0 + wa z/(1+z) (read)
- `de_mass_density_kg_m3`: [Frieman2008] Eq. q (sec2.tex line 140) with Eq. rho_scaling (sec2.tex lines 76-79) (read)
- `de_rho_ratio`: [Linder2003] TeX label wa and the sentence after it (expprl2.tex lines 147-152) (read); [Frieman2008] Eq. rho_scaling (sec2.tex lines 76-79) (read)
- `deceleration_parameter`: [Frieman2008] Eq. q (sec2.tex line 136-137): q = -a_ddot/(a H^2) = (1/2) sum_i Omega_i (1 + 3 w_i) (read)
- `hubble_parameter_km_s_mpc`: [Hogg1999] Eq. 14 (TeX label eq:ez, cosmography.tex lines 238-246): H(z) = H0 E(z) (read)
- `matter_de_equality_redshift`: [Frieman2008] Fig. growth caption (sec2.tex line 278): dark energy dominates when 1+z = (Omega_M/Omega_DE)^{1/(3w)} (read)
- `matter_radiation_equality_redshift`: [Frieman2008] sec2.tex lines 85-88: rho_M ∝ (1+z)^3, rho_R ∝ (1+z)^4 (read)
- `omega_curvature`: [Hogg1999] Eq. 14 (TeX label eq:ez, cosmography.tex lines 238-241) (read); [Frieman2008] Eq. feq (sec2.tex line 48): H^2 = 8 pi G rho / 3 - k/a^2 + Lambda/3 (read)
- `omega_de`: [Frieman2008] Eq. q (sec2.tex line 140) and Eq. rho_scaling with w = -1 (sec2.tex lines 76-79, 88-89) (read)
- `omega_matter`: [Frieman2008] Eq. q (sec2.tex line 140): Omega_i(z) = rho_i(z) / rho_crit(z); rho_M ∝ (1+z)^3 (sec2.tex line 86) (read)
- `omega_radiation`: [Frieman2008] Eq. q (sec2.tex line 140); rho_R ∝ (1+z)^4 (sec2.tex lines 87-88) (read)
- `total_eos`: [Frieman2008] Eq. q (sec2.tex line 136-137) and w_i = p_i/rho_i (sec2.tex line 68) (read)

### `kozmos.cosmology.distance_ladder`

- `hubble_constant_range`: [Riess2022] Eq. (1): m = mu + M + b (log P - 1) + Z [O/H] and Eq. (6) (arXiv:2112.04510 pages 9, 12) (read)
- `solve_ladder`: [Riess2022] Eq. (1)-(6): y = L q, chi2 = (y - L q)^T C^-1 (y - L q), q = (L^T C^-1 L)^-1 L^T C^-1 y (arXiv:2112.04510 pages 9 to 12) (read)

### `kozmos.cosmology.distance_likelihood`

- `acoustic_scale_h_mpc`: [DESI2025DR2] Eq. (17): h r_d in Mpc, with h = H0 / (100 km/s/Mpc) (arXiv:2503.14738 page 19) (read)
- `bao_distance_hubble_units`: [DESI2025DR2] Eq. (3)-(5) for D_M and D_H; text after Eq. (12): D_V = (z D_M^2 D_H)^(1/3) (arXiv:2503.14738 pages 4, 11) (read)
- `bao_fit`: [DESI2025DR2] Section II.A and Eq. (17): BAO alone constrain Omega_m and h r_d (arXiv:2503.14738 pages 4, 19) (read)
- `supernova_data`: [DESI2025DR2] Section IV.C: supernova magnitudes with their full covariance matrix (arXiv:2503.14738 page 18) (read)
- `supernova_fit`: [DESI2025DR2] Section IV.C: the absolute magnitude is marginalized over (arXiv:2503.14738 page 18) (read)

### `kozmos.cosmology.distances`

- `angular_diameter_distance_mpc`: [Hogg1999] Eq. 18 (read)
- `angular_diameter_distance_z1_z2_mpc`: [Hogg1999] Eq. 19 (read)
- `comoving_distance_mpc`: [Hogg1999] Eq. 15 (read)
- `comoving_volume_element_mpc3_sr`: [Hogg1999] Eq. 28 (read)
- `comoving_volume_mpc3`: [Hogg1999] Eq. 29 (read)
- `distance_modulus`: [Hogg1999] Eq. 25 (read)
- `doppler_redshift`: [Hogg1999] Eq. 9 (read)
- `doppler_velocity_km_s`: [Hogg1999] Eq. 9 (read)
- `e_function`: [Frieman2008] Eq. rz (sec2.tex line 177) and Eq. rhow (sec2.tex lines 82-88) (read); [Linder2003] TeX label wa and the sentence after it (expprl2.tex lines 147-152) (read); [Brout2022] H(z) equation (TeX label eq:hz) (read); [Hogg1999] Eq. 14 (read)
- `hubble_distance_mpc`: [Hogg1999] Eq. 4 (read)
- `hubble_time_gyr`: [Hogg1999] Eq. 3 (read)
- `lookback_time_gyr`: [Hogg1999] Eq. 30 (read)
- `luminosity_distance_mpc`: [Hogg1999] Eq. 21 (read)
- `peculiar_velocity_km_s`: [Hogg1999] Eq. 10 (read)
- `transverse_comoving_distance_mpc`: [Hogg1999] Eq. 16 (read)

### `kozmos.cosmology.early_universe`

- `cmb_prior_chi2`: [DESI2025DR2] Appendix A, Eq. (A1), (A2) (arXiv:2503.14738 page 40) (read)
- `decoupling_redshift`: [Aizpuru2021] Eq. (A4): fit to CLASS with HyRec-2, accurate to 0.0005 % (arXiv:2106.00428 page 7) (read)
- `drag_redshift`: [Aizpuru2021] Eq. (A2): fit to CLASS with HyRec-2, accurate to 0.001 % (arXiv:2106.00428 page 6) (read)
- `neutrino_density_h2`: [Komatsu2011] Eq. (23)-(25) (arXiv:1001.4538 page 15) (read)
- `neutrino_mass_factor`: [Komatsu2011] Eq. (25): f(y) = 120 / (7 pi^4) integral_0^inf dx x^2 sqrt(x^2 + y^2) / (e^x + 1) (arXiv:1001.4538 page 15) (read)
- `photon_density_h2`: [Komatsu2011] text after Eq. (27): Omega_gamma = 2.469e-5 h^-2 for T = 2.725 K (arXiv:1001.4538 page 16) (read)
- `sound_horizon_mpc`: [Komatsu2011] Eq. (15) with H(a) of Eq. (27) (arXiv:1001.4538 pages 13, 16) (read)
- `with_radiation`: [Komatsu2011] Eq. (27) (arXiv:1001.4538 page 16) (read)

### `kozmos.cosmology.growth`

- `fsigma8`: [Linder2005] Eq. grot (groexpprdv2.tex line 192): the growth equation is linear and scale independent (read)
- `growth_factor`: [Linder2005] Eq. groq (groexpprdv2.tex lines 215-216) with g = delta/a (line 204) (read)
- `growth_index_gamma`: [Linder2005] Eq. gamma (groexpprdv2.tex line 366): gamma = 0.55 + 0.05 [1 + w(z=1)]; Eq. gammam1 (line 386): gamma = 0.55 + 0.02 [1 + w(z=1)] for w < -1 (read)
- `growth_log_slope`: [Linder2005] Eq. gapx (groexpprdv2.tex line 341): g(a) = exp ∫ dln a [Omega_m(a)^gamma - 1], g = delta/a (line 204) (read)
- `growth_log_slope_from_index`: [Linder2005] Eq. gapx (groexpprdv2.tex line 341) and f = 1 + dln g/dln a (read)
- `growth_suppression`: [Frieman2008] Eq. growth (sec2.tex lines 300-303), solution in matter domination delta ∝ a (read); [Linder2005] Eq. groq (groexpprdv2.tex lines 215-216) with g = delta/a (line 204), primes = d/dln a (line 210) (read)
- `growth_suppression_from_index`: [Linder2005] Eq. gapx (groexpprdv2.tex line 341): g(a) = exp ∫_0^a dln a [Omega_m(a)^gamma - 1] (read)

### `kozmos.cosmology.growth_likelihood`

- `growth_fit`: [Alam2021] Section V.B.1: sigma_8 from the growth measurements alone in a flat LCDM model (arXiv:2007.08991 page 24) (read)
- `growth_residuals`: [Alam2021] Table III, rows f sigma_8 (arXiv:2007.08991 page 13) (read)

### `kozmos.cosmology.history`

- `comoving_distance_hubble_units`: [DESI2025DR2] Eq. (4): D_M(z) = (c / H0) integral_0^z dz' / (H(z') / H0) in a flat universe (arXiv:2503.14738 page 4) (read)
- `distance_modulus_shape`: [DESI2025DR2] text after Eq. (5) and Section I (arXiv:2503.14738 page 5): D_L(z) = (1 + z) D_M(z) (read)
- `linear_growth`: [Demianski2004] Eq. (28): delta'' + 2 H delta' - 4 pi G rho_m delta = 0, and Eq. (33): f = d ln delta / d ln a (arXiv:astro-ph/0410445 pages 6-7) (read)

### `kozmos.cosmology.hubble_diagram`

- `best_absolute_magnitude`: [Brout2022] eq:likelihood (read)
- `log_likelihood`: [Brout2022] eq:likelihood, eq:sh0eslikelihood (read)
- `prepare_data`: [Brout2022] Section 4: z < ~0.01 is not used in the Hubble diagram; eq:dmuprime (read)
- `residual_vector`: [Brout2022] eq:dmu, eq:dmuprime, eq:dl (read)

### `kozmos.cosmology.noether_dark_energy`

- `flat_minisuperspace_lagrangian`: [TsamparlisPaliathanasis2018] Eq. (120), Eq. (121) with Eq. (117)-(119), epsilon = 1 (arXiv:1806.05888 pages 25-26) (read)
- `minisuperspace_coordinates`: [TsamparlisPaliathanasis2018] Eq. (117), Eq. (118): r = sqrt(8/3) a^(3/2), theta = sqrt(3/8) phi, x = r cosh theta, y = r sinh theta (read)
- `minisuperspace_lagrangian`: [TsamparlisPaliathanasis2018] Eq. (116) with epsilon = 1 (arXiv:1806.05888 page 25) (read)
- `symmetric_growth`: [Demianski2004] Eq. (31): delta ~ t^(2/3) 2F1(1/3, 7/6; 11/6; (3 H0 - 2) / (3 H0 - 4) t^2), and Eq. (34) for the growth rate (arXiv:astro-ph/0410445 pages 6-7) (read)
- `symmetric_potential`: [RubanoScudellaro2002] Eq. (8), Eq. (9): V = B^2 exp(-sigma phi), sigma^2 = 12 pi G / c^2 (arXiv:astro-ph/0103335 page 3) (read)
- `thawing_age_gyr`: [RubanoScudellaro2002] Eq. (46) and the text after it (arXiv:astro-ph/0103335 page 8): t_s = 1.14 / H0 and t_0 = 13e9 years for Omega_m = 0.3, h = 0.7 (read)
- `thawing_e_function`: [RubanoScudellaro2002] Eq. (32)-(35) (arXiv:astro-ph/0103335 page 6): a(tau), (1 + z)^3, H and Omega_m of the solution with u_2 = v_2 = 0 (read)
- `thawing_eos`: [RubanoScudellaro2002] Eq. (22) (equation of state in the variables u, v) and Eq. (31): w = -(3 + 2 tau^2) / (3 + 4 tau^2) (arXiv:astro-ph/0103335 pages 5-6) (read)
- `thawing_potential_amplitudes`: [RubanoScudellaro2002] Eq. (45): tau_0 as a function of Omega_m0 (arXiv:astro-ph/0103335 page 8) (read)

### `kozmos.cosmology.nonlinear_power`

- `nonlinear_power`: [Takahashi2012] appendix, Eq. (A1)-(A14) (arXiv:1208.2701 page 10) (read)

### `kozmos.cosmology.particle_mesh`

- `evolve`: [KlypinHoltzman1997] Eq. (8), (10), (14): leapfrog in the scale factor (arXiv:astro-ph/9712217 page 3) (read)
- `lagrangian_growth`: [Crocce2006] Eq. (A3), (A5)-(A6): the equation for the displacement and its solution -3/7 a^2 for Omega_m = 1 (arXiv:astro-ph/0606505 page 13) (read)
- `lagrangian_start`: [Crocce2006] Eq. (A5)-(A8): x = q - D_1 grad phi_1 + D_2 grad phi_2 and the velocities (arXiv:astro-ph/0606505 page 13) (read)
- `mesh_force`: [KlypinHoltzman1997] Section 3: density with cloud-in-cell weights, Eq. (16) for the acceleration on the grid, the same weights for the interpolation (arXiv:astro-ph/9712217 pages 3-4) (read)
- `mesh_potential`: [KlypinHoltzman1997] Eq. (9) and (15): the Laplacian as a sum over the six neighbours, solved exactly with a Fourier transform (arXiv:astro-ph/9712217 page 3) (read)

### `kozmos.cosmology.power_spectrum`

- `linear_power`: [Schaefer2009] Eq. (7) and the text before Eq. (9): P(k) ~ k^n T^2(k), normalized to sigma_8 (arXiv:0808.0203 page 2) (read)
- `no_wiggle_transfer`: [EisensteinHu1998] Eq. (26), (28)-(31): transfer function without acoustic oscillations (arXiv:astro-ph/9709112 pages 12-15) (read)
- `top_hat_sigma`: [Schaefer2009] Eq. (9): sigma_R^2 = (1 / 2 pi^2) integral dk k^2 P(k) W^2(k R) (arXiv:0808.0203 page 2) (read)
- `top_hat_window`: [Schaefer2009] text after Eq. (9): W(x) = 3 j_1(x) / x (arXiv:0808.0203 page 2) (read)

### `kozmos.cosmology.random_field`

- `cloud_in_cell`: [Sefusatti2016] Eq. (7), (13), (16): cloud-in-cell weights 1 - |s| (arXiv:1512.07295 page 3) (read)
- `displacement_field`: [Schaefer2009] Eq. (24) with Laplace Psi = delta (arXiv:0808.0203 page 4) (read)
- `gaussian_random_field`: [Schaefer2009] Eq. (6): <delta(k) delta(k')> = (2 pi)^3 delta_D(k + k') P(k) (arXiv:0808.0203 page 2) (read)
- `tidal_tensor`: [Schaefer2009] Eq. (27): Psi_ij = d_i d_j Psi (arXiv:0808.0203 page 4) (read)
- `zeldovich_density`: [Schaefer2009] Eq. (17), (18), (24): x = q - D grad Psi (arXiv:0808.0203 pages 3-4) (read)

### `kozmos.cosmology.scalar_field`

- `exponential_fixed_points`: [Copeland2006] TABLE I (TeX label crit, hepthv3.tex lines 3909-3946) and the eigenvalue list (lines 3949-3987, Eq. musca for point d) (read)
- `exponential_quintessence_rhs`: [Copeland2006] Eq. autoquin1, autoquin2 (hepthv3.tex lines 3831-3843) with epsilon = +1 and Gamma = 1 (line 3902) (read)
- `integrate_exponential_quintessence`: [Copeland2006] Eq. autoquin1, autoquin2 (hepthv3.tex lines 3831-3843); Eq. wphiquin, Omephiquin, weffquin (read)
- `integrate_quintessence`: [Copeland2006] Eq. phieqF (hepthv3.tex line 2586), Eq. H2 (line 2622), rho and p (lines 2614-2615), Eq. ddota (line 2625); Hdot = -(kappa^2/2)[phi_dot^2 + (1+w_m) rho_m] (line 3806) (read)
- `scalar_eos`: [Copeland2006] equation of state w_phi = (phi_dot^2 - 2V)/(phi_dot^2 + 2V) (hepthv3.tex lines 2662-2664) (read)
- `scalar_omega_phi`: [Copeland2006] Eq. Omephiquin (hepthv3.tex line 3871): Omega_phi = x^2 + y^2 (epsilon = +1) (read)
- `scalar_p`: [Copeland2006] text after Eq. (T_mu_nu): p = phi_dot^2/2 - V (hepthv3.tex line 2615) (read)
- `scalar_rho`: [Copeland2006] text after Eq. (T_mu_nu): rho = phi_dot^2/2 + V (hepthv3.tex line 2614) (read)
- `scalar_w_eff`: [Copeland2006] Eq. weffquin (hepthv3.tex line 3881): w_eff = w_m + (1-w_m) x^2 - (1+w_m) y^2 (read)
- `scalar_w_phi`: [Copeland2006] Eq. wphiquin (hepthv3.tex line 3865): w_phi = (x^2 - y^2)/(x^2 + y^2) (read)
- `slow_roll_eos`: [ScherrerSen2008] Eq. (23): 1 + w = (lambda_0^2 / 3) [1 / sqrt(O) - (1 / O - 1) artanh sqrt(O)]^2 with O = Omega_phi (arXiv:0712.3450 page 3) (read)
- `thawing_history`: [Copeland2006] Eq. phieqF (hepthv3.tex line 2586) and Eq. H2 (line 2622), as in ``integrate_quintessence`` (read)

### `kozmos.ephemeris.kepler`

- `eccentric_anomaly`: [MurrayCorreia2010] TeX label eq37 (Kepler's equation), eq38-eq39 (Newton-Raphson) (read)
- `orbital_period_s`: [MurrayCorreia2010] TeX label eq19 (read)
- `orbital_speed_m_s`: [MurrayCorreia2010] TeX label eq30 (read)
- `true_anomaly`: [MurrayCorreia2010] TeX label eq17 and eq33 (read)

### `kozmos.galaxies.abundance`

- `halo_bias`: [ShethTormen1999] Eq. (12): b = 1 + (a nu - 1)/delta_1 + (2 p / delta_1) / (1 + (a nu)^p) (arXiv:astro-ph/9901122 page 4) (read)
- `halo_mass_function`: [Tinker2008] Eq. (2): dn/dM = f(sigma) rho_mean / M  d ln(1/sigma) / dM (arXiv:0803.2706 page 7) (read)
- `halo_multiplicity_function`: [Tinker2008] Eq. (3), Table 2; Eq. (5)-(8) for the redshift (arXiv:0803.2706 pages 7, 9, 12) (read); [ShethTormen1999] Eq. (10): nu f(nu) = A (1 + 1/nu'^p) (nu'/2)^(1/2) exp(-nu'/2) / sqrt(pi), nu' = a nu, a = 0.707, p = 0.3; Press and Schechter: a = 1, p = 0, A = 1/2 (arXiv:astro-ph/9901122 page 3) (read)
- `lagrangian_radius_mpc`: [Tinker2008] text before Eq. (2): R = (3 M / 4 pi rho_mean)^(1/3) (arXiv:0803.2706 page 7) (read)
- `match_abundance`: [Moster2013] section 3.1: abundance matching, galaxies and haloes are paired in the order of their masses (arXiv:1205.5807 page 4) (read)
- `schechter_luminosity_density`: [MadauDickinson2014] Eq. (14): rho = Gamma(2 + alpha, L_min/L*) phi* L* for a Schechter function (arXiv:1403.0007 page 46) (read)
- `stellar_mass_of_halo`: [Moster2013] Eq. (2): m/M = 2 N [(M/M_1)^-beta + (M/M_1)^gamma]^-1 (arXiv:1205.5807 page 4); Eq. (11)-(14), Table 1 (page 8) (read)

### `kozmos.galaxies.angular_momentum`

- `halo_spin_parameter`: [Bullock2001] Eq. (5): lambda' = J / (sqrt 2 M V R) (arXiv:astro-ph/0011001 page 3) (read)
- `second_moments`: [Schaefer2009] Eq. (28): I_bs = rho_0 a^3 integral d^3q (q - q_mean)_b (q - q_mean)_s (arXiv:0808.0203 page 4) (read)
- `spin_parameter`: [Schaefer2009] Eq. (62): lambda = L sqrt|E| / (G M^(5/2)) (arXiv:0808.0203 page 8) (read)
- `tidal_angular_momentum`: [Schaefer2009] Eq. (23)-(29) (arXiv:0808.0203 page 4) (read)
- `turnaround_spin_parameter`: [Schaefer2009] Eq. (29), (62), and the text after Eq. (29): the torque works until turnaround (arXiv:0808.0203 pages 4, 8) (read)

### `kozmos.galaxies.halo`

- `disc_in_nfw_halo`: [MoMaoWhite1998] Eq. (24)-(31) and the iteration described after Eq. (31) (arXiv:astro-ph/9707093 pages 10-12) (read)
- `exponential_disc_velocity`: [MoMaoWhite1998] Eq. (30) and the text after Eq. (31): rotation curve of the disc alone (arXiv:astro-ph/9707093 page 11-12) (read)
- `isothermal_disc_scale_length_kpc`: [MoMaoWhite1998] Eq. (12): R_d = (1 / sqrt 2) (j_d / m_d) lambda r_200 (arXiv:astro-ph/9707093 page 6) (read)
- `nfw_energy_factor`: [MoMaoWhite1998] Eq. (22), (23): E = -(G M^2 / 2 r_200) f_c (arXiv:astro-ph/9707093 page 10) (read)
- `nfw_mass_fraction`: [MoMaoWhite1998] Eq. (18)-(21), the profile of [NFW1997] (arXiv:astro-ph/9707093 pages 9-10) (read)
- `virial_mass_msun`: [MoMaoWhite1998] Eq. (2): M = V_c^3 / (10 G H) (arXiv:astro-ph/9707093 page 5) (read)
- `virial_radius_kpc`: [MoMaoWhite1998] Eq. (2): r_200 = V_c / (10 H) (arXiv:astro-ph/9707093 page 5) (read)

### `kozmos.galaxies.halo_finder`

- `bound_members`: [Porciani2002] Section 3: iterative removal of the most unbound particle (arXiv:astro-ph/0105123 page 4) (read)
- `corrected_halo_size`: [Warren2006] Eq. (3) (arXiv:astro-ph/0506395 page 2) (read)
- `friends_of_friends`: [Porciani2002] Section 3: groups with a linking length of 0.2 mean particle separations (arXiv:astro-ph/0105123 page 4) (read)
- `halo_angular_momentum`: [Porciani2002] Eq. (1) and (3): angular momentum about the centre of mass (arXiv:astro-ph/0105123 pages 2-3) (read)
- `halo_multiplicity`: [Warren2006] Eq. (5), (8): f = A (sigma^-a + b) exp(-c / sigma^2) (arXiv:astro-ph/0506395 pages 2-3) (read); [Jenkins2001] Eq. (9): f = 0.315 exp(-|ln(1/sigma) + 0.61|^3.8) for friends-of-friends haloes with a linking length of 0.2 (arXiv:astro-ph/0005260 page 9) (read)

### `kozmos.galaxies.potentials`

- `hernquist_potential`: [Helmi2004] Eq. (3): spherical bulge of Hernquist (arXiv:astro-ph/0309579 page 2) (read)
- `kuzmin_kutuzov_potential`: [VieiraRamosCaro2014] Eq. (5) (arXiv:1305.7078 page 4) (read)
- `logarithmic_potential`: [Helmi2004] Eq. (1): Phi = v^2 ln(R^2 + z^2 / q^2 + d^2) (arXiv:astro-ph/0309579 page 2) (read)
- `milky_way_potential_km2_s2`: [Helmi2004] Eq. (1)-(3) and the parameters below them (arXiv:astro-ph/0309579 page 2) (read)
- `miyamoto_nagai_potential`: [Helmi2004] Eq. (2): disc of Miyamoto and Nagai (arXiv:astro-ph/0309579 page 2); also [VieiraRamosCaro2014] Eq. (4) (read)
- `spheroidal_coordinates`: [VieiraRamosCaro2014] Eq. (6) and (7), without the factor 2 on their left sides: coordinate hyperbolae and ellipses (arXiv:1305.7078 page 4) (read)

### `kozmos.galaxies.spherical_halo`

- `halo_spin`: [Bullock2001] Eq. (4), (5): angular momentum about the centre of mass, lambda' = J / (sqrt 2 M V R) (arXiv:astro-ph/0011001 page 3) (read)
- `spherical_haloes`: [Bullock2001] Section 2.1: distinct haloes, virial radius from the mean overdensity (arXiv:astro-ph/0011001 page 3) (read)

### `kozmos.geometry.cartan`

- `connection_forms`: [GibbonsKallosh1995] Eq. (8) and the spin connection 1-form (arXiv:hep-th/9407118 page 8) (read)
- `curvature_forms`: [GibbonsKallosh1995] Eq. (8) (arXiv:hep-th/9407118 page 8) (read)
- `euler_form`: [GibbonsKallosh1995] Eq. (7) for four dimensions (arXiv:hep-th/9407118 page 8) (read)
- `pontryagin_form`: [GibbonsKallosh1995] Eq. (8) for the curvature; the invariant tr R ^ R beside Eq. (7) (arXiv:hep-th/9407118 page 8) (read)

### `kozmos.geometry.forms`

- `codifferential`: [Carroll1997] Eq. (1.82), (1.87), (1.88): the exterior derivative and the dual (arXiv:gr-qc/9712019 pages 22, 23) (read)
- `coordinate_forms`: [Carroll1997] Eq. (1.79): the coordinate basis dx^mu (arXiv:gr-qc/9712019 page 21) (read)
- `exterior_derivative`: [Carroll1997] Eq. (1.82)-(1.84) (arXiv:gr-qc/9712019 page 22) (read)
- `hodge_star`: [Carroll1997] Eq. (1.87), (1.88) with the tensor of Eq. (2.42) (arXiv:gr-qc/9712019 pages 23, 52) (read)
- `integrate_form`: [Carroll1997] Eq. (2.45)-(2.49): integration of forms, Stokes' theorem (arXiv:gr-qc/9712019 pages 53, 54) (read)
- `interior_product`: [Carroll1997] Eq. (5.5): the value of a form on a vector (arXiv:gr-qc/9712019 page 130) (read)
- `lie_derivative`: [Carroll1997] Eq. (5.19)-(5.24): Lie derivative of a tensor (arXiv:gr-qc/9712019 page 136) (read)
- `pullback`: [Carroll1997] Eq. (5.5), (5.6): the pullback of 1-forms (arXiv:gr-qc/9712019 page 130) (read)
- `wedge`: [Carroll1997] Eq. (1.79), (1.81) (arXiv:gr-qc/9712019 pages 21, 22) (read)

### `kozmos.inversion.smooth_solutions`

- `backus_gilbert`: [HansenLupo2019] Eq. (11)-(17), (19), (21)-(23): the method of Backus and Gilbert, g = W^-1 R / (R^T W^-1 R) with W = (1 - lambda) A + lambda Cov (arXiv:1903.06476 pages 3, 4) (read)
- `tikhonov`: [Hansen2008] Eq. (2.6): x = argmin |A x - b|^2 + lambda^2 |L x|^2 (page 12 of the manual); Eq. (2.41): the smallest |L x| with |A x - b| <= delta (page 25) (read)

### `kozmos.inversion.strict_limits`

- `confidence_limit`: [Stark1990] section 3.1, Eq. (25), (26): lambda . delta bounds the functional for every model of the class if lambda . f(t) dominates its kernel (read)
- `linear_data`: [Hansen2008] Eq. (2.1): integral K(s, t) f(t) dt = g(s), a Fredholm equation of the first kind (page 9 of the manual) (read)
- `smallest_chi_square`: [Stark1990] section 2.2, Eq. (21): the misfit |f*[x] - delta| that defines the models consistent with the data (read)
- `strict_range`: [Stark1990] section 2.2, Eq. (11), (12): the interval [inf H, sup H] over the models that fit the data; section 3.2, Eq. (26): its dual for x >= 0, sup {lambda . delta - chi |lambda| : lambda . f(t) <= h(t)}; section 3.1: v(D) <= v(P) (read)
- `uncovered`: [Stark1990] section 5.2: for functions x >= 0 a vector lambda is admissible exactly if h(t) - lambda . f(t) >= 0 for all t (read)

### `kozmos.io.fits`

- `list_hdus`: [FITS2018] Eq. 1 and 2 (data size), Section 3.3-3.4 (HDU order), XTENSION keyword (read)
- `parse_header`: [Hierarch2009] FITS registered conventions page: 'The HIERARCH Keyword Convention', Description (read); [FITS2018] Section 3.3.1 and 4.1: header blocks, header card components; END keyword (read)
- `read_fits`: [FITS2018] Table 8 (BITPIX), Eq. 3 (BZERO, BSCALE), Section 5 (big-endian byte order), Fig. 1 (axis order) (read)
- `read_table`: [FITS2018] Section 7.3.1 (mandatory keywords, Eq. 8), 7.3.2 (TTYPEn, TSCALn, TZEROn, TNULLn, TDIMn, Table 19; Eq. 7 is printed in Section 7.2.2), 7.3.3 (Table 18, data types, main table), 7.3.5 (variable-length arrays, THEAP) (read)
- `write_fits`: [FITS2018] Section 3.3.1, 4.4.1 (mandatory keywords), Table 8, Section 5 (read)

### `kozmos.limits.convex_minimum`

- `minimize_convex`: [Boyd2004] algorithm 11.2, page 612 (primal-dual interior-point method), and Eq. (5.2), page 216 (lower bound from multipliers) (read)
- `point_inside`: [Boyd2004] Section 11.4.1, Eq. (11.19) and page 580 (phase I method: a point strictly inside from a minimization) (read)

### `kozmos.limits.distance_limits`

- `calibrated_supernova_nodes`: [Riess2022] Eq. (3): m_B = mu + M_B for supernovae in galaxies with Cepheids, simultaneously with those in the Hubble flow and their common covariance (arXiv:2112.04510 page 10) (read)
- `supernova_nodes`: [DESI2025DR2] Section IV.C: supernova magnitudes with their full covariance and a free absolute magnitude (arXiv:2503.14738 page 18) (read)

### `kozmos.limits.expansion_set`

- `later_hubble_distances`: [Sahni2008] Eq. (2.5)-(2.8): Om(z) = (H^2 / H0^2 - 1) / ((1 + z)^3 - 1) equals the matter density for a cosmological constant and exceeds it in quintessence (arXiv:0807.3548 page 3) (read); [Lewis2025] Section II, Eq. (1)-(3): the null energy condition says that the density of a conserved dark energy does not decrease with redshift (arXiv:2412.13894 page 3) (read)
- `ramp_history`: [Lewis2025] Section II: a dark energy that obeys the null energy condition has a density that does not decrease with redshift (arXiv:2412.13894 page 3) (read)

### `kozmos.limits.information_limits`

- `largest_power`: [Dette2009] Eq. (2.4) and the text below it: the distance to the closest member of the other model governs the power (arXiv:0908.1912 page 4) (read)
- `smallest_expected_length`: [Armstrong2018] Theorem 3.2: expected length of the shortest confidence set at a given member of a convex class (arXiv:1511.06028v4 page 20) (read)

### `kozmos.mechanics.axisymmetric`

- `axisymmetric_integrals`: [Markakis2014] Sections 2.1-2.5: H = p^2 / 2 + Phi, invariants K^{ij} p_i p_j + K that commute with L_z (arXiv:1202.5228 pages 3-5) (read)
- `two_centre_potential`: [Markakis2014] Eq. (32): two masses at z = a and z = -a (arXiv:1202.5228 page 5), and [Cariglia2014] Eq. (77) for unequal ones (read)
- `vinti_potential`: [Markakis2014] Eq. (33), (34): the oblate case, Vinti's potential of a planet (arXiv:1202.5228 page 5) (read)
- `zonal_potential`: [Markakis2014] Eq. (29): Phi = -sum_L M_L P_L(z/r) / r^(L+1) (arXiv:1202.5228 page 5) (read)

### `kozmos.mechanics.energy`

- `accelerations_m_s2`: [DehnenRead2011] TeX label eqn:direct (line 255): a_i = -G sum_{j != i} m_j (x_i - x_j) / |x_i - x_j|^3; Plummer softening eq:plummer (line 1515) (read)
- `barycenter_m`: [MurrayCorreia2010] TeX label eq49 (position of the centre of mass of two bodies) (read)
- `barycenter_velocity_m_s`: [MurrayCorreia2010] TeX label eq50 and the sentence after it (dR/dt = V = constant) (read)
- `eccentricity_from_vis_viva_constant`: [MurrayCorreia2010] TeX label eq22 (h = sqrt(G(m1 + m2) a (1 - e^2))) and eq24, eq30 (read)
- `escape_speed_m_s`: [MurrayCorreia2010] TeX label eq24 (vis viva integral) (read)
- `kinetic_energy_j`: [DehnenRead2011] TeX line 1234 (virial theorem paragraph): T = sum_i (1/2) m_i |dx_i/dt|^2 (read)
- `potential_energy_j`: [DehnenRead2011] TeX label eqn:direct (line 255): H = sum p^2/2m - G sum_{j>i} m_i m_j / |x_i - x_j|; Plummer softening eq:plummer (line 1515) (read)
- `semi_major_axis_from_vis_viva_constant_m`: [MurrayCorreia2010] TeX label eq24 and eq30 (v^2 = mu (2/r - 1/a)) (read)
- `specific_angular_momentum_m2_s`: [MurrayCorreia2010] TeX label eq04 (r x dr/dt = h) (read)
- `total_angular_momentum`: [MurrayCorreia2010] TeX label eq04: r x dr/dt = h (angular momentum integral, per unit mass) (read)
- `total_energy_j`: [DehnenRead2011] TeX label eqn:direct (line 255), the Hamiltonian H = T + W (read)
- `total_momentum`: [DehnenRead2011] TeX text after eqn:direct (line 255): p_i = m_i dx_i/dt (read)
- `uniform_sphere_binding_energy_j`: [Chiang2020] TeX line 256 (after label eq:Ag): gravitational potential energy of a uniform density sphere -3 G M^2 / (5 R_p) (read)
- `virial_ratio`: [DehnenRead2011] TeX lines 1233-1236 (virial theorem): 2T + W = 0 (line 1233) with T = sum (1/2) m |dx/dt|^2 (line 1234) and W = sum m_i x_i . d2x_i/dt2 (line 1236) (read)
- `vis_viva_constant_m2_s2`: [MurrayCorreia2010] TeX label eq24 (vis viva integral): v^2/2 - G(m1 + m2)/r = C (read)

### `kozmos.mechanics.hamiltonian`

- `canonical_symmetry_variation`: [BanadosReyes2016] Eq. (invNoe) (line 421): delta_s q = eps dQ/dp, delta_s p = -eps dQ/dq (read)
- `conformal_particle_charges`: [BanadosReyes2016] conformal particle in Hamiltonian form, lines 473-475: H = p^2/2m + alpha/q^2, Q = -t H + p q / 2, K = t^2 H + 2 t Q - m q^2 / 2 (read)
- `hamilton_equations`: [BanadosReyes2016] Hamilton's equations after Eq. (Poissonpoint), lines 402-403: qdot = dH/dp, pdot = -dH/dq (read)
- `hamiltonian_from_lagrangian`: [BanadosReyes2016] Eq. (ha) (line 393) together with Eq. (action0) (line 97) (read)
- `integrate_hamiltonian`: [BanadosReyes2016] Hamilton's equations, lines 402-403 (after Eq. (Poissonpoint)) (read)
- `observable_derivative`: [BanadosReyes2016] Eq. (GH) (line 409): dG/dt = [G, H] + dG/dt (explicit) (read)
- `poisson_bracket`: [BanadosReyes2016] Eq. (Poissonpoint) (line 397): [F, G] = dF/dq dG/dp - dF/dp dG/dq (read)

### `kozmos.mechanics.hidden_symmetry`

- `lifted_metric`: [Cariglia2014] Section IV.B, Eq. (177): the metric with one more coordinate; Eq. (145), (147) for the momenta p_i - A_i (arXiv:1411.1262 pages 25 and 22) (read)
- `polynomial_integrals`: [Cariglia2014] Section IV.B, Eq. (180)-(185): a polynomial integral of degree p and a Killing tensor of rank p are the same thing (arXiv:1411.1262 pages 25-26) (read)

### `kozmos.mechanics.integrability`

- `axisymmetric_integral_bound`: [Markakis2014] Sections 2.1-2.5: invariants polynomial in the momenta that commute with L_z (arXiv:1202.5228 pages 3-5) (read)
- `polynomial_integral_bound`: [KruglikovMatveev2012] Section 2: an upper bound from the prolongation at one point (arXiv:1111.4690 pages 2-6) (read); [Cariglia2014] Section IV.B, Eq. (177), (180)-(185): integrals of degree d are Killing tensors of rank d of the lifted metric (arXiv:1411.1262 pages 25-26) (read)

### `kozmos.mechanics.integrators`

- `forest_ruth_step`: [Chin2003] TeX label fr (line 167): T4(eps) = T2(w1 eps) T2(w0 eps) T2(w1 eps), s = 2^(1/3), w1 = 1/(2 - s), w0 = -s/(2 - s); T2 of label second (line 160) is drift-kick-drift (read)
- `integrate`: [DehnenRead2011] TeX label eq:leapfrog (line 437), eqn:kdk:a (line 445) for scheme 'kdk' (read); [Chin2003] TeX label second (line 160) for scheme 'dkd' and label fr (line 167) for scheme 'forest_ruth' (read)
- `leapfrog_dkd_step`: [DehnenRead2011] TeX label eqn:opsplit (line 393), eqn:kick:drift (line 406); footnote after eqn:kdk:a (line 462) names the drift-kick-drift version (read)
- `leapfrog_kdk_step`: [DehnenRead2011] TeX label eq:leapfrog (line 437) and eqn:kdk:a (line 445): kick, drift, kick; eqn:kdk:b (line 471) (read)
- `relative_drift`: [DehnenRead2011] caption of figure fig:force_schematic (TeX lines 544-547): 'Fractional change in energy for the Kepler problem' (read)
- `symplectic_step_separable`: [Chin2003] TeX label second (line 160): e^(eps T/2) e^(eps V) e^(eps T/2) with T = p d/dq the drift and V = F d/dp the kick (lines 124-125), i.e. drift-kick-drift; order 4: label fr (line 167) (read); [DehnenRead2011] TeX label eqn:opsplit (line 393) and eqn:kick:drift (line 406): H = T(p) + V(x) and the two exact maps (drift, kick) (read)

### `kozmos.mechanics.lagrangian`

- `action`: [BanadosReyes2016] Eq. (action0) (line 97): I[q] = integral dt L(q, qdot, t) (read)
- `euler_lagrange_accelerations`: [BanadosReyes2016] Eq. (eom) (line 101) (read)
- `euler_lagrange_residual`: [BanadosReyes2016] Eq. (eom) (line 101) (read)
- `generalized_forces`: [BanadosReyes2016] Eq. (eom) (line 101): the term dL/dq^i (read)
- `generalized_momenta`: [BanadosReyes2016] Eq. (eom) (line 101) and Eq. (qn) (line 236): the combination dL/d(qdot^i) (read)
- `inertia_matrix`: [BanadosReyes2016] Eq. (eom) (line 101) (read)
- `integrate_lagrangian`: [BanadosReyes2016] Eq. (eom) (line 101) (read)
- `jacobi_function`: [BanadosReyes2016] Eq. (qn) (line 236) with Eq. (dr) (line 166) and the boundary term K = -eps L of Eq. (ttt) (line 173-175) (read)

### `kozmos.mechanics.noether`

- `boost_boundary_term`: [BanadosReyes2016] Eq. (sym3) (line 226); derivation in this project (see boost_generator) (read)
- `boost_generator`: [BanadosReyes2016] Eq. (sym), Eq. (sym3) (lines 139, 226) and Eq. (qn) (line 236) (read)
- `noether_charge`: [BanadosReyes2016] Eq. (qn) (line 236): Q = K - dL/d(qdot^i) delta_s q^i (read)
- `planar_rotation_generator`: [BanadosReyes2016] Eq. (rot) (line 159), specialised to a rotation about the third axis in the plane (read)
- `rotation_generator`: [BanadosReyes2016] Eq. (rot) (line 159): delta_s r = alpha x r; Q = -alpha . (m r x rdot) Eq. (angular) (line 247) (read)
- `symmetry_defect`: [BanadosReyes2016] Eq. (sym) (line 139) and Eq. (sym3) (line 226): a symmetry has delta_s L = dK/dt for any q(t) (read)
- `symmetry_variation`: [BanadosReyes2016] Eq. (sym) (line 139) and Eq. (sym3) (line 226): delta I = integral dK/dt; delta_s L = dL/dq.delta_s q + dL/dv.d(delta_s q)/dt from the variation of Eq. (action0) and line 193 (read)
- `t_translation_boundary_term`: [BanadosReyes2016] K = -eps L of Eq. (ttt) (line 173-175) and line 249 (K = -eps L) (read)
- `t_translation_generator`: [BanadosReyes2016] Eq. (dr) (line 166), Eq. (trans) (line 187), K = -eps L from Eq. (ttt) (line 173-175) (read)
- `translation_generator`: [BanadosReyes2016] Eq. (sss) (line 127): translations of x and y are a symmetry; Eq. (Ip2) (line 374): joint translation of two particles (read)
- `weyl_boundary_term`: [BanadosReyes2016] line 301: 'the boundary term is K = -tL' for the Weyl symmetry (read)
- `weyl_generator`: [BanadosReyes2016] line 292: delta_s x = -eps t xdot + (eps/2) x, for the action of Eq. (Iconformal) (line 264) (read)

### `kozmos.mechanics.symmetry`

- `generalized_symmetries`: [Otto2023] Section 7.1, Proposition 11, Eq. (57) (a finite sample has the same null space almost surely) (read); [BanadosReyes2016] Eq. (sym) (line 139) and Eq. (sym3) (line 226): delta_s L = dK/dt for any q(t) (read)
- `point_symmetries`: [Otto2023] Section 5, Theorem 4, Eq. (32) (symmetries are the null space of a linear operator); Section 7.1, Proposition 11, Eq. (57) (a finite sample has the same null space almost surely) (read); [TsamparlisPaliathanasis2018] Section 5.4-5.5, Eq. (48) (Noether condition), Eq. (49) (generalized Killing equations), Eq. (47) (first integral), arXiv:1806.05888 pages 10-11 (read)
- `symmetry_algebra`: [BanadosReyes2016] Section 2.2, Eq. (2.47) (a charge generates its symmetry through the Poisson bracket) and Eq. (2.51) (read); [Govaerts2008] Section 5.5, Eq. (401) and Eq. (404): {gamma^a, gamma^b} = C^ab_c gamma^c + C^ab with constants C^ab, the central extension; Eq. (442)-(445): the free particle, C^ab = m; arXiv:0812.0721 pages 70, 76 (read)
- `symmetry_boundary_term`: [TsamparlisPaliathanasis2018] Eq. (47): the terms f - L xi, arXiv:1806.05888 page 10 (read)
- `symmetry_charge`: [TsamparlisPaliathanasis2018] Eq. (47): I = f - L xi - dL/dqdot^i (eta^i - xi qdot^i), arXiv:1806.05888 page 10 (read)
- `symmetry_generator`: [TsamparlisPaliathanasis2018] Eq. (47): the combination eta^i - xi qdot^i, arXiv:1806.05888 page 10 (read)

### `kozmos.mechanics.variational`

- `discrete_noether_charge`: [LeokShingel2011] section 1.3, discrete Noether's theorem: J . xi = <-D_1 L_d, xi_Q(q_k)> (arXiv:1102.2685 page 4) (read)
- `variational_path`: [LeokShingel2011] section 2 (Galerkin variational integrators) and section 1.3 (discrete Noether theorem, variational error analysis) (arXiv:1102.2685 pages 3-5) (read)
- `variational_step_matrix`: [LeokShingel2011] section 1.2: the map is symplectic (arXiv:1102.2685 page 3) (read)

### `kozmos.nucleosynthesis.light_elements`

- `light_elements`: [Pitrou2018] Eq. (12), (40) expansion; (137)-(141) network and reverse rates; (C5)-(C8) baryons; section V.A the three stages (arXiv:1801.08023 pages 8, 11, 24, 25, 28, 29, 52) (read); [NUBASE2020] table nubase_4.mas20.txt, columns 19-31: mass excess of n, 1H, 2H, 3H, 3He, 4He, 7Li, 7Be (read); [LINX2025] folder linx/data/nuclear_rates/key_PRIMAT_2023, commit 0e41596: rates and uncertainties of twelve reactions (read)

### `kozmos.nucleosynthesis.plasma`

- `neutrino_temperature_ratio`: [Pitrou2018] Eq. (29)-(33): a T is proportional to S^(-1/3) after the neutrinos have decoupled (arXiv:1801.08023 page 9) (read)
- `pair_plasma`: [Pitrou2018] Eq. (A1), (A3): energy density and pressure of a Fermi gas as integrals over the momentum; Eq. (24) entropy (arXiv:1801.08023 pages 9, 41) (read)

### `kozmos.nucleosynthesis.weak_rates`

- `neutron_proton_rates`: [Pitrou2018] Eq. (77)-(83), (89)-(91) rates and lifetime; (99)-(106) and (B32)-(B36) radiation; (115), (119), (B23)-(B25) recoil and weak magnetism (arXiv:1801.08023 pages 16, 19, 22, 23, 47, 48) (read)

### `kozmos.observing.detector`

- `signal_to_noise`: [Howell1989] Eq. 1 ('CCD equation') (read)
- `simulate_raw_frame`: [CraigChambers2026] notebook 01-05 'Calibration overview': raw image equation (read)
- `star_field`: [Photutils2026] API: photutils.psf.GaussianPRF, equation for the integral over a pixel (read)

### `kozmos.observing.planning`

- `time_above_horizon_hr`: [ERFA2023] hd2ae.c (altitude component) (read)
- `transit_jd`: [ERFA2023] era00.c (rotation rate), hd2ae.c (read)
- `visibility`: [ERFA2023] gmst06.c, hd2ae.c, pmat06.c, refco.c (read)

### `kozmos.observing.refraction`

- `observed_altitude`: [ERFA2023] refco.c: 'dZ = A tan Z + B tan^3 Z', Z is the observed zenith distance (read)
- `refraction_constants`: [ERFA2023] refco.c (read)

### `kozmos.photometry.aperture`

- `aperture_photometry`: [Photutils2026] User guide: Aperture Photometry, 'subpixel' method (read)

### `kozmos.photometry.background`

- `background_map`: [SExtractorDocs2026] Modeling the background: Background map (read)
- `estimate_background`: [SExtractorDocs2026] Modeling the background: Background estimation, Eq. 4 (read)

### `kozmos.photometry.detection`

- `detect_sources`: [Photutils2026] User guide: Image Segmentation and Source Deblending (read)

### `kozmos.photometry.psf`

- `fit_psf_width`: [PhotutilsPSF2026] User guide: PSF Photometry, 'Estimating the FWHM of Sources' (fit_fwhm) and 'Terminology' (read)
- `gaussian_prf`: [PhotutilsPSF2026] User guide: PSF Photometry, 'Terminology' and 'Analytic PSF Models' (PRF models integrated over the pixels) (read)
- `moffat_prf`: [Moffat1969] p. 458, Eq. 7: I*(r) = I0 / {1 + (r/R)^2}^beta (scan of the paper, read) (read)
- `psf_photometry`: [Stetson1987] Section III.D.1 'The Basics' (grouping of stars, iterated linearized least squares, Eq. 8) and Section III.D.2 subsections a and b (sky held fixed; pixel weights, Eq. 10) (read)

### `kozmos.radiation.infrared`

- `flux_jy_from_vega_magnitude`: [Wright2010] Section 4.4: F_ν° (read); [Cohen2003] Table 2: F_ν(iso) (read)
- `peak_temperature_k`: [CODATA2022] Wien wavelength displacement law constant (read)
- `peak_wavelength_um`: [CODATA2022] Wien wavelength displacement law constant (read)
- `vega_ab_offset`: [Wright2010] Section 4.4: F_ν° (read); [Cohen2003] Table 2: F_ν(iso) (read)
- `vega_magnitude_from_flux`: [Wright2010] Section 4.4: F_ν° (read); [Cohen2003] Table 2: F_ν(iso) (read)

### `kozmos.radiation.magnitudes`

- `absolute_bolometric_magnitude`: [Mamajek2015] M_Bol definition; L_0 = 3.0128e28 W (read)
- `blackbody_flux`: [CODATA2022] Stefan-Boltzmann constant (read)
- `distance_modulus_from_pc`: [Hogg1999] Eq. 25 (read)
- `luminosity_from_bolometric_magnitude_w`: [Mamajek2015] M_Bol definition; L_0 = 3.0128e28 W (read)
- `pc_from_distance_modulus`: [Hogg1999] Eq. 25 (read)
- `planck_frequency`: [Astropy2022] modeling/physical_models.py, BlackBody.evaluate (read)
- `planck_wavelength`: [Astropy2022] modeling/physical_models.py, BlackBody.evaluate (read)

### `kozmos.reduction.calibration`

- `combine`: [CraigChambers2026] notebook 01-05 'Calibration overview': 'Every image has noise' (read)
- `gain_and_read_noise`: [IRAF2026] noao/obsutil/src/doc/findgain.hlp, ALGORITHM (read)
- `reduce_frame`: [CraigChambers2026] notebook 01-05 'Calibration overview': reduction equation (read)

### `kozmos.reduction.cosmic_rays`

- `detect_cosmic_rays`: [vanDokkum2001] TeX labels kernel.eq, noise.eq, sigmap.eq and the following equations (S′, F, selection criterion) (read)

### `kozmos.reduction.sky`

- `subtract_dynamic_sky`: [Schirmer2013] 'Static and dynamic background models' section: dynamic model (read)
- `subtract_static_sky`: [Schirmer2013] 'Static and dynamic background models' section: static model (read)

### `kozmos.relativity.charges`

- `electric_charge`: [Carroll1997] Eq. (1.77): partial_m F^{n m} = 4 pi J^n (arXiv:gr-qc/9712019 page 21), integrated with Eq. (1.87), (2.49) (read)
- `killing_flux_form`: [Gourgoulhon2007] Eq. (7.90), (7.100): the integrand nabla^m xi^n dS_mn (arXiv:gr-qc/0703035 pages 119, 121) (read)
- `komar_angular_momentum`: [Gourgoulhon2007] Eq. (7.100): J_K = (1 / 16 pi) oint nabla^m phi^n dS_mn (arXiv:gr-qc/0703035 page 121) (read)
- `komar_mass`: [Gourgoulhon2007] Eq. (7.71) as used in (7.86)-(7.91): M_K = -(1 / 8 pi) oint nabla^m k^n dS_mn (arXiv:gr-qc/0703035 page 119) (read)

### `kozmos.relativity.curvature`

- `einstein_tensor`: [Carroll1997] Section 3, Eq. 3.95 (TeX line 4591) (read)
- `kretschmann_scalar`: [Carroll1997] Section 7, Eq. 7.30 (TeX line 9287, left-hand side only) and Eq. 3.76 (TeX line 4406) (read)
- `ricci_scalar`: [Carroll1997] Section 3, Eq. 3.92 (TeX line 4572) (read)
- `ricci_tensor`: [Carroll1997] Section 3, Eq. 3.90 (TeX line 4556) (read)
- `riemann_tensor`: [Carroll1997] Section 3, Eq. 3.67 (TeX line 4242) (read)

### `kozmos.relativity.geodesics`

- `christoffel_symbols`: [Carroll1997] Section 3, Eq. 3.21 (TeX line 3411) (read)
- `geodesic_acceleration`: [Carroll1997] Section 3, Eq. 3.47 (TeX line 3853) (read)
- `integrate_geodesic`: [Carroll1997] Section 3, Eq. 3.47 (TeX line 3853) (read)
- `killing_conserved_quantity`: [Carroll1997] Section 5, Eq. 5.43 (TeX line 7582) and Section 7, Eq. 7.38 (TeX line 9369) (read)
- `killing_equation_defect`: [Carroll1997] Section 5, Eq. 5.41 and Eq. 5.31 (TeX lines 7564, 7417) (read)
- `normalize_tangent`: [Carroll1997] Section 7, Eq. 7.39 (TeX line 9376) and Section 1, Eq. 1.99 (TeX line 1676) (read)
- `stationary_axisymmetric_constants`: [Carroll1997] Section 7, Eq. 7.43 and Eq. 7.44 (TeX lines 9418, 9422) (read)
- `tangent_norm_squared`: [Carroll1997] Section 7, Eq. 7.39 (TeX line 9376) and Section 1, Eq. 1.99 (TeX line 1676) (read)

### `kozmos.relativity.kerr_alternatives`

- `johannsen_metric`: [Johannsen2013] Eq. (51)-(56) at the lowest order of each function (arXiv:1501.02809 page 7) (read)
- `johannsen_psaltis_metric`: [JohannsenPsaltis2011] Eq. (44) (arXiv:1105.3191 page 4) with Eq. (55), h = epsilon_3 M^3 r / Sigma^2 (page 5) (read)
- `kerr_sen_metric`: [Houri2010] Eq. (3.2), (3.3): the black hole of Sen in the string frame and in the Einstein frame (arXiv:1004.1032 page 12) (read)
- `rotating_bounce_metric`: [Mazza2021] Eq. (2.16) (arXiv:2102.01105 page 5) (read)

### `kozmos.relativity.killing`

- `killing_tensors`: [Houri2017] Eq. (5): the largest possible number is C(n + d, d + 1) C(n + d - 1, d) / n, reached in spaces of constant curvature (arXiv:1704.02074 page 3) (read); [KruglikovSteneker2022] Algorithm 1 (prolongation of {I, H} = 0 at a regular point, stopped when two values of delta agree) and Algorithm 2 (products of Killing tensors) (arXiv:2207.03474 pages 4-5) (read)
- `killing_vectors`: [Houri2017] Eq. (2)-(4): the Killing equation and its prolongation (arXiv:1704.02074 pages 2-3) (read)

### `kozmos.relativity.killing_exact`

- `conformal_killing_tensor_bound`: [KruglikovMatveev2012] Section 2: prolongation at one rational point (arXiv:1111.4690 pages 2-6) (read); [KubiznakKrtous2007] Eq. (6) and footnote 1: conformal Killing tensors, defined up to multiples of the metric, are the quantities that null geodesics conserve (arXiv:0707.0409 page 2) (read)
- `independent_products`: [Vollmer2016] the number Lambda^0_d of trivial integrals in section 3.1.1 (arXiv:1602.08968 page 9), there for one tensor of degree 2 (read)
- `killing_tensor_bound`: [Vollmer2016] Sections 2, 3 and theorems 1-3 (arXiv:1602.08968 pages 3-13) (read); [KruglikovMatveev2012] Section 2: prolongation at one rational point, rank of the exact linear system (arXiv:1111.4690 pages 2-6) (read)
- `maximal_killing_tensors`: [Houri2017] Eq. (5): the number of Killing tensors of a space of constant curvature, the largest possible (read)

### `kozmos.relativity.killing_yano`

- `killing_yano_forms`: [HouriYasui2015] Eq. (25)-(32): the equations of a Killing-Yano form as a connection on forms of rank p and p + 1, the largest number of forms (arXiv:1410.1023v2 pages 6-7); Eq. (37), (40): conditions from its curvature (page 7) (read)

### `kozmos.relativity.light_rings`

- `find_light_rings`: [CunhaBertiHerdeiro2017] Eq. (8): the second derivatives of the effective potential V have the sign of pm d^2 H_pm; Eq. (9) (read); [CunhaHerdeiro2020] Eq. (1)-(3): light rings are the zeros of v; the total charge is the sum of the charges inside (read)
- `light_ring_charge`: [CunhaHerdeiro2020] Eq. (3) and the contour of Eq. (4)-(6): r_0 <= r <= R, delta <= theta <= pi - delta (read)
- `light_ring_field`: [CunhaHerdeiro2020] Eq. (2): v_r = d_r H / sqrt(g_rr), v_theta = d_theta H / sqrt(g_theta_theta) (read)
- `light_ring_potential`: [CunhaHerdeiro2020] Eq. (1): H_pm = (-g_t_phi pm sqrt(D)) / g_phi_phi, D = g_t_phi^2 - g_tt g_phi_phi (read)

### `kozmos.relativity.metrics`

- `flrw_metric`: [Carroll1997] Section 8, Eq. 8.7 (TeX line 11409) (read)
- `kerr_eddington_finkelstein_metric`: [Visser2007] section 'Kerr's original coordinates', Eq. E:K1 (TeX lines 203-215) (read)
- `kerr_metric`: [Abramowicz2013] Kerr metric in Boyer-Lindquist coordinates, Eq. kerr-metric (TeX lines 543-580) (read)
- `kottler_metric`: [Perlick2018] Eq. (1), Eq. (2): f(r) = 1 - 2m/r - Lambda r^2 / 3; Eq. (4): two horizons for 0 < Lambda < 1/(9 m^2) (read)
- `metric_inverse`: [Carroll1997] Section 2, Eq. 2.28 (TeX line 2640) (read)
- `minkowski_metric`: [Carroll1997] Section 1, Eq. 1.8 (TeX line 447) (read)
- `reissner_nordstrom_metric`: [Carroll1997] Section 7, Eq. 7.110 and Eq. 7.111 (TeX lines 10602, 10607) (read)
- `schwarzschild_eddington_finkelstein_metric`: [Carroll1997] Section 7, Eq. 7.69 (TeX line 9861) (read)
- `schwarzschild_metric`: [Carroll1997] Section 7, Eq. 7.29 (TeX line 9217) (read)

### `kozmos.relativity.prolate_metrics`

- `tomimatsu_sato_metric`: [Vollmer2016] Eq. (8), (9a)-(9g): the metric of Tomimatsu and Sato for delta = 2 (arXiv:1602.08968 pages 8, 9) (read)
- `zipoy_voorhees_metric`: [KruglikovMatveev2012] the family of metrics in section 3 (arXiv:1111.4690 page 6); Eq. (1.1) is delta = 2 (read)

### `kozmos.relativity.special`

- `aberrated_angle_rad`: [Carroll1997] Section 1, Eq. 1.14, 1.18 and 1.21 (TeX lines 489, 532, 566) (read)
- `add_velocities_collinear_m_s`: [Carroll1997] Section 1, Eq. 1.18 and Eq. 1.20 (TeX lines 532, 560) (read)
- `add_velocities_m_s`: [Carroll1997] Section 1, Eq. 1.98 (TeX line 1671), Eq. 1.11 (TeX line 471), Eq. 1.14 (TeX line 489) and Eq. 1.18 (TeX line 532) (read)
- `boost_four_vector`: [Carroll1997] Section 1, Eq. 1.11 (TeX line 471) and Eq. 1.18 (read)
- `boost_matrix`: [Carroll1997] Section 1, Eq. 1.18, 1.14 and 1.21 (TeX lines 532, 489, 566) (read)
- `contracted_length_m`: [Carroll1997] Section 1, Eq. 1.21 (TeX line 566) (read)
- `dilated_time_s`: [Carroll1997] Section 1, Eq. 1.97 (TeX line 1645) (read)
- `doppler_factor`: [Carroll1997] Section 1, Eq. 1.14, 1.18 and 1.21 (TeX lines 489, 532, 566) (read)
- `doppler_factor_source_frame`: [Carroll1997] Section 1, Eq. 1.14, 1.18 and 1.21 (TeX lines 489, 532, 566) (read)
- `energy_from_momentum_j`: [Carroll1997] Section 1, Eq. 1.99 and Eq. 1.100 (TeX lines 1676, 1686) (read)
- `four_momentum`: [Carroll1997] Section 1, Eq. 1.100 and Eq. 1.101 (TeX lines 1686, 1707) (read)
- `invariant_mass_kg`: [Carroll1997] Section 1, Eq. 1.99 and Eq. 1.100 (TeX lines 1676, 1686) (read)
- `kinetic_energy_j`: [Carroll1997] Section 1, Eq. 1.101 (TeX line 1707) (read)
- `lorentz_factor`: [Carroll1997] Section 1, Eq. 1.21 (TeX line 566) (read)
- `minkowski_inner_product`: [Carroll1997] Section 1, Eq. 1.8 and Eq. 1.9 (TeX lines 447, 452) (read)
- `proper_time_s`: [Carroll1997] Section 1, Eq. 1.97 (TeX line 1645) (read)
- `rapidity`: [Carroll1997] Section 1, Eq. 1.20 (TeX line 560) (read)
- `relativistic_momentum`: [Carroll1997] Section 1, Eq. 1.100 and Eq. 1.101 (TeX lines 1686, 1707) (read)
- `spacetime_interval_squared_m2`: [Carroll1997] Section 1, Eq. 1.9 (TeX line 452) (read)
- `total_energy_j`: [Carroll1997] Section 1, Eq. 1.100 and Eq. 1.101 (TeX lines 1686, 1707) (read)
- `velocity_from_rapidity_m_s`: [Carroll1997] Section 1, Eq. 1.20 (TeX line 560) (read)

### `kozmos.relativity.weak_field`

- `geodetic_precession_circular_rad_s`: [Will2014] subsubsection 'Geodetic precession', Eq. E41 (label at TeX line 3939) (read)
- `geodetic_precession_vector_rad_s`: [Will2014] subsubsection 'Geodetic precession', Eq. E41 (label at TeX line 3939) (read)
- `light_deflection_angle_rad`: [Will2014] subsubsection 'The deflection of light', Eq. E28 (label at TeX line 3014) (read)
- `perihelion_advance_per_orbit_rad`: [Will2014] subsection 'The perihelion shift of Mercury', Eq. E33 (label at TeX line 3430) (read)
- `perihelion_advance_rate_rad_s`: [Will2014] subsection 'The perihelion shift of Mercury', Eq. E33 and E34 (labels at TeX lines 3430, 3475) (read)
- `schwarzschild_clock_ratio`: [Carroll1997] Section 7, Eq. 7.58 (TeX line 9688) (read)
- `shapiro_round_trip_delay_s`: [Will2014] subsubsection 'The time delay of light', Eq. E31 (label at TeX line 3193) (read)
- `static_clock_ratio`: [Carroll1997] Section 7, Eq. 7.28 (TeX line 9208) and Eq. 7.58 (TeX line 9688) (read)

### `kozmos.spectroscopy.extraction`

- `box_extract`: [Horne1986] Eq. 2 and Eq. 3 (standard spectrum and its variance); Eq. 12 (pixel variance); Table I steps 2 and 4 (read)
- `fit_sky_background`: [Horne1986] Table I step 3 (fit sky background, FIT_x[D; V]); Sect. II.A (weighted polynomial per wavelength, weights from Step 2 variances); Sect. II.D (iterative sigma-clipping, threshold sigma_clip^2 about 16) (read)
- `optimal_extract`: [Horne1986] Table I steps 4-9; Eq. 8 and Eq. 9 (optimal spectrum and variance); Eq. 13 (revised variance); Eq. 14 (initial profile); Sect. II.D (profile fit); Sect. II.E (cosmic-ray rejection, threshold 25); Sect. II.F (iteration) (read)

### `kozmos.spectroscopy.lines`

- `equivalent_width`: [VollmannEversberg2006] Eq. 1 (definition; TeX label eq1) and the derivatives following Eq. 3, Eq. for sigma^2(W) (TeX label eq10) (read)
- `equivalent_width_sigma_vollmann_eversberg`: [VollmannEversberg2006] TeX label eq4 (Sect. 'The error of the equivalent width', low- and high-flux lines) (read)
- `fit_gaussian_line`: [SciPyDocs2026] scipy.optimize.curve_fit docstring: parameters sigma and absolute_sigma, covariance pcov (read)
- `voigt_profile`: [Zaghloul2011] Eq. (1): w(z) = exp(-z^2) erfc(-iz) and Re w(x + iy) = V(x, y), the real Voigt function (y > 0) (read); [SciPyDocs2026] scipy.special.voigt_profile Notes: V(x; sigma, gamma) = Re[w(z)] / (sigma sqrt(2 pi)), z = (x + i gamma) / (sqrt(2) sigma) (read)

### `kozmos.spectroscopy.velocity`

- `correlation_r_statistic`: [TonryDavis1979] Eq. 20 (antisymmetric rms sigma_a) and Eq. 23 (r = h / (sqrt(2) sigma_a)) (read)
- `cross_correlate`: [TonryDavis1979] Eqs. 3, 4 and 5 (rms sigma_g, sigma_t; normalised correlation c(n); Fourier form C(k)) (read)
- `fit_correlation_peak`: [TonryDavis1979] Sect. III.b (quadratic least-squares fit to the correlation peak); Sect. III.c.ii (polynomial fit to 11 points around the peak); Sect. IV (parabola fitted to the largest peak in -1000 < cZ < 20000 km/s); the parabola h0 (1 - 2 (n - n0)^2 / w0^2) in the text after Eq. 20 gives the FWHM w (read)
- `half_amplitude_wavenumber`: [TonryDavis1979] p. 1519, text before Eq. 34 (correlation functions have a half-amplitude point in Fourier space of about wavenumber 50); definition of the highest frequency B in Sect. III.c.i, text after Eq. 21 (read)
- `prepare_for_correlation`: [TonryDavis1979] Sect. IV (spectrum preparation: fourth-order least-squares polynomial subtracted, 5 percent cosine-bell end masking, bandpass filter rising from wavenumber 10, 1 at 20, falling from 100, 0 at 200 for N = 2048); Sect. III.a (spectra continuum subtracted, endmasked and filtered) (read)
- `radial_velocity_cross_correlation`: [TonryDavis1979] Eq. 34 (ln(1 + Z) = delta / A) and Eq. 35 (error of ln(1 + Z) = epsilon / A), p. 1519 (read)
- `rebin_log_wavelength`: [TonryDavis1979] Eq. 1 (n = A ln(lambda) + B) and Sect. IV (a section mapped to 2048 bins linear in ln lambda) (read)
- `shift_error_bins`: [TonryDavis1979] Eq. 24 (mean shift error eps = (1/4) (N / 2B) (1 / (1 + r))) and Eq. 35 (the same with numbers) (read)

### `kozmos.spectroscopy.wavelengths`

- `air_refractive_index`: [Morton1991] Eq. 3 (Sect. 2, IAU standard after Oosterhoff 1957 and Edlen 1953) (read)
- `air_to_vacuum`: [Morton1991] Eq. 3 (Sect. 2) (read)
- `doppler_shifted_wavelength`: [Hogg1999] Eq. 9 and the redshift definition z = lambda_o/lambda_e - 1 printed just before it (read)
- `radial_velocity_from_wavelengths`: [Hogg1999] Eq. 9 and the redshift definition z = lambda_o/lambda_e - 1 printed just before it (read)
- `resolving_power`: [TonryDavis1979] Sect. IV: rms resolution about 2 A, given as 120 km per second at 5000 A (read)
- `resolving_power_from_velocity`: [TonryDavis1979] Sect. IV: rms resolution about 2 A, given as 120 km per second at 5000 A (read)
- `vacuum_to_air`: [Morton1991] Eq. 3 (Sect. 2) (read)
- `velocity_resolution_km_s`: [TonryDavis1979] Sect. IV: rms resolution about 2 A, given as 120 km per second at 5000 A (read)

### `kozmos.star_formation.clouds`

- `bonnor_ebert_critical_coefficients`: [Krumholz2015] problems/probset2.tex part (e) (mass expression); probsol2.tex parts (c)-(d) (ODE), part (f) (m_max = 1.18, ρ_c/ρ_s = 14.0) (read)
- `bonnor_ebert_critical_mass_kg`: [Krumholz2015] problems/probsol2.tex, part (h) of the Bonnor-Ebert sphere exercise (read); [McKee2007] TeX label MBE_def (read)
- `bonnor_ebert_radius_m`: [McKee2007] TeX label MBE_def, the next paragraph: R_BE = 0.486 c_s / sqrt(G ρ_0) (read)
- `cloud_star_formation_rate_kg_s`: [McKee2007] TeX label eq:epsff (read)
- `column_density_m2`: [Krumholz2015] Section 8 (Giant Molecular Clouds), Mass Measurement, Optically Thick Lines: N = M / (μ m_H π R²) (read)
- `crossing_time_s`: [Krumholz2015] Section 8 (Giant Molecular Clouds), Molecular Cloud Timescales: t_cr = R/σ (read)
- `free_fall_efficiency`: [Krumholz2015] Section 8 (Giant Molecular Clouds), Depletion Time: ε_ff = t_ff / t_dep (read); [McKee2007] TeX label eq:epsff (read)
- `free_fall_time_s`: [Krumholz2015] Section 6, definition of t_ff after the Jeans analysis; Section 8 timescales (read); [McKee2007] TeX label eq:tff (read)
- `isothermal_collapse_accretion_rate_kg_s`: [McKee2007] TeX label eq:mdssis (Shu expansion wave solution) (read)
- `jeans_length_m`: [Krumholz2015] Section 6 (Gravitational Instability and Collapse), λ_J = 2π/k_J (read); [McKee2007] TeX label LJeans (read)
- `jeans_mass_kg`: [Krumholz2015] Section 6, definition of the Jeans mass and its footnote (read); [McKee2007] TeX label LJeans, the paragraph that follows (M_J = 2.47 M_BE) (read)
- `linewidth_size_km_s`: [Krumholz2015] Section 8 (Giant Molecular Clouds), Scaling Relations: Larson's second law (read); [McKee2007] TeX label GMC_lws (PCA fit of Heyer and Brunt 2004) (read)
- `mach_number`: [Krumholz2015] Section 4 (Gas Flows and Turbulence), Reynolds and Mach numbers subsection: M ~ V/c_s (read)
- `magnetic_critical_mass_kg`: [Krumholz2015] Section 6, Magnetic Support and the Magnetic Critical Mass (read); [McKee2007] TeX label eq:mphi (read)
- `mass_density_kg_m3`: [Krumholz2015] Section 8 (Giant Molecular Clouds), Scaling Relations: n = 3M / (4π R³ μ m_H) (read)
- `normalized_mass_to_flux_ratio`: [McKee2007] After TeX label eq:mphi: G^{1/2}(Σ/B)_cr = 1/(2π) (infinite cold sheet) (read)
- `number_density_m3`: [Krumholz2015] Section 8 (Giant Molecular Clouds), Scaling Relations: n = 3M / (4π R³ μ m_H) (read)
- `sound_speed_m_s`: [Krumholz2015] Section 4 (Gas Flows and Turbulence), the c_s expression in the Reynolds and Mach numbers subsection (read)
- `surface_density_kg_m2`: [Krumholz2015] Section 8 (Giant Molecular Clouds), Mass Measurement, Optically Thick Lines: N = M / (μ m_H π R²) (read)
- `virial_parameter`: [Krumholz2015] Section 8 (Giant Molecular Clouds), Larson's third law: α_vir = 5σ²R/(GM) (read); [McKee2007] TeX label alpha_vir_def (read)
- `virial_parameter_from_surface_density`: [McKee2007] TeX label alpha_vir_def (read)

### `kozmos.star_formation.cosmic_history`

- `core_collapse_efficiency`: [MadauDickinson2014] Eq. (16): k_CC = integral phi dm / integral m phi dm = 0.0068 per solar mass for 8 to 40 solar masses (arXiv:1403.0007 page 49) (read)
- `ionized_volume_fraction`: [Robertson2015] Eq. (1), (4), (5): dQ/dt = n_ion / n_H - Q / t_rec with n_ion = f_esc xi_ion psi, xi_ion = 10^53.14 photons per second and unit rate, a clumping factor of 3 and 20000 K (arXiv:1502.02024 pages 2, 3) (read)
- `madau_dickinson_rate`: [MadauDickinson2014] Eq. (15): psi = 0.015 (1+z)^2.7 / (1 + ((1+z)/2.9)^5.6) (arXiv:1403.0007 page 48) (read)
- `reionization_optical_depth`: [Robertson2015] Eq. (3): tau = c n_H sigma_T integral f_e Q (1 + z)^2 / H dz (arXiv:1502.02024 page 2) (read)
- `stellar_mass_density`: [MadauDickinson2014] Eq. (2): rho_*(z) = (1 - R) integral_z^inf psi dz' / (H(z') (1 + z')) (arXiv:1403.0007 page 5); R = 0.27 for Salpeter (pages 6, 7) (read)
- `supernova_neutrino_background`: [Horiuchi2009] Eq. (7): d phi/dE = c integral R(z) dN/dE'(E (1+z)) (1+z) |dt/dz| dz; Eq. (8): thermal spectrum with a sixth of 3e53 erg for one species (arXiv:0812.3157 page 7) (read)

### `kozmos.star_formation.laws`

- `depletion_time_yr`: [Krumholz2015] Section 8 (Giant Molecular Clouds), Depletion Time: t_dep = Σ_gas / Σ̇_* (read)
- `free_fall_sfr_surface_density`: [McKee2007] TeX label SFR-ff (read)
- `kennicutt_orbital_sfr_surface_density`: [McKee2007] TeX label eq:ks (read); [Kennicutt1998] Eq. 7 (order in the text; referred to as 'equation (7)') (read)
- `kennicutt_schmidt_sfr_surface_density`: [McKee2007] TeX label eq:ks (read); [Kennicutt1998] Eq. 4 (order in the text; referred to as 'equation (4)') (read)
- `life_cycle_sfr_surface_density`: [McKee2007] TeX label SFR-lc (read)
- `sfr_calibration_msun_yr`: [Kennicutt2012] Table 1 (TeX label sfrequations) and the equation log SFR = log L_x − log C_x in the subsection 'An Updated Compendium of Integrated SFR Calibrations' (read)
- `sfr_radio_1p4ghz_msun_yr`: [Kennicutt2012] Table 1 (TeX label sfrequations), 1.4 GHz row, and the equation log SFR = log L_x − log C_x (read)
- `toomre_q_gas`: [McKee2007] TeX label Qdef (read)
- `two_dimensional_jeans_mass_msun`: [McKee2007] TeX label MJ2D (MJ2Ddef) (read)

### `kozmos.stars.imf`

- `chabrier_dn_dm`: [Chabrier2003] Section 'The disk stellar mass function', TeX label IMFdisk and Table 1 (table.diskIMF), 'IMF' row (read)
- `chabrier_mass_fraction_above`: [Chabrier2003] Section 'The disk stellar mass function', TeX label IMFdisk and Table 1 (read)
- `chabrier_mean_mass`: [Chabrier2003] Section 'The disk stellar mass function', TeX label IMFdisk and Table 1 (read)
- `chabrier_sample`: [Chabrier2003] Section 'The disk stellar mass function', TeX label IMFdisk and Table 1 (read)
- `kroupa_dn_dm`: [Kroupa2001] Section 'The universal IMF', TeX labels eq:xi and eq:imf (read)
- `kroupa_mass_fraction_above`: [Kroupa2001] Section 'The universal IMF', TeX label eq:imf and the mass-fraction sentences (read)
- `kroupa_mean_mass`: [Kroupa2001] Section 'The universal IMF', TeX label eq:imf and the mean-mass sentence (read)
- `kroupa_sample`: [Kroupa2001] Section 'The universal IMF', TeX label eq:imf (read)
- `salpeter_dn_dm`: [Salpeter1955] Eq. 2 (definition) and Eq. 5 (read); [Kroupa2001] Section '0.1 < m < 1 M_⊙': Salpeter 1955, α = 2.35 (read); [Chabrier2003] Section 'Mass function' and 'Functional forms' (TeX label IMF1): α = 2.35, x = 1.35 (read)
- `salpeter_mass_fraction_above`: [Salpeter1955] Eq. 2 (definition) and Eq. 5 (read); [Kroupa2001] Section '0.1 < m < 1 M_⊙': Salpeter 1955, α = 2.35 (read); [Chabrier2003] Section 'Mass function' and 'Functional forms' (TeX label IMF1) (read)
- `salpeter_mean_mass`: [Salpeter1955] Eq. 2 (definition) and Eq. 5 (read); [Kroupa2001] Section '0.1 < m < 1 M_⊙': Salpeter 1955, α = 2.35 (read); [Chabrier2003] Section 'Mass function' and 'Functional forms' (TeX label IMF1) (read)
- `salpeter_sample`: [Salpeter1955] Eq. 2 (definition) and Eq. 5 (read); [Kroupa2001] Section '0.1 < m < 1 M_⊙': Salpeter 1955, α = 2.35 (read); [Chabrier2003] Section 'Mass function' and 'Functional forms' (TeX label IMF1) (read)

### `kozmos.stars.scaling`

- `chandrasekhar_mass_kg`: [Bludman2010] Section II (introduction) M = 4π 0ω_3 (K/πG)^{3/2}; Section II.A M_Ch = 5.83 M_⊙/μ_e² = 1.46 M_⊙ (read)
- `critical_angular_velocity_rad_s`: [Paxton2013] sentence after the equation labeled mdotomega: Ω_crit² = (1 - L/L_Edd) G M / R³ (read)
- `eddington_beta`: [Bludman2010] Section II.B, Eddington quartic equation: (1-β)/β⁴ = (M μ²/M_*)² (read)
- `eddington_luminosity_w`: [Bludman2010] Section II.B, Eddington standard model: L_Edd := 4π c G M/κ_p (read); [Paxton2013] Section 'Rotationally-Enhanced Mass Loss' (TeX label s.rotation-mass-loss): L_Edd = 4π c G M/κ (read)
- `eddington_scale_mass_kg`: [Bludman2010] Section II.B: M_* := 3√10 0ω_3/π³ (hc/(G m_H^{4/3}))^{3/2} = 18.3 M_⊙ (read)
- `effective_temperature_k`: [Prsa2016] text: T_eff from the Stefan-Boltzmann law; Table 'formu', M_Bol row (read)
- `free_fall_time_s`: [McKee2007] TeX etiketi eq:tff (read)
- `kelvin_helmholtz_timescale_s`: [Zinnecker2007] Section 'The Accretion Phase / Formation of the Hydrostatic Core' text and GLOSSARY: t_KH = G M²/(R L) (read)
- `log_surface_gravity_cgs`: [Prsa2016] Table 'formu', 'log of surface gravity' row: 4.438068... + log M - 2 log R (read)
- `luminosity_w`: [Prsa2016] Table 'formu', M_Bol row (4πσR² term); text: T_eff from the Stefan-Boltzmann law (read)
- `mean_density_kg_m3`: [Bludman2010] Section I, text before Table I: ρ̄_n = 3M/4πR³ (read)
- `nuclear_timescale_yr`: [Pols2011] Section 2.4.2, Eq. 2.37 (read)
- `standard_model_luminosity_w`: [Bludman2010] Section II.B: L = L_Edd [1 - β(M)] (read)
- `surface_gravity_m_s2`: [Prsa2016] Table 'formu', 'log of surface gravity' row: log g = log(10^6 GM) - 2 log(100 R) [cgs] (read)
- `white_dwarf_k_coefficient_si`: [Bludman2010] Section II.A (relativistic degenerate stars): K_WD = (hc/8)(3/π)^{1/3}(m_H μ_e)^{-4/3} (read)

### `kozmos.stars.structure`

- `lane_emden_analytic`: [Bludman2010] Table II (rows n = 0, 1, 5) (read)
- `lane_emden_central_to_mean_density`: [Liu1995] Eq. 38 (m = M at r = R) (read); [Bludman2010] Table I, ρ_cn/ρ̄_n column; definition ρ̄_n = 3M/4πR³ (read)
- `lane_emden_first_zero`: [Liu1995] Eq. 2 (the first zero of θ is the surface of the star) (read); [Bludman2010] Table I, ξ_1n column (read)
- `lane_emden_mass_coefficient`: [Bludman2010] Table I (0ω_3 = 2.018) and Section II, M = 4π 0ω_3 (K/πG)^{3/2} (read); [Liu1995] Eq. 38 (m = 4π ρ_c r³ (-θ'/ξ)) (read)
- `lane_emden_solve`: [Bludman2010] Table II (Taylor series 1 - ξ²/6 + n ξ⁴/120 ...) (read); [Liu1995] Eq. 2, 4, 5 (Lane-Emden equation, central conditions, power series) (read)
- `polytrope_central_density_kg_m3`: [Liu1995] Eq. 38 (at r = R), [Bludman2010] Table I for the definition of ρ̄ (read)
- `polytrope_central_pressure_pa`: [Liu1995] Eq. 41 (P = K ρ_c^{(n+1)/n} ω^{n+1}, ω = 1 at the center) and Eq. 3 (read)
- `polytrope_central_temperature_k`: [Liu1995] Eq. 42 (T = μ m_p K ρ_c^{1/n} ω / k, ω = 1 at the center) (read)
- `polytrope_gravitational_energy_j`: [Liu1995] Eq. 44 and 45 (E_g; Φ = 0 and P = 0 at the surface) (read)
- `polytrope_k_coefficient_si`: [Liu1995] Eq. 3 (definition of A², A = ξ_1/R) (read)
- `polytrope_radius_m`: [Bludman2010] Table I, last column (M ~ R^{(n-3)/(n-1)}) (read); [Liu1995] Eq. 3 and Eq. 38 (read)
- `virial_mean_temperature_k`: [Liu1995] Eq. 44 and 45 (read); [McKee2007] TeX labels eq:iddot, eq:calt (virial theorem) (read)

### `kozmos.statistics.fitting`

- `chi_square`: [HoggBovyLang2010] TeX label eq:chisquared (read)
- `fit_line`: [HoggBovyLang2010] TeX label eq:fofx, eq:lsf (read)
- `linear_least_squares`: [HoggBovyLang2010] TeX label eq:lsf and the parameter covariance equation (read)

### `kozmos.statistics.mcmc`

- `autocorrelation_time`: [ForemanMackey2013] Section 3, 'Autocorrelation time': τ_f and C_f(T) equations (read)
- `ensemble_sample`: [ForemanMackey2013] Eq. proposal, acceptance; Algorithm 3 (parallel stretch move) (read)
- `rank_normalized_rhat`: [Vehtari2021] Section 4.1-4.2: rank normalization and folding equations (read)
- `sample_until_converged`: [Vehtari2021] Section 'Recommendations for practice': use the sample only if the rank-normalized, folded R-hat < 1.01 (read)
- `split_rhat`: [Vehtari2021] Section 3.1: B, W, var⁺ and R̂ equations (read)
- `stretch_factor`: [ForemanMackey2013] Eq. goodmanprop (g(z) ∝ 1/√z, z ∈ [1/a, a]) (read)

### `kozmos.statistics.robust`

- `biweight_location`: [Astropy2022] stats/biweight.py, biweight_location docstring (read)
- `biweight_scale`: [Astropy2022] stats/biweight.py, biweight_scale docstring (read)
- `mad_scale`: [Astropy2022] stats/funcs.py, median_absolute_deviation and mad_std (read)
- `sigma_clip`: [Astropy2022] stats/sigma_clipping.py, SigmaClip docstring (read)

### `kozmos.statistics.scatter`

- `intrinsic_scatter`: [Maccio2007] Eq. (6), (7): weights 1 / (sigma_int^2 + sigma_i^2), iterated together with the scatter (arXiv:astro-ph/0608157 page 5) (read)

### `kozmos.time.julian`

- `calendar_to_jd`: [ERFA2023] cal2jd.c; erfam.h ERFA_DJM0 (read)
- `calendar_to_mjd`: [ERFA2023] cal2jd.c (read)
- `earth_rotation_angle`: [ERFA2023] era00.c (read)
- `greenwich_mean_sidereal_time`: [ERFA2023] gmst06.c (read)
- `jd_to_calendar`: [ERFA2023] jd2cal.c (read)
- `local_mean_sidereal_time`: [Astropy2022] time/core.py, Time._sid_time_or_earth_rot_ang (read); [ERFA2023] gmst06.c (read)
- `mean_obliquity`: [ERFA2023] obl06.c (read)
- `tai_to_tt`: [ERFA2023] erfam.h ERFA_TTMTAI, ERFA_DAYSEC (read)
- `tt_to_tai`: [ERFA2023] erfam.h ERFA_TTMTAI, ERFA_DAYSEC (read)

### `kozmos.time.scales`

- `tai_minus_utc_s`: [ERFA2023] dat.c (read)
- `tt_minus_utc_s`: [ERFA2023] dat.c; erfam.h ERFA_TTMTAI (read)

### `kozmos.timeseries.periodogram`

- `false_alarm_probability`: [Astropy2022] timeseries/periodograms/lombscargle/_statistics.py, fap_single and fap_naive (read); [VanderPlas2018] TeX label eq:FAP-neff and the following paragraph (read)
- `frequency_grid`: [VanderPlas2018] Section 7.1, TeX label eq:n-eval (read)
- `lomb_scargle`: [VanderPlas2018] eq:floating-mean-model, eq:chi2-with-errors, eq:lomb-scargle-normalized (read)
- `lomb_scargle_classical`: [VanderPlas2018] eq:lomb-scargle-periodogram, eq:tau-def (read)

### `kozmos.topology.berry`

- `berry_curvature`: [Delplace2017] caption of figure 3: B_n = -i curl (Psi_n^dagger grad Psi_n) (arXiv:1702.07583 page 6) (read)
- `berry_phase`: [Fukui2005] Eq. (7), (8), (16): product of the link variables along a closed path (read)
- `chern_numbers`: [Fukui2005] Eq. (6)-(9), (13)-(16) (arXiv:cond-mat/0503172 pages 2, 3) (read)
- `lattice_field_strength`: [Fukui2005] Eq. (7)-(9), (12), (16): lattice field strength and Chern number (arXiv:cond-mat/0503172 pages 2, 3) (read)
- `monopole_charges`: [Fukui2005] Eq. (7)-(9), used here on a mesh of a sphere (read); [Delplace2017] figures 2, 3 and the text on Berry monopoles: flux through a closed surface around a band crossing (arXiv:1702.07583 pages 5, 6) (read)
- `quantum_geometric_tensor`: [Cheng2010] Eq. (5), (6), (11): the tensor as a sum over the other states (arXiv:1012.1337 pages 4, 5) (read)
- `spectral_flow`: [Faure2023] section 2.2 and theorem 2.7: the number of eigenvalues that move upwards through a gap equals the Chern index (arXiv:1901.10592 pages 7, 8) (read)

### `kozmos.topology.cubical`

- `betti_curves`: [Pranav2019] Section 3.3: Betti numbers of the superlevel sets as functions of the threshold (arXiv:1812.07310 page 9) (read)
- `betti_numbers`: [Pranav2019] Section 3.3: beta_0 components, beta_1 tunnels, beta_2 cavities; Eq. (35) (arXiv:1812.07310 pages 8-9) (read)
- `cell_counts`: [SchmalzingBuchert1997] Eq. (5)-(10): numbers of cubes, faces, edges and lattice points of the body (arXiv:astro-ph/9702130 page 4) (read)
- `component_lengths`: [NewmanZiff2001] Section II.D, 'Cluster wrapping': displacement vectors to the root of the cluster (arXiv:cond-mat/0101295 pages 8-9) (read)
- `component_persistence`: [NewmanZiff2001] Section II.B: weighted union-find, sites added in a given order (arXiv:cond-mat/0101295 pages 5-6) (read)
- `euler_characteristic`: [Pranav2019] Eq. (35): chi = beta_0 - beta_1 + beta_2 (arXiv:1812.07310 page 9) (read)
- `wrapping_rank`: [NewmanZiff2001] Section II.D, 'Cluster wrapping': displacement vectors to the root of the cluster (arXiv:cond-mat/0101295 pages 8-9) (read)

### `kozmos.topology.degree`

- `find_zeros`: [CunhaHerdeiro2020] text after Eq. (3): for any curve C the total w is the sum of the individual charges within C (read)
- `jacobian_index`: [CunhaBertiHerdeiro2017] text before Eq. (9) and Eq. (9): deg(f) = sum over the zeros of sign(J_n), J_n = det(df/dx) at the zero (read)
- `winding_number`: [CunhaHerdeiro2020] Eq. (3) and the paragraphs after it: the closed-loop integral of dOmega equals 2 pi w; deforming the curve without crossing a zero does not change w; the total w is the sum of the charges inside (read)
- `zero_index`: [CunhaHerdeiro2020] text after Eq. (3): when the curve encloses a single zero, the integer w is its topological charge (read)

### `kozmos.topology.minkowski`

- `gaussian_minkowski_functionals`: [SchmalzingBuchert1997] Eq. (14) (arXiv:astro-ph/9702130 page 5) (read)
- `gaussian_wavenumber`: [SchmalzingBuchert1997] Eq. (11): lambda = sqrt(|xi''(0)| / (2 pi xi(0))) (arXiv:astro-ph/9702130 page 5) (read)
- `minkowski_functionals`: [SchmalzingBuchert1997] Eq. (10), Crofton's formula on a cubic lattice (arXiv:astro-ph/9702130 page 4) (read)

### `kozmos.topology.persistence`

- `bottleneck_distance`: [KerberMorozovNigmetov2016] Lemma 2 and Eq. (2): the bottleneck cost of a matching with the diagonal (arXiv:1606.03357 pages 4-5) (read)
- `gaussian_critical_points`: [GayPichonPogosyan2012] Eq. (42)-(44) and (76), first terms; R* = sigma_1 / sigma_2 on page 3 (arXiv:1110.0261 pages 3, 10, 16) (read)
- `persistence_diagram`: [Bleile2022] Theorem 6.1: [p, q) in dimension k becomes [-q, -p) in dimension d - k - 1 (arXiv:2102.11397 page 16) (read); [Reininghaus2012] Algorithm 1: the gradient, one lower star after the other (arXiv:1208.6523 page 5) (read)
- `wasserstein_distance`: [KerberMorozovNigmetov2016] Lemma 2 and Eq. (2): the q-Wasserstein cost of a matching with the diagonal (arXiv:1606.03357 pages 4-5) (read)

### `kozmos.visualization.stretch`

- `asinh_stretch`: [Lupton2004] Section 2, footnote: f(x) = asinh(α Q (x − m)) / Q (read)
- `lupton_rgb`: [Lupton2004] Section 2, TeX label EqIntensityStretch (read)
- `percentile_scale`: [Lupton2004] Section 2: linear mapping and the maximum value M (read)

### `kozmos.waves.shallow_water`

- `equatorial_wave_frequencies`: [Faure2023] Proposition 4.2, Eq. (4.6) and the Kelvin and Yanai modes (arXiv:1901.10592 page 27) (read)
- `shallow_water_matrix`: [Faure2023] Eq. (4.4): the symbol of Matsuno's model on (eta, u, v) (arXiv:1901.10592 page 26) (read)
- `waves_at_frequency`: [Faure2023] Eq. (4.3) and theorem 2.7: the net number of branches through a gap (arXiv:1901.10592 pages 8, 26) (read)
- `zonal_waves`: [Faure2023] Eq. (4.3): the operator with x = f and xi = -i d/dy (arXiv:1901.10592 page 26) (read)

### `kozmos.waves.stellar`

- `acoustic_buoyant_frequency`: [Leclerc2022] Eq. (3), (A4) (arXiv:2210.02783 pages 2, 7) (read)
- `oscillation_frequencies`: [Leclerc2022] section 3 and figure 3: spectrum against the angular degree (arXiv:2210.02783 pages 3, 4) (read)
- `polytropic_wave_profile`: [Leclerc2022] appendix B, Eq. (B5)-(B10) (arXiv:2210.02783 pages 7, 8) (read)
- `radial_operator`: [Leclerc2022] Eq. (1), (A2) after separation of the angles, (4)-(7) (arXiv:2210.02783 pages 2, 7) (read)
- `stellar_wave_matrix`: [Leclerc2022] Eq. (12), (C26) (arXiv:2210.02783 pages 3, 9) (read)
- `topological_mode`: [Leclerc2022] sections 3 and 4, Eq. (25), appendix D: Chern numbers +-1 and one mode through the gap (arXiv:2210.02783 pages 3, 5, 10) (read)
- `wave_band_edges`: [Leclerc2022] Eq. (12) and figure 1: the two bands of the local dispersion relation (arXiv:2210.02783 page 3) (read)

## Constants

- `SPEED_OF_LIGHT` = 299792458 m s^-1 (exact) [CODATA2022] speed of light in vacuum (read)
- `PLANCK` = 6.62607015e-34 J Hz^-1 (exact) [CODATA2022] Planck constant (read)
- `BOLTZMANN` = 1.380649e-23 J K^-1 (exact) [CODATA2022] Boltzmann constant (read)
- `GRAVITATIONAL_CONSTANT` = 6.6743e-11 m^3 kg^-1 s^-2 (± 1.5e-15) [CODATA2022] Newtonian constant of gravitation (read)
- `ELEMENTARY_CHARGE` = 1.602176634e-19 C (exact) [CODATA2022] elementary charge (read)
- `ELECTRON_MASS` = 9.1093837139e-31 kg (± 2.8e-40) [CODATA2022] electron mass (read)
- `PROTON_MASS` = 1.67262192595e-27 kg (± 5.2e-37) [CODATA2022] proton mass (read)
- `ATOMIC_MASS_UNIT` = 1.66053906892e-27 kg (± 5.2e-37) [CODATA2022] atomic mass constant (read)
- `AVOGADRO` = 6.02214076e+23 mol^-1 (exact) [CODATA2022] Avogadro constant (read)
- `THOMSON_CROSS_SECTION` = 6.6524587051e-29 m^2 (± 6.2e-38) [CODATA2022] Thomson cross section (read)
- `STEFAN_BOLTZMANN` = 5.67037441918e-08 W m^-2 K^-4 (exact) [CODATA2022] Stefan-Boltzmann constant (5.670 374 419... e-8) (read; derivation: 2 pi^5 k^4 / (15 h^3 c^2))
- `WIEN_WAVELENGTH` = 0.00289777195519 m K (exact) [CODATA2022] Wien wavelength displacement law constant (2.897 771 955... e-3) (read; derivation: h c / (k x), x the root of x = 5 (1 - exp(-x)))
- `SECOND_RADIATION_CONSTANT` = 0.014387768775 m K (exact) [CODATA2022] second radiation constant (1.438 776 877... e-2) (read; derivation: h c / k)
- `SOLAR_RADIUS` = 695700000 m (exact) [Prsa2016] Table 1 (read)
- `SOLAR_LUMINOSITY` = 3.828e+26 W (exact) [Prsa2016] Table 1 (read)
- `SOLAR_EFFECTIVE_TEMPERATURE` = 5772 K (exact) [Prsa2016] Table 1 (read)
- `SOLAR_CONSTANT` = 1361 W m^-2 (exact) [Prsa2016] Table 1 (read)
- `GM_SUN` = 1.3271244e+20 m^3 s^-2 (exact) [Prsa2016] Table 1 (read)
- `GM_EARTH` = 3.986004e+14 m^3 s^-2 (exact) [Prsa2016] Table 1 (read)
- `GM_JUPITER` = 1.2668653e+17 m^3 s^-2 (exact) [Prsa2016] Table 1 (read)
- `EARTH_EQUATORIAL_RADIUS` = 6378100 m (exact) [Prsa2016] Table 1 (read)
- `EARTH_POLAR_RADIUS` = 6356800 m (exact) [Prsa2016] Table 1 (read)
- `JUPITER_EQUATORIAL_RADIUS` = 71492000 m (exact) [Prsa2016] Table 1 (read)
- `JUPITER_POLAR_RADIUS` = 66854000 m (exact) [Prsa2016] Table 1 (read)
- `BOLOMETRIC_ZERO_POINT_LUMINOSITY` = 3.0128e+28 W (exact) [Mamajek2015] L_0 definition (read)
- `ASTRONOMICAL_UNIT` = 149597870700 m (exact) [ERFA2023] erfam.h ERFA_DAU (read)
- `DAY_SECONDS` = 86400 s (exact) [ERFA2023] erfam.h ERFA_DAYSEC (read)
- `JULIAN_YEAR_DAYS` = 365.25 day (exact) [ERFA2023] erfam.h ERFA_DJY (read)
- `JULIAN_CENTURY_DAYS` = 36525 day (exact) [ERFA2023] erfam.h ERFA_DJC (read)
- `J2000_JD` = 2451545 day (exact) [ERFA2023] erfam.h ERFA_DJ00 (read)
- `MJD_ZERO_JD` = 2400000.5 day (exact) [ERFA2023] erfam.h ERFA_DJM0 (read)
- `TT_MINUS_TAI` = 32.184 s (exact) [ERFA2023] erfam.h ERFA_TTMTAI (read)
- `PARSEC` = 3.08567758149e+16 m (exact) [Mamajek2015] final note: the parsec is exactly (648000/π) au (read; derivation: au · 648000 / pi)
- `MEGAPARSEC` = 3.08567758149e+22 m (exact) [Mamajek2015] final note: the parsec is exactly (648000/π) au (read; derivation: 1e6 · parsec)
- `JULIAN_YEAR_SECONDS` = 31557600 s (exact) [ERFA2023] erfam.h ERFA_DJY · ERFA_DAYSEC (read; derivation: 365.25 · 86400)

## Number of functions per source

- [ADQL2023]: 2
- [Abramowicz2013]: 22
- [Aizpuru2021]: 2
- [Alam2021]: 4
- [Armitage2011]: 3
- [Armstrong2018]: 1
- [Astropy2022]: 8
- [Babusiaux2018]: 2
- [BanadosReyes2016]: 29
- [Bardeen1972]: 1
- [Blas2011]: 1
- [Bleile2022]: 1
- [Bludman2010]: 13
- [Boyd2004]: 2
- [Brout2022]: 8
- [Bullock2001]: 3
- [CAMB2026]: 1
- [CODATA2022]: 3
- [CalabrettaGreisen2002]: 6
- [Caldarelli1999]: 2
- [Camphuis2025]: 2
- [Cariglia2014]: 3
- [Carroll1997]: 58
- [Chabrier2003]: 8
- [ChallinorLewis2005]: 2
- [Cheng2010]: 1
- [ChevallierPolarski2001]: 1
- [Chiang2020]: 1
- [Chin2003]: 3
- [Cohen2003]: 3
- [Copeland2006]: 12
- [CraigChambers2026]: 3
- [Crocce2006]: 2
- [CunhaBertiHerdeiro2017]: 2
- [CunhaHerdeiro2020]: 7
- [DES2024SN5YR]: 1
- [DESI2025DR2]: 12
- [DehnenRead2011]: 11
- [Delplace2017]: 2
- [Demianski2004]: 2
- [Dette2009]: 1
- [Dumas2009]: 3
- [EHT2019]: 4
- [ERFA2023]: 33
- [EisensteinHu1998]: 1
- [FITS2018]: 5
- [Fang2008]: 1
- [Faure2023]: 5
- [ForemanMackey2013]: 3
- [Frieman2008]: 17
- [Fukui2005]: 4
- [GayPichonPogosyan2012]: 1
- [GibbonsKallosh1995]: 4
- [Gourgoulhon2007]: 3
- [Govaerts2008]: 1
- [Groth1986]: 3
- [Hansen2008]: 2
- [HansenLupo2019]: 1
- [Helmi2004]: 4
- [Hierarch2009]: 1
- [HoffleitWarren1991]: 1
- [Hogg1999]: 21
- [HoggBovyLang2010]: 3
- [Horiuchi2009]: 1
- [Horne1986]: 3
- [Houri2010]: 1
- [Houri2017]: 3
- [HouriYasui2015]: 1
- [Howell1989]: 1
- [Hoyt2026]: 1
- [Hu1998]: 1
- [IRAF2026]: 1
- [IRSA2026]: 3
- [Inayoshi2020]: 5
- [Izzo2016]: 4
- [Jenkins2001]: 1
- [Johannsen2013]: 1
- [JohannsenPsaltis2011]: 1
- [Kennicutt1998]: 2
- [Kennicutt2012]: 2
- [KerberMorozovNigmetov2016]: 2
- [KlypinHoltzman1997]: 3
- [Komatsu2011]: 5
- [Komossa2015]: 2
- [Kroupa2001]: 8
- [KruglikovMatveev2012]: 4
- [KruglikovSteneker2022]: 1
- [Krumholz2015]: 17
- [KubiznakKrtous2007]: 1
- [LINX2025]: 1
- [Leclerc2022]: 7
- [LeokShingel2011]: 3
- [Lewis2008]: 1
- [Lewis2025]: 2
- [Linder2003]: 3
- [Linder2005]: 7
- [Liu1995]: 11
- [Louis2025]: 3
- [Lupton2004]: 3
- [MaBertschinger1995]: 3
- [Maccio2007]: 1
- [MadauDickinson2014]: 4
- [Mamajek2015]: 2
- [Markakis2014]: 5
- [Mazza2021]: 1
- [McKee2007]: 21
- [MoMaoWhite1998]: 7
- [Moffat1969]: 1
- [Morton1991]: 3
- [Moster2013]: 2
- [MurrayCorreia2010]: 12
- [NUBASE2020]: 1
- [NewmanZiff2001]: 3
- [Otto2023]: 2
- [Page2005]: 13
- [Paxton2013]: 2
- [Peraro2016]: 2
- [Perlick2018]: 1
- [Photutils2026]: 3
- [PhotutilsPSF2026]: 2
- [Pitrou2018]: 4
- [Planck2020]: 1
- [Pols2011]: 1
- [Popovic2025]: 1
- [Porciani2002]: 3
- [Pranav2019]: 3
- [PrezeauReinecke2010]: 1
- [PrinceDunkley2019]: 5
- [Prsa2016]: 4
- [Pugliese2011]: 2
- [Qu2024]: 3
- [Reininghaus2012]: 1
- [Reynolds2021]: 4
- [Riess2022]: 4
- [Robertson2015]: 2
- [RubanoScudellaro2002]: 5
- [Rubin2023]: 1
- [SExtractorDocs2026]: 2
- [SIBrochure9]: 2
- [SUNDIALS2026]: 1
- [Sahni2008]: 1
- [Salpeter1955]: 4
- [Sathyaprakash2009]: 7
- [Schaefer2009]: 11
- [ScherrerSen2008]: 1
- [Schirmer2013]: 2
- [SchmalzingBuchert1997]: 4
- [SciPyDocs2026]: 2
- [Scolnic2022]: 1
- [Seager1999]: 3
- [Sefusatti2016]: 1
- [SeljakZaldarriaga1996]: 1
- [ShethTormen1999]: 2
- [Shupe2005]: 4
- [SkyView2026]: 1
- [Smith2020]: 2
- [Stark1990]: 4
- [Stetson1987]: 1
- [TAP2019]: 3
- [Takahashi2012]: 2
- [Tinker2008]: 3
- [TonryDavis1979]: 11
- [TsamparlisPaliathanasis2018]: 7
- [VanderPlas2018]: 4
- [Vehtari2021]: 3
- [VieiraRamosCaro2014]: 2
- [Visser2007]: 2
- [VollmannEversberg2006]: 2
- [Vollmer2016]: 3
- [Warren2006]: 2
- [WeiLiuMann2022]: 2
- [Will2014]: 6
- [Wong2008]: 2
- [Wright2010]: 3
- [Zaghloul2011]: 1
- [ZaldarriagaSeljak1997]: 2
- [Zinnecker2007]: 1
- [vanDokkum2001]: 1

## Functions awaiting source reading

