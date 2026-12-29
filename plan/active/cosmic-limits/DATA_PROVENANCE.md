# Data: origin, content, overlap

Everything is downloaded by `kozmos.archives.distance_data` and `kozmos.archives.pantheon` from fixed commits into `data/raw/`, with a record of the checksum beside each file. Nothing is redistributed; licences are in the [ledger](../expansion/research/LICENSE_LEDGER.md).

## Files

| Data set | Release and address | File | SHA-256, first 24 digits |
|---|---|---|---|
| DESI DR2, acoustic oscillations | CobayaSampler/bao_data at bb0c1c9; numbers of [DESI2025DR2] Table IV | `desi_gaussian_bao_ALL_GCcomb_mean.txt` | 9ac154ab583ce759c0f7eef3 |
| | | `desi_gaussian_bao_ALL_GCcomb_cov.txt` | 252a143274c8a07c78694c11 |
| Pantheon+ | PantheonPlusSH0ES/DataRelease | `Pantheon+SH0ES.dat` | 1cb0fc379ef066afdc2ffd18 |
| | | `Pantheon+SH0ES_STAT+SYS.cov` | abf806d966485e64afdb359c |
| Union3.1 | rubind/union3_release at f5c3873, MIT licence; [Hoyt2026] | `mu_mat_union3.1_UNITY1.7_template_cosmo=2_0_mu.fits` | ce1cc90f9206d98c2398e798 |
| DES-Dovekie | CobayaSampler/sn_data at 61d9643; [Popovic2025] | `DES-Dovekie_HD.csv` | c614821f2108f97279b753d1 |
| | | `covtot_inv_000.npz` | ffd3124b32148b1372bd95fd |
| Union3 (superseded) | the same; [Rubin2023] | `lcparam_full.txt` | a840fe71c606bda11b869dbf |
| | | `mag_covmat.txt` | 64c79abd24bf5154bc1e38ad |
| DES-SN5YR (superseded) | the same; [DES2024SN5YR] | `DES-SN5YR_HD.csv` | 95ab1e9f5460a056de37d2b4 |
| Microwave background, three numbers | printed in [DESI2025DR2] Eq. (A1), (A2) | in the code, `early_universe.CMB_PRIOR_MEAN` | |
| Planck 2018 spectra, foregrounds marginalized | heatherprince/planck-lite-py at 2c0d0f6; [PrinceDunkley2019] | `cl_cmb_plik_v22.dat` | dac0d9d493213e77c940a10a |
| | | `c_matrix_plik_v22.dat` | ad90378c50bd67841764179c |
| | | `CTT_bin_low_ell_2018.dat` | 5d8220fc16b9f9faa330b20b |
| Planck 2018 lensing, multipoles 8 to 400 | CobayaSampler/planck_supp_data_and_covmats at 621f4c5; [Planck2020Lensing] | `..._consext8_bandpowers.dat` | 0113871c95b026dbf544c21f |
| | | `..._consext8_cov.dat` | fdd19b43dacd3c65a3d09244 |
| Growth rate, six redshifts | CobayaSampler/bao_data at bb0c1c9; [Alam2021] | see `archives.growth_data` | |

## What is in them

* **DESI DR2.** 13 numbers in units of the sound horizon $r_d$: $D_V$ at $z = 0.295$; $D_M$ and $D_H$ at 0.51, 0.706, 0.934, 1.321, 1.484 and 2.33, with correlations between the two of one tracer. The tracers cover ranges of redshift (0.4 to 0.6 and so on); the fits take the measurement at the effective redshift, and `systematics.py` replaces $D_H$ by an average over the range.
* **Supernovae.** Magnitudes with full covariance, statistical and systematic; the absolute magnitude is free. Pantheon+: the 1590 light curves at $z > 0.01$, as in the DESI analysis. Union3.1 and Union3: 22 nodes published by the authors. DES-Dovekie: 1820, DES-SN5YR: 1829. The samples with single supernovae are reduced to 30 nodes in redshift; what that costs is in the [verification report](VERIFICATION_REPORT.md).
* **Microwave background.** $\theta_* = 0.01041$, $\omega_b = 0.02223$, $\omega_b + \omega_c$, with covariance: the angular size of the sound horizon and the physical densities, meant to be independent of the late universe ([Lemos2023]). No lensing, no integrated Sachs-Wolfe effect.
* **Spectra, lensing, growth** (only in `spectra.py`). 613 bandpowers of temperature and polarization, two temperature bins below multipole 30, a prior on the optical depth, 0.0506 ± 0.0086, for the polarization there ([Planck2020]); nine bandpowers of the lensing potential with their windows and the linear corrections for the spectra; $f\sigma_8$ at redshifts 0.15 to 1.48.

## A mean that does not say what its label says

The third number is printed as $\omega_{bc} = \omega_b + \omega_c = 0.14208$. Table I of [Lemos2023], the analysis from which it is taken, has $\omega_b = 0.02223$ and $\omega_c = 0.1192$, which add up to 0.1414. The difference, 0.0006, is the density of neutrinos of 0.06 eV: 0.14208 is the matter density *with* neutrinos. [Hauptmann2026] noticed this. It is half a standard deviation.

* All results of this project use 0.14144 ("corrected"); `price.json` and `systematics.json` have the same with 0.14208 ("as printed").
* The published fit of DESI with these three numbers, $\Delta\chi^2 = -8.0$ for $w_0w_a$, is recovered with 0.14208 ($-8.09$) and not with 0.14144 ($-6.65$). So the published number seems to rest on the printed value. The means of $w_0$ and $w_a$ move by 0.03 and 0.10, a seventh of their errors.
* Results of `projects/dark_energy` that rest on these three numbers use the printed value. Differences of chi-square move by up to 1.6 with the other one (`symmetry.json`, `baseline.json`); signs and order stay the same.

## Overlap: what may be combined

* The supernova samples share many objects, in particular at low redshift, and their light-curve models. They are alternatives. They are never combined, and agreement between them is not counted as independent support.
* The three numbers of the microwave background are never combined with its spectra.
* DESI and SDSS overlap on the sky. Of SDSS only the growth rates are used, and only in `spectra.py`; their correlation with the DESI distances is not known and neglected.
* DESI and the microwave background are treated as independent. The reconstructed lensing and the spectra are treated as independent too, as in the Planck analysis.
