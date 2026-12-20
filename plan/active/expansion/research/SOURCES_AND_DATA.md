# Reference and data ledger

**Status legend:** IDENTIFIED = live bibliographic record or official technical/data documentation located at planning time; it does not imply the complete paper/equations have been read or license verified. Existing Kozmos source records have their own status. The implementation agent must open primary sources, record version/dates and exact equation/section, symbol mapping, method constraints, and licensing. Add verified keys to repository bibliography; don't blindly paste this ledger as "read". No papers or datasets included in this ZIP.

## Literature & official documentation — identified
| Key | Package | Source / location | Use |
|---|---|---|---|
| BS1998 | WP01 | Baumgarte & Shapiro, https://arxiv.org/abs/gr-qc/9810065 ; DOI https://doi.org/10.1103/PhysRevD.59.024007 | 3+1/BSSN evolution |
| Babiuc2007 | WP01 | https://arxiv.org/abs/0709.3559 | standard numerical relativity testbeds |
| ETCapabilities | WP01 | https://www.einsteintoolkit.org/capabilities.html | McLachlan reference solver and scope |
| EHTRTCompare | WP02 | https://doi.org/10.3847/1538-4357/acc586 | polarized radiative transfer cross-code benchmark |
| ipole | WP02 | https://horizon.astro.illinois.edu/2019/07/09/ipole-semi-analytic-scheme-for-relativistic-polarized-radiative-transport/ | radiative transfer method, follow primary publication |
| MaBertschinger1995 | WP03 | https://arxiv.org/abs/astro-ph/9506072 | perturbations in synchronous and Newtonian gauges |
| SeljakZaldarriaga1996 | WP03 | https://arxiv.org/abs/astro-ph/9603033 | line-of-sight integration |
| CLASSI | WP03 | https://arxiv.org/abs/1104.2932 | Boltzmann solver overview |
| CLASSII | WP03 | https://arxiv.org/abs/1104.2933 | approximation regimes |
| CLASSIV | WP03 | https://arxiv.org/abs/1104.2935 | non-cold relics |
| CAMBDocs | WP03/04 | https://camb.info/doc/modules/CAMBmain.html ; https://camb.info/readme.html | evolution and LOS, oracle output convention |
| DESIDR2BAO | WP04/05 | https://arxiv.org/abs/2503.14738 ; https://doi.org/10.1103/tr6y-kpc6 | DR2 likelihood and cosmological measurements |
| DESIDR2Pubs | WP04 | https://data.desi.lbl.gov/doc/papers/dr2/ | official papers/data navigation |
| CobayaBAO | WP04 | https://cobaya.readthedocs.io/en/latest/likelihood_bao.html | BAO adapter/oracle |
| Planck2018VI | WP04 | https://arxiv.org/abs/1807.06209 | cosmological results baseline, exact compared config |
| PlanckInterfaces | WP04 | https://github.com/CobayaSampler/cobaya/blob/master/docs/likelihood_planck.rst | official likelihood interfaces; pin version |
| Pantheon | WP04/05 | https://github.com/PantheonPlusSH0ES/DataRelease | actual SN data/covariance and release docs |
| HutererStarkman | WP05 | https://doi.org/10.1103/PhysRevLett.90.031301 | w(z) principal components |
| SeikelClarksonSmith | WP05 | https://arxiv.org/abs/1204.2832 | Gaussian process reconstruction |
| SpringelAREPO | WP06 | https://arxiv.org/abs/0901.4107 ; https://wwwmpa.mpa-garching.mpg.de/~volker/arepo/ | moving mesh/Godunov reference design |
| MovingMeshCosmology | WP06 | https://arxiv.org/abs/1109.1281 | comparison of hydro solvers in cosmology |
| Lang2010 | WP07 | https://arxiv.org/abs/0910.2233 ; https://doi.org/10.1088/0004-6256/139/5/1782 | geometric hashing, blind calibration |
| AstrometryDocs | WP07 | https://astrometry.net/doc/readme.html | index construction/solver reference |
| GaiaDR3 | WP07/08 | https://gaia.aip.de/cms//data/gdr3/ ; https://gea.esac.esa.int/archive/ | data access, ICRS epoch propagation |
| SDSSDR17 | WP08 | https://www.sdss4.org/dr17/spectro/ ; https://www.sdss4.org/dr17/spectro/spectro_access | spectra and catalog product access |
| DESICoadd | WP08 | https://desidatamodel.readthedocs.io/en/23.1/DESI_SPECTRO_REDUX/SPECPROD/tiles/GROUPTYPE/TILEID/GROUPID/coadd-SPECTROGRAPH-TILEID-GROUPID.html | FITS coadd layouts, camera data |
| DESIMasks | WP08 | https://desidatamodel.readthedocs.io/en/latest/bitmasks.html | mask semantics |
| DESIEDR | WP08 | https://datalab.noirlab.edu/data/desi | EDR overview and access route |

### Required further reading queues
- WP01 moving-puncture gauge variants, initial data elliptic formulations, wave extraction/tetrads, horizon finding, outer-boundary and AMR algorithms.
- WP02 analytic Kerr critical curves and observer screens, invariant radiative transfer normalization, thermal synchrotron, polarization sign conventions, GRMHD fields.
- WP03 recombination and reionization, line-of-sight polarization, PPF, neutrino masses and lensing. Need exact inputs/outputs for code comparisons; no blind assumption same defaults.
- WP04 official clik data release/version, Planck likelihood paper and release-specific calibration/foreground/nuisance priors, DESI DR2 full covariance file paths.
- WP05 functional inverse/PCA, GP derivative kernels, data-vs-prior information, newer DESI DR2 nonparametric reconstruction research and regularization novelty review.
- WP06 exact Riemann solver references, Sedov normalization, HLL/HLLC/MUSCL, CIC/PM/2LPT, astrophysical cooling/feedback primary sources and benchmark configs.
- WP07 spherical indexing/HEALPix, official Gaia DR3 data model, SIP/FITS WCS standards, epoch perspective and uncertainties.
- WP08 Horne/Tonry-Davis original papers, RV conventions, LSF and resolution, barycentric correction reference, templates and line lists.
Do not claim bibliography complete. For references already in Kozmos check original keys before adding duplicates.

## Dataset acquisition ledger (no data included)
| Dataset | Minimum | Later | Access constraints / audit |
|---|---|---|---|
| NR testbeds | analytic test parameters from primary paper | pinned Einstein Toolkit output | version/parameter files, oracle setup |
| Ray-transfer benchmark | analytic Minkowski/Schwarzschild | public EHT inter-code benchmark/GRMHD snapshots where available | confirm dataset release, licensing, units |
| Boltzmann | pinned CLASS/CAMB outputs generated locally | parameter grid | exact compiler/build versions, thermo assumptions |
| Pantheon+ | existing selected data/stat+sys covariance | SH0ES calibrators if appropriate | hash, row labels, calibrator overlap |
| DESI DR2 BAO | recommended BAO data vector/covariance | separate DR1 comparison or RSD | release-specific combinations and no double count |
| Planck | low/high ell official likelihood in local optional environment | PR4 separate study | data license, download size, nuisance and clik compatibility |
| Hydro | analytic Sod/Sedov/Jeans setups | small oracle outputs and ICs | seed, EOS, normalization, box/softening |
| Gaia DR3 | magnitude-limited tile pilot | sharded all-sky index | query rate, source_id, epoch 2016.0, licenses and acknowledgements |
| SDSS DR17 | stratified reduced individual spectra | calibrated 2D and repeat obs | exact spec product and catalog flags, object split |
| DESI | released coadds small subset | individual exposures/reference catalogs | camera resolution matrices, TARGETID, release label, files |
Create manifests with actual URL/version/checksum, downloaded bytes, access date and terms. Do not invent hashes or exact file URLs until resolved. Use independent source/oracle outputs, not reproductions generated by solver under test.

## v1.1: keys that already exist in the repository bibliography
Before adding any key above, check `architecture/REPO_ALIGNMENT.md` §4. Already present (checked with a grep of
`bibliography/*.bib` on 2026-12-20): `DESI2025DR2` (= DESIDR2BAO), `Planck2020` (= Planck2018VI), `Lang2010`,
`Scolnic2022`, `Brout2022`, `Gorski2005` (HEALPix), `EisensteinHu1998`, `Bardeen1972`, `Eastman2010`,
`WrightEastman2014`, `DormandPrince1980`, `GoodmanWeare2010`, `ForemanMackey2013`, `Horne1986`, `TonryDavis1979`,
`Springel2005` (GADGET-2, not AREPO). A key's presence does not make a new `where` location `read`.
Licences of tools and datasets go to `research/LICENSE_LEDGER.md`, not to this ledger.
