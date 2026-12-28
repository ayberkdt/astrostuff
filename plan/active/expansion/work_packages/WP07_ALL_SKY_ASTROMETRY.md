# WP07 — All-sky blind astrometry solver

## 1. Scope
Current `astrometry.triangles.blind_solve` can solve scale/rotation/mirror without initial WCS but needs approximate field catalog and minimum match threshold. Extend to globally indexed Gaia DR3 sky: input image alone, no sky center/scale prior if supported scale range; output ICRS TAN/SIP WCS and confidence, not an arbitrary best match. Large data index outside repo, optional Gaia/2MASS complementary catalogs only with documented epoch/systematic differences. Existing images/FITS, photometry and WCS reused. Full sky ≠ all possible fields, epochs, survey passbands. Declare supported FoV/resolution, star density and epoch; for very narrow FOV insufficient stars/quad coverage may be unresolvable.

## 2. Geometry
ICRS unit vector u=(cosδ cosα, cosδ sinα, sinδ). Avoid RA wrap/polar singularity by tangent basis/sphere vectors. Gnomonic projection around tangent point u0, local east e and north n: ξ=u·e/(u·u0), η=u·n/(u·u0) for valid hemisphere; inverse normalize u0+ξe+ηn. FITS convention CD, CRPIX one-based; tested conversion to zero-based pixel centers. For Gaia pmra=μ_α cosδ; proper motion propagate to epoch using vector formulation; include radial velocity/parallax perspective for nearby/high-PM stars where relevant and source uncertainty; don't treat missing measurements as zero with false certainty.
Hash quads: select farthest pair A,B (canonical ordering and tie policy); normalized screen coordinates of C,D along/perp baseline, scale/translation/rotation invariant. Reflections and A/B swap canonical or enumerate with checks; near-degenerate/collinear and pair ambiguity, FoV distortions flagged. For small angular fields tangent map approximates Euclidean geometry; large fields distortion affects hash => multiple scale bins/tolerance. Alg inspired by Lang et al.; implement independently, verify actual quad canonicalization from source. Alternative spherical geometric hashes (angular separations) for wide fields with own distortion model.
Candidate WCS using similarity first, robust affine/linear TAN fit; RANSAC/weighted least squares with uncertainty; SIP fit only adequate point distribution and held-out residual test, correct degeneracy regularization. Existing WCS covers TAN/SIP; `fit_wcs/refine_wcs` linear output drops SIP, so preserve/fit intentionally, never silently remove.
Verification: independent image/catalog features not used in proposing quad; score under H_match versus H_background (positional likelihood using match uncertainties, expected local star density, outlier mixture) with calibrated threshold accounting multiple searched hypotheses. Astrometry.net Bayesian decision approach reference; implement formula from primary full text or independent model with explicit assumptions. A large score from correlated quad matches is not independent evidence. Enforce one-to-one assignment, geometric distribution/footprint, held-out residual and minimum number unrelated stars. Reject ambiguity, timeout, underdetermined fit. False positives measured on no-solution images and mismatched field. Score is not probability until calibrated.

## 3. Index building
Gaia DR3 data access official archive/TAP, select magnitude/quality/position/proper motion with explicit completeness and selection; do not indiscriminately download full Gaia. Pilot small tile set then all-sky magnitude-limited and downsample spatially. HEALPix Nside and nested/ring convention; catalog tile overlap halo to avoid seam misses, de-dup source_id. Magnitude cuts and top stars per cell tuned for coverage across plane and sparse regions, not top global magnitude. Query manifest ADQL, epoch, filtering, checksum. Multiple scale bins logarithmic baselines arcmin→degree range chosen by user instruments. Coverage uniform enough; tile/scale coverage diagnostics. Cap combinatorial quadruple growth: choose candidate bright/local-neighbor selection, sample with seeded schedule, min shape condition. Estimate disk bytes per quad (4×float32 or 4×float64 coords, four source IDs, metadata, index overhead), precompute estimate; limit chunks and memory-map arrays. Store hash index version, epoch, HEALPix convention, query hash, source IDs, scale range, catalog/license; optional KD tree per shard; approximate nearest neighbor only if accuracy and recall proven. Index generation resumable, immutable sharded files.
Do not evaluate only on fields used to choose thresholds; train calibration vs held-out sky tiles and separate image instruments. Tiny offline fixture synthetic stars + small legal catalog subset (or selection IDs and generated points). Query offline from pinned index. Index disk size and RAM measured. For full sky avoid loading all shards per solve; route by scale and feature retrieval, global index shards may all be searched; benchmark. Wide-field projective/spherical solution separate.

## 4. Solver
- Input FITS, validate header but no position/scale hint required for blind test; if hints used tag assisted solve.
- Source detection existing photometry; masks bad pixels, saturation, cosmic rays, deblend, quality rank, spatial footprint. Fit centroid errors, don't rely on flux across different bandpasses. Coordinate conventions explicit.
- Form image quads at several baselines, candidate query with hash tolerance from error propagation (local noise/distortion), candidate order deterministic. Deduplicate candidate transforms.
- Candidate hypothesis TAN center/scale/parity orientation derived from catalog vectors and pixel coordinates; robust refine using projected catalog stars in footprint. Candidate score uses extra stars not enumerated in hash. Refine linear solution, then SIP if validated and enough matches. Verify WCS invertibility and residual across field, parity and rotation correct, use holdout.
- Return `PlateSolution`/ `SolveFailure(reason, diagnostics)`, candidate count, max score vs second best, match count, RMS/median residual in arcsec and pixels, error estimates, elapsed time, provenance. Config time limit, max candidates, deterministic failure; optional network-free.
- Catalogue mismatches due to proper motion, transient sources, near IR band and blends. Proper-motion epoch propagation before final matching. Matching uncertainty covariance includes centroid and catalog, WCS fit residuals; systematic distortion diagnose. Astrometry.net as external reference solver (version/index scale); no exact visual clone.

## 5. APIs/tasks
`CatalogSelection`, `IndexBuildConfig`, `healpix_tiles`, `make_quad_hash(points)`, `build_index(catalog, scale_bins, cfg)`, `query_index(hash, scales)`, `solve_all_sky(image, index, cfg)`, `verify_hypothesis(catalog, sources, wcs)`, `propagate_epoch(catalog, epoch)`, `refine_distortion(solution, matches)`.
AS01 conventions and projection/reference tests. AS02 Gaia tile query, epoch propagation/quality selection, small fixture. AS03 canonical quad hashing and similarity/noise/reflection properties. AS04 sharded index for pilot across several sky regions, memory/coverage estimates. AS05 image detection → hypotheses → refinement → heldout verification. AS06 calibrated decision threshold, false-positive injection suite and no-match tests. AS07 all-sky index building with FoV bins, coverage map, resumable retrieval. AS08 real heldout DSS/2MASS/SOFI field comparison to trusted WCS/Astrometry.net without header hint. AS09 SIP/distortion and crowded/sparse field stress, proper motion. AS10 performance/failure report and optional Gaia catalog update.

## 6. Verification and acceptance
| ID | Check | Target |
|---|---|---|
| AS-V01 | synthetic WCS roundtrip near RA wrap and poles | <1e-8 deg regular TAN with Astropy oracle; outside projection domain explicit failure |
| AS-V02 | hash invariance to translation/scale/rotation and canonical reflection | near floating-point for ideal nondegenerate planar case, tolerance validated for noise |
| AS-V03 | all-sky synthetic 500+ held-out fields across equal-area cells, scale 5′–2° illustrative | ≥95% correct under predeclared adequate star density and SNR; stratify by FoV/galactic latitude/epoch; not a claim for all fields |
| AS-V04 | mismatched/no-solution random star fields ≥1000, near-duplicate patterns | measure false-positive count with exact/binomial upper bound; target 0 accepted wrong of 1000 initial (95% upper ~0.3%, not proof zero rate) |
| AS-V05 | heldout real images across ≥3 fields/instruments if data available | angular residual target median <1 pixel or reference uncertainty floor; correct pointing/scale/parity; no header hint |
| AS-V06 | corruption of FITS WCS (position wrong arbitrary sky, no hint) | blind result matches trusted calibration within predeclared error; orientation and mirror tested |
| AS-V07 | Gaia epoch propagation high-PM, RA wrap | compare Astropy or independently computed propagation; flag missing RV/parallax limitations |
| AS-V08 | index coverage/edge and scale bins | seams no systematic miss on held-out synthetic fields; report unsupported cells/scale |
| AS-V09 | benchmark RAM/time | pilot target <2 GB RSS and <30 s median per representative image on stated hardware; full index measurement separate, no guaranteed speed |
| AS-V10 | SIP known distortion and held-out stars | improves residual without overfit; if star distribution insufficient retain linear/flag |
Do not choose confidence based on final test results. Separate score threshold calibration and sealed holdout. Negative controls weak/no stars, mirrored data, high noise, duplicate catalog, unknown scale > range; reject gracefully.

## 7. Data & references
Lang et al. Astrometry.net, https://arxiv.org/abs/0910.2233 and https://doi.org/10.1088/0004-6256/139/5/1782; docs https://astrometry.net/doc/readme.html. Gaia DR3 epoch and catalog metadata https://gaia.aip.de/cms//data/gdr3/; Gaia archive https://gea.esac.esa.int/archive/; check current ESA DR3 data model, catalog citation, proper motion and pixel indexing. Existing Kozmos WCS references Calabretta/Greisen and Shupe; review originals. HEALPix official reference and exact indexing algorithm before implementation. Data licenses and query limits respected.

## 8. v1.1 additions
- **`archives/gaia.py` already exists** (`cone_search`, `nearby_stars`, `absolute_magnitude` via IRSA TAP; plus
  `archives/tap.py`, `archives/cache.py`). v1.0 architecture proposed creating it. AS02 extends it; an ADR records
  whether queries go to IRSA (current code) or the ESA archive (v1.0 text), with rate limits and column names.
- **HEALPix**: no HEALPix code or dependency exists in the repository. `Gorski2005` is already in `references.bib`.
  AS04 opens an ADR: native NESTED/RING indexing written from [Gorski2005] versus an optional extra (healpy or
  astropy-healpix; licence row in `research/LICENSE_LEDGER.md`). A native version still needs an external oracle test.
- **Existing triangle solver**: `astrometry.triangles` implements Groth 1986 triangles, not Lang et al. quads; keep it
  as the assisted/small-field path and as a comparison baseline. `astrometry.solve.fit_wcs`/`refine_wcs` return a
  linear WCS and drop SIP (stated in §2); AS09 must keep or refit SIP deliberately.
- **False-positive bound (AS-V04)** checked: 0 wrong acceptances in 1000 trials gives an exact one-sided 95% upper
  bound of 0.299% (rule of three 0.300%); 3000 trials give 0.100% (`plan/archive/2026-12-20_expansion-v1.0/REVIEW_v1.0_to_v1.1.md` Appendix A).
- **Published-result acceptance**: success and false-positive rates from the test section of [Lang2010], reproduced on
  a comparable held-out set, values read from the paper.
