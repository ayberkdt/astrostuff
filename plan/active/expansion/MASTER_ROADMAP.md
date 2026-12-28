# Master roadmap — phased scientific development

## 1. Core strategy
Kozmos's distinguishing quality is that physical equations are tied to sources and compared independently. The expansion must not break this. It is not realistic to build a competitor in one move to mature and specialized software such as Einstein Toolkit, CAMB, CLASS, Cobaya, Astrometry.net, AREPO, ipole. These can be used as independent oracles or, if the user chooses, as optional backends. It is forbidden for Kozmos-native code to copy an oracle's output verbatim and present it as a native solver. The two execution paths are labeled explicitly: NATIVE and REFERENCE_BACKEND.

## 2. Dependencies
- WP00 → all packages: unit/quantity, grid, provenance, regression, source gate.
- WP01 and WP02 differ: ray tracing does not need a dynamic Einstein solver; WP02 can be started with the analytic Kerr metric. WP01 dynamic metric export is connected to WP02 later.
- WP03 → WP04 high-coverage CMB; for BAO, an early native background + sound horizon or an oracle can be provided. SN+BAO MVP is possible before WP03 is finished.
- WP04 → WP05 real-data UQ. The WP05 synthetic analytic model test starts earlier.
- WP03 → WP06 cosmological initial conditions and power spectrum; hydro validation is independent of this dependency.
- WP07 → WP08 optional fiber/target association; the two packages are fundamentally independent.
- Uncertis/Stats-Lab optional integration: Fisher, SVD, inverse problem, uncertainty. YKN optional scientific dependency graph, source and test traces. Before integration, the current API and license in the two repos must really be verified; no hidden assumptions.

## 3. Phases and closure gates

| Phase | Content | Closure (PASS/FAIL) |
|---|---|---|
| G0 — baseline | Existing CI, import, source registry, license, data folder, manifest, fixture independence | No new failures in existing tests; baseline commit/hash recorded; new work on a separate branch |
| G1 — first research | WP04 BAO, WP05 SN/BAO inverse, WP02 shadow, WP07 small index, WP08 SDSS pilot | In each vertical slice synthetic+real/oracle validation; no-network CI; results report |
| G2 — solvers | WP03 flat scalar Einstein-Boltzmann limited, WP01 linear/gauge wave, WP06 Euler hydro | Mesh/time/k/ell convergence, independent reference, physical invariant check |
| G3 — strong physics | WP03 CMB TT/TE/EE, WP04 Planck likelihood, WP02 invariant transfer, WP01 moving puncture, WP06 gravity/cosmology | Oracle comparison and separate accuracy regions; run manifest |
| G4 — advanced research | Polarization, CMB lensing, dynamically evolving metric, AMR, subgrid, nonlinear cosmology | Suitable HPC and large dataset; new acceptance report per scope. Do not declare large tasks complete. |

## 4. Proposed priority and cost
Engineering size is a rough relative estimate (S/M/L/XL); it does not guarantee parallelism of coding agents or calendar days.
| Package | MVP | Full scope | User's computer |
|---|---|---|---|
| WP04 | M | XL | BAO laptop, Planck likelihood/data optional |
| WP05 | M | L | 20–100 basis coefficients, whitened solve; CPU |
| WP02 | M | XL | 128²–256² pilot; GPU only after profiling |
| WP07 | M | L | small index pilot, all-sky is a disk/CPU job |
| WP08 | M | L | 100–1000 real spectra, selected archive |
| WP03 | L | XL | native MVP small k grid; production external oracle |
| WP01 | L | XL | 1D/2D/32³; binary BH HPC |
| WP06 | L | XL | 1D/2D, 32³/64³ PM; galaxy formation HPC |

**v1.1 hardware correction.** v1.0 said "Mac M1 8 GB or GTX 1660 Ti". Values read on 20 December 2026 on the machine this session ran on, with `Win32_ComputerSystem`/`Win32_Processor`/`Win32_VideoController`: Windows 11, Intel i7-9750H (6 cores / 12 threads), 15.9 GiB RAM, NVIDIA GTX 1660 Ti (WMI `AdapterRAM` shows 4095 MiB; since this field is 32-bit it saturates at 4 GiB, read the real VRAM with `nvidia-smi`), Python 3.12.1, free disk C: 21.1 GiB, D: 263.9 GiB. Consequence: the data cache and large outputs are kept **on D:** (C: fills up with a single Gaia/Planck download). If an M1 8 GB machine is still the target, the limits are chosen accordingly; the agent re-reads in BASE05 which machine it is running on.

Initial limits: proposed hard memory cap 2 GB per fast test, 4 GB per interactive benchmark; adjust according to the measurement result. Compute the number of 3D n^3 arrays: e.g. 24 f64 fields × 128³ ≈ 384 MiB for field storage only; excluding RK stage/ghost/FFT copies. For 256³ the same storage is 3 GiB. (v1.1: both numbers are correct; 24 = BSSN variables χ 1 + γ̃ 6 + K 1 + Ã 6 + Γ̃ 3 + α 1 + β 3 + B 3. Rough working set: for RK4 state + 4 stages + 1 RHS ≈ 6 copies; adding 3 first derivatives per variable gives ≈ 9 copies. 64³: 288–432 MiB; 128³: 2.3–3.4 GiB. That is, 128³ is on the limit alone on an 8 GB machine, and on 16 GB only with measurement. The calculation script and its output: `plan/archive/2026-12-20_expansion-v1.0/REVIEW_v1.0_to_v1.1.md` Appendix A.) Do not start a large simulation uncontrolled. GPU optional, CPU accuracy canonical; user permission before using cloud/HPC credits or data transfer.

## 5. Vertical slice for each package
1. Freeze the physical and numerical scope. ADR for units, gauge, signs, domain and normalization.
2. Read the sources from the text; create provenance records. Plan the independence of the test.
3. Minimal model, data contract, failure mode. Analytic unit test and golden input first.
4. Keep the native implementation and the independent oracle adapter separate.
5. Refinement ladder and adversarial domain tests; source registry test.
6. Offline regression with a small dataset/fixture. Network download only by an explicit script.
7. The planned experiment against real data or external code; raw logs and manifest.
8. Report errors/pass-fail, failing regions, performance and coverage. Do not hide a failed test or produce PASS by increasing the tolerance.
9. Changelog, docstring, API example, test id, bibliography; versioning.
10. Advance to the next task only with a gate PASS/waiver.

## 6. First scientific product: dark energy information content
Proposal: before the CMB, characterize the posterior information content with real Pantheon+ and DESI DR2 BAO. Compare ΛCDM, wCDM, CPL, piecewise w(z), GP/log-density models. Likelihood noise whitening, nuisance-marginalized SVD/Fisher, resolution kernels, effective rank, prior-to-posterior information, prior sensitivity, synthetic coverage. After adding the CMB, look at the change in inferred modes. According to the `WP05` research plan, novelty must be determined after the literature survey; merely applying the existing PCA does not provide paper originality. The second product is ray tracing: tolerance, shadow observables and coordinate invariance validation. Neither product waits for the hardest areas of the code to be completed.

## 7. Release gates
- R0 (spec): task/ADR source, scope, validation plan, data license.
- R1 (prototype): analytic/synthetic PASS; explicit limitation; network independent.
- R2 (research): external oracle and real-data comparison PASS, convergence, uncertainty; versioned figures/manifest.
- R3 (advanced): comprehensive domain grid, reproducibility on a second machine or CI, adversarial, performance scaling.
- No release label means the other packages are complete. Use an experimental label in APIs; semantic version and backward compatibility migration plan.

## 8. Package acceptance projects: reproducing a published result (v1.1)
The repo's own rule: "A phase does not close until its acceptance project reproduces a published result"
(`plan/active/library/07_roadmap.md`, Rules between phases). The v1.0 gates consisted of synthetic and oracle tests; there was
no published-result requirement. The targets below are **a selection**; numerical values are deliberately not written here. The agent reads the value from the
primary source's table, records it with the table/page number, and fixes the threshold before the run.

Rows are in G1 priority order (the first scientific product first).

| Package | Published result to reproduce | Source (repo key if any) | Earliest gate |
|---|---|---|---|
| WP04 | DESI DR2 BAO-only flat ΛCDM Ωm and r_d·h, and the combined DESI+Pantheon+ result | `DESI2025DR2` result tables | G1 |
| WP05 | CPL (w0, wa) posterior with DESI DR2 BAO + Pantheon+; this anchor before the non-parametric analysis | `DESI2025DR2`, `Brout2022` | G1 |
| WP02 | Schwarzschild and Kerr shadow boundary (analytic) and the image metrics in the EHT code-to-code comparison configuration | `Bardeen1972`; EHTRTCompare (doi 10.3847/1538-4357/acc586) | G1 analytic, G3 comparison |
| WP07 | Reproduction of the success and false-positive rates in the Lang et al. 2010 test section on a comparable subset | `Lang2010` | G1 pilot |
| WP08 | Reproduction of SDSS DR17 pipeline redshifts on a selected, held-out sample; recovery rate and catastrophic outlier fraction | SDSS DR17 documentation (key to be added) | G1 pilot |
| WP03 | Reproduction, in the same cosmology, of the CLASS–CAMB agreement reported in CLASS II (background and r_drag first) | CLASSII (key to be added) | G2 |
| WP01 | Babiuc et al. 2007 "Apples with Apples" linear wave and gauge wave convergence results | Babiuc2007 (key to be added) | G2 |
| WP06 | Sod/Sedov configurations and convergence behavior in the Springel 2010 (AREPO) test section | SpringelAREPO (`Springel2005` is a different paper; new key) | G2 |

## 9. Critical path: first scientific product (v1.1)
v1.0 chooses the first product as "dark energy information content with real SN+BAO"; but in the backlog the main task of this product,
DE07, was at `G3/G4` priority and was not dependent on LK11 (the Jacobian interface). Fixed in the v1.1 backlog. The product's critical path:

BASE01 → BASE02 → BASE03 → BASE04 → BASE07 → LK01 → LK02 → LK03 → LK04 → LK05 → LK06 → LK11 → DE07,
and two parallel arms: BASE04 → DE00 (field survey and originality) → DE07; BASE07 → DE01 → … → DE06 → DE07.
LK06 also depends on LK12 (the r_drag provider). Verification: `python plan/active/expansion/agent/validate_backlog.py`.

DE00 was deliberately placed at the very start: v1.0 left the originality review to DE10, that is, until after everything was written. The repo
rule ("A field survey of its own is made before each topic is started", `plan/active/library/07_roadmap.md` Phase 10) and v1.0
§6 itself ("novelty must be determined after the literature survey") require the survey to be done **first**.
DE00's output is a go/no-go decision: if no original question is found, the WP05 scope is relabeled as "tool and
reproduction", and the paper claim is dropped.

## 10. Risk register (v1.1)
The order is descending by probability × impact (design judgment, not measurement).

| Risk | Early sign | Mitigation | Owning task |
|---|---|---|---|
| A comparison against an in-repo function is reported as an "independent oracle" | A name starting with `kozmos.` in the oracle column of the report table | The report template made oracle type a mandatory field (`agent/REPORT_TEMPLATE.md`); an in-repo comparison does not count as V3 | every task |
| Physics is written in class methods and bypasses the source gate | New public class, method without `@source` | BASE07 | BASE07 |
| WP05 has no originality, effort is wasted | Similar DESI DR2 reconstruction publications at DE00 | DE00 go/no-go decision; paper claim only with DE00 PASS | DE00 |
| Heavy oracle (CAMB/CLASS/Cobaya/clik) installation breaks the 6 CI jobs or does not compile on Windows | Build error at the `pip install` step | Heavy oracles do not enter fast CI; a separate manually triggered job, pinned environment | BASE04 |
| The C: disk fills up | C: free space < 10 GiB | Cache root on D:, recorded in the manifest | BASE03, BASE05 |
| Tests are order dependent (no evidence so far; the audit's random-order runs differ from file-order runs only by the 6 deselected network tests, lines 43 and 215) | A test passes in one order and fails in the other | The BASE01 baseline report runs file order and random order separately | BASE01 |
| The pilot Monte Carlo coverage test cannot discriminate | With 100 mocks, the ±2σ band of 68% coverage is [0.587, 0.773] (Appendix A) | The pilot only catches gross errors; the acceptance decision with ≥500 mocks ([0.638, 0.722]) | DE04, DE06, LK06 |
| Data version changes (DESI file paths, Gaia query limits) | Hash mismatch on download | URL+version+SHA256 in the manifest; BLOCKED on mismatch, no silent re-download | LK03, AS02, SP01 |
| `read` status is given without reading | No page/equation in the `where` field, only a DOI | BASE02 test checks the `where` format; to the main branch with `pending = 0` | BASE02 |
| Scope growth is added to a running phase | New physics entering the task definition | Repo rule: written to the advanced-phase list; to the backlog with a new id | every task |
