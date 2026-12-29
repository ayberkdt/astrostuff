# Cosmic limits

What do the measured distances say about dark energy if nothing is assumed about the form of $w(z)$ except limits on it, and what can no analysis of them say? The method is in `kozmos.limits`, the reasoning in [plan/active/cosmic-limits](../../plan/active/cosmic-limits/README.md), the text in [papers/cosmic_limits](../../papers/cosmic_limits/README.md).

```
python -m pip install -e ".[dev]"
python projects/cosmic_limits/baseline.py
```

The data (DESI DR2 and five supernova samples, about 100 MB) are downloaded on first use. Every script writes one file in `results/`, with the versions and the checksums of the library modules it used. If the library changes, the results have to be made again.

| Script | What it does | Time on two cores |
|---|---|---|
| `common.py` | Data, classes, fits of models with a formula; used by all others | |
| `baseline.py` | Published fits of DESI DR2, posteriors included | 4 min |
| `price.py` | Best history for thirteen lower limits on $w$, with a proof | 5 min |
| `atlas.py` | Ranges of the mean of $w$ and other properties; smallest error for any method | 20 min |
| `twins.py` | A universe with a phantom phase and its closest one without; potentials | 5 min |
| `design.py` | Which measurement would separate them, and how precise it has to be | 1 min |
| `calibration.py`, `calibration.py wide` | Simulated data: chance and coverage; gain of a nearly free class by chance | 35 min |
| `systematics.py` | Other data, curvature, neutrinos, errors of calibration, single supernovae | 7 min |
| `blind.py make`, `analyse`, `open` | 48 sealed universes | 3 min |
| `representations.py` | Steps, lines, splines, polynomials against all functions | 2 min |
| `spectrum.py` | Linear analysis: modes of $w(z)$ and the evidence in each | seconds |
| `symmetry.py` | Potentials with and without Noether symmetries | 1 min |
| `spectra.py`, `spectra.py chance` | The Planck 2018 spectra, the reconstructed lensing and the growth rate in place of three numbers, with and without a free smoothing of the peaks; needs `camb` | 45 min |
| `verify.py` | Conic solver on a grid, CAMB, scan of the densities, effect of the tangents; needs `cvxpy`, `clarabel`, `camb` | 2 min |
| `certificate.py export`, `check` | The lower bounds as files, and their proof in interval arithmetic for all densities at once; the check needs only [uncertis](https://github.com/ayberkdt/uncertis) | 1 min |
| `figures.py`, `tables.py` | Figures and tables of the paper, from `results/` alone; needs `matplotlib` | 1 min |

`blind.py make` draws new universes on every call, on purpose: it seals the truths with a checksum before `analyse` sees the data. The stored set is the first and only one that was drawn.

## A pair that these data cannot tell apart

![Left: density of dark energy against redshift in two universes, one with a phantom phase and one with a scalar field. Right: their distances differ by less than one per cent, less than the errors of DESI DR2](../../figures/dark_energy_twins.png)

Left: the universe that $w_0 + w_a\,z/(1+z)$ prefers with DESI DR2, the microwave background and the DES-Dovekie supernovae, and the closest universe whose dark energy is a canonical scalar field. The first has a phantom phase, the second has none. Right: what the galaxies measure differs by less than the errors. All data together separate the two by 1.6 standard deviations, and no test that keeps to 5 % false alarms finds the phantom phase of the first more often than in 50 % of the cases. Numbers: `results/twins.json`.
