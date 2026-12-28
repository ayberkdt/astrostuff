"""Likelihood of binned CMB spectra: bins, covariance, file layout, and the reference values of the Planck likelihood."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from kozmos.archives.cache import download
from kozmos.archives.planck_lite import PLANCK_LITE_URL, load_planck_lite, read_planck_lite
from kozmos.cosmology.cmb_likelihood import bandpower_residuals, bandpowers, bin_spectrum

CACHE = Path(__file__).resolve().parents[2] / "data" / "raw" / "planck_lite"


def _spectrum(top: int, seed: int) -> np.ndarray:
    ell = np.arange(top + 1.0)
    return 1e3 * np.exp(-ell / 700.0) * (1.2 + np.sin(ell / 90.0 + seed))


def test_a_bin_is_the_weighted_mean_of_the_multipoles_in_it():
    d_l = _spectrum(300, 1)
    first, last = np.array([2, 16, 100, 299]), np.array([15, 29, 131, 300])
    binned = bin_spectrum(d_l, first, last)
    for low, high, value in zip(first, last, binned, strict=True):
        ell = np.arange(low, high + 1.0)
        c_l = 2.0 * np.pi * d_l[low : high + 1] / (ell * (ell + 1.0))
        assert value == pytest.approx(np.average(c_l, weights=ell * (ell + 1.0)), rel=1e-12)
    # a spectrum with constant C_l is its own average
    ell = np.arange(301.0)
    assert np.allclose(bin_spectrum(3.0 * ell * (ell + 1.0) / (2.0 * np.pi), first, last), 3.0, rtol=1e-12)
    with pytest.raises(ValueError, match="multipole 300"):
        bin_spectrum(d_l[:-1], first, last)


def _synthetic(rng):
    names = ("TT",) * 6 + ("TE",) * 4 + ("EE",) * 4
    first = np.concatenate([30 + 20 * np.arange(n) for n in (6, 4, 4)])
    last = first + 19
    tt, te, ee = (_spectrum(200, k) for k in range(3))
    theory = np.concatenate(
        [
            bin_spectrum(x, first[a:b], last[a:b])
            for x, (a, b) in zip((tt, te, ee), ((0, 6), (6, 10), (10, 14)), strict=True)
        ]
    )
    root = rng.normal(size=(14, 14)) * 0.02 * np.abs(theory)[:, None]
    covariance = root @ root.T + np.diag((0.03 * theory) ** 2)
    return names, first, last, theory, covariance, (tt, te, ee)


def test_residuals_are_whitened_and_the_calibration_divides_the_theory():
    rng = np.random.default_rng(4)
    names, first, last, theory, covariance, spectra = _synthetic(rng)
    noise = rng.multivariate_normal(np.zeros(14), covariance)
    data = bandpowers(names, first, last, theory + noise, covariance)
    residual = bandpower_residuals(data, *spectra)
    assert residual @ residual == pytest.approx(noise @ np.linalg.solve(covariance, noise), rel=1e-9)
    shifted = bandpowers(names, first, last, theory / 1.01**2, covariance)
    assert np.allclose(bandpower_residuals(shifted, *spectra, calibration=1.01), 0.0, atol=1e-9)
    # order of the bins does not matter
    order = rng.permutation(14)
    permuted = bandpowers(
        tuple(names[i] for i in order),
        first[order],
        last[order],
        (theory + noise)[order],
        covariance[np.ix_(order, order)],
    )
    again = bandpower_residuals(permuted, *spectra)
    assert again @ again == pytest.approx(residual @ residual, rel=1e-9)


def test_what_does_not_fit_is_refused():
    names, first, last, theory, covariance, spectra = _synthetic(np.random.default_rng(5))
    data = bandpowers(names, first, last, theory, covariance)
    with pytest.raises(ValueError, match="no EE spectrum"):
        bandpower_residuals(data, spectra[0], spectra[1])
    with pytest.raises(ValueError, match="calibration"):
        bandpower_residuals(data, *spectra, calibration=0.0)
    with pytest.raises(ValueError, match="matching lengths"):
        bandpowers(names[:-1], first, last, theory, covariance)
    with pytest.raises(ValueError, match="one of"):
        bandpowers(("BB", *names[1:]), first, last, theory, covariance)
    with pytest.raises(ValueError, match="first <= last"):
        bandpowers(names, last + 1, last, theory, covariance)
    lopsided = covariance.copy()
    lopsided[0, 1] *= 1.1
    with pytest.raises(ValueError, match="symmetric"):
        bandpowers(names, first, last, theory, lopsided)
    with pytest.raises(ValueError, match="variances"):
        bandpowers(names, first, last, theory, -covariance)
    indefinite = covariance.copy()
    indefinite[0, 1] = indefinite[1, 0] = 2.0 * np.sqrt(covariance[0, 0] * covariance[1, 1])
    with pytest.raises(np.linalg.LinAlgError):
        bandpowers(names, first, last, theory, indefinite)


def test_reader_of_the_planck_files(tmp_path):
    """A folder in the layout of the release, with one triangle of the matrix filled, as in the original."""
    rng = np.random.default_rng(6)
    n = 613
    root = np.eye(n) + 0.05 * rng.normal(size=(n, n)) / np.sqrt(n)
    covariance = root @ root.T
    values = rng.normal(size=n)
    high, low = tmp_path / "planck2018_plik_lite", tmp_path / "planck2018_low_ell"
    high.mkdir()
    low.mkdir()
    np.savetxt(high / "cl_cmb_plik_v22.dat", np.column_stack([np.arange(n), values, np.ones(n)]))
    size = (8 * n * n).to_bytes(4, "little")
    (high / "c_matrix_plik_v22.dat").write_bytes(size + np.tril(covariance).astype("<f8").tobytes() + size)
    edges = np.arange(216) * 5
    np.savetxt(high / "blmin.dat", edges[:-1])
    np.savetxt(high / "blmax.dat", edges[1:] - 1)
    np.savetxt(low / "CTT_bin_low_ell_2018.dat", [[8.5, 50.0, 5.0], [22.5, 10.0, 0.5]])

    data = read_planck_lite(tmp_path)
    assert len(data) == 615 and data.spectrum[:3] == ("TT", "TT", "TT") and data.spectrum.count("TE") == 199
    assert (data.first[0], data.last[0], data.first[1], data.last[1]) == (2, 15, 16, 29)
    assert (data.first[2], data.last[2], data.last[216]) == (30, 34, 30 + 215 * 5 - 1)
    recovered = np.linalg.inv(data.whitening.T @ data.whitening)
    assert np.allclose(recovered[2:, 2:], covariance, atol=1e-10)
    assert np.allclose(np.diag(recovered)[:2], [25.0, 0.25])
    polarization = read_planck_lite(tmp_path, ("EE",))
    assert set(polarization.spectrum) == {"EE"} and np.array_equal(polarization.value, values[-199:])
    assert len(read_planck_lite(tmp_path, low_multipoles=False)) == n
    with pytest.raises(ValueError, match="chosen from"):
        read_planck_lite(tmp_path, ("BB",))
    (high / "c_matrix_plik_v22.dat").write_bytes(size)
    with pytest.raises(ValueError, match="613 x 613"):
        read_planck_lite(tmp_path)


# log-likelihoods for the spectra in Dl_planck2015fit.dat, quoted in planck_lite_py.py (Prince and Dunkley, commit
# 2c0d0f6); for the two sets without low multipoles the file states the same values for the Planck likelihood in Cobaya
REFERENCE = {
    (("TT", "TE", "EE"), False): -291.33481235418026,
    (("TT", "TE", "EE"), True): -293.95586501795134,
    (("TT",), False): -101.58123068722583,
    (("TT",), True): -104.20228335099686,
}


@pytest.mark.network
@pytest.mark.parametrize(("spectra", "low"), REFERENCE, ids=["all", "all+low", "tt", "tt+low"])
def test_the_reference_values_of_the_planck_likelihood(spectra, low):
    name = "Dl_planck2015fit.dat"
    table = np.loadtxt(download(PLANCK_LITE_URL + name, CACHE / name, attribution="Prince and Dunkley 2019"))
    theory = np.zeros((3, int(table[-1, 0]) + 1))
    theory[:, table[:, 0].astype(int)] = table[:, 1:].T
    residual = bandpower_residuals(load_planck_lite(CACHE, spectra, low), *theory)
    assert -0.5 * residual @ residual == pytest.approx(REFERENCE[spectra, low], abs=1e-8)
