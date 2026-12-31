"""Likelihood of binned CMB spectra: bins, covariance, file layout, and the reference values of the Planck likelihood."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from scipy.stats import chi2

from kozmos.archives.cache import download
from kozmos.archives.ground_cmb import (
    ACT_DR6_URL,
    SPT3G_D1_URL,
    load_act_dr6,
    load_act_dr6_lensing,
    load_spt3g_d1,
)
from kozmos.archives.planck_lite import PLANCK_LITE_URL, load_planck_lite, read_planck_lite
from kozmos.cmb import Universe, lensing_potential, primordial_power, transfer_functions
from kozmos.cosmology.cmb_likelihood import (
    bandpower_residuals,
    bandpowers,
    bin_spectrum,
    lensing_bandpowers,
    lensing_residuals,
    windowed_bandpowers,
    windowed_residuals,
)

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
        assert value == pytest.approx(np.average(c_l, weights=ell * (ell + 1.0)), rel=1e-12, abs=0.0)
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


# ---- bandpowers with window functions ---------------------------------------------------------------------------------------


def _windowed(rng, aberration=0.0):
    names = ("TT",) * 5 + ("TE",) * 4 + ("EE",) * 4
    centre = np.concatenate([60.0 + 30.0 * np.arange(n) for n in (5, 4, 4)])
    ell = np.arange(301.0)
    window = np.exp(-0.5 * ((ell - centre[:, None]) / 9.0) ** 2)
    window[:, :2] = 0.0
    window /= window.sum(axis=1)[:, None]
    spectra = tuple(_spectrum(300, k) for k in range(3))
    theory = np.concatenate([window[a:b] @ x for x, (a, b) in zip(spectra, ((0, 5), (5, 9), (9, 13)), strict=True)])
    root = rng.normal(size=(13, 13)) * 0.02 * np.abs(theory)[:, None]
    covariance = root @ root.T + np.diag((0.03 * theory) ** 2)
    return names, window, theory, covariance, spectra, centre


def test_windowed_residuals_and_their_two_calibrations():
    rng = np.random.default_rng(5)
    names, window, theory, covariance, spectra, centre = _windowed(rng)
    noise = rng.multivariate_normal(np.zeros(13), covariance)
    data = windowed_bandpowers(names, window, theory + noise, covariance, calibration_error=0.003)
    residual = windowed_residuals(data, *spectra)
    assert residual @ residual == pytest.approx(noise @ np.linalg.solve(covariance, noise), rel=1e-9)
    assert data.multipole == pytest.approx(centre, abs=1e-3)
    assert data.calibration_error == 0.003
    scale = np.repeat([1.01**-2, 1.01**-2 / 0.95, 1.01**-2 / 0.95**2], [5, 4, 4])
    shifted = windowed_bandpowers(names, window, theory * scale, covariance)
    assert np.allclose(windowed_residuals(shifted, *spectra, calibration=1.01, polarization=0.95), 0.0, atol=1e-9)


def test_aberration_shifts_the_multipoles():
    rng = np.random.default_rng(6)
    names, window, _, covariance, spectra, _ = _windowed(rng)
    beta = 1e-3
    ell = np.arange(2.0, 301.0)
    moved = []
    for d_l in spectra:  # C_l at l (1 - beta) to first order
        c_l = d_l[2:] / (ell * (ell + 1.0))
        moved.append(np.concatenate([[0.0, 0.0], np.interp(ell * (1.0 - beta), ell, c_l) * ell * (ell + 1.0)]))
    theory = np.concatenate([window[a:b] @ x for x, (a, b) in zip(moved, ((0, 5), (5, 9), (9, 13)), strict=True)])
    still = windowed_bandpowers(names, window, theory, covariance)
    corrected = windowed_bandpowers(names, window, theory, covariance, aberration=beta)
    before, after = (np.linalg.norm(windowed_residuals(d, *spectra)) for d in (still, corrected))
    assert after < 0.02 * before


def test_selected_bandpowers_and_refused_input():
    rng = np.random.default_rng(7)
    names, window, theory, covariance, spectra, _ = _windowed(rng)
    data = windowed_bandpowers(names, window, theory, covariance, 1e-4, 0.01)
    part = data.select(TT=(80.0, 160.0), EE=(0.0, 100.0))
    assert part.spectrum == ("TT", "TT", "TT", "EE", "EE")
    keep = [1, 2, 3, 9, 10]
    assert part.covariance == pytest.approx(covariance[np.ix_(keep, keep)])
    assert (part.aberration, part.calibration_error) == (1e-4, 0.01)
    assert windowed_residuals(part, spectra[0], ee=spectra[2]).size == 5
    with pytest.raises(ValueError, match="no TE spectrum"):
        windowed_residuals(data, spectra[0], ee=spectra[2])
    with pytest.raises(ValueError, match="inside a window"):
        windowed_residuals(data, *(x[:180] for x in spectra))
    with pytest.raises(ValueError, match="positive"):
        windowed_residuals(data, *spectra, calibration=0.0)
    with pytest.raises(ValueError, match="no bandpower"):
        data.select(TT=(1000.0, 2000.0))
    with pytest.raises(ValueError, match="name limits"):
        data.select(BB=(0.0, 100.0))
    with pytest.raises(ValueError, match="matching lengths"):
        windowed_bandpowers(names[:-1], window, theory, covariance)
    with pytest.raises(ValueError, match="name one of"):
        windowed_bandpowers(("BB",) * 13, window, theory, covariance)
    with pytest.raises(ValueError, match="positive sum"):
        windowed_bandpowers(names, 0.0 * window, theory, covariance)
    crooked = covariance.copy()
    crooked[0, 1] *= 1.5
    with pytest.raises(ValueError, match="not symmetric"):
        windowed_bandpowers(names, window, theory, crooked)


@pytest.mark.network
def test_reference_values_of_act_and_spt():
    # the chi-square that the authors of the likelihood code quote for the spectra in their folders of tests
    folder = Path(__file__).resolve().parents[2] / "data" / "raw"
    act, spt = load_act_dr6(folder / "act_dr6"), load_spt3g_d1(folder / "spt3g_d1")
    assert (len(act), len(spt)) == (135, 196)
    tests = {
        "ACT_DR6_TTTEEE_test_spec.txt": (act, ACT_DR6_URL, "act_dr6", (1.01, 0.95)),
        "SPT3G_D1_TnE_test_spec.txt": (spt, SPT3G_D1_URL, "spt3g_d1", (1.001, 0.999)),
    }
    found = []
    for file, (data, url, name, calibrations) in tests.items():
        address = url.split("/ACT_DR6_CMB_only_v0")[0].split("/SPT3G_D1_TnE_v0")[0] + "/tests/" + file
        table = np.loadtxt(download(address, folder / name / file, attribution="candl [Balkenhol2024]"))
        spectra = np.concatenate([np.zeros((2, 3)), table[:, 1:4]]).T  # the tables begin at multipole 2
        residual = windowed_residuals(data, *spectra, *calibrations)
        found.append(float(residual @ residual))
    assert found[0] == pytest.approx(695.5870410399649, rel=1e-10)
    # the second number is the logarithm of the likelihood with the priors on the calibration and the optical depth
    priors = (0.001 / 0.0036) ** 2 + (0.003 / 0.006) ** 2
    assert -0.5 * (found[1] + priors) == pytest.approx(-83.20924274, abs=1e-7)


# ---- bandpowers of the lenses -------------------------------------------------------------------------------------------------


def _lenses():
    ell = np.arange(400.0)
    potential = 1e-7 / (1.0 + (ell / 60.0) ** 2) / np.maximum(ell * (ell + 1.0), 1.0) ** 1.5
    window = np.stack([(ell >= low) & (ell < low + 50) for low in (20, 70, 120)]) / 50.0
    value = window @ (0.25 * (ell * (ell + 1.0)) ** 2 * potential)
    return window, value, np.diag((0.03 * value) ** 2), potential


def test_lensing_residuals():
    window, value, covariance, potential = _lenses()
    data = lensing_bandpowers(window, value, covariance)
    assert data.multipole == pytest.approx([44.5, 94.5, 144.5]) and len(data) == 3
    assert lensing_residuals(data, potential) == pytest.approx(0.0, abs=1e-10)
    assert lensing_residuals(data, 1.03 * potential) == pytest.approx(-1.0, rel=1e-10)
    # the multipoles beyond the last window do not matter, and a finite number of simulations widens the errors
    assert lensing_residuals(data, potential[:170]) == pytest.approx(0.0, abs=1e-10)
    few = lensing_bandpowers(window, value, covariance, simulations=23)
    assert lensing_residuals(few, 1.03 * potential) == pytest.approx(-np.sqrt(18.0 / 22.0), rel=1e-10)


def test_wrong_lensing_input():
    window, value, covariance, potential = _lenses()
    data = lensing_bandpowers(window, value, covariance)
    with pytest.raises(ValueError, match="multipole 169"):
        lensing_residuals(data, potential[:100])
    with pytest.raises(ValueError, match="simulations"):
        lensing_bandpowers(window, value, covariance, simulations=4)
    with pytest.raises(ValueError, match="lengths"):
        lensing_bandpowers(window, value[:2], covariance)
    with pytest.raises(ValueError, match="window"):
        lensing_bandpowers(0.0 * window, value, covariance)
    crooked = covariance.copy()
    crooked[0, 1] = covariance[0, 0]
    with pytest.raises(ValueError, match="symmetric"):
        lensing_bandpowers(window, value, crooked)


@pytest.mark.network
def test_the_lensing_amplitude_of_act():
    # [Qu2024] table 4, Eq. (46) and the text after it: 1.013 +- 0.023 times the Planck cosmology, probabilities 0.13 and 0.17
    data = load_act_dr6_lensing(Path(__file__).resolve().parents[2] / "data" / "raw" / "act_dr6_lensing")
    table = [2.354, 1.822, 1.368, 1.000, 0.758, 0.617, 0.439, 0.409, 0.249, 0.156]
    assert 1e7 * data.value == pytest.approx(table, abs=6e-4)
    planck = Universe(h=0.6732, omega_b=0.022383, omega_c=0.12011, optical_depth=0.0543)
    potential = lensing_potential(
        transfer_functions(planck, 2510), lambda k: primordial_power(k, 3.0448, 0.96605), nonlinear=True
    )
    nothing, one = lensing_residuals(data, 0.0 * potential), lensing_residuals(data, potential)
    slope = nothing - one
    amplitude = float(slope @ nothing / (slope @ slope))
    assert amplitude == pytest.approx(1.013, abs=0.005)
    assert float((slope @ slope) ** -0.5) == pytest.approx(0.0257, abs=3e-4)  # wider: it includes the calibration
    assert chi2.sf(np.sum((nothing - amplitude * slope) ** 2), 9) == pytest.approx(0.13, abs=0.01)
    assert chi2.sf(one @ one, 10) == pytest.approx(0.17, abs=0.01)
