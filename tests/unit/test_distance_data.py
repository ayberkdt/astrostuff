"""Readers for the acoustic-scale and supernova tables: file formats on synthetic files, contents with the network."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from kozmos.archives import distance_data as dd
from kozmos.cosmology.distance_likelihood import supernova_data, supernova_fit
from kozmos.io.fits import write_fits

CACHE = Path(__file__).resolve().parents[2] / "data" / "raw"


def _e(z):
    return np.sqrt(0.3 * (1 + z) ** 3 + 0.7)


def _write_square(path, matrix):
    path.write_text(f"{len(matrix)}\n" + "\n".join(f"{x:.17g}" for x in matrix.ravel()) + "\n", encoding="utf-8")


def test_bao_table(tmp_path):
    (tmp_path / "mean.txt").write_text(
        "# [z] [value at z] [quantity]\n0.295 7.94 DV_over_rs\n0.51 13.59 DM_over_rs\n\n0.51 21.86 DH_over_rs\n",
        encoding="utf-8",
    )
    np.savetxt(tmp_path / "cov.txt", np.diag([0.1, 0.2, 0.3]))
    data = dd.read_bao_table(tmp_path / "mean.txt", tmp_path / "cov.txt")
    assert data.quantity == ("DV", "DM", "DH") and data.z.tolist() == [0.295, 0.51, 0.51]
    assert data.ratio.tolist() == [7.94, 13.59, 21.86] and data.covariance[2, 2] == 0.3


@pytest.fixture
def sample():
    rng = np.random.default_rng(12)
    n = 6
    a = rng.normal(0.0, 0.05, (n, n))
    z = np.sort(rng.uniform(0.05, 1.0, n))
    return z, z + 1e-3, rng.normal(40.0, 1.0, n), rng.uniform(0.1, 0.2, n), a @ a.T


def test_union3(tmp_path, sample):
    z, z_hel, m, _, c = sample
    c = c + 0.01 * np.eye(len(z))
    rows = zip(z.tolist(), z_hel.tolist(), m.tolist(), strict=True)
    lines = ["#name zcmb zhel dz mb dmb", *(f"bin{i} {a!r} {b!r} 0.0 {x!r} 0.0" for i, (a, b, x) in enumerate(rows))]
    (tmp_path / "t.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    _write_square(tmp_path / "c.txt", c)
    read = dd.read_union3(tmp_path / "t.txt", tmp_path / "c.txt")
    expected = supernova_data(z, m, z_heliocentric=z_hel, covariance=c)
    assert np.allclose(read.whitening, expected.whitening) and np.array_equal(read.z_heliocentric, z_hel)


def test_union3_1(tmp_path, sample):
    z, _, m, _, c = sample
    inverse = np.linalg.inv(c + 0.01 * np.eye(len(z)))
    image = np.zeros((len(z) + 1, len(z) + 1))
    image[0, 1:], image[1:, 0], image[1:, 1:] = z, m, inverse
    write_fits(tmp_path / "t.fits", image)
    read = dd.read_union3_1(tmp_path / "t.fits")
    expected = supernova_data(z, m, inverse_covariance=inverse)
    assert np.allclose(read.whitening, expected.whitening) and np.array_equal(read.magnitude, m)
    write_fits(tmp_path / "bad.fits", image[:-1])
    with pytest.raises(ValueError, match="square"):
        dd.read_union3_1(tmp_path / "bad.fits")


def _csv(path, names, columns):
    rows = [",".join(["CID", *names])]
    rows += [",".join([f"sn{i}", *(repr(float(x)) for x in row)]) for i, row in enumerate(zip(*columns, strict=True))]
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")


def test_des_y5_adds_the_statistical_errors(tmp_path, sample):
    z, z_hel, m, sigma, c = sample
    _csv(tmp_path / "t.csv", ("zHD", "zHEL", "MU", "MUERR_FINAL"), (z, z_hel, m, sigma))
    _write_square(tmp_path / "c.txt", c)
    read = dd.read_des_y5(tmp_path / "t.csv", tmp_path / "c.txt")
    expected = supernova_data(z, m, z_heliocentric=z_hel, covariance=c + np.diag(sigma**2))
    assert supernova_fit(read, _e).chi2 == pytest.approx(supernova_fit(expected, _e).chi2, rel=1e-12)


def test_des_dovekie_stores_the_inverse_as_a_triangle(tmp_path, sample):
    z, z_hel, m, sigma, c = sample
    total = c + np.diag(sigma**2)
    inverse = np.linalg.inv(total)
    _csv(tmp_path / "t.csv", ("zHD", "zHEL", "MU"), (z, z_hel, m))
    np.savez(tmp_path / "c.npz", nsn=len(z), cov=inverse[np.triu_indices(len(z))].astype(np.float32))
    read = dd.read_des_dovekie(tmp_path / "t.csv", tmp_path / "c.npz")
    expected = supernova_data(z, m, z_heliocentric=z_hel, covariance=total)
    assert supernova_fit(read, _e).chi2 == pytest.approx(supernova_fit(expected, _e).chi2, rel=1e-4)


def test_damaged_files_are_rejected(tmp_path, sample):
    z, z_hel, m, sigma, c = sample
    _csv(tmp_path / "t.csv", ("zHD", "zHEL", "MU", "MUERR_FINAL"), (z, z_hel, m, sigma))
    (tmp_path / "c.txt").write_text("6\n1.0\n2.0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="expected 37 numbers"):
        dd.read_des_y5(tmp_path / "t.csv", tmp_path / "c.txt")
    np.savez(tmp_path / "c.npz", cov=np.ones(5))
    with pytest.raises(ValueError, match="upper triangle"):
        dd.read_des_dovekie(tmp_path / "t.csv", tmp_path / "c.npz")
    with pytest.raises(ValueError, match="unknown sample"):
        dd.load_supernovae("jla", tmp_path)


@pytest.mark.network
def test_the_real_tables():
    bao = dd.load_desi_bao(CACHE / "distance_data")
    # [DESI2025DR2] Table IV: BGS D_V / r_d = 7.942 +- 0.075; LRG1 D_M / r_d = 13.588 +- 0.167, D_H / r_d = 21.863 +- 0.425
    assert len(bao) == 13 and bao.quantity[:3] == ("DV", "DM", "DH")
    assert np.allclose(bao.ratio[:3], [7.942, 13.588, 21.863], atol=6e-4)
    # the errors of the file are 1 % larger than the ones printed in the table
    assert np.allclose(np.sqrt(np.diag(bao.covariance)[:3]), [0.075, 0.167, 0.425], rtol=0.02)
    sizes = {name: len(dd.load_supernovae(name, CACHE / "distance_data")) for name in dd.SUPERNOVA_FILES}
    assert sizes == {"union3": 22, "union3_1": 22, "des_y5": 1829, "des_dovekie": 1820}
