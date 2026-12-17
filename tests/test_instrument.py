"""Photometric artifacts and oriented films through a PEM instrument (pystratify.instrument): every row of
benchmarks/instrument_checks.py (INSTRUMENT_CHECKS.md), the module's contract and the refusals."""

import sys
from pathlib import Path

import numpy as np
import pytest

from pystratify import instrument as inst

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
import instrument_checks as checks  # noqa: E402
from checks import assert_rows  # noqa: E402

LAM = np.array([5.8, 5.9])
EPS = (1.5 + 0.03j) ** 2 * np.eye(2) + (0.02 + 0.01j) * inst.axis_tensor(0.3)


@pytest.mark.parametrize("check", checks.CHECKS, ids=lambda c: c.__name__)
def test_rows(check):
    assert_rows(check())


def test_exports_are_the_module_contract():
    assert all(callable(getattr(inst, name)) for name in inst.__all__)
    assert not any(name.startswith("_") for name in inst.__all__)


def test_no_artifact_is_the_identity():
    A = np.linspace(0.0, 2.0, 9)
    value, slope = inst.photometric_absorbance(A, slope=True)
    np.testing.assert_allclose(value, A, rtol=0, atol=1e-15)
    np.testing.assert_allclose(slope, 1.0, rtol=1e-15)


def test_vcd_is_g_scaled_by_the_log_slope():
    """For small Delta A, the recorded dissymmetry g = Delta A / A is scaled by A f'(A) / f(A)."""
    A, dA = 0.7, 1e-6
    kw = dict(spread=0.2, pinholes=0.02)
    f, slope = inst.photometric_absorbance(A, slope=True, **kw)
    recorded = inst.photometric_absorbance(A + dA / 2, **kw) - inst.photometric_absorbance(A - dA / 2, **kw)
    np.testing.assert_allclose((recorded / f) / (dA / A), A * slope / f, rtol=1e-8)


def test_cone_rays_pass_through_pem_signals():
    J, w = inst.oriented_film_cone(EPS, 1.0, LAM, 0.4, 0.1, 1e-3)
    assert J.shape == (2, w.size, 2, 2)
    np.testing.assert_allclose(w.sum(), 1.0, rtol=1e-14)
    m = inst.pem_apparent(J, LAM, 5.88, weights=w)
    assert m["vcd"].shape == m["absorbance"].shape == (2,)


@pytest.mark.parametrize("kw", [dict(spread=-0.1), dict(spread=1.0), dict(pinholes=1.0), dict(stray=np.inf),
                                dict(compression=1.0), dict(compression=True), dict(spread=0.1, distribution="flat")])
def test_photometric_refusals(kw):
    with pytest.raises(ValueError):
        inst.photometric_absorbance(0.5, **kw)


def test_other_refusals():
    B = np.linspace(0.0, 1.0, 9)
    with pytest.raises(ValueError):
        inst.interferogram_absorbance(B, np.zeros(8), 0.1)
    with pytest.raises(ValueError):
        inst.interferogram_absorbance(B, np.zeros(9), 1.0)
    with pytest.raises(ValueError):
        inst.interferogram_absorbance(-B, np.zeros(9), 0.1)
    with pytest.raises(ValueError):
        inst.tilt_factor(1.2, 1.0, n_ambient=1.5)
    R = np.linspace(0.5, 3.0, 11)
    for bad in (dict(radii=R[::-1]), dict(sigma=0.0), dict(median=-1.0), dict(values=np.ones(10))):
        args = dict(radii=R, values=np.ones(11), median=1.5, sigma=0.3) | bad
        with pytest.raises(ValueError):
            inst.lognormal_average(**args)
    for bad in (dict(thickness=-1.0), dict(wavelength=0.0), dict(eps=np.eye(3))):
        args = dict(eps=EPS, thickness=1.0, wavelength=LAM) | bad
        with pytest.raises(ValueError):
            inst.oriented_film_jones(**args)
    with pytest.raises(ValueError):
        inst.oriented_film_cone(EPS, 1.0, LAM, 0.2, 0.3)
    with pytest.raises(ValueError):
        inst.oriented_film_cone(EPS, 1.0, LAM, 1.6)
    J = inst.oriented_film_jones(EPS, 1.0, LAM)
    for kw in (dict(steps=4), dict(detector=(1.0, 0.0)), dict(weights=np.ones(3))):
        with pytest.raises(ValueError):
            inst.pem_signals(J, LAM, 5.88, **kw)
