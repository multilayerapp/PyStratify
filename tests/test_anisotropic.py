"""Films of general media (`pystratify.anisotropic`) through benchmarks/anisotropic_checks.py, with shapes and refusals."""

import sys
from pathlib import Path

import numpy as np
import pytest
from numpy import inf

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
import anisotropic_checks  # noqa: E402
from checks import assert_rows  # noqa: E402

from pystratify.anisotropic import Medium, solve_anisotropic_films  # noqa: E402

FILM = [1.0, Medium.uniaxial(1.5 + 0.01j, 1.7, tilt=0.7, azimuth=0.3), 1.5]
D = [inf, 200.0, inf]


@pytest.mark.parametrize("name", ["limits", "extended_precision", "closed_forms", "conservation", "degenerate"])
def test_rows(name):
    assert_rows(getattr(anisotropic_checks, name)())


def test_against_pyelli():
    pytest.importorskip("elli")
    assert_rows(anisotropic_checks.pyelli())


def test_against_pymoosh():
    pytest.importorskip("PyMoosh")
    assert_rows(anisotropic_checks.pymoosh())


def test_batch_equals_single_points():
    lam, angle = np.array([500.0, 620.0, 700.0]), np.array([0.0, 0.8])
    n = 1.5 + 0.1 * lam / 700
    media = [1.0, Medium.uniaxial(n, n + 0.2, tilt=0.4), 0.3 + 3j, 1.5]
    d = [inf, 150.0, 15.0, inf]
    grid = solve_anisotropic_films(media, d, lam, angle, 0.5)
    assert grid.r_ps.shape == (3, 2, 2, 2) and grid.R.shape == (3, 2, 2) and grid.absorption([1, 0]).shape == (3, 2, 2)
    E, _ = grid.field(60.0, [1, 0])
    for i, w in enumerate(lam):
        single = [1.0, Medium.uniaxial(n[i], n[i] + 0.2, tilt=0.4), 0.3 + 3j, 1.5]
        for j, th in enumerate(angle):
            one = solve_anisotropic_films(single, d, w, th, 0.5)
            assert one.r_ps.shape == (2, 2)
            np.testing.assert_allclose(grid.r_ps[i, j], one.r_ps, atol=1e-13)
            np.testing.assert_allclose(grid.absorption([1, 0])[i, j], one.absorption([1, 0]), atol=1e-13)
            np.testing.assert_allclose(E[i, j], one.field(60.0, [1, 0])[0], atol=1e-13)


def test_fields_are_continuous_across_the_stack():
    s = solve_anisotropic_films(FILM, D, 550.0, 0.6, 0.2)
    for depth in (0.0, 200.0):
        above, below = (np.concatenate(s.field(depth + e, [0.6, 0.8j])) for e in (-1e-9, 1e-9))
        np.testing.assert_allclose(above[[0, 1, 3, 4]], below[[0, 1, 3, 4]], atol=1e-10)


def test_media():
    assert Medium.isotropic(1.5).is_isotropic and Medium.isotropic(1.5).index == 1.5
    assert Medium.uniaxial(1.5, 1.6).is_axial and not Medium.uniaxial(1.5, 1.6, tilt=0.1).is_axial
    assert Medium.gyrotropic(1.5, [0, 0, 0.1]).is_axial and Medium.isotropic(1.5, kappa=0.1).is_axial
    # the optic axis points where tilt and azimuth say
    axis = np.array([np.sin(0.3) * np.cos(1.1), np.sin(0.3) * np.sin(1.1), np.cos(0.3)])
    eps = Medium.uniaxial(1.5, 1.8, tilt=0.3, azimuth=1.1).eps
    np.testing.assert_allclose(eps @ axis, 1.8**2 * axis, atol=1e-14)


@pytest.mark.parametrize("arguments", [
    dict(media=[1.0 + 0.1j, 1.5, 1.5]), dict(media=[Medium.uniaxial(1.0, 1.1), 1.5, 1.5]), dict(media=[1.0, 1.5]),
    dict(thickness=[inf, -1.0, inf]), dict(thickness=[1.0, 1.0, inf]), dict(angle=np.pi / 2), dict(wavelength=0.0),
    dict(media=[1.0, 1.5, Medium.uniaxial(1.5, 1.6)], window=(1e5, 1.0)),
])
def test_refusals(arguments):
    call = dict(media=FILM, thickness=D, wavelength=550.0) | arguments
    with pytest.raises(ValueError):
        solve_anisotropic_films(**call)


def test_medium_refusals():
    for bad in (lambda: Medium([[1, 2], [3, 4]]), lambda: Medium(np.nan), lambda: Medium(2.0).rotated(np.diag([1, 1, -1])),
                lambda: Medium.gyrotropic(1.5, 0.1), lambda: Medium.uniaxial(1.5, 1.6).index):
        with pytest.raises(ValueError):
            bad()
