"""Point sources in films of general media through benchmarks/anisotropic_emission_checks.py, and `Problem` with them."""

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from numpy import inf

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
import anisotropic_emission_checks as checks  # noqa: E402
from checks import assert_rows  # noqa: E402

from pystratify import FocusedBeam, Hydrodynamic, Medium, PlaneWave, PointDipole, Problem, solve_problem  # noqa: E402
from pystratify.anisotropic_emission import AnisotropicFilmSource  # noqa: E402

CRYSTAL = Medium.biaxial(1.5, 1.7, 1.9, tilt=0.8, azimuth=0.3)


@pytest.mark.parametrize("check", checks.CHECKS, ids=lambda c: c.__name__)
def test_rows(check):
    assert_rows(check())


def test_isotropic_average_equals_the_mean_over_the_axes():
    rates = AnisotropicFilmSource([1, checks.CHIRAL, 1.5], [inf, 200, inf], 600.0, 0, -60.0).rates(1e-6)
    axes = np.mean([rates.rate(e, 0.3j * e) for e in np.eye(3)])
    # p and m along the same axis: the average over rotations of the pair is the mean over three axes
    assert rates.isotropic([1, 0, 0], [0.3j, 0, 0]) == pytest.approx(axes, abs=1e-12)
    # perpendicular p and m, averaged over the rotation group by quadrature
    x, w = np.polynomial.legendre.leggauss(4)
    from pystratify.anisotropic import _rotation
    total = 0.0
    for c, wc in zip(x, w):
        for a in 2 * np.pi * np.arange(6) / 6:
            for b in 2 * np.pi * np.arange(6) / 6:
                R = _rotation(2, a) @ _rotation(1, np.arccos(c)) @ _rotation(2, b)
                total += wc / 2 / 36 * rates.rate(R @ [1, 0, 0], R @ [0.2, 0.5, 0])
    assert rates.isotropic([1, 0, 0], [0.2, 0.5, 0]) == pytest.approx(total, abs=1e-12)


def test_problem_media_equal_indices_and_kappa():
    d, wave = [inf, 200.0, 5e4, inf], PlaneWave(0.6, "left", azimuth=0.4)
    column = ("i", "c", "i", "i")
    a = solve_problem(Problem("films", d, [1.0, 1.6, 1.5, 1.0], 600.0, wave, coherence=column, kappa=[0, 0.05, 0, 0]))
    b = solve_problem(Problem("films", d, [1.0, Medium.isotropic(1.6, kappa=0.05), 1.5, 1.0], 600.0, wave, coherence=column))
    for key in ("reflectance", "transmittance", "absorptance"):
        assert a[key] == pytest.approx(b[key], abs=1e-13)
    assert a["circular_dichroism"]["reflection"] == pytest.approx(b["circular_dichroism"]["reflection"], abs=1e-12)
    plain = Problem("films", [inf, inf], [Medium.isotropic(1.0), 1.5], 600.0)
    assert plain.media is None and plain.n[0] == 1.0
    # replace() keeps the media
    p = Problem("films", [inf, 100.0, inf], [1.0, CRYSTAL, 1.5], 600.0)
    assert replace(p, wavelength=500.0).media[1] is CRYSTAL and np.isnan(p.n[1])


def test_problem_point_source_and_pattern():
    d, theta = [inf, 200.0, inf], np.array([0.3, 2.0])
    nearly = Medium(np.diag([4.0, 4.0, 4.0 + 1e-13]))
    for kind in ("electric", "magnetic"):
        source = PointDipole(-50.0, kind, layer=0)
        a = solve_problem(Problem("films", d, [1.0, 2.0, 1.45], 600.0, source), ("pattern",), theta=theta, phi=0.0)
        b = solve_problem(Problem("films", d, [1.0, nearly, 1.45], 600.0, source), ("pattern",), theta=theta, phi=0.0)
        for key in ("total", "escape", "guided", "absorbed", "upper", "lower", "extraction_fraction"):
            np.testing.assert_allclose(a[key], b[key], atol=1e-6)
        np.testing.assert_allclose(a["pattern"][:, [0, 2]], b["pattern"][:, [0, 2]], atol=1e-10)
        assert b["diagnostics"]["converged"]


@pytest.mark.parametrize("change", [
    dict(kappa=[0, 0.1, 0]), dict(hydrodynamic={1: Hydrodynamic(1.0, 0.1, 0.01)}), dict(source=FocusedBeam(0.4)),
    dict(geometry="spheres", dimensions=[10.0, 20.0]), dict(coherence=("i", "i", "i")),
    dict(n=[1.0, Medium(np.ones((2, 1, 1)) * np.eye(3)), 1.5]), dict(media={7: CRYSTAL}),
])
def test_problem_refusals(change):
    with pytest.raises((ValueError, TypeError)):
        Problem(**(dict(geometry="films", dimensions=[inf, 100.0, inf], n=[1.0, CRYSTAL, 1.5], wavelength=600.0) | change))


@pytest.mark.parametrize("media, layer, depth", [
    ([1.0, CRYSTAL, 1.5], 1, 50.0), ([1.0, 1.7, CRYSTAL], 0, -50.0), ([1.0, 1.6 - 0.1j, 1.5], 0, -50.0),
    ([1.0, Medium(-4.0), 1.5], 0, -50.0), ([1.0, CRYSTAL, 1.5], 0, 10.0),
    ([1.0, Medium.isotropic(1.6, kappa=0.1 + 0.01j), 1.5], 0, -50.0),
])
def test_source_refusals(media, layer, depth):
    with pytest.raises(ValueError):
        AnisotropicFilmSource(media, [inf, 100.0, inf], 600.0, layer, depth)
