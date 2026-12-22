"""Cylinders and spheres of general media through benchmarks/anisotropic_radial_checks.py, and `Problem` with them."""

import sys
from pathlib import Path

import numpy as np
import pytest
from numpy import inf

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
import anisotropic_radial_checks as checks  # noqa: E402
from checks import assert_rows  # noqa: E402

from pystratify import (  # noqa: E402
    AnisotropicCylinderSource, AnisotropicSphereSource, FocusedBeam, Medium, PlaneWave, PointDipole, Problem,
    solve_anisotropic_cylinder, solve_anisotropic_sphere, solve_problem)

RADII, INDICES = [60.0, 95.0], [1.8 + 0.3j, 2.4, 1.3]
NEARLY = Medium.uniaxial(1.8 + 0.3j, 1.8 + 0.3j + 1e-13)            # not a plain index: takes the general solvers


@pytest.mark.parametrize("check", checks.CHECKS, ids=lambda c: c.__name__)
def test_rows(check):
    assert_rows(check())


def pair(geometry, source, **options):
    return (solve_problem(Problem(geometry, RADII, media, 500.0, source, tolerance=1e-6), **options)
            for media in ([NEARLY, 2.4, 1.3], INDICES))


@pytest.mark.parametrize("polarization", ("unpolarized", "left", "axial-magnetic"))
def test_problem_plane_wave_on_cylinders(polarization):
    ours, reference = pair("cylinders", PlaneWave(1.1, polarization), theta=np.array([0.3, 1.0]))
    for key in ("extinction", "scattering", "absorption", "pattern"):
        assert ours[key] == pytest.approx(reference[key], rel=1e-10)


def test_problem_plane_wave_on_spheres():
    ours, reference = pair("spheres", PlaneWave(polarization="right"))
    for key in ("extinction", "scattering", "absorption"):
        assert ours[key] == pytest.approx(reference[key], rel=1e-10)


@pytest.mark.parametrize("geometry", ("spheres", "cylinders"))
@pytest.mark.parametrize("kind", ("electric", "magnetic"))
def test_problem_dipoles(geometry, kind):
    ours, reference = pair(geometry, PointDipole(130.0, kind), outputs=("rates", "pattern"),
                           theta=np.array([0.4, 1.3, 2.5]), phi=np.array([0.2, 1.0, 2.0]))
    assert ours["diagnostics"]["converged"] and ours["orientations"] == reference["orientations"]
    for key in ("total", "escape", "guided", "absorbed", "eta_escape", "extraction_fraction"):
        assert ours[key] == pytest.approx(reference[key], abs=3e-6)
    assert ours["pattern"] == pytest.approx(reference["pattern"], rel=1e-9)


@pytest.mark.parametrize("geometry, dimensions, n, kappa, source", [
    ("films", [inf, 60, 95, inf], [1.3, 1.8, 2.4, 1], [0, 0.1, 0, 0], PointDipole(20.0, layer=2)),
    ("spheres", RADII, [1.8, 2.4, 1.3], [0.1, 0, 0], PointDipole(80.0)),
    ("cylinders", RADII, [1.8, 2.4, 1.3], [0.1, 0, 0], PointDipole(80.0))])
def test_problem_dipole_beside_a_chiral_region(geometry, dimensions, n, kappa, source):
    chiral = [Medium.isotropic(a, kappa=k) if k else a for a, k in zip(n, kappa)]
    a = solve_problem(Problem(geometry, dimensions, n, 500.0, source, kappa=kappa, tolerance=1e-4))
    b = solve_problem(Problem(geometry, dimensions, chiral, 500.0, source, tolerance=1e-4))
    assert a["diagnostics"]["converged"] and np.array_equal(a["total"], b["total"])
    # a mirror image, kappa -> -kappa, leaves the rates of a single linear dipole
    c = solve_problem(Problem(geometry, dimensions, n, 500.0, source, kappa=-np.array(kappa), tolerance=1e-4))
    assert a["total"] == pytest.approx(c["total"], abs=1e-4)


def test_centre_and_axis():
    """At the centre of a sphere every orientation is alike; on the axis of a cylinder the two transverse ones."""
    total = AnisotropicSphereSource([70.0, 120.0], [1.4, checks.WIRE, 1.0], 500.0, 0.0).rates().total
    assert np.allclose(np.diag(total)[:3], total[0, 0], rtol=1e-9)
    r = AnisotropicCylinderSource([70.0, 120.0], [1.4, checks.WIRE, 1.0], 500.0, 0.0).rates(1e-4)
    assert r.converged and r.total[0, 0] == pytest.approx(r.total[1, 1], rel=1e-7)


def test_refusals():
    tilted = Medium.uniaxial(1.5, 1.7, tilt=0.4)
    with pytest.raises(ValueError, match="rotations about the radius"):
        solve_anisotropic_sphere([50.0], [tilted, 1.0], 500.0)
    with pytest.raises(ValueError, match="rotations about the radius"):
        Problem("spheres", [50.0], [tilted, 1.0], 500.0)
    solve_anisotropic_cylinder([50.0], [tilted, 1.0], 500.0, m_max=3)
    with pytest.raises(ValueError, match="host must be isotropic and lossless"):
        solve_anisotropic_cylinder([50.0], [1.5, tilted], 500.0)
    with pytest.raises(ValueError, match="no regular field"):
        solve_anisotropic_sphere([50.0], [Medium(np.diag([4, 4, -3 + 1e-6j])), 1.0], 500.0)
    with pytest.raises(ValueError, match="passive media"):
        AnisotropicSphereSource([50.0], [Medium.isotropic(1.5, kappa=0.1 + 0.1j), 1.0], 500.0, 80.0)
    with pytest.raises(ValueError, match="source region must be isotropic"):
        AnisotropicCylinderSource([50.0], [checks.WIRE, 1.0], 500.0, 20.0)
    with pytest.raises(ValueError, match="off the interfaces"):
        AnisotropicSphereSource([50.0], [1.5, 1.0], 500.0, 50.0)
    with pytest.raises(ValueError, match="achiral region of their own"):
        Problem("spheres", [50.0], [1.5, 1.0], 500.0, PointDipole(20.0), kappa=[0.1, 0])
    with pytest.raises(ValueError, match="focused beams"):
        Problem("spheres", [50.0], [checks.WIRE, 1.0], 500.0, FocusedBeam(0.5))
