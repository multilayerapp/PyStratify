"""Focused illumination of chiral samples, circular pupils and the Gaussian fill: every row of
benchmarks/focused_chiral_checks.py (FOCUSED_CHIRAL_CHECKS.md), and the refusals."""

import sys
from pathlib import Path

import numpy as np
import pytest

import pystratify as ps
from pystratify import focused as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
import focused_chiral_checks as checks  # noqa: E402
from checks import assert_rows  # noqa: E402

inf = np.inf


@pytest.mark.parametrize("check", checks.FILM_CHECKS, ids=lambda c: c.__name__)
def test_films(check):
    assert_rows(check())


def test_beam_refusals():
    with pytest.raises(ValueError, match="scalar"):
        ps.FocusedBeam(0.5, model="scalar", polarization="left")
    with pytest.raises(ValueError, match="coherent"):
        ps.FocusedBeam(0.5, illumination="kohler", field_stop=20.0, fill=1.0)
    for fill in (0.0, -1.0, inf, np.nan):
        with pytest.raises(ValueError, match="filling"):
            ps.FocusedBeam(0.5, fill=fill)
    assert ps.FocusedBeam(0.5, fill=2).fill == 2.0


def test_film_refusals():
    n, d = np.array([1.0, 1.5, 1.45, 1.0]), np.array([inf, 1.0, 300.0, inf])
    beam = ps.FocusedBeam(0.5)
    with pytest.raises(ValueError, match="incoherent"):
        F.focused_films(n, d, 0.6, beam, ["i", "i", "c", "i"], kappa=[0, 0.01, 0, 0])
    with pytest.raises(ValueError, match="achiral"):
        F.focused_films(n, d, 0.6, beam, ["i", "c", "i", "i"], kappa=[0, 0, 0.01, 0])
    with pytest.raises(ValueError, match="half-spaces"):
        F.focused_films(n, d, 0.6, beam, kappa=[0.01, 0, 0, 0])
    r = F.focused_films(n, d, 0.6, beam, kappa=[0, 0.01, 0, 0])
    assert np.all(np.isnan(r["layer_absorptance"])) and np.isfinite(r["absorptance"])


@pytest.mark.parametrize("check", checks.SPHERE_CHECKS, ids=lambda c: c.__name__)
def test_spheres(check):
    assert_rows(check())


@pytest.mark.parametrize("check", checks.FILL_CHECKS, ids=lambda c: c.__name__)
def test_gaussian_fill(check):
    assert_rows(check())


def test_sphere_refusals_and_shapes():
    radii, n = checks.SPHERE
    with pytest.raises(ValueError, match="scalar"):
        F.focused_spheres(radii, n, 3.0, ps.FocusedBeam(0.5, model="scalar"), kappa=checks.SPHERE_KAPPA)
    beams = [ps.FocusedBeam(0.5, 0.2, polarization=p) for p in ("left", "right")] + [ps.FocusedBeam(0.5, 0.2, offset=(0.3, 0, 0))]
    r = F.focused_spheres(radii, n, [3.0, 4.0], beams, kappa=checks.SPHERE_KAPPA)
    assert r.detected.shape == (3, 2) and r.multipoles["extinction"].shape[:3] == (3, 2, 2)
    assert np.allclose(r.multipoles["extinction"].sum(axis=(-2, -1)), r["extinction"], rtol=1e-12)


@pytest.mark.parametrize("check", checks.CYLINDER_CHECKS, ids=lambda c: c.__name__)
def test_cylinders(check):
    assert_rows(check())


def test_sphere_against_treams():
    pytest.importorskip("treams")
    assert_rows(checks.sphere_against_treams())


def test_cylinder_refusals_and_polarizations():
    radii, n = checks.CYLINDER
    with pytest.raises(ValueError, match="scalar"):
        F.focused_cylinders(radii, n, 3.0, ps.FocusedBeam(0.5, model="scalar"), kappa=checks.CYLINDER_KAPPA)
    plain = F.focused_cylinders(radii, n, 3.0, ps.FocusedBeam(0.5, 0.2))
    assert set(plain.by_polarization) == {"x", "y"}
    r = F.focused_cylinders(radii, n, 3.0, [ps.FocusedBeam(0.5, 0.2, polarization=p) for p in ("left", "x")], kappa=checks.CYLINDER_KAPPA)
    assert set(r.by_polarization) == {"x", "y", "left", "right"}
    assert np.isclose(r["extinction"][0], r.by_polarization["left"]["extinction"][0], rtol=1e-14)
    assert np.isclose(r["extinction"][1], r.by_polarization["x"]["extinction"][1], rtol=1e-14)


def test_near_fields_refuse_circular_and_filled_pupils():
    radii, n = checks.SPHERE
    for beam in (ps.FocusedBeam(0.5, polarization="left"), ps.FocusedBeam(0.5, fill=1.0)):
        with pytest.raises(NotImplementedError):
            F.focused_field_spheres(radii, n, 3.0, beam, np.zeros((1, 3)))
