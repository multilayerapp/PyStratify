"""A film detected through a finite aperture: every row of benchmarks/aperture_checks.py (APERTURE_CHECKS.md),
focused_films with an aperture, and the refusals."""

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

import pystratify as ps

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
import aperture_checks as checks  # noqa: E402
from checks import assert_rows  # noqa: E402

inf = np.inf
LAM = checks.LAM


@pytest.mark.parametrize("check", checks.CHECKS, ids=lambda c: c.__name__)
def test_rows(check):
    assert_rows(check())


def test_focused_films_detects_through_the_aperture():
    beam = ps.FocusedBeam(0.5, 0.23, polarization="left", aperture=3.0, offset=(0, 0, 1.0))
    ref = (np.array([1.0, 1.43]), np.array([inf, inf]))
    r = ps.focused_films(checks.FILM_N, checks.FILM_D, LAM, [beam, replace(beam, aperture=None)], reference=ref,
                         kappa=checks.K3, tolerance=1e-10)
    # the cone averages are those of the beam without the aperture; detected and reference are through it
    for key in ("reflectance", "transmittance", "absorptance"):
        np.testing.assert_array_equal(r.values[key][0], r.values[key][1])
    np.testing.assert_allclose(r.detected[0], checks.engine(checks.FILM_N, checks.K3, checks.FILM_D, LAM, beam, "left"),
                               rtol=1e-9)
    np.testing.assert_allclose(r.reference[0], checks.engine(*ref[:1], None, ref[1], LAM, beam, "left"), rtol=1e-9)
    assert r.detected[0] < r.detected[1] and bool(r.diagnostics["aperture_converged"][0][0])
    # through the unified problem
    p = ps.solve_problem(ps.Problem("films", checks.FILM_D, checks.FILM_N, LAM, beam, kappa=checks.K3),
                         reference=ps.Problem("films", ref[1], ref[0], LAM, beam))
    np.testing.assert_allclose(p["detected"], r.detected[0], rtol=1e-12)


def test_unpolarized_is_the_mean_of_any_orthogonal_pair():
    beam = ps.FocusedBeam(0.85, aperture=2.0, aperture_shape="square", offset=(0, 0, -1.0))
    args = (checks.FILM_N, checks.K3, checks.FILM_D, LAM, beam)
    unpolarized = checks.engine(*args, "unpolarized")
    np.testing.assert_allclose(unpolarized, 0.5 * (checks.engine(*args, "x") + checks.engine(*args, "y")), rtol=1e-12)


def test_best_collection_focus_peaks_the_window():
    beam = ps.FocusedBeam(0.5, aperture=5.0)
    n, d, c = np.array([1.0, 1.43, 1.0]), np.array([inf, 400.0, inf]), "iii"
    focuses = np.linspace(0.0, 250.0, 26)
    best, powers = ps.best_collection_focus(n, d, LAM, beam, focuses, c)
    assert best == focuses[np.argmax(powers)] and 50.0 < best < 200.0 and powers.max() > 2 * powers[0]


@pytest.mark.parametrize("kw", [dict(aperture=0.0), dict(aperture=-1.0), dict(aperture=np.nan), dict(aperture=True),
                                dict(aperture=2.0, aperture_shape="hexagon"),
                                dict(aperture=2.0, illumination="kohler", field_stop=10.0),
                                dict(aperture=2.0, model="scalar"), dict(collection_focus=5.0),
                                dict(aperture=2.0, mode="reflection", collection_focus=5.0),
                                dict(aperture=2.0, collection_focus=np.inf)])
def test_beam_refusals(kw):
    with pytest.raises(ValueError):
        ps.FocusedBeam(0.5, **kw)


def test_geometry_and_layout_refusals():
    beam = ps.FocusedBeam(0.5, aperture=2.0)
    for geometry in ("spheres", "cylinders"):
        with pytest.raises(ValueError, match="applies to films"):
            ps.Problem(geometry, [1.0], [1.5, 1.0], LAM, beam)
    with pytest.raises(ValueError, match="incoherent layer"):
        ps.focused_films([1.0, 1.5, 1.43, 1.0], [inf, 1.0, 400.0, inf], LAM, beam, coherence="iici")


def test_the_helpers_refuse_what_the_model_does_not_cover():
    film_n, film_d = [1.0, 1.5, 1.5], [inf, 0.1, inf]
    with pytest.raises(ValueError, match="NA must be smaller"):
        ps.aperture_flux(film_n, film_d, LAM, ps.FocusedBeam(1.2, collection_na=1.2), [0.1])
    with pytest.raises(ValueError, match="coherent, vector"):
        ps.aperture_flux(film_n, film_d, LAM, ps.FocusedBeam(0.5, illumination="kohler", field_stop=10.0), [0.1])
    with pytest.raises(ValueError, match="coherent, vector"):
        ps.aperture_flux(film_n, film_d, LAM, ps.FocusedBeam(0.5, model="scalar"), [0.1])
    with pytest.raises(ValueError, match="needs an aperture"):
        ps.FocusedBeam(0.5, aperture_shape="square")


def test_a_layout_the_aperture_cannot_take_is_refused_before_any_integration():
    beam = ps.FocusedBeam(0.5, aperture=2.0)
    n, d = [1.0, 1.5, 1.43, 1.0], [inf, 1.0, 400.0, inf]
    with pytest.raises(ValueError, match="incoherent layer"):
        ps.Problem("films", d, n, LAM, beam, coherence=("i", "i", "c", "i"))
    with pytest.raises(ValueError, match="incoherent layer"):
        ps.focused_films(n, d, LAM, [ps.FocusedBeam(0.5), beam], coherence="iici")


def test_flux_takes_a_collection_focus_without_an_aperture():
    film_n, film_d = [1.0, 1.5 + 0.01j, 1.43], [inf, 1.0, inf]
    beam = ps.FocusedBeam(0.5)
    radii = np.linspace(0.05, 3.0, 5)
    moved = ps.aperture_flux(film_n, film_d, LAM, beam, radii, collection_focus=5.0, nodes=64)
    same = ps.aperture_flux(film_n, film_d, LAM, replace(beam, aperture=1.0, collection_focus=5.0), radii, nodes=64)
    for m in moved:
        np.testing.assert_array_equal(moved[m], same[m])
