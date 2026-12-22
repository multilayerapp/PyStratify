"""Chirality on the unified problem: ``Problem.kappa`` and circular plane waves through ``solve_problem``.

Every route is checked against a direct call of the solver it dispatches to, so that the problem layer adds
no physics of its own; the closed forms and symmetries are the dispatch's, the solvers' own accuracy is theirs
(tests/test_chiral_planar.py, test_chiral.py, test_chiral_cylinder.py, test_focused_chiral.py).
"""

import numpy as np
import pytest

import pystratify as ps
from pystratify.chiral_cylinder import helicity_cross_widths, solve_chiral_cylinder
from pystratify.chiral_planar import solve_chiral_films
from pystratify.cylindrical import cross_widths, cylinder_pattern

LAM = 1e4 / 1700.0
KAPPA = 2e-4 + 5e-5j
FILM_N = np.array([1.0, 1.5 + 0.05j, 1.4])
FILM_K = np.array([0, KAPPA, 0])
FILM_D = np.array([np.inf, 1.0, np.inf])


def film(polarization="unpolarized", angle=0.3, kappa=FILM_K, **kw):
    return ps.Problem("films", FILM_D, FILM_N, LAM, ps.PlaneWave(angle, polarization), kappa=kappa, **kw)


def test_problem_validates_and_normalizes_kappa():
    assert film(kappa=np.zeros(3)).kappa is None
    assert film(kappa=None).kappa is None
    np.testing.assert_array_equal(film().kappa, FILM_K)
    # the API builds problems positionally: kappa is the last field
    p = ps.Problem("films", FILM_D, FILM_N, LAM, ps.PlaneWave(), 1e-6, None, 20000, None)
    assert p.kappa is None and p.coherence is None
    bad = [
        (dict(kappa=[0, KAPPA]), "shape of n"),
        (dict(kappa=[KAPPA, 0, 0]), "achiral"),
        (dict(kappa=[0, 0, KAPPA]), "achiral"),
        (dict(kappa=[0, 0.1j, 0]), "passive"),            # Im(n - kappa) = 0.05 - 0.1 < 0
        (dict(kappa=[0, np.nan, 0]), "finite"),
    ]
    for kw, words in bad:
        with pytest.raises(ValueError, match=words):
            film(**kw)
    with pytest.raises(ValueError, match="achiral"):
        ps.Problem("spheres", [1.0], [1.5, 1.0], LAM, kappa=[0, KAPPA])
    with pytest.raises(ValueError, match="point sources"):
        ps.Problem("films", FILM_D, FILM_N, LAM, ps.PointDipole(0.5, layer=1), kappa=FILM_K)
    # an all-zero kappa is accepted with a point source: it is the achiral problem
    assert ps.Problem("films", FILM_D, FILM_N, LAM, ps.PointDipole(0.5, layer=1), kappa=np.zeros(3)).kappa is None


@pytest.mark.parametrize("geometry", ["films", "cylinders", "spheres"])
def test_zero_kappa_is_the_achiral_problem_bit_for_bit(geometry):
    if geometry == "films":
        args = (FILM_D, FILM_N)
        source = ps.PlaneWave(0.3, "p")
    elif geometry == "cylinders":
        args = ([0.6, 1.0], [1.5 + 0.05j, 2.0, 1.0])
        source = ps.PlaneWave(1.2, "axial-electric")
    else:
        args = ([0.6, 1.0], [1.5 + 0.05j, 2.0, 1.0])
        source = ps.PlaneWave()
    plain = ps.solve_problem(ps.Problem(geometry, *args, LAM, source))
    zero = ps.solve_problem(ps.Problem(geometry, *args, LAM, source, kappa=np.zeros(len(args[1]))))
    assert plain.keys() == zero.keys()
    for key in plain:
        if key in ("solution", "cross_sections"):
            continue
        assert np.array_equal(plain[key], zero[key]), key
    if geometry == "spheres":
        assert np.array_equal(plain["cross_sections"].ext, zero["cross_sections"].ext)


def test_chiral_film_equals_the_direct_solver_and_the_closed_form():
    sol = solve_chiral_films(FILM_N, FILM_K, FILM_D, LAM, 0.3)
    for pol, (R, T) in dict(left=(sol.R[0], sol.T[0]), right=(sol.R[1], sol.T[1]), p=(sol.R_ps[0], sol.T_ps[0]),
                            s=(sol.R_ps[1], sol.T_ps[1])).items():
        r = ps.solve_problem(film(pol))
        assert r["reflectance"] == R and r["transmittance"] == T and r["absorptance"] == 1 - R - T
    r = ps.solve_problem(film("unpolarized"))
    # unpolarized: the mean of the helicities, equal to the mean of p and s (the trace of the kernel)
    np.testing.assert_allclose(r["reflectance"], 0.5 * (sol.R_ps[0] + sol.R_ps[1]), rtol=1e-14)
    np.testing.assert_allclose(r["transmittance"], 0.5 * (sol.T_ps[0] + sol.T_ps[1]), rtol=1e-14)
    assert r["helicity"]["left"]["transmittance"] == sol.T[0]
    assert r["circular_dichroism"]["transmission"] == sol.cd_transmission
    assert r["circular_dichroism"]["absorptance"] == sol.delta_A
    # normal incidence on a transparent substrate: -log10(T+/T-) = 8 pi d Im kappa / (lambda ln 10), exactly
    exact = 8 * np.pi * 1.0 * KAPPA.imag / (LAM * np.log(10))
    for pol in ("left", "unpolarized"):
        cd = ps.solve_problem(film(pol, angle=None))["circular_dichroism"]["transmission"]
        # the log of a ratio within 2e-4 of 1: double precision leaves ~1e-16 absolute, 4e-12 of this CD
        np.testing.assert_allclose(cd, exact, rtol=0, atol=1e-15)


def test_chiral_film_on_an_incoherent_window():
    n = np.array([1.0, 1.5 + 0.05j, 1.43 + 1e-5j, 1.0])
    k = np.array([0, KAPPA, 0, 0])
    d = np.array([np.inf, 1.0, 400.0, np.inf])
    sol = solve_chiral_films(n[:3], k[:3], np.array([np.inf, 1.0, np.inf]), LAM, 0.2, window=(400.0, 1.0))
    r = ps.solve_problem(ps.Problem("films", d, n, LAM, ps.PlaneWave(0.2, "left"), coherence=("i", "c", "i", "i"),
                                    kappa=k))
    assert r["transmittance"] == sol.T[0] and r["reflectance"] == sol.R[0]
    with pytest.raises(ValueError, match="incoherent"):
        ps.solve_problem(ps.Problem("films", d, n, LAM, ps.PlaneWave(0.2), coherence=("i", "i", "c", "i"), kappa=k))


def test_achiral_problems_under_circular_waves_see_equal_helicities():
    # films: either helicity is the mean of p and s, here through an incoherent window as well
    n = np.array([1.0, 1.5 + 0.05j, 1.43 + 1e-5j, 1.0])
    d = np.array([np.inf, 1.0, 400.0, np.inf])
    coherence = ("i", "c", "i", "i")
    unpol = ps.solve_problem(ps.Problem("films", d, n, LAM, ps.PlaneWave(0.4), coherence=coherence))
    for pol in ("left", "right"):
        r = ps.solve_problem(ps.Problem("films", d, n, LAM, ps.PlaneWave(0.4, pol), coherence=coherence))
        assert r["reflectance"] == unpol["reflectance"] and r["transmittance"] == unpol["transmittance"]
        assert r["circular_dichroism"]["transmission"] == 0.0
    # spheres: circular = unpolarized
    args = ([0.6, 1.0], [1.5 + 0.05j, 2.0, 1.0])
    plain = ps.solve_problem(ps.Problem("spheres", *args, LAM, ps.PlaneWave()))["cross_sections"]
    left = ps.solve_problem(ps.Problem("spheres", *args, LAM, ps.PlaneWave(None, "left")))
    np.testing.assert_allclose(left["extinction"], plain.ext[0], rtol=1e-13)
    np.testing.assert_allclose(left["absorption"], plain.abs[0], rtol=1e-12)
    assert abs(left["circular_dichroism"]["extinction"]) <= 1e-15 * plain.ext[0]
    # cylinders at normal incidence: circular = the mean of TE and TM, widths and pattern
    phi = np.linspace(0, 2 * np.pi, 13)
    unpol = ps.solve_problem(ps.Problem("cylinders", *args, LAM, ps.PlaneWave()), theta=phi)
    left = ps.solve_problem(ps.Problem("cylinders", *args, LAM, ps.PlaneWave(None, "left")), theta=phi)
    for key in ("extinction", "scattering", "absorption"):
        np.testing.assert_allclose(left[key], unpol[key], rtol=1e-12)
    np.testing.assert_allclose(left["pattern"], unpol["pattern"], rtol=1e-11)


def test_chiral_sphere_equals_the_direct_solver():
    radii, n, k = [0.6, 1.0], [1.5 + 0.05j, 2.0, 1.0], [KAPPA, 0.01, 0]
    h = ps.helicity_cross_sections(ps.solve_chiral(radii, n, k, LAM))
    for pol, c in (("left", 0), ("right", 1)):
        r = ps.solve_problem(ps.Problem("spheres", radii, n, LAM, ps.PlaneWave(None, pol), kappa=k))
        assert r["extinction"] == h.ext[0, c] and r["scattering"] == h.sca[0, c] and r["absorption"] == h.abs[0, c]
    r = ps.solve_problem(ps.Problem("spheres", radii, n, LAM, ps.PlaneWave(), kappa=k))
    np.testing.assert_allclose(r["extinction"], h.ext[0].mean(), rtol=1e-15)
    assert r["circular_dichroism"]["absorption"] == h.cd_abs[0]
    # kappa -> -kappa exchanges the helicities
    m = ps.solve_problem(ps.Problem("spheres", radii, n, LAM, ps.PlaneWave(), kappa=-np.asarray(k)))
    np.testing.assert_allclose(m["helicity"]["left"]["extinction"], r["helicity"]["right"]["extinction"], rtol=1e-12)


def test_chiral_cylinder_equals_the_direct_solver_and_its_pattern_integrates():
    radii, n, k = [0.6, 1.0], [1.5 + 0.05j, 2.0, 1.0], [KAPPA, 0.01, 0]
    angle = 1.1
    beta = 2 * np.pi / LAM * np.cos(angle)
    sol = solve_chiral_cylinder(radii, n, k, LAM, beta=beta)
    h = helicity_cross_widths(sol)
    phi = np.linspace(0, 2 * np.pi, 257)[:-1]
    for pol, name in (("left", "+"), ("right", "-")):
        r = ps.solve_problem(ps.Problem("cylinders", radii, n, LAM, ps.PlaneWave(angle, pol), kappa=k), theta=phi)
        for key, value in h[name].items():
            assert r[key] == value, key
        # the pattern integrates over the azimuth to the scattering width (periodic: the rectangle rule is spectral)
        np.testing.assert_allclose(np.sum(r["pattern"]) * 2 * np.pi / phi.size, h[name]["scattering"], rtol=1e-12)
    for pol in ("axial-electric", "axial-magnetic", "unpolarized"):
        r = ps.solve_problem(ps.Problem("cylinders", radii, n, LAM, ps.PlaneWave(angle, pol), kappa=k), theta=phi)
        for key, value in cross_widths(sol, pol).items():
            assert r[key] == value, key
        np.testing.assert_allclose(r["pattern"], cylinder_pattern(sol, phi, pol), rtol=1e-14)
    # unpolarized is the mean of the two helicities: the mean over any orthonormal pair of polarizations
    r = ps.solve_problem(ps.Problem("cylinders", radii, n, LAM, ps.PlaneWave(angle), kappa=k))
    for key in ("extinction", "scattering", "absorption"):
        np.testing.assert_allclose(r[key], 0.5 * (h["+"][key] + h["-"][key]), rtol=1e-12)
    assert r["circular_dichroism"] == h["circular_dichroism"]


def test_focused_problems_pass_kappa_through():
    beam = ps.FocusedBeam(0.5, 0.23, polarization="left")
    n, d = FILM_N, FILM_D
    ref = ps.Problem("films", [np.inf, np.inf], [1.0, 1.4], LAM, ps.FocusedBeam(0.5, 0.23))
    r = ps.solve_problem(ps.Problem("films", d, n, LAM, beam, kappa=FILM_K), reference=ref)
    direct = ps.focused_films(n, d, LAM, beam, reference=([1.0, 1.4], [np.inf, np.inf]), kappa=FILM_K)
    assert r["detected"] == direct.detected[0] and r["reference"] == direct.reference[0]
    radii, nr, kr = [1.0], [1.5 + 0.05j, 1.0], [KAPPA, 0]
    for geometry, function in (("spheres", ps.focused_spheres), ("cylinders", ps.focused_cylinders)):
        b = ps.FocusedBeam(0.4, polarization="right")
        r = ps.solve_problem(ps.Problem(geometry, radii, nr, LAM, b, kappa=kr))
        assert r["detected"] == function(radii, nr, LAM, b, kappa=kr).detected[0]
        with pytest.raises(ValueError, match="near fields of chiral"):
            ps.solve_problem(ps.Problem(geometry, radii, nr, LAM, ps.FocusedBeam(0.4), kappa=kr), outputs=("field",),
                             points=np.zeros((1, 3)))


def test_sources_and_layouts_are_checked_when_the_problem_is_built():
    with pytest.raises(ValueError, match="polarization"):
        ps.PlaneWave(0.2, "lft")          # misspelt: never silently the unpolarized mean
    with pytest.raises(ValueError, match="incoherent"):
        ps.Problem("films", [np.inf, 1.0, 400.0, np.inf], [1.0, 1.5 + 0.05j, 1.43, 1.0], LAM, ps.PlaneWave(0.2),
                   coherence=("i", "i", "c", "i"), kappa=[0, KAPPA, 0, 0])


def test_a_circular_wave_keeps_every_key_of_the_achiral_result():
    n, d = np.array([1.0, 1.5 + 0.05j, 1.43]), np.array([np.inf, 1.0, np.inf])
    plain = ps.solve_problem(ps.Problem("films", d, n, LAM, ps.PlaneWave(0.4)))
    left = ps.solve_problem(ps.Problem("films", d, n, LAM, ps.PlaneWave(0.4, "left")))
    assert set(plain) <= set(left) and set(left["solution"]) == {"s", "p"}
    args = ([0.6, 1.0], [1.5 + 0.05j, 2.0, 1.0])
    plain = ps.solve_problem(ps.Problem("spheres", *args, LAM, ps.PlaneWave()))
    left = ps.solve_problem(ps.Problem("spheres", *args, LAM, ps.PlaneWave(None, "left")))
    assert set(plain) <= set(left)
    np.testing.assert_array_equal(left["cross_sections"].ext, plain["cross_sections"].ext)


def test_a_chiral_near_field_is_refused_before_the_powers_are_computed(monkeypatch):
    def never(*args, **kwargs):
        raise AssertionError("computed before refusing")

    monkeypatch.setattr(ps.focused, "focused_spheres", never)
    with pytest.raises(ValueError, match="near fields of chiral"):
        ps.solve_problem(ps.Problem("spheres", [0.6], [1.5, 1.0], LAM, ps.FocusedBeam(0.4), kappa=[1e-3, 0]),
                         outputs=("field",), points=np.zeros((1, 3)))
