"""A collimated Gaussian (laser) beam, ``collimated_beam``: the Gaussian-filled pupil of filling factor 1/cut.

    python benchmarks/collimated_checks.py        # prints COLLIMATED_CHECKS.md

What this script checks (lengths and wavelengths in um):

* **the beam**: ``collimated_beam(theta0)`` is the coherent pupil of NA index * cut * theta0 filled by a Gaussian of
  factor 1/cut, whose angular power spectrum in u = sin^2(theta) is exp(-2 u / theta0^2) with unit power;
* **films**: the detected power of ``focused_films`` against an independent adaptive quadrature (scipy's ``quad``)
  of plane-wave powers over that spectrum, for theta0 from a bench QCL's 1.3 mrad to 0.1 rad: an achiral film in
  transmission and off a metal (``planar.coh_tmm``), and a chiral film under left and right beams
  (``solve_chiral_films``);
* **particles at the waist** see a near-plane wave: a sphere's extinguished fraction tends to its plane-wave cross
  section times the peak irradiance 2 / (pi w0^2), w0 = lambda / (pi theta0), departing as theta0^2 (the beam's own
  nonparaxial correction); a cylinder through the centre, to its plane-wave width times the peak line irradiance
  sqrt(2 / pi) / w0.

``tests/test_collimated_beam.py`` asserts every row.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy.integrate import quad

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pystratify as ps  # noqa: E402
from checks import close, flag, report, row  # noqa: E402
from pystratify.chiral_planar import helicity_jones, solve_chiral_films  # noqa: E402
from pystratify.focused import _sine_weight  # noqa: E402
from pystratify.planar import coh_tmm  # noqa: E402

inf = np.inf
LAM = 1e4 / 1700.0
FILM = (np.array([1.0, 1.5 + 0.05j, 1.43]), np.array([inf, 1.0, inf]))
METAL = (np.array([1.0, 1.5 + 0.05j, 12.0 + 60.0j]), np.array([inf, 1.0, inf]))
KAPPA = np.array([0, 2e-4 + 5e-5j, 0])
THETAS = (1.3e-3, 3e-2, 0.1)


def spectrum_average(power, theta0, u2):
    """Int exp(-2u/theta0^2) power(u) du / Int exp(-2u/theta0^2) du over [0, u2], u = sin^2 theta (ambient n = 1)."""
    w = lambda u: np.exp(-2 * u / theta0**2)  # noqa: E731
    top = quad(lambda u: w(u) * power(u), 0, u2, epsabs=0, epsrel=1e-12, limit=400)[0]
    return top / quad(w, 0, u2, epsabs=0, epsrel=1e-13)[0]


def beam_is_the_gaussian_pupil():
    name = "collimated_beam: the Gaussian-filled pupil"
    out = []
    for theta0, index in ((1.3e-3, 1.0), (1e-2, 1.5)):
        beam = ps.collimated_beam(theta0, "left", index=index, mode="reflection")
        out += [close(name, f"theta0 = {theta0:g}, index {index:g}: NA = index * 6 theta0", beam.na, index * 6 * theta0,
                      1e-15),
                close(name, f"theta0 = {theta0:g}: fill = 1/6", beam.fill, 1 / 6, 1e-15),
                flag(name, f"theta0 = {theta0:g}: coherent, keeps polarization and mode",
                     beam.illumination == "coherent" and beam.polarization == "left" and beam.mode == "reflection")]
    theta0 = 1e-2
    u2 = (6 * theta0) ** 2
    power = quad(lambda u: _sine_weight(u, 0.0, u2, 1 / 6, 6 * theta0), 0, u2, epsabs=0, epsrel=1e-13)[0]
    shape = max(abs(_sine_weight(u, 0.0, u2, 1 / 6, 6 * theta0) / _sine_weight(0.0, 0.0, u2, 1 / 6, 6 * theta0)
                    - np.exp(-2 * u / theta0**2)) for u in np.linspace(0, u2, 9))
    out += [close(name, "the spectrum's power over the cone", power, 1.0, 1e-12),
            row(name, "max |w(u)/w(0) - exp(-2u/theta0^2)|", shape, 1e-14)]
    return out


def films():
    name = "films: focused_films against a quadrature of plane-wave powers over exp(-2u/theta0^2)"
    out = []
    for theta0 in THETAS:
        u2 = (6 * theta0) ** 2
        beam = ps.collimated_beam(theta0)
        n, d = FILM
        got = ps.focused_films(n, d, LAM, beam, tolerance=1e-12).detected[0]
        want = spectrum_average(lambda u: 0.5 * sum(coh_tmm(p, n, d, np.arcsin(np.sqrt(u)), LAM)["T"] for p in "sp"),
                                theta0, u2)
        out.append(close(name, f"theta0 = {theta0:g}: transmission, unpolarized", got, want, 1e-10))
        n, d = METAL
        got = ps.focused_films(n, d, LAM, ps.collimated_beam(theta0, mode="reflection"), tolerance=1e-12).detected[0]
        want = spectrum_average(lambda u: 0.5 * sum(coh_tmm(p, n, d, np.arcsin(np.sqrt(u)), LAM)["R"] for p in "sp"),
                                theta0, u2)
        out.append(close(name, f"theta0 = {theta0:g}: off a metal, unpolarized", got, want, 1e-10))
        n, d = FILM
        for pol, s in (("left", 1), ("right", -1)):
            got = ps.focused_films(n, d, LAM, ps.collimated_beam(theta0, pol), kappa=KAPPA, tolerance=1e-12).detected[0]
            want = spectrum_average(
                lambda u: solve_chiral_films(n, KAPPA, d, LAM, np.arcsin(np.sqrt(u))).powers(helicity_jones(s))[1],
                theta0, u2)
            out.append(close(name, f"theta0 = {theta0:g}: chiral film, {pol}", got, want, 1e-10))
    return out


def particles_at_the_waist():
    name = "particles at the waist: plane-wave cross section times the peak irradiance (R = 1.5, n = 1.5 + 0.05i)"
    radii, n = [1.5], [1.5 + 0.05j, 1.0]
    c_ext = ps.cross_sections(ps.solve(radii, n, LAM)).ext[0]
    width = float(np.ravel(ps.cross_widths(ps.solve_cylinder(radii, n, LAM), "unpolarized")["extinction"])[0])
    out, departure = [], {}
    for theta0 in (1e-3, 1e-2, 3e-2):
        w0 = LAM / (np.pi * theta0)
        beam = ps.collimated_beam(theta0)
        ext = float(np.ravel(ps.focused_spheres(radii, n, LAM, beam).values["extinction"])[0])
        departure[theta0] = ext / (c_ext * 2 / (np.pi * w0**2)) - 1
        out.append(row(name, f"sphere, theta0 = {theta0:g}: |ext / (C_ext 2/(pi w0^2)) - 1| / theta0^2",
                       abs(departure[theta0]) / theta0**2, 0.2))
        if theta0 <= 1e-2:
            ext = float(np.ravel(ps.focused_cylinders(radii, n, LAM, beam).values["extinction"])[0])
            out.append(close(name, f"cylinder across the waist, theta0 = {theta0:g}: ext against C'_ext sqrt(2/pi)/w0",
                             ext, width * np.sqrt(2 / np.pi) / w0, 3e-6))
    ratio = departure[3e-2] / departure[1e-2]
    out.append(row(name, "sphere: the departure scales as theta0^2: |ratio(30 mrad / 10 mrad) / 9 - 1|",
                   abs(ratio / 9 - 1), 0.01))
    return out


CHECKS = (beam_is_the_gaussian_pupil, films, particles_at_the_waist)


def all_rows():
    rows = []
    for check in CHECKS:
        rows += check()
    return rows


if __name__ == "__main__":
    report("A collimated Gaussian (laser) beam",
           "Generated by `python benchmarks/collimated_checks.py`; `tests/test_collimated_beam.py` asserts every row "
           "(lengths and wavelengths in um). close rows are numpy's isclose / allclose: max |a - b| / (atol + rtol "
           "|b|) <= 1.", all_rows())
