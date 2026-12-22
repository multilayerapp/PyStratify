"""Cylinders and spheres of general media, plane waves and point sources, against independent routes.

    python benchmarks/anisotropic_radial_checks.py        # prints ANISOTROPIC_RADIAL_CHECKS.md

What this script checks (lengths in nm; media on the local axes, (rho, phi, z) in cylinders, (theta, phi, r) in spheres):

* **isotropic and chiral bodies** against `solve_chiral`, `solve_chiral_cylinder`, `decay_rates` and `CylinderSource`:
  T-matrices, fields, rates;
* **closed forms** in 30 digits: the radially anisotropic sphere, whose TM waves are Riccati-Bessel functions of the
  order nu, nu (nu + 1) = l (l + 1) eps_t/eps_r (Roth & Dignam 1973); the cylinder with eps_rho != eps_phi, order
  m sqrt(eps_phi/eps_rho); the wire crystal at oblique incidence, m = 0, with q_e^2 = eps_z (eps_x - b^2)/eps_x;
* **fine laminates**: a shell of N isotropic bilayers, by the package's isotropic solvers, tends to the crystal
  eps_t = <eps>, 1/eps_r = <1/eps> as N^-2;
* **two evaluations** of one formulation: Bessel functions against steps through the layer, which use none;
* **Maxwell's equations** by finite differences of the reported fields inside a crystal and a gyrotropic shell, and the
  absorption by region against extinction - scattering;
* **point sources**: the energy balance as 6 x 6 matrices; reciprocity, the pattern of an elliptical chiral source
  against the plane-wave field in the body of transposed media; the integral of the pattern; the guided power of a
  lossless crystal wire against the absorption at vanishing loss;
* **the flat limit**: a source above a coated body of radius R against `AnisotropicFilmSource`, extrapolated in 1/R.

``tests/test_anisotropic_radial.py`` asserts every row.
"""

from __future__ import annotations

import sys
from pathlib import Path

import mpmath as mp
import numpy as np
from numpy import inf

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from checks import report, row  # noqa: E402
from pystratify import (  # noqa: E402
    AnisotropicCylinderSource, AnisotropicFilmSource, AnisotropicSphereSource, Medium, cross_widths, decay_rates,
    helicity_cross_sections, solve, solve_anisotropic_cylinder, solve_anisotropic_sphere, solve_chiral,
    solve_chiral_cylinder, solve_cylinder)
from pystratify.cylinder_emission import CylinderSource  # noqa: E402
from pystratify.radial import Body, Channels  # noqa: E402

LAM = 500.0
K0 = 2 * np.pi / LAM
WIRE = Medium.uniaxial(1.5, 1.9 + 0.05j)                                  # the axis along the third local axis
ROLLED = Medium.uniaxial(1.6, 2.1 + 0.1j, tilt=np.pi / 2)                 # in a cylinder, along the radius
CHIRAL = Medium.isotropic(1.7 + 0.05j, mu=1.1 + 0.05j, kappa=0.12 + 0.01j)
P, M = np.array([0.3, 0.5j, 0.8]), np.array([0.2j, 0.4, -0.3])


def gyrotropic(sign=1):
    return Medium.gyrotropic(1.8 + 0.05j, (0, 0, 0.2 * sign))


def points(count=10, reach=130.0):
    return np.random.default_rng(1).uniform(-reach, reach, (count, 3))


def isotropic_bodies():
    radii, n, mu = np.array([60.0, 95, 140]), np.array([1.8 + 0.3j, 2.4, 1.5 + 0.05j, 1.3]), np.array([1.2, 1, 1.1 + 0.02j, 1])
    kappa = np.array([0.05, 0, -0.08, 0])
    media = [Medium.isotropic(a, mu=b, kappa=c) for a, b, c in zip(n, mu, kappa)]
    ours, reference = solve_anisotropic_sphere(radii, media, LAM), solve_chiral(radii, n, kappa, LAM, mu=mu)
    a, b = helicity_cross_sections(ours), helicity_cross_sections(reference)
    rows = [row("three-layer chiral sphere", "max |cross section / solve_chiral - 1|",
                max(np.max(np.abs(getattr(a, k) / getattr(b, k) - 1)) for k in ("ext", "sca", "abs")), 1e-12)]
    ours = solve_anisotropic_cylinder(radii, media, LAM, beta=0.4 * K0, m_max=20)
    reference = solve_chiral_cylinder(radii, n, kappa, LAM, mu=mu, beta=0.4 * K0, m_max=20)
    rows.append(row("three-layer chiral cylinder, oblique", "max |t - solve_chiral_cylinder|", np.max(np.abs(ours.t - reference.t)), 1e-12))
    p = points()
    worst = max(np.max(np.abs(np.array(ours.field(p, i)) - np.array(reference.field(p, i)))) for i in ("axial-electric", "helicity+"))
    rows.append(row("the same, 10 points inside and outside", "max |E, H - solve_chiral_cylinder.field|", worst, 1e-12))
    radii, n = np.array([60.0, 95]), np.array([1.8 + 0.3j, 2.4, 1.3])
    for geometry, radius in (("sphere", 75.0), ("sphere", 130.0), ("cylinder", 75.0), ("cylinder", 130.0)):
        kind = AnisotropicSphereSource if geometry == "sphere" else AnisotropicCylinderSource
        rates, worst = kind(radii, n, LAM, radius).rates(1e-6), 0.0
        for k, dipole in enumerate(("electric", "magnetic")):
            if geometry == "sphere":
                r = decay_rates(radii, n, LAM, radius, dipole=dipole, normalization="shell", tol=1e-10)
                reference = {"total": r.total[0][[1, 1, 0]], "escape": r.radiative[0][[1, 1, 0]]}
            else:
                r = CylinderSource(radii, n, LAM, radius, dipole).rates(1e-6)
                reference = {c: getattr(r, c) for c in ("total", "escape", "absorbed")}
            for channel, values in reference.items():
                for axis in range(3):
                    moments = np.zeros((2, 3))
                    moments[k, axis] = 1
                    worst = max(worst, abs(rates.rate(*moments, channel) - values[axis]))
        rows.append(row(f"dipoles at r = {radius:g} in a two-layer {geometry} of radius 95", f"max |rate - {'decay_rates' if geometry == 'sphere' else 'CylinderSource'}|, both kinds, 3 axes", worst, 3e-6))
    return rows


def _reflection(inner, scale, order, x):
    """-(D j - j')/(D h - h') with D = scale * inner'/inner at x: Riccati functions of a real order."""
    j, h = (lambda z: mp.sqrt(mp.pi * z / 2) * mp.besselj(order + 0.5, z)), (lambda z: mp.sqrt(mp.pi * z / 2) * mp.hankel1(order + 0.5, z))
    return -(inner * scale * j(x) - mp.diff(j, x)) / (inner * scale * h(x) - mp.diff(h, x))


def closed_forms():
    rows = []
    with mp.workdps(30):
        x = mp.mpf(K0 * 130.0)
        for t, r in ((2.25, 3.61), (2 + 0.5j, -3 + 0.8j), (-4 + 0.3j, 2 + 0.1j)):
            sol, worst, m = solve_anisotropic_sphere([130.0], [Medium(np.diag([t, t, r])), 1.0], LAM, l_max=6), 0.0, mp.sqrt(mp.mpmathify(t))
            for l in (1, 2, 6):
                nu = (-1 + mp.sqrt(1 + 4 * l * (l + 1) * mp.mpmathify(t) / mp.mpmathify(r))) / 2
                psi = lambda z: mp.sqrt(mp.pi * z / 2) * mp.besselj(nu + 0.5, z)                      # noqa: B023, E731
                exact = _reflection(mp.diff(psi, m * x) / psi(m * x), 1 / m, l, x)
                worst = max(worst, abs(sol.t_matrix[0, l - 1, 0, 0] / complex(exact) - 1))
            rows.append(row(f"sphere, eps_t = {t}, eps_r = {r}", "max |T_TM / closed form - 1|, l = 1, 2, 6", worst, 1e-12))
        for rho, phi in ((2.0, 3.5), (2 + 0.5j, -3 + 0.4j)):
            sol, worst, m = solve_anisotropic_cylinder([130.0], [Medium(np.diag([rho, phi, 2.2])), 1.0], LAM, m_max=5), 0.0, mp.sqrt(mp.mpmathify(phi))
            for order in (0, 1, 4):
                nu = order * mp.sqrt(mp.mpmathify(phi) / mp.mpmathify(rho))
                j, h, inner = (lambda z: mp.besselj(order, z)), (lambda z: mp.hankel1(order, z)), (lambda z: mp.besselj(nu, z))    # noqa: B023, E731
                D = mp.diff(inner, m * x) / inner(m * x) / m
                exact = -(D * j(x) - mp.diff(j, x)) / (D * h(x) - mp.diff(h, x))
                worst = max(worst, abs(sol.t[5 + order, 1, 1] / complex(exact) - 1))
            rows.append(row(f"cylinder, eps_rho = {rho}, eps_phi = {phi}, H along the axis", "max |T_TE / closed form - 1|, m = 0, 1, 4", worst, 1e-12))
        o, e, b = 2.25, 3.4 + 0.2j, 0.7
        sol = solve_anisotropic_cylinder([130.0], [Medium(np.diag([o, o, e])), 1.0], LAM, beta=b * K0, m_max=3)
        q, qe = mp.sqrt(1 - mp.mpf(b) ** 2), mp.sqrt(mp.mpmathify(e) * (o - mp.mpf(b) ** 2) / o)
        inner = o / (o - mp.mpf(b) ** 2) * qe * -mp.besselj(1, qe * x) / mp.besselj(0, qe * x)
        outer = lambda f, g: 1 / q * -g(1, q * x)                                                    # noqa: E731
        exact = -(inner * mp.besselj(0, q * x) - outer(0, mp.besselj)) / (inner * mp.hankel1(0, q * x) - outer(0, mp.hankel1))
        rows.append(row("wire crystal, axis along the wire, oblique, m = 0", "|T_TM / closed form - 1|", abs(sol.t[3, 0, 0] / complex(exact) - 1), 1e-12))
    return rows


def laminates():
    """Symmetric cells a/2 b a/2, so that the first correction is of second order in the cell."""
    ea, eb, inside, outside, rows = 2.0 + 0.1j, 6.0 + 0.4j, 80.0, 140.0, []
    t, r = (ea + eb) / 2, 2 / (1 / ea + 1 / eb)

    def stack(N):
        cell = (outside - inside) / N
        radii = np.concatenate([[inside], np.sort(np.concatenate([inside + cell * (np.arange(N) + 0.25), inside + cell * (np.arange(N) + 0.75)])), [outside]])
        return radii, np.sqrt(np.concatenate([[2.0], np.tile([ea, eb], N), [ea, 1.0]]).astype(complex))
    for name, solver, crystal in (
            ("sphere", lambda r, n: solve(r, n, LAM, l_max=6).t_matrix[0], Medium(np.diag([t, t, r]))),
            ("cylinder, oblique", lambda r, n: solve_cylinder(r, n, LAM, beta=0.5 * K0, m_max=6).t, Medium(np.diag([r, t, t])))):
        coarse, fine = solver(*stack(20)), solver(*stack(40))
        radii, media = [inside, outside], [np.sqrt(2.0), crystal, 1.0]
        ours = (solve_anisotropic_sphere(radii, media, LAM, l_max=6).t_matrix[0] if name == "sphere"
                else solve_anisotropic_cylinder(radii, media, LAM, beta=0.5 * K0, m_max=6).t)
        ratio = np.max(np.abs(coarse - ours)) / np.max(np.abs(fine - ours))
        rows.append(row(f"laminate shell on a {name}, 20 and 40 cells", "| ratio of the two errors - 4 |", abs(ratio - 4), 0.05))
        rows.append(row("the same, extrapolated to thin cells", "max |T - crystal|", np.max(np.abs((4 * fine - coarse) / 3 - ours)), 1e-6))
    return rows


def two_evaluations():
    rows = []
    for name, medium in (("wire crystal", WIRE), ("gyrotropic", gyrotropic()), ("chiral", CHIRAL)):
        worst = 0.0
        for b in (0.0, 0.6, 1.4):
            for media, radii in (([medium, Medium.isotropic(1.3)], [140.0]), ([Medium.isotropic(1.6), medium, Medium.isotropic(1.3)], [90.0, 140.0])):
                channels = Channels("cylinders", np.arange(-9, 10), b)
                a, c = (Body(media, K0 * np.array(radii), channels, march).t_columns() for march in (False, True))
                worst = max(worst, np.max(np.abs(a - c)))
        rows.append(row(f"{name} core and shell of a cylinder, b = 0, 0.6, 1.4", "max |T by Bessel functions - T by steps|", worst, 1e-11))
    return rows


def _residual(solution, tensors, where, h=0.5, **incident):
    """Largest |curl E - i k0 B|, |curl H + i k0 D| over |k0 E| at the points, sixth-order differences."""
    weights = {1: 0.75, 2: -0.15, 3: 1 / 60}
    grad = np.zeros((2, len(where), 3, 3), complex)                    # [field, point, derivative, component]
    for axis in range(3):
        for step, w in weights.items():
            shift = step * h * np.eye(3)[axis]
            up, down = np.array(solution.field(where + shift, **incident)), np.array(solution.field(where - shift, **incident))
            grad[:, :, axis] += w * (up - down) / h
    curl = np.stack([grad[..., 1, 2] - grad[..., 2, 1], grad[..., 2, 0] - grad[..., 0, 2], grad[..., 0, 1] - grad[..., 1, 0]], -1) / K0
    E, H = solution.field(where, **incident)
    D = np.einsum("pij,pj->pi", tensors, E)
    return max(np.max(np.abs(curl[0] - 1j * H)), np.max(np.abs(curl[1] + 1j * D))) / np.max(np.abs(E))


def maxwell():
    u = points(6)
    u /= np.linalg.norm(u, axis=1)[:, None]
    rows = []
    for name, medium in (("uniaxial", WIRE), ("gyrotropic", gyrotropic())):
        where = 100.0 * u
        theta, phi = np.arccos(u[:, 2]), np.arctan2(u[:, 1], u[:, 0])
        axes = np.stack([np.stack([np.cos(theta) * np.cos(phi), np.cos(theta) * np.sin(phi), -np.sin(theta)], -1),
                         np.stack([-np.sin(phi), np.cos(phi), 0 * phi], -1), u], -1)
        eps = axes @ medium.eps @ np.swapaxes(axes, 1, 2)
        sol = solve_anisotropic_sphere([70.0, 130.0], [1.4, medium, 1.2], LAM)
        rows.append(row(f"radially {name} shell of a sphere", "residual of both curl equations, 6 points", _residual(sol, eps, where, jones=(0.6, 0.8j)), 1e-8))
        h = helicity_cross_sections(sol)
        rows.append(row("the same", "|absorption by region / (extinction - scattering) - 1|", np.max(np.abs(sol.absorption_by_region().sum(0) / h.abs[0] - 1)), 1e-12))
    for name, medium in (("rolled film", ROLLED), ("gyrotropic", gyrotropic())):
        phi = np.arange(6) * 1.1
        where = np.stack([100 * np.cos(phi), 100 * np.sin(phi), 30 * phi], -1)
        axes = np.stack([np.stack([np.cos(phi), np.sin(phi), 0 * phi], -1), np.stack([-np.sin(phi), np.cos(phi), 0 * phi], -1),
                         np.broadcast_to([0, 0, 1.0], (6, 3))], -1)
        eps = axes @ medium.eps @ np.swapaxes(axes, 1, 2)
        sol = solve_anisotropic_cylinder([70.0, 130.0], [1.4, medium, 1.2], LAM, beta=0.5 * K0)
        rows.append(row(f"{name} shell of a cylinder, oblique", "residual of both curl equations, 6 points", _residual(sol, eps, where, incident="helicity+"), 1e-8))
        rows.append(row("the same", "|absorption by region / (extinction - scattering) - 1|",
                        abs(sol.absorption_by_region().sum() / cross_widths(sol, "axial-electric")["absorption"] - 1), 1e-12))
    return rows


SPHERES = {"chiral shell": lambda s: [1.5, CHIRAL, 1.2], "crystal core, gyrotropic shell": lambda s: [WIRE, gyrotropic(s), 1.2]}
CYLINDERS = {"chiral shell": lambda s: [1.5, CHIRAL, 1.2], "gyrotropic core, wire crystal shell": lambda s: [gyrotropic(s), WIRE, 1.2],
             "rolled film": lambda s: [1.5, ROLLED, 1.2]}
RADII = [70.0, 120.0]


def emission_energy():
    rows = []
    for name, media in SPHERES.items():
        r = AnisotropicSphereSource(RADII, media(1), LAM, 150.0).rates()
        rows.append(row(f"sphere, {name}: source outside", "|total - escape - absorption|, 6 x 6", r.balance_error, 1e-11))
    r = AnisotropicSphereSource(RADII, [CHIRAL, 1.5, 1.2], LAM, 95.0).rates()
    rows.append(row("sphere, chiral core: source in the shell", "|total - escape - absorption|, 6 x 6", r.balance_error, 1e-11))
    for name, media, radius in (("chiral core: source in the shell", [CHIRAL, 1.5, 1.2], 95.0), ("rolled film: source in the core", [1.4, ROLLED, 1.0], 30.0)):
        r = AnisotropicCylinderSource(RADII, media, LAM, radius).rates(1e-4)
        rows.append(row(f"cylinder, {name}", "|total - escape - absorption|, 6 x 6", r.balance_error, 1e-11))
    return rows


def reciprocity():
    """Power towards d of (p, m) in the body: 3/(8 pi) sum over polarizations |p.E - m.H|^2 / (|p|^2 + Y^2 |m|^2), E and H of
    the plane wave that travels along -d in the body of transposed media."""
    n, norm = 1.2, np.sum(np.abs(P) ** 2) + 1.2**2 * np.sum(np.abs(M) ** 2)

    def received(E, H, axes):
        return sum(np.abs(np.einsum("pi,pij,j->p", E[i], axes, P) - np.einsum("pi,pij,j->p", H[i], axes, M)) ** 2 for i in range(2)) * 3 / (8 * np.pi) / norm
    rows, alpha = [], np.array([0.3, 1.1, 2.0, 2.9])
    up = np.stack([np.sin(alpha), 0 * alpha, np.cos(alpha)], -1)
    axes = np.stack([np.stack([np.cos(alpha), 0 * alpha, -np.sin(alpha)], -1), np.broadcast_to([0, 1.0, 0], (4, 3)), up], -1)
    for name, media in SPHERES.items():
        pattern = AnisotropicSphereSource(RADII, media(1), LAM, 140.0).pattern(np.pi - alpha, 0.0, P, M)
        solution = solve_anisotropic_sphere(RADII, media(-1), LAM, l_max=30)
        E, H = zip(*(solution.field(140.0 * up, jones) for jones in ((1, 0), (0, 1))))
        rows.append(row(f"sphere, {name}: 4 directions", "max |pattern / received field - 1|", np.max(np.abs(pattern / received(E, H, axes) - 1)), 1e-10))
    phi = np.array([0.4, 1.7, 2.8])
    radial = np.stack([np.cos(phi), np.sin(phi), 0 * phi], -1)
    axes = np.stack([radial, np.stack([-np.sin(phi), np.cos(phi), 0 * phi], -1), np.broadcast_to([0, 0, 1.0], (3, 3))], -1)
    for name, media in CYLINDERS.items():
        source, worst = AnisotropicCylinderSource(RADII, media(1), LAM, 140.0), 0.0
        for theta in (0.7, 1.4, 2.3):
            solution = solve_anisotropic_cylinder(RADII, media(-1), LAM, beta=n * K0 * np.cos(theta), m_max=30)
            E, H = zip(*(solution.field(140.0 * radial, i) for i in ("axial-electric", "axial-magnetic")))
            pattern = source.pattern(np.pi - theta, np.pi - phi, P, M, m_max=30)
            worst = max(worst, np.max(np.abs(pattern / received(E, H, axes) - 1)))
        rows.append(row(f"cylinder, {name}: 9 directions", "max |pattern / received field - 1|", worst, 1e-10))
    return rows


def pattern_integral():
    phi, rows = np.arange(64) * 2 * np.pi / 64, []
    cos, w = np.polynomial.legendre.leggauss(60)
    source = AnisotropicSphereSource(RADII, SPHERES["crystal core, gyrotropic shell"](1), LAM, 150.0)
    power = (w @ source.pattern(np.arccos(cos)[:, None], phi, P, M)).sum() * 2 * np.pi / 64
    rows.append(row("sphere, crystal core, gyrotropic shell", "|integral of the pattern / escape - 1|", abs(power / source.rates().rate(P, M, "escape") - 1), 1e-10))
    source = AnisotropicCylinderSource(RADII, [1.5, CHIRAL, 1.2], LAM, 150.0)
    x, w = np.polynomial.legendre.leggauss(40)                          # cos(theta) = sin(t): smooth at grazing
    t = x * np.pi / 2
    power = ((w * np.cos(t)) @ source.pattern(np.pi / 2 - t[:, None], phi, P, M)).sum() * np.pi / 2 * 2 * np.pi / 64
    rows.append(row("cylinder, chiral shell", "|integral of the pattern / escape - 1|", abs(power / source.rates(1e-6).rate(P, M, "escape") - 1), 1e-5))
    return rows


def guided_power():
    core = np.diag([2.6, 2.6, 3.4])                                       # V = 3.0, between the cutoffs 2.4 and 3.8
    lossless = AnisotropicCylinderSource([190.0], [Medium(core), 1.0], LAM, 230.0).rates(1e-6)
    absorbed = [AnisotropicCylinderSource([190.0], [Medium(core + 1j * loss * np.eye(3)), 1.0], LAM, 230.0).rates(1e-5).absorbed for loss in (8e-3, 4e-3)]
    worst = np.max(np.abs(2 * absorbed[1] - absorbed[0] - lossless.guided))
    return [row("sources beside a lossless wire crystal", "max |guided - absorption extrapolated to zero loss|, 6 x 6", worst, 1e-3),
            row("the same", "guided power of a radial dipole", lossless.rate([1, 0, 0], channel="guided"), 0.05, ">")]


def flat_limit():
    metal, rows = 0.3 + 3j, []
    for name, medium, kind, radii, distance, limit in (
            ("sphere", Medium.uniaxial(1.5, 2.0 + 0.2j), AnisotropicSphereSource, (5000.0, 10000.0), 60.0, 1e-4),
            ("cylinder", CHIRAL, AnisotropicCylinderSource, (1500.0, 3000.0), 120.0, 1e-3)):
        film = AnisotropicFilmSource([1.0, medium, metal, 1.0], [inf, 60.0, 400.0, inf], LAM, 0, -distance).rates(1e-6)
        values = []
        for R in radii:
            r = kind([R - 60.0, R], [metal, medium, 1.0], LAM, R + distance).rates(1e-5)
            normal, plane = (2, (0, 1)) if name == "sphere" else (0, (1, 2))
            values.append([r.rate(np.eye(3)[normal]), np.mean([r.rate(np.eye(3)[i]) for i in plane])])
        flat = np.array([film.rate([0, 0, 1]), film.rate([1, 0, 0])])
        extrapolated = 2 * np.array(values[1]) - np.array(values[0])
        rows.append(row(f"dipoles {distance:g} nm above a {'crystal' if name == 'sphere' else 'chiral'} coat on a metal {name}, R = {radii[0]:g}, {radii[1]:g}",
                        "max |total extrapolated in 1/R - AnisotropicFilmSource|", np.max(np.abs(extrapolated - flat)), limit))
    return rows


CHECKS = (isotropic_bodies, closed_forms, laminates, two_evaluations, maxwell, emission_energy, reciprocity, pattern_integral,
          guided_power, flat_limit)

if __name__ == "__main__":
    report("Cylinders and spheres of general media: closed forms, laminates, Maxwell's equations, reciprocity, the flat limit",
           "Generated by `python benchmarks/anisotropic_radial_checks.py`; `tests/test_anisotropic_radial.py` asserts every row.",
           [r for check in CHECKS for r in check()])
