"""Sheets, Feibelman surfaces, stored energy, level shifts and Casimir-Polder potentials in films, cylinders and spheres.

    python benchmarks/interface_checks.py        # prints INTERFACE_CHECKS.md

These were quantities of spheres; the solvers of general media (`pystratify.anisotropic`, `pystratify.radial`) give them in
every geometry. What this script checks (lengths in nm):

* **sheets and Feibelman surfaces** (`pystratify.interfaces`): spheres against `solve` and `decay_rates` with the same
  `sheets`; closed forms for a sheet between two half-spaces and on a cylinder; a thin film against `Sheet.from_film`,
  whose error falls fourfold when the film is halved; the energy balance of sources beside them;
* **stored energy** by region: spheres against `shell_energy`; films, cylinders and spheres of lossless crystals, chiral
  and gyrotropic media against Poynting's variation theorem, which gives the energy in a volume from the derivative of
  the fields on its surface with respect to frequency;
* **level shifts**: spheres against `decay_rates`, the static image limit at a film;
* **Casimir-Polder potentials** at films: a perfect mirror far away, -3 hbar c alpha/(8 pi z^4); the van der Waals limit at
  isotropic and uniaxial half-spaces, (g - 1)/(g + 1) with g = sqrt(eps_o eps_e); `casimir_polder` of a coated sphere of
  growing radius; reversal of the stack.

``tests/test_interfaces.py`` asserts every row.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from numpy import inf
from scipy.special import h1vp, hankel1, jv, jvp

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from checks import report, row  # noqa: E402
from pystratify import (  # noqa: E402
    AnisotropicCylinderSource, AnisotropicFilmSource, AnisotropicSphereSource, Feibelman, Medium, Sheet, casimir_polder,
    casimir_polder_films, decay_rates, graphene_conductivity, helicity_cross_sections, shell_energy, solve,
    solve_anisotropic_cylinder, solve_anisotropic_films, solve_anisotropic_sphere, solve_cylinder)

LAM = 500.0
K0 = 2 * np.pi / LAM
RADII, INDICES = [60.0, 95.0], [1.8 + 0.3j, 2.4, 1.3]
RESPONSES = {"two sheets": {0: Sheet(0.05 + 0.1j, 2 + 0.3j), 1: Sheet(0.02 - 0.3j, 0.7)},
             "Feibelman surface of the core": {0: Feibelman(0.4 + 0.3j, 0.2 + 0.1j)},
             "Feibelman surface, metal outside": {1: Feibelman(0.4 + 0.3j, -0.2 + 0.1j, "outer")}}
SIGMA = 0.03 + 0.2j
CRYSTAL = Medium.biaxial(1.5, 1.9, 2.2, tilt=0.6, azimuth=0.4)
CHIRAL = Medium.isotropic(1.8, kappa=0.2, mu=1.3)


def spheres():
    rows = []
    for name, sheets in RESPONSES.items():
        ours, reference = solve_anisotropic_sphere(RADII, INDICES, LAM, l_max=8, sheets=sheets), solve(RADII, INDICES, LAM, l_max=8, sheets=sheets)
        rows.append(row(f"sphere, {name}", "max |T - solve|", np.max(np.abs(ours.t_matrix - reference.t_matrix)), 1e-14))
        absorbed = ours.absorption_by_region().sum(0) + ours.absorption_by_region(sheets=True).sum(0)
        rows.append(row("the same", "|absorption, regions and sheets / (extinction - scattering) - 1|",
                        np.max(np.abs(absorbed / helicity_cross_sections(ours).abs[0] - 1)), 1e-13))
        worst, balance = 0.0, 0.0
        for radius in (75.0, 130.0):
            rates = AnisotropicSphereSource(RADII, INDICES, LAM, radius, sheets=sheets).rates(1e-9)
            balance = max(balance, rates.balance_error)
            for k, dipole in enumerate(("electric", "magnetic")):
                r = decay_rates(RADII, INDICES, LAM, radius, dipole=dipole, normalization="shell", tol=1e-10, sheets=sheets)
                for axis, orientation in ((2, 0), (0, 1)):
                    moments = np.zeros((2, 3))
                    moments[k, axis] = 1
                    worst = max(worst, abs(rates.rate(*moments) - r.total[0, orientation]), abs(rates.rate(*moments, "shift") - r.shift[0, orientation]))
        rows.append(row("the same, dipoles in the shell and outside", "max |total, shift - decay_rates|", worst, 1e-7))
        rows.append(row("the same", "|total - escape - absorption|, 6 x 6", balance, 1e-12))
    return rows


def closed_forms():
    n1, n2, angle = 1.2, 1.5, 0.6
    film = solve_anisotropic_films([n1, n2], [inf, inf], LAM, angle, sheets={0: Sheet(SIGMA)})
    c1, c2 = np.cos(angle), np.sqrt(1 - (n1 * np.sin(angle) / n2) ** 2)
    s = (n1 * c1 - n2 * c2 - SIGMA) / (n1 * c1 + n2 * c2 + SIGMA)
    p = (n2 / c2 - n1 / c1 + SIGMA) / (n2 / c2 + n1 / c1 + SIGMA)
    rows = [row("sheet between two half-spaces, 34 degrees", "|r_s, r_p - closed form|", np.max(np.abs(film.r_ps - np.diag([p, s]))), 1e-14)]
    lost = [1 - film.R_ps[i] - film.T_ps[i] - film.absorption(np.eye(2)[i], sheets=True)[0] for i in range(2)]
    rows.append(row("the same", "|1 - R - T - absorption of the sheet|", np.max(np.abs(lost)), 1e-14))
    cylinder, x, worst = solve_anisotropic_cylinder([100.0], [1.6, 1.0], LAM, m_max=4, sheets={0: SIGMA}), K0 * 100, 0.0
    for m in (0, 1, 3):
        D = jvp(m, 1.6 * x) / jv(m, 1.6 * x)
        tm, te = 1.6 * D - 1j * SIGMA, 1.6 / D + 1j * SIGMA                 # H_phi/E_z and H_z/E_phi outside the sheet
        worst = max(worst, abs(cylinder.t[4 + m, 0, 0] + (tm * jv(m, x) - jvp(m, x)) / (tm * hankel1(m, x) - h1vp(m, x))),
                    abs(cylinder.t[4 + m, 1, 1] + (te * jvp(m, x) - jv(m, x)) / (te * h1vp(m, x) - hankel1(m, x))))
    rows.append(row("sheet on a cylinder, m = 0, 1, 3", "max |t - closed form|", worst, 1e-14))
    return rows


def thin_films():
    index, rows = 3 + 0.5j, []

    def film(t):
        exact = solve_anisotropic_films([1.0, index, 1.5], [inf, t, inf], LAM, 0.7).r_ps
        sheet = solve_anisotropic_films([1.0, 1.5], [inf, inf], LAM, 0.7, sheets={0: Sheet.from_film(index**2, t, LAM, 1.0)}).r_ps
        return np.max(np.abs(exact - sheet * np.exp(2j * K0 * np.cos(0.7) * t)))

    def cylinder(t):
        exact = solve_cylinder([80.0, 80 + t], [1.5, index, 1.0], LAM, beta=0.4 * K0, m_max=5).t
        sheet = {0: Sheet.from_film(index**2, t, LAM, 1.0)}
        return np.max(np.abs(exact - solve_anisotropic_cylinder([80.0], [1.5, 1.0], LAM, beta=0.4 * K0, m_max=5, sheets=sheet).t))
    for name, error in (("film, 40 degrees", film), ("cylinder, oblique", cylinder)):
        coarse, fine = error(0.2), error(0.1)
        rows.append(row(f"0.1 nm layer against its sheet: {name}", "max |r or t - exact|", fine, 1e-5))
        rows.append(row("the same, 0.2 and 0.1 nm", "|ratio of the errors - 4|", abs(coarse / fine - 4), 0.05))
    return rows


def sources_beside_sheets():
    rows, graphene = [], graphene_conductivity(10000.0, 0.4, 0.004)
    film = AnisotropicFilmSource([1.0, 1.5], [inf, inf], 10000.0, 0, -100.0, sheets={0: graphene}).rates(1e-6)
    rows.append(row("dipole 100 nm above graphene on glass, 10 um", "|total/escape/absorption balance| / total", film.balance_error / film.rate([0, 0, 1]), 1e-9))
    # r = 1/(1 + 2 i eps_mean/(K sigma)) for K >> 1: the plasmon's pole in the static limit
    K = np.linspace(0, 400, 400001)[1:]
    r = 1 - 2 / (1 + 1.5**2 + 1j * K * graphene)
    static = 1.5 * np.sum(K**2 * r.imag * np.exp(-2 * K * 2 * np.pi / 100)) * (K[1] - K[0])
    rows.append(row("the same", "|normal dipole / static integral over the plasmon - 1|", abs(film.rate([0, 0, 1]) / static - 1), 0.01))
    cylinder = AnisotropicCylinderSource([100.0], [1.6, 1.0], LAM, 140.0, sheets={0: SIGMA}).rates(1e-4)
    rows.append(row("dipole beside a sheet on a cylinder", "|total - escape - absorption|, 6 x 6", cylinder.balance_error, 1e-12))
    return rows


def _derivative(function, step=1e-4):
    """d/dk0 by differences of the fourth order."""
    f = {s: function(K0 * (1 + s * step)) for s in (-2, -1, 1, 2)}
    return (f[-2] - 8 * f[-1] + 8 * f[1] - f[2]) / (12 * step * K0)


def _outflow(fields, derivative, normals):
    """-i (E^* x dH + dE x H^*) . n, whose integral over a closed surface is the integral of E^*.D + H^*.B inside."""
    S = np.cross(fields[0].conj(), derivative[1]) + np.cross(derivative[0], fields[1].conj())
    return np.real(-1j * np.sum(S * normals, -1))


def stored_energy():
    rows = []
    for mu in ([1, 1, 1], [1.2, 1, 1.1]):
        media = [Medium.isotropic(n, mu=m) for n, m in zip(INDICES, mu)]
        ours, reference = solve_anisotropic_sphere(RADII, media, LAM).energy_by_region(), shell_energy(solve(RADII, INDICES, LAM, mu=mu)).total
        rows.append(row(f"core and shell of a sphere, mu = {mu}", "max |energy / shell_energy - 1|", np.max(np.abs(ours / reference[:, None] - 1)), 1e-10))
    jones, Kx = np.array([0.6, 0.8j]), 1.2 * K0 * np.sin(0.5)
    for name, medium in (("biaxial", CRYSTAL), ("chiral", CHIRAL), ("gyrotropic", Medium.gyrotropic(1.9, (0.1, 0.2, 0.3)))):
        def film(k0):
            return solve_anisotropic_films([1.2, medium, 1.5], [inf, 340.0, inf], 2 * np.pi / k0, np.arcsin(Kx / (1.2 * k0)), 0.3)  # noqa: B023

        def faces(k0):
            s = film(k0)                                                                                   # noqa: B023
            return np.swapaxes([s.field(z, jones) for z in (0.0, 340.0)], 0, 1)
        flow = _outflow(faces(K0), _derivative(faces), np.array([[0, 0, -1.0], [0, 0, 1.0]])).sum()
        rows.append(row(f"lossless {name} film, elliptical light at 29 degrees", "|energy / variation theorem - 1|",
                        abs(film(K0).energy_by_region(jones)[0] * 340 * 2 * 1.44 / flow - 1), 1e-9))
    R, phi = 110.0, np.arange(48) * 2 * np.pi / 48
    normals = np.stack([np.cos(phi), np.sin(phi), 0 * phi], -1)
    for name, medium in (("wire crystal", Medium.uniaxial(1.5, 2.0)), ("chiral", CHIRAL), ("rolled crystal", Medium.uniaxial(1.5, 2.0, tilt=np.pi / 2))):
        def cylinder(k0):
            return solve_anisotropic_cylinder([R], [medium, 1.2], 2 * np.pi / k0, beta=0.5 * K0, m_max=12)       # noqa: B023

        def side(k0):
            return np.array(cylinder(k0).field(R * (1 - 1e-12) * normals, "helicity+"))                   # noqa: B023
        flow = _outflow(side(K0), _derivative(side), normals).sum() * 2 * np.pi * R / 48
        rows.append(row(f"lossless {name} cylinder, oblique", "|energy / variation theorem - 1|",
                        abs(cylinder(K0).energy_by_region("helicity+")[0] * np.pi * R**2 * 2 * 1.44 / flow - 1), 1e-9))
    cos, w = np.polynomial.legendre.leggauss(30)
    sin = np.sqrt(1 - cos**2)[:, None]
    normals = np.stack([sin * np.cos(phi), sin * np.sin(phi), cos[:, None] * np.ones(48)], -1).reshape(-1, 3)
    for name, medium in (("radially uniaxial", Medium.uniaxial(1.7, 1.5)), ("chiral", CHIRAL)):
        def sphere(k0):
            return solve_anisotropic_sphere([R], [medium, 1.2], 2 * np.pi / k0, l_max=12)                  # noqa: B023

        def surface(k0):
            return np.array(sphere(k0).field(R * (1 - 1e-12) * normals, (np.sqrt(0.5), 1j * np.sqrt(0.5))))         # noqa: B023
        flow = (w @ _outflow(surface(K0), _derivative(surface), normals).reshape(30, 48)).sum() * 2 * np.pi / 48 * R**2
        rows.append(row(f"lossless {name} sphere, helicity +1", "|energy / variation theorem - 1|",
                        abs(sphere(K0).energy_by_region()[0, 0] * 4 / 3 * np.pi * R**3 * 2 * 1.44 / flow - 1), 1e-9))
    return rows


def level_shift():
    eps, distance, lam = 4 + 0.5j, 0.25, 1000.0
    rates = AnisotropicFilmSource([1.0, np.sqrt(eps), 1.5], [inf, 60.0, inf], lam, 0, -distance).rates(1e-6)
    static = -3 / (16 * (2 * np.pi / lam * distance) ** 3) * ((eps - 1) / (eps + 1)).real
    return [row("dipoles lambda/4000 above an absorbing film", "max |shift / static image - 1|, normal and parallel",
                max(abs(rates.rate([0, 0, 1], channel="shift") / static - 1), abs(rates.rate([1, 0, 0], channel="shift") * 2 / static - 1)), 1e-4)]


def casimir_polder_potentials():
    hbar, c, rows = 1.054571817e-34, 2.99792458e17, []
    static = lambda xi: 1.0                                                                       # noqa: E731
    mirror = casimir_polder_films([inf, inf], lambda xi: [1.0, 1e8], 0, -1e4, static, xi_range=(1e6, 1e17)).energy[0]
    rows.append(row("atom 10 um from a mirror", "|U / (-3 hbar c alpha/(8 pi z^4)) - 1|", abs(mirror / (-3 * hbar * c / (8 * np.pi * 1e16)) - 1), 1e-6))
    w0, z = 1e16, 1e-3
    alpha = lambda xi: 1 / (1 + (xi / w0) ** 2)                                                   # noqa: E731
    for eps_o, eps_e in ((4.0, 4.0), (3.0, 5.0)):
        g = np.sqrt(eps_o * eps_e)
        U = casimir_polder_films([inf, 200.0, inf], lambda xi: [1.0, Medium.uniaxial(eps_o**0.5, eps_e**0.5), 1.5], 0, -z, alpha,   # noqa: B023
                                 xi_range=(1e9, 1e21)).energy[0]
        rows.append(row(f"van der Waals limit, eps_o = {eps_o:g}, eps_e = {eps_e:g}", "|U / static limit - 1|",
                        abs(U / (-hbar / (4 * np.pi * z**3) * (g - 1) / (g + 1) * np.pi / 2 * w0) - 1), 1e-4))
    coat, core = (lambda xi: 1 + 2 / (1 + (xi / 1.5e16) ** 2)), (lambda xi: 1 + 8 / (1 + (xi / 8e15) ** 2))
    film = casimir_polder_films([inf, 20.0, inf], lambda xi: [1.0, np.sqrt(coat(xi)), np.sqrt(core(xi))], 0, -30.0, alpha, xi_range=(1e12, 1e18))
    a, b = (casimir_polder([R - 20, R], lambda xi: [core(xi), coat(xi), 1.0], [R + 30], alpha, xi_range=(1e12, 1e18), nodes=48).energy[0] for R in (2000.0, 4000.0))
    rows.append(row("30 nm above a coated half-space, spheres of R = 2, 4 um", "|sphere extrapolated in 1/R / film - 1|", abs((2 * b - a) / film.energy[0] - 1), 5e-4))
    one = casimir_polder_films([inf, 100.0, inf], lambda xi: [2.0, 1.0, 3.0], 1, 30.0, alpha).energy[0]
    other = casimir_polder_films([inf, 100.0, inf], lambda xi: [3.0, 1.0, 2.0], 1, 70.0, alpha).energy[0]
    rows.append(row("atom in a gap, the stack reversed", "|U / U reversed - 1|", abs(one / other - 1), 1e-12))
    return rows


CHECKS = (spheres, closed_forms, thin_films, sources_beside_sheets, stored_energy, level_shift, casimir_polder_potentials)

if __name__ == "__main__":
    report("Sheets, Feibelman surfaces, stored energy, level shifts and Casimir-Polder potentials in every geometry",
           "Generated by `python benchmarks/interface_checks.py`; `tests/test_interfaces.py` asserts every row.",
           [r for check in CHECKS for r in check()])
