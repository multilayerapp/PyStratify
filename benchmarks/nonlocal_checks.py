"""Hydrodynamic (nonlocal) metals against published results, another code and closed forms, in every geometry.

    python benchmarks/nonlocal_checks.py         # prints NONLOCAL_CHECKS.md; the rows of PyMoosh need that package

The model: a hydrodynamic electron gas with a hard wall, n.J = 0 where it meets a dielectric, with the diffusion of
GNOR where the row says so (:mod:`pystratify.hydrodynamic`). The tests of the five solvers (`tests/test_nonlocal_*.py`)
hold them to an extended-precision global matrix; this script asks whether the model is the one the literature uses.

* **Published numbers**, stated in a text, or read from a figure where the row says "figure" (the limit is then the reading):
  a gold wire (Raza et al., Phys. Rev. B 84, 121412(R) (2011); Toscano et al., Opt. Express 20, 4176 (2012); Yan et al.,
  Phys. Rev. B 88, 155414 (2013)); a Drude sphere (Christensen et al., ACS Nano 8, 1745 (2014); Raza et al., J. Phys.:
  Condens. Matter 27, 183204 (2015)); standing waves of a film (Melnyk & Harrison, Phys. Rev. B 2, 835 (1970)); a silver
  nanoshell and a 40-shell onion with GNOR (Dong et al., J. Phys. D 50, 495302 (2017)).
* **PyMoosh** (`PyMoosh.non_local`, scattering matrices of films with separated nonlocal layers): complex r, and T from its
  t, the ratio of the magnetic fields. (Its own T indexes the permittivities twice where the layer types are not 0, 1, 2,
  ... in order, and then divides by another layer's.)
* **Emitters**: above a half-space the rate is the Sommerfeld integral over the closed-form r_p of a hydrodynamic metal.
  A dipole much closer to a sphere or wire than the wavelength feels the static response, which has a closed form too. Its boundary answers a potential varying as h(s) (exp(q s), r^l or I_m(b r)) like a local
  one of permittivity

      eps_eff = eps_T / (1 + (h'/h) / (g'/g) (eps_T - eps_b)/eps_b),

  g the longitudinal solution of the same symmetry (exp(kappa s), i_l(kappa r), I_m(kappa r)): from n.J = 0 and the
  continuity of the potential and of D_n (for the sphere, David & Garcia de Abajo, J. Phys. Chem. C 115, 19470 (2011)).
  The rates are then one integral or sum. What they leave out is retardation, of the order (k0 R)^2: the check shrinks
  every length of the problem, v_F/c included, tenfold against the wavelength, which leaves the static problem as it is.

``tests/test_nonlocal_checks.py`` asserts every row.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from numpy import inf
from scipy.integrate import quad
from scipy.special import ive, kve, spherical_in

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from checks import report, row  # noqa: E402
from pystratify import (  # noqa: E402
    Hydrodynamic, PointDipole, Problem, cross_sections, cross_widths, solve, solve_nonlocal_cylinder, solve_nonlocal_film,
    solve_nonlocal_sphere, solve_problem)
from pystratify.hydrodynamic import HC_EV_NM as HC  # noqa: E402

GOLD = Hydrodynamic.from_ev(8.812, 0.0752, 1.39e6)
C_HBAR = 197.3269804                                                   # eV nm


def beta(metal):
    """hbar beta in eV nm."""
    return C_HBAR * np.sqrt(metal.beta_squared(500.0).real)


def _peak(function, low, high, points=41, rounds=3):
    """The highest maximum of ``function`` (of an array) in (low, high): grids refined around it."""
    for _ in range(rounds):
        x = np.linspace(low, high, points)
        y = function(x)
        i = int(np.clip(np.argmax(y), 1, points - 2))
        low, high = x[i - 1], x[i + 1]
    a, b = y[i + 1] - y[i - 1], y[i + 1] - 2 * y[i] + y[i - 1]
    return float(x[i] - (x[1] - x[0]) * a / (2 * b)), float(y[i])


def wire(radius, energies, nonlocal_, order=None):
    """Extinction efficiency of a gold wire in air, E across the axis; ``order``: of the orders +-m alone."""
    out = []
    for lam in HC / np.atleast_1d(energies):
        n = [complex(GOLD.transverse_index(lam)), 1.0]
        s = solve_nonlocal_cylinder([radius], n, lam, {0: GOLD} if nonlocal_ else {}, beta=0.0, m_max=12 if radius > 5 else 6)
        if order is None:
            out.append(cross_widths(s, "axial-magnetic")["efficiency_extinction"])
        else:
            out.append(-lam / (np.pi * radius) * np.sum(s.t[np.abs(s.orders) == order, 1, 1].real))
    return np.array(out)


def wires():
    rows = []
    for name, on, published in (("local", False, 6.20), ("nonlocal", True, 6.39)):
        energy = _peak(lambda e: wire(2.0, e, on), 6.0, 6.6, 13)[0]                                    # noqa: B023
        rows.append(row(f"gold wire of 2 nm, {name} (Toscano 2012: {published} eV)", "|resonance - published| (eV)", abs(energy - published), 0.015))
    plasmon = _peak(lambda e: wire(2.0, e, True, 2), 1.17 * 8.812, 1.22 * 8.812, 13)[0] / 8.812
    rows.append(row("the same, confined bulk plasmon of the quadrupole (Raza 2011: 1.1963 omega_p)", "|resonance - published| (omega_p)", abs(plasmon - 1.1963), 0.002))
    for radius, published in ((2.0, 0.03), (10.0, 0.006)):
        a, b = (_peak(lambda e: wire(radius, e, on, 1), 5.8, 6.6, 13)[0] for on in (False, True))      # noqa: B023
        rows.append(row(f"blue shift of the dipole, gold wire of {radius:g} nm (Yan 2013: about {published:.1%})", "|relative shift - published|", abs((b - a) / a - published), 0.0005))
    energies = np.linspace(1.5, 12.0, 106)
    a, b = (wire(25.0, energies, on) for on in (False, True))
    rows.append(row("gold wire of 25 nm, 1.5-12 eV (Toscano 2012: 7%)", "|largest relative change by nonlocality - published|", abs(np.max(np.abs(b / a - 1)) - 0.07), 0.01))
    return rows


def spheres():
    rows, metal, radius = [], Hydrodynamic.from_ev(10.0, 0.1, 1.494e6), 2.5
    for l, published in ((1, 5.989), (2, 6.698), (3, 7.074)):
        def t(energies):
            lam = HC / energies
            n = np.stack([metal.transverse_index(lam), np.ones_like(lam)], 1)
            return np.abs(solve_nonlocal_sphere([radius], n, lam, {0: metal}, l_max=4).solution.t[0, :, l - 1])      # noqa: B023
        first = 10 / np.sqrt(1 + (l + 1) / l) + np.sqrt(l * (l + 1)) * beta(metal) / (2 * radius)
        rows.append(row(f"Drude sphere of 2.5 nm, l = {l} (Christensen 2014, first order in 1/R: {published} eV)", "|their formula, our beta - published| (eV)", abs(first - published), 0.001))
        # the formula leaves out (l beta/(omega R))^2 of the frequency
        rows.append(row("the same", "|resonance - first order| (eV)", abs(_peak(t, published - 0.3, published + 0.3)[0] - first), first * (l * beta(metal) / (first * radius)) ** 2))
    return rows


def films():
    metal, rows = Hydrodynamic.from_ev(5.89, 0.01, 1.05e6), []

    def absorptance(energies):
        return np.array([solve_nonlocal_film([1.0, complex(metal.transverse_index(HC / e)), 1.0], [inf, 1.0, inf], HC / e, {1: metal}, np.pi / 4)["A_p"] for e in energies])
    for order in (1, 3):
        expected = np.sqrt(5.89**2 + (beta(metal) * order * np.pi) ** 2)
        rows.append(row(f"standing wave {order} in 1 nm of sodium (Melnyk & Harrison 1970: {expected:.3f} eV)", "|absorption peak - published formula| (eV)",
                        abs(_peak(absorptance, expected - 0.05, expected + 0.05)[0] - expected), 0.001))
    return rows


def _shells(radii, regions, diffusion):
    """Extinction and scattering efficiencies of silver shells in silica in water; ``diffusion`` None: local."""
    metal = Hydrodynamic.from_ev(9.17, 0.025, 1.39e6, diffusion=diffusion or 0.0)

    def efficiencies(lam, which):
        n = np.full((lam.size, len(radii) + 1), 1.5, complex)
        n[:, regions], n[:, -1] = metal.transverse_index(lam, 3.8)[:, None], 1.33
        if diffusion is None:
            solution = solve(radii, n, lam, l_max=8)
        else:
            solution = solve_nonlocal_sphere(radii, n, lam, dict.fromkeys(regions, metal), l_max=8).solution
        # their prefactor holds the wavenumber of vacuum: 1.33^2 times the efficiency
        return 1.33**2 * getattr(cross_sections(solution), which) / (np.pi * radii[-1] ** 2)
    return efficiencies


def nanoshells():
    rows, models = [], {"local": None, "hydrodynamic": 0.0, "GNOR": 9.62e-4}
    for (name, diffusion), peak, height, dip in zip(models.items(), (1807, 1803, 1803), (23.5, 23.5, 22.0), (572, 566, 563)):
        q = _shells([29.5, 30.0], [1], diffusion)
        at, top = _peak(lambda x: np.ravel(q(x, "ext")), 1780, 1830)                                  # noqa: B023
        rows.append(row(f"silica core, 0.5 nm of silver, {name} (Dong 2017, figure 3: {peak} nm)", "|extinction peak - published| (nm)", abs(at - peak), 2))
        rows.append(row("the same", f"|its height / {height} - 1|", abs(top / height - 1), 0.02))
        rows.append(row(f"the same (figure 3: {dip} nm)", "|dip of the scattering - published| (nm)", abs(_peak(lambda x: -np.ravel(q(x, "sca")), 540, 600)[0] - dip), 2))   # noqa: B023
    radii, regions = [10.5 + 0.5 * k for k in range(40)], list(range(1, 40, 2))
    for name, peak in (("local", 1030), ("hydrodynamic", 920), ("GNOR", 900)):
        q = _shells(radii, regions, models[name])
        rows.append(row(f"onion of 40 shells of 0.5 nm, {name} (Dong 2017, figure 4: {peak} nm)", "|extinction peak - published| (nm)",
                        abs(_peak(lambda x: np.ravel(q(x, "ext")), peak - 60, peak + 60, 25, 2)[0] - peak), 15))           # noqa: B023
    return rows


def pymoosh():
    """Complex r and t of films whose nonlocal layers do not touch."""
    import contextlib
    import io

    from PyMoosh.non_local import NLcoefficient, NLMaterial, NLStructure
    rows, metal = [], Hydrodynamic.from_ev(9.17, 0.025, 1.39e6)

    def model(lam):
        free = -metal.free_susceptibility(lam)
        return metal.beta_squared(lam).real, 2.8, complex(free), 2 * np.pi / metal.plasma_wavelength
    for name, layers, d in (("3 nm of silver on glass", [0, 2, 1], [3.0]), ("silver of 2, 5 and 1 nm in glass", [0, 2, 1, 2, 1, 2, 1], [2.0, 4.0, 5.0, 3.0, 1.0])):
        worst = 0.0
        for lam in (200.0, 330.0, 500.0):
            index = [1.0, 1.5, complex(metal.transverse_index(lam, 3.8))]
            for angle in (0.2, 1.0):
                with contextlib.redirect_stdout(io.StringIO()):
                    s = NLStructure([1.0, 2.25, NLMaterial(model)], layers, [0.0, *d, 0.0], verbose=False)
                    r, t, R, T = NLcoefficient(s, lam, angle, 1)
                ours = solve_nonlocal_film([index[j] for j in layers], [inf, *d, inf], lam, dict.fromkeys(np.flatnonzero(np.array(layers) == 2).tolist(), metal), angle)
                T = abs(t) ** 2 * np.sqrt(1 - np.sin(angle) ** 2 / 2.25) / 1.5 / np.cos(angle)
                worst = max(worst, abs(ours["r_p"] - r), abs(ours["R_p"] - R), abs(ours["T_p"] - T))
        rows.append(row(f"{name}, 200-500 nm, 11 and 57 degrees", "max |r, R, T - PyMoosh|", worst, 1e-11))
    return rows


# --------------------------------------------------------------------------- emitters
SILVER, LAM = Hydrodynamic.from_ev(9.0, 0.07, 1.39e6), HC / 3.0
EPS_T, EPS_B = complex(SILVER.transverse_index(LAM, 4.5)) ** 2, 4.5
K0, K_L = 2 * np.pi / LAM, complex(SILVER.longitudinal_wavenumber(LAM, EPS_T))


def plane_rate(gap):
    """Dipole along the normal: r_p of the half-space with a = q^2/kappa (eps_T - eps_b)/eps_b in the magnetic balance."""
    def integrand(q, k):
        k1, k2 = 1j * np.sqrt(q**2 - K0**2 + 0j) if q > K0 else np.sqrt(K0**2 - q**2), 1j * np.sqrt(q**2 - EPS_T * K0**2)
        x = (k2 + 1j * q**2 / np.sqrt(q**2 - K_L**2) * (EPS_T - EPS_B) / EPS_B) / (EPS_T * k1)
        return q**3 / K0**3 * np.real((1 - x) / (1 + x) * np.exp(2j * k1 * gap) * k / k1)
    # q = K0 sin t below the light line and K0 cosh t above it
    below = quad(lambda t: integrand(K0 * np.sin(t), K0 * np.cos(t)), 0, np.pi / 2, epsrel=1e-10)[0]
    top = np.arccosh(1 + 25 / (K0 * gap))
    above = quad(lambda t: integrand(K0 * np.cosh(t), K0 * np.sinh(t)), 0, top, epsrel=1e-10, limit=500, points=[0.3, 0.6, 1.0])[0]
    return 1 + 1.5 * (below + above)


def _effective(ratio):
    """eps_eff for ratio = (h'/h)/(g'/g)."""
    return EPS_T / (1 + ratio * (EPS_T - EPS_B) / EPS_B)


def sphere_rate(gap, radius):
    l, x = np.arange(1, 121), complex(-1j * K_L * radius)
    g = np.array([x * spherical_in(j, x, True) / spherical_in(j, x) for j in l])
    eps = _effective(l / g)
    return 1 + 1.5 / K0**3 * np.sum((l + 1) ** 2 * (l * (eps - 1) / (l * eps + l + 1)).imag * (radius / (radius + gap)) ** (2 * l + 1) / (radius + gap) ** 3)


def cylinder_rate(gap, radius, nodes=2000):
    """Radial dipole: 1/|r - r'| = (2/pi) sum_m int_0^inf db cos(b dz) e^(i m dphi) I_m(b r<) K_m(b r>)."""
    t, w = np.polynomial.legendre.leggauss(nodes)                      # in ln b: the wire's plasmons are resonances in b
    low, high = np.log(1e-5 / radius), np.log(20 / gap)
    b = np.exp((low + high + (high - low) * t) / 2)
    w = (high - low) / 2 * b * w
    r, total = radius + gap, 0.0
    slope = lambda f, sign, m, x: sign * (f(m - 1, x) + f(m + 1, x)) / 2                             # noqa: E731
    for m in range(81):
        x, kappa = b * radius, np.sqrt(b**2 - K_L**2)
        tiny = x < 0.02 * m                                            # there I_m = c x^m and K_m = x^-m/(2 m c)
        x_, ratio = np.where(tiny, 1.0, x), b * r / x
        i, k = ive(m, x_), kve(m, x_)
        h = np.where(tiny, m / x, slope(ive, 1, m, x_) / i)
        dk = np.where(tiny, m / x, -slope(kve, -1, m, x_) / k)
        ik = np.where(tiny, 1 / (2 * max(m, 1)), i * k)
        out = np.where(tiny, m / (b * r) * ratio ** (-float(m)), -slope(kve, -1, m, x_ * ratio) / k * np.exp(-b * gap))
        g = kappa / b * slope(ive, 1, m, kappa * radius) / ive(m, kappa * radius)
        eps = _effective(h / g)
        total += (1 if m == 0 else 2) * np.sum(w * b**2 * ik * h * ((eps - 1) / (eps * h + dk)).imag * out**2)
    return 1 + 1.5 / K0**3 * 2 / np.pi * total


def emitters():
    rows, n, fast = [], np.sqrt(EPS_T), 0.1
    small = Hydrodynamic(SILVER.plasma_wavelength, SILVER.damping_wavelength, fast * SILVER.fermi_velocity)
    cases = (("normal dipole above a film of 200 nm", "films", 1.0, SILVER, plane_rate, 1e-5),
             ("radial dipole outside a sphere of 4 nm, light 10 times faster", "spheres", fast, small, lambda g: sphere_rate(g, 4.0), 1e-3),
             ("radial dipole outside a wire of 4 nm, light 10 times faster", "cylinders", fast, small, lambda g: cylinder_rate(g, 4.0), 1e-3))
    for name, geometry, scale, metal, closed, limit in cases:
        error, change, balance = 0.0, inf, 0.0
        film = geometry == "films"
        for gap in (0.5, 1.0, 2.0):
            source = PointDipole(-gap, layer=0) if film else PointDipole(scale * (4 + gap))
            args = (geometry, [inf, 200.0, inf] if film else [4 * scale], [1.0, n, 1.0] if film else [n, 1.0], LAM, source)
            result = solve_problem(Problem(*args, tolerance=1e-5, hydrodynamic={1 if film else 0: metal}))
            local = solve_problem(Problem(*args, tolerance=1e-5))["total"][0]
            excess = (result["total"][0] - 1) * scale**3
            error = max(error, abs(excess / (closed(gap) - 1) - 1))
            change = min(change, abs(local / result["total"][0] - 1))
            balance = max(balance, float(np.max(result["diagnostics"]["balance_error"])))
        rows.append(row(f"{name}, 0.5, 1 and 2 nm from silver", f"max |(rate - 1) / (closed form - 1) - 1|; local theory is off by at least {change:.0%}", error, limit))
        rows.append(row("the same", "|total - escape - absorption| / total", balance, 1e-8))
    return rows


CHECKS = (wires, spheres, films, nanoshells, pymoosh, emitters)

if __name__ == "__main__":
    report("Hydrodynamic (nonlocal) metals: published results, PyMoosh and the static limit of emitters",
           "Generated by `python benchmarks/nonlocal_checks.py`; `tests/test_nonlocal_checks.py` asserts every row.",
           [r for check in CHECKS for r in check()])
