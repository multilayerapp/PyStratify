"""Point sources in films of general media (`pystratify.anisotropic_emission`) against independent routes.

    python benchmarks/anisotropic_emission_checks.py        # prints ANISOTROPIC_EMISSION_CHECKS.md

What this script checks (lengths in nm, powers in units of the source's in its infinite medium):

* **isotropic stacks**: every channel (total, both escapes, guided, absorbed) and both source types against
  `planar_emission.FilmSource`: half-space, waveguide, metal film, OLED;
* **energy**: in absorbing crystal, chiral and gyrotropic stacks the total rate, from the field scattered back to the
  source, against escape + absorption, from Poynting fluxes; as 6 x 6 matrices, so every electric, magnetic and
  chiral source is covered;
* **reciprocity**: the pattern of an elliptical chiral source (p and m) against the field that a plane wave from the
  direction of observation has at the source in the stack of transposed media, from `solve_anisotropic_films.field`;
* **the integral of the pattern** over each hemisphere against the escape of the rates;
* **the guided power** of a lossless crystal waveguide, from a contour that encloses its modes, against the absorption
  of the same waveguide with a vanishing loss, which light of the guided modes ends in;
* **the static limit** near a crystal surface: P/P_0 - 1 -> 3/(8 (kd)^3) Im r for a dipole along the normal, with
  r = (beta - 1)/(beta + 1), beta = sqrt(eps_z eps_x) for the axis along the normal, and averaged over the azimuth
  with eps(phi) for an axis in the surface (hyperbolic crystals included);
* **helicity**: a dipole rotating in the plane sends opposite helicities up and down; p = -i m sends one helicity
  everywhere; both against `dipole_far_field`, the spheres' independent convention.

``tests/test_anisotropic_emission.py`` asserts every row.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from numpy import inf

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from checks import flag, report, row  # noqa: E402
from pystratify import dipole_far_field, solve_anisotropic_films  # noqa: E402
from pystratify.anisotropic import Medium  # noqa: E402
from pystratify.anisotropic_emission import AnisotropicFilmSource  # noqa: E402
from pystratify.planar_emission import FilmSource  # noqa: E402

CHANNELS = ("total", "upper", "lower", "guided", "absorbed")
CRYSTAL = Medium(Medium.biaxial(1.5, 1.7, 1.9, twist=0.4, tilt=0.8, azimuth=0.3).eps + 0.05j * np.eye(3))
GYROTROPIC = Medium.gyrotropic(0.3 + 2.5j, [0.3, 0.2, 0.4])
CHIRAL = Medium.isotropic(1.6 + 0.02j, kappa=0.05 + 0.01j, mu=1.2 + 0.02j)
TELLEGEN = Medium(CRYSTAL.eps, 1.1 * np.eye(3), 0.2 * np.eye(3) + 0.1j * np.diag([1, 2, 0]), 0.2 * np.eye(3) - 0.1j * np.diag([1, 2, 0]))


def isotropic_stacks():
    cases = {
        "above glass": ([1, 1.5], [inf, inf], 0, -50.0),
        "in a waveguide": ([1, 2.0, 1.45], [inf, 300, inf], 1, 120.0),
        "above a waveguide": ([1, 2.0, 1.45], [inf, 300, inf], 0, -40.0),
        "on a silver film": ([1, 0.05 + 4j, 1.5], [inf, 30, inf], 0, -20.0),
        "in an OLED": ([1, 1.9, 1.7, 0.13 + 3.2j, 1.5], [inf, 100, 80, 100, inf], 2, 40.0),
    }
    rows = []
    for name, (n, d, layer, depth) in cases.items():
        rates = AnisotropicFilmSource(n, d, 550.0, layer, depth).rates(1e-8)
        worst = 0.0
        for k, kind in enumerate(("electric", "magnetic")):
            film = FilmSource(n, d, 550.0, layer, depth, kind).rates(1e-8, 20000)
            for channel in CHANNELS:
                for axis, orientation in ((0, 1), (1, 1), (2, 0)):
                    moment = [np.zeros(3), np.zeros(3)]
                    moment[k][axis] = 1
                    worst = max(worst, abs(rates.rate(*moment, channel) - getattr(film, channel)[orientation]))
        rows.append(row(f"dipole {name}, electric and magnetic", "max |channel - FilmSource|, 5 channels, 3 axes", worst, 1e-8))
    return rows


def energy():
    stacks = {
        "above a tilted absorbing biaxial film on glass": ([1, CRYSTAL, 1.5], [inf, 200, inf], 0, -60.0),
        "above an absorbing chiral magnetic film on glass": ([1, CHIRAL, 1.5], [inf, 200, inf], 0, -60.0),
        "between a gyrotropic metal and a crystal": ([1, GYROTROPIC, 1.6, CRYSTAL, 1.5], [inf, 20, 120, 150, inf], 2, 50.0),
        "above a nonreciprocal magnetoelectric crystal": ([1, TELLEGEN, 1.5], [inf, 150, inf], 0, -70.0),
    }
    rows = []
    for name, (media, d, layer, depth) in stacks.items():
        rates = AnisotropicFilmSource(media, d, 600.0, layer, depth).rates(1e-5)
        rows.append(row(f"dipoles {name}", "max |total - escape - absorption| of the 6 x 6 matrices", rates.balance_error, 1e-10))
        rows.append(flag(f"dipoles {name}", "converged", rates.converged))
    return rows


def _transposed(medium):
    return Medium(medium.eps.T, medium.mu.T, -medium.zeta.T, -medium.xi.T)


def reciprocity():
    media, d = [Medium.isotropic(1.0), GYROTROPIC, Medium.isotropic(1.6), TELLEGEN, Medium.isotropic(1.45)], [inf, 15.0, 120.0, 150.0, inf]
    layer, depth, lam = 2, 50.0, 600.0
    source = AnisotropicFilmSource(media, d, lam, layer, depth)
    p, m = np.array([0.3, 0.5j, 0.8]), np.array([0.2j, 0.4, -0.3])
    norm = np.sum(np.abs(p) ** 2) + 1.6**2 * np.sum(np.abs(m) ** 2)
    turn = np.diag([1.0, -1.0, -1.0])                                          # about x, to send light from below
    worst = 0.0
    for theta in (0.2, 1.0, 1.4, 1.8, 2.5, 3.0):
        for phi in (0.3, 2.0, 4.4):
            upper = theta < np.pi / 2
            # the wave comes from the observer, so it travels along -k: azimuth phi + pi
            if upper:
                s = solve_anisotropic_films([_transposed(v) for v in media], d, lam, theta, phi + np.pi)
                where, back, nh = d[1] + depth, np.eye(3), 1.0
            else:
                s = solve_anisotropic_films([_transposed(v).rotated(turn) for v in media[::-1]], d[::-1], lam, np.pi - theta, -(phi + np.pi))
                where, back, nh = d[3] + d[2] - depth, turn, 1.45
            power = 0.0
            for jones in np.eye(2):
                E, H = s.field(where, jones)
                power += abs(p @ back @ E - m @ back @ H) ** 2
            expected = 3 / (8 * np.pi) * nh / 1.6 * power / norm
            worst = max(worst, abs(source.pattern(theta, phi, p, m).sum() - expected) / expected)
    return [row("chiral elliptical source between a gyrotropic metal and a Tellegen crystal, 18 directions",
                "max relative |pattern - |p.E - m.H|^2 of the reciprocal plane wave|", worst, 1e-10)]


def pattern_integral():
    media, d = [1, GYROTROPIC, 1.6, CRYSTAL, 1.5], [inf, 15, 120, 150, inf]
    source = AnisotropicFilmSource(media, d, 600.0, 2, 50.0)
    rates = source.rates(1e-7)
    p, m = np.array([0.3, 0.5j, 0.8]), np.array([0.2j, 0.4, -0.3])
    x, w = np.polynomial.legendre.leggauss(24)
    phi = 2 * np.pi * np.arange(64) / 64
    rows = []
    for name, start in (("upper", 0.0), ("lower", np.pi / 2)):
        # below, the pattern has a kink where the wave becomes evanescent in the incident medium
        edges = [0.0, np.pi / 2] if name == "upper" else [0.0, np.pi - np.arcsin(1 / 1.5) - np.pi / 2, np.pi / 2]
        total = 0.0
        for a, b in zip(edges[:-1], edges[1:]):
            t = (np.pi / 2) * (x + 1) / 2
            theta = start + a + (b - a) * np.sin(t) ** 2
            weight = w * np.pi / 4 * (b - a) * np.sin(2 * t) * np.sin(theta) * 2 * np.pi / phi.size
            total += np.sum(weight[:, None] * source.pattern(theta[:, None], phi, p, m).sum(-1))
        rows.append(row(f"chiral elliptical source between a gyrotropic metal and a crystal, {name} side",
                        "|integral of the pattern - escape|", abs(total - rates.rate(p, m, name)), 1e-7))
    return rows


def guided_power():
    crystal = Medium.biaxial(1.7, 1.9, 2.2, tilt=0.6, azimuth=0.5)
    lossless = AnisotropicFilmSource([1, crystal, 1.45], [inf, 250, inf], 600.0, 0, -50.0).rates(1e-6)
    difference = []
    for loss in (4e-3, 2e-3):
        absorbing = Medium(crystal.eps + 1j * loss * np.eye(3))
        r = AnisotropicFilmSource([1, absorbing, 1.45], [inf, 250, inf], 600.0, 0, -50.0).rates(1e-6, 400000)
        difference.append(r.absorbed - lossless.guided)
    worst = float(np.max(np.abs(2 * difference[1] - difference[0])))
    return [row("dipoles above a tilted biaxial waveguide", "max |guided - absorption extrapolated to zero loss|, 6 x 6", worst, 2e-4),
            row("the same", "guided power of a normal dipole", lossless.rate([0, 0, 1], channel="guided"), 0.1, ">")]


def static_limit():
    lam, rows = 1000.0, []
    for name, eps_x, eps_z in (("elliptic", 4 + 0.5j, 2.5 + 0.2j), ("type I hyperbolic", 4 + 0.3j, -3 + 0.4j), ("type II hyperbolic", -3 + 0.4j, 4 + 0.3j)):
        for tilt, orientation in ((0.0, "along the normal"), (np.pi / 2, "in the surface")):
            crystal = Medium.uniaxial(np.sqrt(eps_x), np.sqrt(eps_z), tilt=tilt)
            phi = 2 * np.pi * np.arange(1024) / 1024
            if tilt == 0:
                beta = np.sqrt(eps_x) * np.sqrt(eps_z) * np.ones_like(phi)
            else:
                beta = np.sqrt(eps_x) * np.sqrt(eps_z * np.cos(phi) ** 2 + eps_x * np.sin(phi) ** 2)
            r = (beta - 1) / (beta + 1)
            d = 0.25                    # an absorbing film far thicker than d stands for the half-space
            rates = AnisotropicFilmSource([1, crystal, 1.5], [inf, 60.0, inf], lam, 0, -d).rates(1e-5, 400000)
            ours = np.array([rates.rate(e) for e in np.eye(3)])
            static = np.array([np.mean(r.imag * np.cos(phi) ** 2), np.mean(r.imag * np.sin(phi) ** 2), np.mean(r.imag)])
            static *= 3 / (8 * (2 * np.pi / lam * d) ** 3)
            rows.append(row(f"{name} crystal, axis {orientation}, d = lambda/4000", "max |P / static limit - 1|, 3 axes", np.max(np.abs(ours / static - 1)), 1e-4))
    return rows


def helicity():
    glass = AnisotropicFilmSource([1.3, 1.3], [inf, inf], 600.0, 0, -100.0)
    up, down = glass.pattern(0.0, 0.0, [1, 1j, 0]), glass.pattern(np.pi, 0.0, [1, 1j, 0])
    theta, phi = np.linspace(0.1, 3.0, 7), 0.7
    p, m = np.array([0.3, 0.5j, 0.8]), np.array([0.2j, 0.4, -0.3])
    ours = glass.pattern(theta, phi, p, m)
    # the spheres' z axis is ours reversed (z points down here): turn the source about x, phi -> -phi
    turn = np.diag([1.0, -1.0, -1.0])
    far = dipole_far_field([50.0], [1.3, 1.3], 600.0, [0, 0, 200.0], turn @ p, theta, -phi, magnetic_moment=turn @ m)
    reference = np.stack(far.helicity_intensity, -1) / far.reference
    dual = glass.pattern(theta, phi, [0.4, 0.2, 0.5j], np.array([0.4, 0.2, 0.5j]) * 1j / 1.3)
    rows = [row("dipole rotating from x to y (z down), light along +z", "helicity -1 / total", down[1] / down.sum(), 1e-14),
            row("the same, light along -z", "helicity +1 / total", up[0] / up.sum(), 1e-14),
            row("dual source |p| = Y |m|, m = i p / Y", "smaller helicity / total, 7 directions", float(np.max(dual.min(-1) / dual.sum(-1))), 1e-14)]
    rows.append(row("elliptical p + m in a homogeneous medium", "max |pattern by helicity - dipole_far_field|", np.max(np.abs(ours - reference)), 1e-10))
    return rows


CHECKS = (isotropic_stacks, energy, reciprocity, pattern_integral, guided_power, static_limit, helicity)

if __name__ == "__main__":
    report("Point sources in films of general media: FilmSource, energy, reciprocity, the static limit, helicity",
           "Generated by `python benchmarks/anisotropic_emission_checks.py`; `tests/test_anisotropic_emission.py` asserts every row.",
           [r for check in CHECKS for r in check()])
