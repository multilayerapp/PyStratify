"""Hydrodynamic films, cylinders and spheres against OpenSANS, an independent S-matrix code.

    python benchmarks/opensans_nonlocal.py       # prints OPENSANS.md; needs GNU Octave and OpenSANS (opensans_octave.py)

OpenSANS (Mystilidis, Zheng & Vandenbosch, Comput. Phys. Commun. 284, 108609 (2023)) solves the model PyStratify's
hydrodynamic solvers solve: n.J = 0 where an electron gas meets a dielectric, and between two gases continuity of n.J
and of (beta^2/omega_p^2) div J, PyStratify's default ``contact="electrochemical"``. It was written independently, in
another basis, and multiplies S-matrices of the interfaces where PyStratify runs a recursion on scaled functions.

**What is compared**: the complex amplitudes before any cross-section is formed, at six wavelengths from 300 to 800 nm.
Films: r and t of both polarisations at 0, 35 and 70 degrees. Cylinders: the 2 x 2 T-matrix of the orders -4..4 at normal
incidence, and 60 and 25 degrees from the axis. Spheres: T of both polarisations, l = 1..4.

**Same input.** Gold, silver and aluminium are OpenSANS's Lorentz-Drude metals: it prints their permittivity, and PyStratify
is given that number and an electron gas with the same omega_p, gamma and v_F, in OpenSANS's rounded constants
(eps_0 = 8.85e-12 makes its c 0.02 % too large, which would otherwise be the largest difference here). A row compares
the longitudinal wavenumbers the two codes then derive.

**Conventions**, read off the field components in both sources, not fitted: both use exp(-i omega t). OpenSANS's N-wave
amplitude b is that of H, a_N = i Z b with Z = 1/n of the host, so T_MN = R_12/(i Z) and T_NM = i Z R_21; the diagonal
elements are the same numbers. Its film t is a ratio of electric fields; PyStratify's p-polarised t is one of magnetic
fields, t_H = t_E n_exit/n_incident.

**Error**: |difference| / |value|, the largest over wavelengths, angles and orders. The off-diagonal elements of the cylinder
are divided by sqrt|T_MM T_NN|, since they pass through zero. Each row also has the change the electron gas makes to
the same quantities, |hydrodynamic/local - 1| at its largest, to show what the agreement is worth; the last row is a control: with the other metal/metal condition the codes differ.

``tests/test_opensans_nonlocal.py`` asserts every row.
"""

from __future__ import annotations

import sys
from functools import lru_cache
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import opensans_octave  # noqa: E402
from checks import report, row  # noqa: E402
from pystratify import Hydrodynamic, solve, solve_cylinder, solve_nonlocal_cylinder, solve_nonlocal_sphere  # noqa: E402
from pystratify.nonlocal_film import film_response  # noqa: E402
from pystratify.planar import coh_tmm  # noqa: E402

WAVELENGTHS = np.array([300.0, 350.0, 420.0, 520.0, 650.0, 800.0])
FILM_ANGLES, AXIS_ANGLES = (0.0, 35.0, 70.0), (90.0, 60.0, 25.0)
ORDERS = 4
C = 1 / np.sqrt(8.85e-12 * 4e-7 * np.pi)  # OpenSANS's speed of light
HC = 6.626007004e-34 * C / 1.602176565e-19 * 1e9  # and its h c, eV nm
GASES = {"Ag": (np.sqrt(0.845) * 9.01, 0.048, 1.39e6), "Au": (np.sqrt(0.760) * 9.03, 0.053, 1.40e6),
         "Al": (np.sqrt(0.523) * 14.98, 0.047, 2.03e6)}  # hbar omega_p sqrt(f_0), hbar gamma_0 (eV), v_F (m/s)

# media in PyStratify's order: films from the incident side, wires and spheres from the core, the host last.
# A metal is hydrodynamic; "Au local" is the same permittivity without its gas.
FILMS = (("silver, 10 nm, in air", (10.0,), (1.0, "Ag", 1.0)),
         ("gold on silver, 5 + 5 nm, glass to air", (5.0, 5.0), (2.25, "Au", "Ag", 1.0)),
         ("gold, glass, silver, 3 + 4 + 6 nm, on glass", (3.0, 4.0, 6.0), (1.0, "Au", 2.25, "Ag", 2.25)),
         ("gold and aluminium, 5 + 5 nm, on bulk silver", (5.0, 5.0), (1.0, "Au", "Al", "Ag")),
         ("local gold on silver, 5 + 5 nm, in air", (5.0, 5.0), (1.0, "Au local", "Ag", 1.0)))
ROUND = (("gold, 5 nm, in air", (5.0,), ("Au", 1.0)),
         ("silver, 10 nm, in water", (10.0,), ("Ag", 1.77)),
         ("gold in glass, 5/15 nm, in air", (5.0, 15.0), ("Au", 5.0, 1.0)),
         ("glass in silver, 8/10 nm, in water", (8.0, 10.0), (2.25, "Ag", 1.77)),
         ("gold in silver, 5/8 nm, in air", (5.0, 8.0), ("Au", "Ag", 1.0)),
         ("aluminium, gold, glass, silver, 3/5/7/9 nm, in air", (3.0, 5.0, 7.0, 9.0), ("Al", "Au", 2.25, "Ag", 1.0)),
         ("local gold in silver, 5/8 nm, in air", (5.0, 8.0), ("Au local", "Ag", 1.0)))


def _octave_case(name, geometry, dims, media):
    """The MATLAB lines of one case. OpenSANS numbers the media from the outside (films: from the top) and lists the
    interfaces from the inside (films: from the bottom, at rising z)."""
    outward = media[::-1] if geometry == "planar" else media
    M = len(media)
    cells = [f"materialconst( {m}, enei )" if not isinstance(m, str) else f"materialnlocal( '{m[:2]}', enei, 'LD' )"
             for m in outward[::-1]]
    gas = [int(m in GASES) for m in outward]
    inout = "; ".join(f"{M - j}, {M - j - 1}" for j in range(M - 1))
    local = "; ".join(f"{gas[j]}, {gas[j + 1]}" for j in range(M - 1))
    where = -np.cumsum((0.0,) + tuple(dims))[::-1] if geometry == "planar" else dims
    angles = {"planar": FILM_ANGLES, "cylindrical": AXIS_ANGLES, "spherical": (0.0,)}[geometry]
    head = (f"p = multiIF( {np.array2string(np.asarray(where), separator=',')}, {{ {', '.join(cells)} }}, [ {inout} ], [ {local} ] );\n"
            f"theta = [ {', '.join(map(repr, angles))} ] * pi / 180;  ndir = {len(angles)};\n")
    if geometry == "planar":
        return head + "".join(
            "[ kx, ky ] = drtpwinc( p, theta, 0 * theta, 'top', 'planar' );\n"
            f"[ r, t ] = multilayer( kx, ky, p, 'top', '{pol}', 'planar' );\n"
            f"show( '{name}|r{pol}', r( 1, 1, :, : ) );  show( '{name}|t{pol}', t( 1, 1, :, : ) );\n" for pol in ("TE", "TM"))
    n = "2 * nn + 1" if geometry == "cylindrical" else "nn * ( nn + 2 )"
    angle = "theta" if geometry == "cylindrical" else "[]"
    return head + (f"o = ones( {n}, ndir, nenei );\n"
                   f"[ a, b ] = multilayer( o, 0 * o, p, {angle}, [], '{geometry}' );\n"
                   f"show( '{name}|MM', a );  show( '{name}|NM', b );\n"
                   f"[ a, b ] = multilayer( 0 * o, o, p, {angle}, [], '{geometry}' );\n"
                   f"show( '{name}|MN', a );  show( '{name}|NN', b );\n")


@lru_cache(None)
def opensans():
    """Every number OpenSANS contributes, {key: complex array}, from one Octave run."""
    script = [
        f"global nn ndir nenei;  nn = {ORDERS};  enei = {np.array2string(WAVELENGTHS, separator=',')};  nenei = numel( enei );",
        "function show( key, v )\n  printf( '%s', key );  v = v( : );\n"
        "  printf( ' %.17g', [ real( v ), imag( v ) ].' );  printf( '\\n' );\nend"]
    script += [f"m = materialnlocal( '{g}', enei, 'LD' );  show( '{g}|et', m.et );  show( '{g}|kl', m.kl );" for g in GASES]
    for geometry, cases in (("planar", FILMS), ("cylindrical", ROUND), ("spherical", ROUND)):
        script += [_octave_case(f"{geometry}{i}", geometry, dims, media) for i, (_, dims, media) in enumerate(cases)]
    out = {}
    for line in opensans_octave.run("\n".join(script)).splitlines():
        if "|" in line:
            key, *numbers = line.split()
            v = np.array(numbers, float)
            out[key] = v[::2] + 1j * v[1::2]
    return out


def _gas(metal):
    energy, damping, speed = GASES[metal]
    return Hydrodynamic(HC / energy, HC / damping, speed / C)


def _media(media, w):
    """Indices at wavelength number ``w`` and the hydrodynamic regions."""
    n = [np.sqrt(complex(m)) if not isinstance(m, str) else np.sqrt(opensans()[f"{m[:2]}|et"][w]) for m in media]
    return np.array(n), {j: _gas(m) for j, m in enumerate(media) if m in GASES}


def _worst(ours, theirs, scale=None):
    return float(np.max(np.abs(ours - theirs) / np.abs(theirs if scale is None else scale)))


def materials():
    data = opensans()
    return [row("the longitudinal wavenumber of gold, silver and aluminium", "max |k_L / k_L(OpenSANS) - 1|",
                max(_worst(_gas(g).longitudinal_wavenumber(WAVELENGTHS, data[f"{g}|et"]), data[f"{g}|kl"]) for g in GASES), 1e-13)]


def films():
    rows, data = [], opensans()
    for i, (name, dims, media) in enumerate(FILMS):
        shape = (len(WAVELENGTHS), len(FILM_ANGLES))  # MATLAB's order: angle fastest
        theirs = {q: data[f"planar{i}|{q}"].reshape(shape) for q in ("rTE", "tTE", "rTM", "tTM")}
        ours, plain = ({q: np.empty(shape, complex) for q in theirs} for _ in range(2))
        d = np.r_[np.inf, dims, np.inf]
        for w, lam in enumerate(WAVELENGTHS):
            n, gases = _media(media, w)
            for a, angle in enumerate(np.radians(FILM_ANGLES)):
                p = film_response(n, d, lam, 2 * np.pi * n[0].real / lam * np.sin(angle), gases)
                s, local = coh_tmm("s", n, d, angle, lam), coh_tmm("p", n, d, angle, lam)
                ours["rTE"][w, a], ours["tTE"][w, a] = s["r"], s["t"]
                ours["rTM"][w, a], ours["tTM"][w, a] = p.r[0], p.t_h[0] * n[0] / n[-1]
                plain["rTM"][w, a], plain["tTM"][w, a] = local["r"], local["t"]
        change = max(_worst(plain[q], ours[q]) for q in ("rTM", "tTM"))
        rows.append(row(f"film: {name}", f"r and t, s and p; the gas changes those of p by up to {change:.1%}",
                        max(_worst(ours[q], theirs[q]) for q in theirs), LIMIT))
    return rows


def cylinders():
    rows, data = [], opensans()
    for i, (name, radii, media) in enumerate(ROUND):
        shape = (len(WAVELENGTHS), len(AXIS_ANGLES), 2 * ORDERS + 1)
        R = {q: data[f"cylindrical{i}|{q}"].reshape(shape) for q in ("MM", "MN", "NM", "NN")}
        ours, plain = np.empty(shape + (2, 2), complex), np.empty(shape + (2, 2), complex)
        for w, lam in enumerate(WAVELENGTHS):
            n, gases = _media(media, w)
            for a, angle in enumerate(np.radians(AXIS_ANGLES)):
                beta = 2 * np.pi * n[-1].real / lam * np.cos(angle) if AXIS_ANGLES[a] != 90 else 0.0
                ours[w, a] = solve_nonlocal_cylinder(radii, n, lam, gases, beta=beta, m_max=ORDERS).t
                plain[w, a] = solve_cylinder(radii, n, lam, beta=beta, m_max=ORDERS).t
        iZ = 1j / np.sqrt(media[-1])
        theirs = np.stack([np.stack([R["NN"], iZ * R["NM"]], -1), np.stack([R["MN"] / iZ, R["MM"]], -1)], -2)
        diagonal = np.diagonal(theirs, axis1=-2, axis2=-1)
        cross = np.sqrt(np.abs(diagonal[..., 0] * diagonal[..., 1]))
        error = max(_worst(ours[..., 0, 0], theirs[..., 0, 0]), _worst(ours[..., 1, 1], theirs[..., 1, 1]),
                    _worst(ours[..., 0, 1], theirs[..., 0, 1], cross), _worst(ours[..., 1, 0], theirs[..., 1, 0], cross))
        change = max(_worst(plain[..., j, j], ours[..., j, j]) for j in (0, 1))
        rows.append(row(f"cylinder: {name}", f"T-matrix; the gas changes it by up to {change:.1%}", error, LIMIT))
    return rows


def spheres():
    rows, data = [], opensans()
    first = np.array([l * l - 1 for l in range(1, ORDERS + 1)])  # OpenSANS repeats each l for its 2l + 1 values of m
    for i, (name, radii, media) in enumerate(ROUND):
        theirs = np.stack([data[f"spherical{i}|{q}"].reshape(len(WAVELENGTHS), -1)[:, first] for q in ("NN", "MM")])
        ours, plain = np.empty_like(theirs), np.empty_like(theirs)
        for w, lam in enumerate(WAVELENGTHS):
            n, gases = _media(media, w)
            ours[:, w] = np.exp(solve_nonlocal_sphere(radii, n, lam, gases, l_max=ORDERS).solution.log_t[:, 0])
            plain[:, w] = np.exp(solve(radii, n, lam, l_max=ORDERS).log_t[:, 0])
        rows.append(row(f"sphere: {name}", f"T-matrix; the gas changes it by up to {_worst(plain, ours):.1%}",
                        _worst(ours, theirs), LIMIT))
    return rows


def contact():
    """The comparison tells the two metal/metal conditions apart: Boardman's is not the one OpenSANS has."""
    i, w = 4, 1
    _, radii, media = ROUND[i]
    n, gases = _media(media, w)
    theirs = opensans()[f"spherical{i}|NN"].reshape(len(WAVELENGTHS), -1)[w, 0]
    ours = [np.exp(solve_nonlocal_sphere(radii, n, WAVELENGTHS[w], gases, l_max=1, contact=c).solution.log_t[0, 0, 0])
            for c in ("electrochemical", "boardman")]
    return [row("sphere: gold in silver, 350 nm, electric dipole", "|T / T(OpenSANS) - 1|, contact='electrochemical'", _worst(ours[0], theirs), LIMIT),
            row("the same", "|T / T(OpenSANS) - 1|, contact='boardman' (must differ)", _worst(ours[1], theirs), 1e-3, ">=")]


LIMIT = 1e-10
CHECKS = (materials, films, cylinders, spheres, contact)

if __name__ == "__main__":
    report("Hydrodynamic metals against OpenSANS",
           "Generated by `python benchmarks/opensans_nonlocal.py`; `tests/test_opensans_nonlocal.py` asserts every row.",
           [r for check in CHECKS for r in check()])
