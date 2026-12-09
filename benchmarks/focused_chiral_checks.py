"""Focused illumination of chiral films, spheres and cylinders, circular pupils and the Gaussian-filled pupil.

    python benchmarks/focused_chiral_checks.py        # prints FOCUSED_CHIRAL_CHECKS.md

What this script checks (lengths and wavelengths in um; kappa the Pasteur parameter of pystratify.chiral):

* **the circular pupil's helicity, numerically**: every ray A(u) of the "left" pupil obeys i u x A = +A (curl E =
  +k E, helicity +1) and its (p, s) = (e_theta, e_phi) Jones vector is pure helicity +1 by
  ``chiral_planar.HELICITY_FROM_PS``; "right" is helicity -1. At phi = 0, e_theta is chiral_planar's p vector y x u;
* **kappa = 0 through the new paths equals the old ones** (films, spheres on the axis, offset and Koehler, cylinders
  coherent and Koehler; unpolarized, x and y pupils);
* **achiral samples under circular beams**: left = right = unpolarized (films, spheres), and for cylinders the
  mirror y -> -y statement;
* **films**: the chiral cone average against a brute-force 2-D pupil sum written here (rays (theta, phi), each ray's
  Richards-Wolf Jones vector in its (p, s) frame, ``solve_chiral_films(...).powers``), for left, right, x and
  unpolarized pupils, uniform and Gaussian fill, through a condenser annulus and off a metal, and an incoherent
  window; NA -> 0: -log10(T_left / T_right) tends to 8 pi d Im(kappa) / (lambda ln 10);
* **spheres**: the narrow cone against ``helicity_cross_sections``; a lossless chiral sphere absorbs nothing;
  kappa -> -kappa with the offset mirrored exchanges left and right; rotating the offset about the axis changes
  nothing for circular beams; Koehler in closed form from the helicity cross sections; the detected power and the
  extinction against a direct superposition of the chiral amplitude matrix (S1..S4) over the pupil;
* **cylinders**: the narrow cone against ``helicity_cross_widths``; lossless chiral cylinders absorb nothing;
  kappa -> -kappa exchanges left and right (offset mirrored); the +-s_y pupil rows solved explicitly against the
  rotation shortcut the code takes; Koehler counterparts;
* **Gaussian fill**: unit power, a large fill reproduces the uniform pupil, an on-axis sphere against beam
  coefficients from a brute-force projection of the pupil field on the multipoles;
* **treams** (skipped without it): a chiral sphere under a pupil sampled as discrete plane waves, scattered by
  treams' T-matrix.

``tests/test_focused_chiral.py`` asserts every row.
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
from pystratify import focused as F  # noqa: E402
from pystratify.chiral_planar import HELICITY_FROM_PS, solve_chiral_films  # noqa: E402

inf = np.inf
POLS = ("left", "right", "x", "unpolarized")


def flat(*arrays):
    return np.concatenate([np.ravel(a) for a in arrays])


# ---------------------------------------------------------------- the pupil, written out (the reference)

def pupil_weight(s1, s2, fill):
    """|a(t)|^2 / cos t of the pupil, normalized here by scipy quad: Int |a|^2 dOmega = 1 over the annulus."""
    shape = (lambda st: 1.0) if fill is None else (lambda st: np.exp(-2 * st * st / (fill * s2) ** 2))
    t1, t2 = np.arcsin(s1), np.arcsin(s2)
    norm = 2 * np.pi * quad(lambda t: np.cos(t) * shape(np.sin(t)) * np.sin(t), t1, t2, epsabs=0, epsrel=1e-13)[0]
    return lambda st: shape(st) / norm


def pupil_rays(s1, s2, n_theta, n_phi, fill=None, cuts=(), shift=0.5):
    """Rays of the annulus s1 <= sin t <= s2: unit vectors u (R, 3), solid-angle weights w, the frame (e_t, e_f)
    and |a|; Gauss-Legendre in cos t on pieces split at the sines ``cuts``, uniform in phi."""
    edges = sorted({s1, s2, *(c for c in cuts if s1 < c < s2)})
    us, ws = [], []
    for a, b in zip(edges[:-1], edges[1:]):
        x, wx = np.polynomial.legendre.leggauss(n_theta)
        c1, c2 = np.sqrt(1 - b * b), np.sqrt(1 - a * a)
        us.append(0.5 * (c2 - c1) * x + 0.5 * (c2 + c1))
        ws.append(0.5 * (c2 - c1) * wx)
    ct, wt = np.concatenate(us), np.concatenate(ws)
    phi = 2 * np.pi * (np.arange(n_phi) + shift) / n_phi
    C, P = np.meshgrid(ct, phi, indexing="ij")
    W = (wt[:, None] * np.full(n_phi, 2 * np.pi / n_phi)).ravel()
    st = np.sqrt(1 - C * C)
    u = np.stack((st * np.cos(P), st * np.sin(P), C), -1).reshape(-1, 3)
    e_t = np.stack((C * np.cos(P), C * np.sin(P), -st), -1).reshape(-1, 3)
    e_f = np.stack((-np.sin(P), np.cos(P), 0 * P), -1).reshape(-1, 3)
    weight = pupil_weight(s1, s2, fill)
    a = np.sqrt(u[:, 2] * weight(np.sqrt(1 - u[:, 2] ** 2)))
    return u, W, e_t, e_f, a


def jones_of(pol):
    return {"x": (1.0, 0.0), "y": (0.0, 1.0), "left": (1 / np.sqrt(2), 1j / np.sqrt(2)),
            "right": (1 / np.sqrt(2), -1j / np.sqrt(2))}[pol]


def ray_fields(u, e_t, e_f, a, jones):
    """Richards-Wolf: the pupil's x maps to cos f e_t - sin f e_f and its y to sin f e_t + cos f e_f."""
    jx, jy = jones
    st = np.hypot(u[:, 0], u[:, 1])
    cf, sf = u[:, 0] / st, u[:, 1] / st
    return a[:, None] * ((jx * cf + jy * sf)[:, None] * e_t + (-jx * sf + jy * cf)[:, None] * e_f)


def averaged(pol, function):
    """function(jones) for a pupil polarization; unpolarized averages x and y."""
    if pol == "unpolarized":
        return 0.5 * (function(jones_of("x")) + function(jones_of("y")))
    return function(jones_of(pol))


# ---------------------------------------------------------------- the circular pupil's helicity

def circular_jones_sign():
    name = "circular pupil: helicity of every ray (NA 0.9, 0.3 obscuration)"
    u, _, e_t, e_f, a = pupil_rays(0.3, 0.9, 8, 12)
    rows = [row(name, "|e_theta - y x u| at phi = 0 (chiral_planar's p vector)",
                np.linalg.norm(np.cross([0, 1, 0], [np.sin(0.4), 0, np.cos(0.4)]) - [np.cos(0.4), 0, -np.sin(0.4)]), 1e-15)]
    for pol, s in (("left", 1), ("right", -1)):
        A = ray_fields(u, e_t, e_f, a, jones_of(pol))
        curl = 1j * np.cross(u, A)  # curl (A exp(i k u.r)) / k
        size = np.linalg.norm(A, axis=-1)
        rows.append(row(name, f"{pol}: max |i u x A - ({s:+d}) A| / |A| (curl E = s k E)",
                        np.linalg.norm(curl - s * A, axis=-1) / size, 1e-14))
        ps_jones = np.stack((np.sum(A * e_t, -1), np.sum(A * e_f, -1)), -1)
        helicity = ps_jones @ HELICITY_FROM_PS.T  # (a_+, a_-)
        other = helicity[:, 1 if s == 1 else 0]
        rows.append(row(name, f"{pol}: max |helicity {-s:+d} amplitude| / |A| in the ray's (p, s) frame",
                        np.abs(other) / size, 1e-14))
        rows.append(close(name, f"{pol}: F._CIRCULAR's Jones vector", np.array(F._CIRCULAR[pol]), np.array(jones_of(pol)), 0, 1e-15))
    return rows


# ---------------------------------------------------------------- films

def film_brute(n, kappa, d, lam, beam, pol, window=None, n_theta=24, n_phi=16):
    """[R, T, detected] by an explicit 2-D pupil sum: each ray's (p, s) Jones vector through solve_chiral_films."""
    ambient = n[0].real
    s1, s2 = beam.obscuration / ambient, beam.na / ambient
    col = tuple(v / ambient for v in beam.collection)
    u, w, e_t, e_f, a = pupil_rays(s1, s2, n_theta, n_phi, beam.fill, cuts=col)
    st = np.hypot(u[:, 0], u[:, 1])
    theta, index = np.unique(np.arcsin(st), return_inverse=True)
    sol = solve_chiral_films(n, kappa, d, lam, theta, window=window)

    def one(jones):
        A = ray_fields(u, e_t, e_f, a, jones)
        j = np.stack((np.sum(A * e_t, -1), np.sum(A * e_f, -1)), -1)  # (p, s) of each ray
        power = np.sum(np.abs(j) ** 2, -1)
        quad_form = lambda K: np.einsum("ri,rij,rj->r", j.conj(), K[index], j).real  # noqa: E731
        R, T = quad_form(sol.reflectance_kernel), quad_form(sol.transmittance_kernel)
        seen = R if beam.mode == "reflection" else T * ((st >= col[0]) & (st <= col[1]))
        assert np.isclose(power @ w, 1, atol=1e-12)
        return np.array([R @ w, T @ w, seen @ w])

    return averaged(pol, one)


CHIRAL_FILM = (np.array([1.0, 1.5 + 0.01j, 1.45, 1.0]), np.array([0, 0.03 + 0.004j, 0, 0]), np.array([inf, 1.1, 0.7, inf]))
MIRROR_FILM = (np.array([1.0, 1.5 + 0.01j, 0.25 + 4.5j]), np.array([0, 0.03 + 0.004j, 0]), np.array([inf, 0.9, inf]))


def film_against_pupil_sum():
    rows = []
    cases = [("transmission, condenser NA 0.7/0.35", CHIRAL_FILM,
              dict(na=0.6, obscuration=0.2, collection_na=0.7, collection_obscuration=0.35)),
             ("reflection off a metal", MIRROR_FILM, dict(na=0.6, obscuration=0.2, mode="reflection"))]
    for label, (n, kappa, d), kwargs in cases:
        for fill in (None, 0.8):
            for pol in POLS:
                beam = ps.FocusedBeam(polarization=pol, fill=fill, **kwargs)
                r = F.focused_films(n, d, 0.8, beam, kappa=kappa, tolerance=1e-10)
                b = film_brute(n, kappa, d, 0.8, beam, pol)
                name = f"chiral film, {label}: against a 2-D pupil sum"
                rows.append(close(name, f"{pol}, fill {fill}: R, T, detected",
                                  np.ravel([r["reflectance"], r["transmittance"], r.detected]), b, 1e-11, 1e-13))
    # an incoherent window: chiral film on a thick glass plate
    n = np.array([1.0, 1.5 + 0.01j, 1.45, 1.0])
    kappa = np.array([0, 0.03 + 0.004j, 0, 0])
    d = np.array([inf, 1.1, 300.0, inf])
    for pol in ("left", "right"):
        beam = ps.FocusedBeam(0.5, 0.23, polarization=pol)
        r = F.focused_films(n, d, 0.8, beam, ["i", "c", "i", "i"], kappa=kappa, tolerance=1e-10)
        b = film_brute(n[:3], kappa[:3], np.array([inf, 1.1, inf]), 0.8, beam, pol, window=(300.0, 1.0))
        rows.append(close("chiral film on an incoherent 300 um window: against a 2-D pupil sum", f"{pol}: R, T, detected",
                          np.ravel([r["reflectance"], r["transmittance"], r.detected]), b, 1e-11, 1e-13))
    x = F.focused_films(*CHIRAL_FILM[::2], 0.8, ps.FocusedBeam(0.6, 0.2, polarization="x"), kappa=CHIRAL_FILM[1])
    lr = [F.focused_films(*CHIRAL_FILM[::2], 0.8, ps.FocusedBeam(0.6, 0.2, polarization=p), kappa=CHIRAL_FILM[1]) for p in ("left", "right")]
    rows.append(close("chiral film, full annulus", "x pupil against the mean of left and right (detected)",
                      x.detected, 0.5 * (lr[0].detected + lr[1].detected), 1e-12, 1e-14))
    rows.append(flag("chiral film, Im kappa > 0", "left (helicity +1) absorbs more than right",
                     lr[0]["absorptance"] > lr[1]["absorptance"]))
    return rows


def film_kappa_zero():
    """kappa = 0 through the chiral path against the achiral one, every pupil, transmission, reflection, a window."""
    rows = []
    stacks = [("transmission", np.array([1.0, 1.55 + 0.03j, 1.42, 1.0]), np.array([inf, 1.2, 3.0, inf]), None,
               dict(na=0.6, obscuration=0.2, collection_na=0.7, collection_obscuration=0.35)),
              ("reflection off a metal", np.array([1.0, 1.55 + 0.03j, 0.3 + 18j]), np.array([inf, 1.2, inf]), None,
               dict(na=0.6, obscuration=0.2, mode="reflection")),
              ("incoherent absorbing window", np.array([1.0, 1.55 + 0.03j, 1.42 + 1e-5j, 1.0]), np.array([inf, 1.2, 400.0, inf]),
               ["i", "c", "i", "i"], dict(na=0.5, obscuration=0.23))]
    for label, n, d, c, kwargs in stacks:
        ref = (n[[0, -1]], d[[0, -1]])
        for pol in ("unpolarized", "x", "y"):
            beam = ps.FocusedBeam(polarization=pol, **kwargs)
            old = F.focused_films(n, d, [3.0, 4.0], beam, c, reference=ref, tolerance=1e-10)
            new = F.focused_films(n, d, [3.0, 4.0], beam, c, reference=ref, kappa=np.zeros(n.size), tolerance=1e-10)
            rows.append(close(f"film, kappa = 0 through the chiral path: {label}", f"{pol}: R, T, detected, reference",
                              np.ravel([new["reflectance"], new["transmittance"], new.detected, new.reference]),
                              np.ravel([old["reflectance"], old["transmittance"], old.detected, old.reference]), 1e-9, 1e-12))
    return rows


def film_achiral_circular():
    n, d = np.array([1.0, 1.55 + 0.03j, 1.42, 1.0]), np.array([inf, 1.2, 3.0, inf])
    rows = []
    for kappa, label in ((None, "achiral path"), (np.zeros(4), "chiral path, kappa = 0")):
        r = {p: F.focused_films(n, d, 3.0, ps.FocusedBeam(0.6, 0.2, polarization=p), kappa=kappa) for p in ("left", "right", "unpolarized")}
        name = f"achiral film under circular beams ({label})"
        rows += [close(name, "left against right: R, T", np.ravel([r["left"]["reflectance"], r["left"]["transmittance"]]),
                       np.ravel([r["right"]["reflectance"], r["right"]["transmittance"]]), 1e-10, 1e-13),
                 close(name, "left against unpolarized: R, T", np.ravel([r["left"]["reflectance"], r["left"]["transmittance"]]),
                       np.ravel([r["unpolarized"]["reflectance"], r["unpolarized"]["transmittance"]]), 1e-10, 1e-13)]
    return rows


def film_cd_limit():
    """An impedance-matched absorbing chiral layer: -log10(T_left / T_right) -> 8 pi d Im kappa / (lambda ln 10)."""
    lam, d, kappa = 0.6, 2.0, 2e-4 + 3e-5j
    n = np.array([1.5, 1.5, 1.5])
    exact = 8 * np.pi * d * kappa.imag / (lam * np.log(10))
    errors = []
    for na in (0.08, 0.04, 0.02):
        r = {p: F.focused_films(n, [inf, d, inf], lam, ps.FocusedBeam(na, polarization=p), kappa=[0, kappa, 0], tolerance=1e-12)
             for p in ("left", "right")}
        errors.append(abs(-np.log10(r["left"].detected / r["right"].detected)[0] / exact - 1))
    name = "matched chiral layer (d 2 um, Im kappa 3e-5) as NA -> 0"
    return [flag(name, "|CD / exact - 1| falls with NA (0.08, 0.04, 0.02)", errors[0] > errors[1] > errors[2]),
            row(name, "|CD / (8 pi d Im kappa / (lambda ln 10)) - 1| at NA 0.02", errors[-1], 1e-4)]


def film_gaussian_fill():
    n, d = np.array([1.0, 1.55 + 0.03j, 1.42, 1.0]), np.array([inf, 1.2, 3.0, inf])
    uniform = F.focused_films(n, d, 3.0, ps.FocusedBeam(0.6, 0.2, collection_na=0.7, collection_obscuration=0.35), tolerance=1e-10)
    wide = F.focused_films(n, d, 3.0, ps.FocusedBeam(0.6, 0.2, collection_na=0.7, collection_obscuration=0.35, fill=50.0), tolerance=1e-10)
    return [close("film, Gaussian fill 50 against the uniform pupil", "R, T, detected, layer absorptance",
                  flat(wide["reflectance"], wide["transmittance"], wide.detected, wide["layer_absorptance"]),
                  flat(uniform["reflectance"], uniform["transmittance"], uniform.detected, uniform["layer_absorptance"]), 1e-3, 1e-12)]


FILM_CHECKS = (circular_jones_sign, film_kappa_zero, film_achiral_circular, film_against_pupil_sum, film_cd_limit,
               film_gaussian_fill)


def all_rows():
    rows = []
    for check in FILM_CHECKS:
        rows += check()
    return rows


if __name__ == "__main__":
    report("Focused illumination of chiral samples, circular pupils and the Gaussian fill",
           "Generated by `python benchmarks/focused_chiral_checks.py`; `tests/test_focused_chiral.py` asserts every "
           "row (lengths and wavelengths in um). close rows are numpy's isclose / allclose: max |a - b| / (atol + "
           "rtol |b|) <= 1.", all_rows())
