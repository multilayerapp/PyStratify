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


# ---------------------------------------------------------------- spheres

SPHERE = ([0.8, 1.4], np.array([1.5 + 0.08j, 1.3 + 0.02j, 1.0]))
SPHERE_KAPPA = np.array([0.12 + 0.03j, 0.06 + 0.01j, 0])
LOSSLESS_SPHERE = ([0.8, 1.4], np.array([1.6, 1.35, 1.0]), np.array([0.15, 0.08, 0]))
SPHERE_LAM = np.array([3.0, 4.5])


def sphere_scattered(sol, u_out, u_in, A_in, w_in):
    """G_sca(u_out) = -(1/2pi) Int [(S2 a_par + S3 a_perp) e_par_s + (S4 a_par + S1 a_perp) e_perp] dOmega' (units
    2pi/(ik)), the full Bohren-Huffman amplitude matrix of a (chiral) sphere, e_perp = u_out x u_in normalized."""
    cos = np.clip(u_out @ u_in.T, -1, 1)
    S1, S2, S3, S4 = (s[0].reshape(cos.shape) for s in ps.amplitude_matrix(sol, np.arccos(cos).ravel()))
    perp = np.cross(u_out[:, None], u_in[None])
    perp /= np.linalg.norm(perp, axis=-1, keepdims=True)
    par_in, par_out = np.cross(u_in[None], perp), np.cross(u_out[:, None], perp)
    a_par = np.sum(A_in[None] * par_in, -1) * w_in
    a_perp = np.sum(A_in[None] * perp, -1) * w_in
    return -(np.einsum("oi,oic->oc", S2 * a_par + S3 * a_perp, par_out)
             + np.einsum("oi,oic->oc", S4 * a_par + S1 * a_perp, perp)) / (2 * np.pi)


def sphere_brute(radii, n, kappa, lam, beam, pol):
    """{extinction, scattering, detected} of a (chiral) sphere by direct superposition over pupil rays: the beam
    A(u) written here, the scattered amplitude from S1..S4, and |A + F_sca|^2 summed over the condenser."""
    sol = ps.solve_chiral(radii, n, kappa, lam)
    k = 2 * np.pi * n[-1].real / lam
    ill = (beam.obscuration / n[-1].real, beam.na / n[-1].real)
    col = tuple(v / n[-1].real for v in beam.collection)
    offset = np.asarray(beam.offset)
    rays_in = pupil_rays(*ill, 24, 40, beam.fill)
    rays_out = pupil_rays(*ill, 24, 40, beam.fill, shift=0.0)
    u_all, w_all = pupil_rays(0.0, 1.0, 40, 48, shift=0.25)[:2]
    u_all, w_all = np.concatenate((u_all, u_all * [1, 1, -1])), np.concatenate((w_all, w_all))
    u_c = pupil_rays(*col, 24, 40, cuts=ill, shift=0.25)[:2]

    def beam_at(rays):
        u, _, e_t, e_f, a = rays
        return lambda jones: ray_fields(u, e_t, e_f, a, jones) * np.exp(-1j * k * u @ offset)[:, None]

    def one(jones):
        u_in, w_in = rays_in[:2]
        A_in = beam_at(rays_in)(jones)
        ext = -2 * np.real(np.sum(np.conj(beam_at(rays_out)(jones)) * sphere_scattered(sol, rays_out[0], u_in, A_in, w_in), -1) @ rays_out[1])
        sca = np.sum(np.abs(sphere_scattered(sol, u_all, u_in, A_in, w_in)) ** 2, -1) @ w_all
        # the beam inside the condenser: zero outside the illuminated annulus
        u, w = u_c
        st = np.hypot(u[:, 0], u[:, 1])
        inside = (st >= ill[0] - 1e-12) & (st <= ill[1] + 1e-12)
        e_t = np.stack((u[:, 2] * u[:, 0] / st, u[:, 2] * u[:, 1] / st, -st), -1)
        e_f = np.stack((-u[:, 1] / st, u[:, 0] / st, 0 * st), -1)
        a = np.where(inside, np.sqrt(u[:, 2] * pupil_weight(*ill, beam.fill)(st)), 0.0)
        A_c = ray_fields(u, e_t, e_f, a, jones) * np.exp(-1j * k * u @ offset)[:, None]
        det = np.sum(np.abs(A_c + sphere_scattered(sol, u, u_in, A_in, w_in)) ** 2, -1) @ w
        return np.array([ext, sca, det])

    return averaged(pol, one)


def sphere_against_superposition():
    radii, n = SPHERE
    rows = []
    for offset, fill in (((0.5, -0.3, 0.2), None), ((0.0, 0.0, 0.3), None), ((0.4, 0.2, 0.0), 0.9)):
        for pol in ("left", "right", "x"):
            beam = ps.FocusedBeam(0.6, 0.2, collection_na=0.8, collection_obscuration=0.1, polarization=pol, offset=offset, fill=fill)
            r = F.focused_spheres(radii, n, 3.0, beam, kappa=SPHERE_KAPPA)
            b = sphere_brute(radii, n, SPHERE_KAPPA, 3.0, beam, pol)
            rows.append(close(f"chiral coated sphere, focus {offset}, fill {fill}: against the S1..S4 superposition",
                              f"{pol}: extinction, scattering, detected", flat(r["extinction"], r["scattering"], r.detected), b, 2e-8, 1e-11))
    return rows


def sphere_kappa_zero():
    radii, n = SPHERE
    rows = []
    for label, kwargs in (("on the axis, z 0.4", dict(offset=(0, 0, 0.4))), ("offset (0.5, -0.3, 0.2)", dict(offset=(0.5, -0.3, 0.2), collection_na=0.8)),
                          ("Koehler", dict(collection_na=0.7, collection_obscuration=0.3, illumination="kohler", field_stop=25.0))):
        for pol in ("unpolarized", "x", "y"):
            beam = ps.FocusedBeam(0.6, 0.2, polarization=pol, **kwargs)
            old = F.focused_spheres(radii, n, SPHERE_LAM, beam)
            new = F.focused_spheres(radii, n, SPHERE_LAM, beam, kappa=np.zeros(3))
            rows.append(close(f"sphere, kappa = 0 through the chiral path: {label}", f"{pol}: extinction, scattering, detected, reference, multipoles",
                              flat(new["extinction"], new["scattering"], new.detected, new.reference, new.multipoles["extinction"]),
                              flat(old["extinction"], old["scattering"], old.detected, old.reference, old.multipoles["extinction"]), 1e-12, 1e-15))
    return rows


def sphere_achiral_circular():
    radii, n = SPHERE
    rows = []
    for label, kwargs in (("on the axis", {}), ("offset (0.5, -0.3, 0.2)", dict(offset=(0.5, -0.3, 0.2), collection_na=0.8)),
                          ("Koehler", dict(illumination="kohler", field_stop=25.0))):
        r = {p: F.focused_spheres(radii, n, 3.0, ps.FocusedBeam(0.6, 0.2, polarization=p, **kwargs)) for p in ("left", "right", "unpolarized")}
        name = f"achiral sphere under circular beams, {label}"
        for p in ("right", "unpolarized"):
            rows.append(close(name, f"left against {p}: extinction, scattering, detected",
                              flat(r["left"]["extinction"], r["left"]["scattering"], r["left"].detected),
                              flat(r[p]["extinction"], r[p]["scattering"], r[p].detected), 1e-12, 1e-15))
    return rows


def sphere_narrow_cone():
    """NA -> 0: extinction per beam power -> sigma_s |E(0)|^2 (the irradiance at the focus per unit power)."""
    radii, n = SPHERE
    hc = ps.helicity_cross_sections(ps.solve_chiral(radii, n, SPHERE_KAPPA, SPHERE_LAM))
    errors, ratio_errors = [], []
    for na in (0.04, 0.02):
        r = {p: F.focused_spheres(radii, n, SPHERE_LAM, ps.FocusedBeam(na, polarization=p), kappa=SPHERE_KAPPA) for p in ("left", "right")}
        focus = (1 / SPHERE_LAM) ** 2 * F.focal_amplitude((0.0, na)) ** 2
        errors.append(max(np.max(np.abs(r["left"]["extinction"] / focus / hc.ext[:, 0] - 1)),
                          np.max(np.abs(r["right"]["extinction"] / focus / hc.ext[:, 1] - 1))))
        ratio_errors.append(np.max(np.abs(r["left"]["extinction"] / r["right"]["extinction"] / (hc.ext[:, 0] / hc.ext[:, 1]) - 1)))
    name = "chiral coated sphere as NA -> 0 (lambda 3, 4.5)"
    return [row(name, "plane-wave |C_ext,+ / C_ext,- - 1| (the dichroism resolved)", np.min(np.abs(hc.ext[:, 0] / hc.ext[:, 1] - 1)), 1e-2, ">="),
            flag(name, "|extinction / (|E(0)|^2 sigma_s) - 1| falls from NA 0.04 to 0.02", errors[1] < errors[0]),
            row(name, "|extinction / (|E(0)|^2 sigma_s) - 1| at NA 0.02, both helicities", errors[1], 1e-3),
            flag(name, "|(ext_left / ext_right) / (C_ext,+ / C_ext,-) - 1| falls from NA 0.04 to 0.02", ratio_errors[1] < ratio_errors[0]),
            row(name, "|(ext_left / ext_right) / (C_ext,+ / C_ext,-) - 1| at NA 0.02", ratio_errors[1], 2e-4)]


def sphere_lossless():
    radii, n, kappa = LOSSLESS_SPHERE
    rows = []
    for offset in ((0, 0, 0), (0.6, -0.4, 0.3)):
        for pol in ("left", "right", "x"):
            r = F.focused_spheres(radii, n, SPHERE_LAM, ps.FocusedBeam(0.9, 0.2, collection_na=0.95, polarization=pol, offset=offset), kappa=kappa)
            rows.append(row(f"lossless chiral sphere, NA 0.9, focus {offset}", f"{pol}: max |absorption| / extinction",
                            np.abs(r["absorption"]) / r["extinction"], 1e-11))
    return rows


def sphere_symmetries():
    radii, n = SPHERE
    offset = np.array([0.5, -0.3, 0.2])
    mirrored = offset * [1, -1, 1]
    angle = 1.1
    rotated = [offset[0] * np.cos(angle) - offset[1] * np.sin(angle), offset[0] * np.sin(angle) + offset[1] * np.cos(angle), offset[2]]

    def run(pol, kappa, where, **kwargs):
        r = F.focused_spheres(radii, n, SPHERE_LAM, ps.FocusedBeam(0.6, 0.2, collection_na=0.8, polarization=pol, offset=tuple(where), **kwargs), kappa=kappa)
        return flat(r["extinction"], r["scattering"], r.detected)

    rows = []
    for a, b in (("left", "right"), ("right", "left")):
        rows.append(close("chiral sphere: kappa -> -kappa, focus (0.5, -0.3, 0.2) mirrored to (0.5, 0.3, 0.2)",
                          f"{a}(kappa) against {b}(-kappa): extinction, scattering, detected",
                          run(a, SPHERE_KAPPA, offset), run(b, -SPHERE_KAPPA, mirrored), 1e-11, 1e-15))
        rows.append(close("chiral sphere: kappa -> -kappa on the axis", f"{a}(kappa) against {b}(-kappa)",
                          run(a, SPHERE_KAPPA, (0, 0, 0.3)), run(b, -SPHERE_KAPPA, (0, 0, 0.3)), 1e-12, 1e-15))
        rows.append(close("chiral sphere: the focus (0.5, -0.3, 0.2) rotated by 1.1 rad about the beam axis",
                          f"{a}: extinction, scattering, detected", run(a, SPHERE_KAPPA, rotated), run(a, SPHERE_KAPPA, offset), 1e-11, 1e-15))
    left, right = run("left", SPHERE_KAPPA, offset), run("right", SPHERE_KAPPA, offset)
    rows.append(row("chiral sphere, focus (0.5, -0.3, 0.2)", "|left - right| / |left| (the dichroism resolved)",
                    np.min(np.abs(left - right) / np.abs(left)), 1e-3, ">="))
    return rows


def sphere_koehler_closed_form():
    """Koehler: each pupil direction a plane wave of the pupil's helicity (half of each for a linear pupil) filling
    the field stop G; with the aplanatic weighting a cross section enters as sigma 2 pi (cos t1 - cos t2) / (G pi
    (s2^2 - s1^2))."""
    radii, n = SPHERE
    D = 25.0
    s1, s2 = 0.2, 0.6
    factor = 2 * np.pi * (np.sqrt(1 - s1 ** 2) - np.sqrt(1 - s2 ** 2)) / (np.pi * D * D / 4 * np.pi * (s2 ** 2 - s1 ** 2))
    hc = ps.helicity_cross_sections(ps.solve_chiral(radii, n, SPHERE_KAPPA, SPHERE_LAM))
    rows = []
    expected = {"left": (hc.ext[:, 0], hc.sca[:, 0]), "right": (hc.ext[:, 1], hc.sca[:, 1]),
                "x": (hc.ext.mean(1), hc.sca.mean(1)), "unpolarized": (hc.ext.mean(1), hc.sca.mean(1))}
    for pol in POLS:
        r = F.focused_spheres(radii, n, SPHERE_LAM, ps.FocusedBeam(s2, s1, collection_na=0.7, collection_obscuration=0.3, illumination="kohler",
                                                                    field_stop=D, polarization=pol), kappa=SPHERE_KAPPA)
        rows.append(close("chiral sphere, Koehler (field stop 25 um): closed form from helicity_cross_sections",
                          f"{pol}: extinction, scattering", flat(r["extinction"], r["scattering"]), flat(*expected[pol]) * factor, 1e-12, 1e-16))
    return rows


def sphere_koehler_detected():
    """Koehler detected power against an explicit cone of plane waves (one azimuth, by symmetry; helicity s), the
    scattering that lands in the condenser summed from S1..S4 on a 2-D grid."""
    radii, n = SPHERE
    lam, D = 3.0, 25.0
    sol = ps.solve_chiral(radii, n, SPHERE_KAPPA, lam)
    hc = ps.helicity_cross_sections(sol)
    k = 2 * np.pi / lam
    G = np.pi * D * D / 4
    ill, col = (0.2, 0.6), (0.3, 0.7)
    u_in, w_in, e_t, e_f, a = pupil_rays(*ill, 30, 1, cuts=col)
    dP = a ** 2 * w_in  # power per direction, all azimuths
    irradiance = dP / (G * u_in[:, 2])
    u_c, w_c = pupil_rays(*col, 30, 64, cuts=ill)[:2]
    st = np.hypot(u_in[:, 0], u_in[:, 1])
    seen = (st >= col[0]) & (st <= col[1])
    rows = []
    for pol, s, c in (("left", 1, 0), ("right", -1, 1)):
        landed = []
        for ui, et, ef in zip(u_in, e_t, e_f):
            A = (et + 1j * s * ef)[None] / np.sqrt(2)
            F_ = sphere_scattered(sol, u_c, ui[None], A, np.ones(1)) * (-2j * np.pi / k)  # the plane wave's own far field
            landed.append(np.sum(np.abs(F_) ** 2, -1) @ w_c)
        detected = np.sum(dP * seen) - hc.ext[0, c] * np.sum(irradiance * seen) + np.sum(irradiance * np.array(landed))
        r = F.focused_spheres(radii, n, lam, ps.FocusedBeam(0.6, 0.2, collection_na=0.7, collection_obscuration=0.3, illumination="kohler",
                                                             field_stop=D, polarization=pol), kappa=SPHERE_KAPPA)
        rows.append(close("chiral sphere, Koehler: detected against a plane-wave cone with S1..S4", pol, r.detected, detected, 1e-9, 1e-12))
    return rows


SPHERE_CHECKS = (sphere_kappa_zero, sphere_achiral_circular, sphere_against_superposition, sphere_narrow_cone, sphere_lossless,
                 sphere_symmetries, sphere_koehler_closed_form, sphere_koehler_detected)


# ---------------------------------------------------------------- the Gaussian fill

def fill_unit_power():
    rows = []
    for s1, s2 in ((0.0, 0.5), (0.2, 0.6), (0.35, 0.95)):
        for fill in (0.3, 1.0, 3.0):
            power = 2 * np.pi * quad(lambda x: F._pupil_amplitude(x, s1, s2, fill) ** 2, np.sqrt(1 - s2 * s2), np.sqrt(1 - s1 * s1),
                                     epsabs=0, epsrel=1e-13)[0]
            rows.append(close("Gaussian-filled pupil: Int |A|^2 dOmega over the annulus (scipy quad)", f"sines {s1}-{s2}, fill {fill}", power, 1, 1e-12, 0))
    a, b = F._pupil_amplitude(0.9, 0.2, 0.6, 1e3), F.aplanatic_amplitude(0.9, 0.2, 0.6)
    rows.append(close("Gaussian-filled pupil", "fill 1000 against the uniform amplitude at cos t = 0.9", a, b, 1e-6, 0))
    return rows


def fill_wide_is_uniform():
    radii, n = SPHERE
    rows = []
    for offset in ((0, 0, 0.3), (0.5, -0.3, 0.2)):
        wide = F.focused_spheres(radii, n, SPHERE_LAM, ps.FocusedBeam(0.6, 0.2, collection_na=0.8, polarization="x", offset=offset, fill=50.0))
        uniform = F.focused_spheres(radii, n, SPHERE_LAM, ps.FocusedBeam(0.6, 0.2, collection_na=0.8, polarization="x", offset=offset))
        rows.append(close(f"sphere, focus {offset}: Gaussian fill 50 against the uniform pupil", "extinction, scattering, detected",
                          flat(wide["extinction"], wide["scattering"], wide.detected), flat(uniform["extinction"], uniform["scattering"], uniform.detected), 1e-3, 0))
    return rows


def fill_beam_coefficients():
    """An on-axis achiral sphere under a Gaussian-filled x pupil: alpha_lm, beta_lm projected here from the pupil
    field on a 2-D grid onto X_lm, Z_lm = u x X_lm (every m), P_ext = -4 Re sum (T_TE |alpha|^2 + T_TM |beta|^2)."""
    radii, n = SPHERE
    lam, z = 3.0, 0.3
    sol = ps.solve(radii, n, lam)
    k = 2 * np.pi / lam
    rows = []
    for fill in (0.5, 1.2):
        u, w, e_t, e_f, a = pupil_rays(0.2, 0.6, 40, 16, fill)
        A = ray_fields(u, e_t, e_f, a, (1.0, 0.0)) * np.exp(-1j * k * z * u[:, 2])[:, None]
        phi = np.arctan2(u[:, 1], u[:, 0])
        L = sol.orders.size
        ext = sca = 0.0
        for m, P, pi, tau in F.vector_harmonics(L, u[:, 2]):
            for l in range(max(1, abs(m)), L + 1):
                norm = np.exp(1j * m * phi) / np.sqrt(2 * np.pi * l * (l + 1))
                X = norm[:, None] * (-pi[l][:, None] * e_t - 1j * tau[l][:, None] * e_f)
                Z = np.cross(u, X)
                alpha, beta = np.sum(np.conj(X) * A, -1) @ w, np.sum(np.conj(Z) * A, -1) @ w
                tm, te = sol.t[0, 0, l - 1], sol.t[1, 0, l - 1]
                ext += -4 * np.real(te * abs(alpha) ** 2 + tm * abs(beta) ** 2)
                sca += 4 * (abs(te * alpha) ** 2 + abs(tm * beta) ** 2)
        r = F.focused_spheres(radii, n, lam, ps.FocusedBeam(0.6, 0.2, polarization="x", offset=(0, 0, z), fill=fill))
        rows.append(close(f"achiral sphere on the axis, Gaussian fill {fill}: brute-force beam coefficients", "extinction, scattering",
                          flat(r["extinction"], r["scattering"]), [ext, sca], 1e-10, 1e-14))
    return rows


FILL_CHECKS = (fill_unit_power, fill_wide_is_uniform, fill_beam_coefficients)


# ---------------------------------------------------------------- treams

def sphere_against_treams():
    """The chiral SPHERE under a pupil sampled as discrete plane waves (16 x 24 rays, focus (0.5, -0.3, 0.2)),
    each expanded by treams in its own helicity basis and scattered by treams' T-matrix (treams.Material(eps, mu,
    kappa), the same Pasteur convention); TMatrix.xs with the beam's flux 0.5 (2 pi / k)^2 gives the fractions."""
    import treams

    radii, n = SPHERE
    lam = 3.0
    k0 = 2 * np.pi / lam
    materials = [treams.Material(v ** 2, 1, kk) for v, kk in zip(n, SPHERE_KAPPA)]
    l_max = int(ps.solve_chiral(radii, n, SPHERE_KAPPA, lam).orders[-1])
    tmatrix = treams.TMatrix.sphere(l_max, k0, radii, materials, poltype="helicity")
    offset = np.array([0.5, -0.3, 0.2])
    u, w, e_t, e_f, a = pupil_rays(0.2, 0.6, 16, 24)
    rows = []
    for pol in ("left", "right", "x"):
        A = ray_fields(u, e_t, e_f, a, jones_of(pol)) * np.exp(-1j * k0 * u @ offset)[:, None]
        illumination = None
        for ui, Ai, wi in zip(u, A, w):
            wave = treams.plane_wave(k0 * ui, list(Ai * wi), k0=k0, material=materials[-1], poltype="helicity")
            expanded = wave.expand(tmatrix.basis)
            illumination = expanded if illumination is None else illumination + expanded
        sca, ext = tmatrix.xs(illumination, flux=0.5 * (2 * np.pi / k0) ** 2)
        r = F.focused_spheres(radii, n, lam, ps.FocusedBeam(0.6, 0.2, polarization=pol, offset=tuple(offset)), kappa=SPHERE_KAPPA)
        rows.append(close("chiral coated sphere, focus (0.5, -0.3, 0.2): against treams, the pupil as 384 plane waves",
                          f"{pol}: extinction, scattering, absorption", flat(r["extinction"], r["scattering"], r["absorption"]),
                          [ext, sca, ext - sca], 1e-8, 1e-12))
    return rows


# ---------------------------------------------------------------- cylinders (axis y)

CYLINDER = ([0.7, 1.2], np.array([1.5 + 0.08j, 1.3 + 0.02j, 1.0]))
CYLINDER_KAPPA = np.array([0.12 + 0.03j, 0.06 + 0.01j, 0])
LOSSLESS_CYLINDER = ([0.7, 1.2], np.array([1.6, 1.35, 1.0]), np.array([0.15, 0.08, 0]))
ROW_BEAM = dict(na=0.6, obscuration=0.2, collection_na=0.8, collection_obscuration=0.1, offset=(0.4, 0.0, 0.3))


def beam_on(u, beam, ill, jones, k):
    """The pupil field A(u) at any directions u (zero outside the annulus), written out as in pupil_rays."""
    st = np.hypot(u[..., 0], u[..., 1])
    safe = np.where(st > 0, st, 1.0)
    e_t = np.stack((u[..., 2] * u[..., 0] / safe, u[..., 2] * u[..., 1] / safe, -st), -1)
    e_f = np.stack((-u[..., 1] / safe, u[..., 0] / safe, 0 * st), -1)
    inside = (st >= ill[0]) & (st <= ill[1])
    a = np.where(inside, np.sqrt(u[..., 2] * pupil_weight(*ill, beam.fill)(st)), 0.0)
    return ray_fields(u, e_t, e_f, a, jones) * np.exp(-1j * k * u @ np.asarray(beam.offset))[:, None]


def row_brute(radii, n, kappa, lam, sy, beam, pol, m_max):
    """[ext, sca, detected, reference] of one SIGNED pupil row s_y: solve_chiral_cylinder at beta = k s_y, every plane
    wave alpha of the row scattered and summed on observation angles, powers by direct quadrature."""
    from pystratify.chiral_cylinder import solve_chiral_cylinder

    host = n[-1].real
    k = 2 * np.pi * host / lam
    ill = (beam.obscuration / host, beam.na / host)
    col = tuple(v / host for v in beam.collection)
    sol = solve_chiral_cylinder(radii, n, kappa, lam, beta=k * sy, m_max=m_max)
    intervals = F._row_intervals(abs(sy), *ill)
    alpha = np.concatenate([F._nodes(a, b, 60)[0] for a, b in intervals])
    w = np.concatenate([F._nodes(a, b, 60)[1] for a, b in intervals])

    def one(jones):
        def on_row(phi):
            u, e_n, e_m = F._row_basis(phi, sy)
            A = beam_on(u, beam, ill, jones, k)
            return np.stack((np.sum(A * e_n, -1), np.sum(A * e_m, -1)))

        c_n, c_m = on_row(alpha)

        def scattered(phi):  # (1/pi) sum over the row's plane waves of their rotated far fields, on (e_N, e_M)
            out = np.zeros((2, phi.size), complex)
            for cn, cm, a, wa in zip(c_n, c_m, alpha, w):
                b = sol.t @ np.array([cn, 1j * cm])
                phase = np.exp(1j * np.outer(phi - a, sol.orders))
                out[0] += wa * phase @ b[:, 0]
                out[1] += wa * (-1j) * phase @ b[:, 1]
            return out / np.pi

        ext = 0.0
        for a, b in intervals:
            p, wq = F._nodes(a, b, 80)
            ext += -2 * np.real(np.sum(np.conj(on_row(p)) * scattered(p), 0) @ wq)
        phi = 2 * np.pi * np.arange(256) / 256
        sca = np.sum(np.abs(scattered(phi)) ** 2, 0).sum() * 2 * np.pi / 256
        det = ref = 0.0
        edges = [e for a, b in intervals for e in (a, b)]
        for lo, hi in F._row_intervals(abs(sy), *col):
            for a, b in F._cuts(lo, hi, edges):
                p, wq = F._nodes(a, b, 80)
                det += np.sum(np.abs(on_row(p) + scattered(p)) ** 2, 0) @ wq
                ref += np.sum(np.abs(on_row(p)) ** 2, 0) @ wq
        return np.array([ext, sca, det, ref])

    return averaged(pol, one)


def cylinder_rows():
    """The +-s_y rows solved explicitly (solve_chiral_cylinder at +-beta, the row's own plane waves) against the
    code's row (s_y with the focus as given, plus s_y with the focus rotated by pi about the beam axis)."""
    radii, n = CYLINDER
    beam = ps.FocusedBeam(polarization="left", **ROW_BEAM)
    rows_ = F._CylinderRows(radii, n, 3.0, [beam], 14, CYLINDER_KAPPA, True)
    out = []
    for sy in (0.05, 0.3, 0.55):
        value = rows_(sy)
        for p, pol in enumerate(("x", "y", "left", "right")):
            plus = row_brute(radii, n, CYLINDER_KAPPA, 3.0, sy, beam, pol, 14)
            minus = row_brute(radii, n, CYLINDER_KAPPA, 3.0, -sy, beam, pol, 14)
            name = f"chiral coated cylinder, rows +-s_y = {sy:g}, focus (0.4, 0, 0.3)"
            out.append(close(name, f"{pol}: ext, sca, detected, reference of both rows against plane-wave sums",
                             value[p * rows_.width:p * rows_.width + 4], plus + minus, 1e-9, 1e-12))
            if sy == 0.3:
                out.append(row(name, f"{pol}: |row(-s_y) - row(s_y)| / |row(s_y)| (why the mirror doubling is not used)",
                               np.max(np.abs(minus - plus)[:3] / np.abs(plus[:3])), 1e-3, ">="))
    # on the plane x = 0 the rotation leaves the beam unchanged: the rows are equal and the code doubles
    beam = ps.FocusedBeam(polarization="left", **{**ROW_BEAM, "offset": (0.0, 0.2, 0.3)})
    for pol in ("left", "x"):
        plus, minus = (row_brute(radii, n, CYLINDER_KAPPA, 3.0, s, beam, pol, 14) for s in (0.3, -0.3))
        out.append(close("chiral coated cylinder, focus (0, 0.2, 0.3) on the plane x = 0", f"{pol}: row(-s_y) against row(s_y), s_y = 0.3",
                         minus, plus, 1e-10, 1e-13))
    # an achiral cylinder: the mirror y -> -y exchanges the circular pupils, row_left(s_y) = row_right(-s_y)
    achiral = ps.FocusedBeam(polarization="left", **ROW_BEAM)
    left, right = (row_brute(radii, n, np.zeros(3), 3.0, 0.3, achiral, p, 14) for p in ("left", "right"))
    right_minus = row_brute(radii, n, np.zeros(3), 3.0, -0.3, achiral, "right", 14)
    name = "achiral coated cylinder, circular pupils, row s_y = 0.3, focus (0.4, 0, 0.3)"
    out += [close(name, "row_left(s_y) against row_right(-s_y) (mirror y -> -y)", left, right_minus, 1e-10, 1e-13),
            row(name, "|row_left(s_y) - row_right(s_y)| / |row_left(s_y)| (single rows differ)", np.max(np.abs(left - right)[:3] / np.abs(left[:3])), 1e-3, ">=")]
    return out


def cylinder_kappa_zero():
    radii, n = CYLINDER
    rows = []
    for label, kwargs in (("coherent, focus (0.4, 0, 0.3)", ROW_BEAM),
                          ("Koehler", dict(na=0.6, obscuration=0.2, collection_na=0.7, collection_obscuration=0.3, illumination="kohler", field_stop=30.0))):
        beams = [ps.FocusedBeam(polarization=p, **kwargs) for p in ("unpolarized", "x", "y")]
        old = F.focused_cylinders(radii, n, [3.0, 4.0], beams, m_max=14, tolerance=1e-9)
        new = F.focused_cylinders(radii, n, [3.0, 4.0], beams, m_max=14, tolerance=1e-9, kappa=np.zeros(3))
        for b, pol in enumerate(("unpolarized", "x", "y")):
            rows.append(close(f"cylinder, kappa = 0 through the chiral path: {label}", f"{pol}: extinction, scattering, detected, reference, multipoles",
                              flat(new["extinction"][b], new["scattering"][b], new.detected[b], new.reference[b], new.multipoles["extinction"][b]),
                              flat(old["extinction"][b], old["scattering"][b], old.detected[b], old.reference[b], old.multipoles["extinction"][b]), 1e-8, 1e-12))
    return rows


def cylinder_achiral_circular():
    """An achiral cylinder: the mirror y -> -y (a symmetry of the cylinder, the annulus and the focus up to its
    irrelevant y) exchanges left and right, so the whole beams give left = right = unpolarized, while x != y."""
    radii, n = CYLINDER
    rows = []
    for label, kwargs in (("coherent, focus (0.4, 0, 0.3)", ROW_BEAM),
                          ("Koehler", dict(na=0.6, obscuration=0.2, collection_na=0.7, collection_obscuration=0.3, illumination="kohler", field_stop=30.0))):
        r = F.focused_cylinders(radii, n, 3.0, ps.FocusedBeam(polarization="left", **kwargs), m_max=14, tolerance=1e-10)
        bp = r.by_polarization
        get = lambda p: flat(bp[p]["extinction"], bp[p]["scattering"], bp[p]["detected"])  # noqa: E731
        name = f"achiral cylinder under circular beams, {label}"
        rows += [close(name, "left against right: extinction, scattering, detected", get("left"), get("right"), 1e-8, 1e-12),
                 close(name, "left against (x + y) / 2", get("left"), 0.5 * (get("x") + get("y")), 1e-8, 1e-12),
                 row(name, "|x - y| / |x| (the cylinder is anisotropic)", np.max(np.abs(get("x") - get("y")) / np.abs(get("x"))), 1e-3, ">=")]
    return rows


def line_irradiance(na, pol, lam):
    """|E|^2 of the unobscured beam integrated along the axis line (x = z = 0), per unit beam power, in units k/2pi."""
    k = 2 * np.pi / lam
    sy, wy = F._mapped_nodes(0, na, 60)
    line = 0
    for s, w in zip(sy, wy):
        (a, b), = F._row_intervals(s, 0, na)
        al, wa = F._nodes(a, b, 40)
        u, _, _ = F._row_basis(al, s)
        A = beam_on(u, ps.FocusedBeam(na), (0, na), jones_of(pol), k)
        line += 2 * w * np.sum(np.abs(np.sum(A * wa[:, None], 0)) ** 2)
    return k / (2 * np.pi) * line


def cylinder_narrow_cone():
    radii, n = CYLINDER
    lam = 3.0
    from pystratify.chiral_cylinder import solve_chiral_cylinder
    h = ps.helicity_cross_widths(solve_chiral_cylinder(radii, n, CYLINDER_KAPPA, lam))
    errors, ratio_errors = [], []
    for na in (0.04, 0.02):
        r = F.focused_cylinders(radii, n, lam, [ps.FocusedBeam(na, polarization=p) for p in ("left", "right")], kappa=CYLINDER_KAPPA, tolerance=1e-9)
        ext = np.ravel(r["extinction"])
        errors.append(max(abs(ext[0] / line_irradiance(na, "left", lam) / h["+"]["extinction"] - 1),
                          abs(ext[1] / line_irradiance(na, "right", lam) / h["-"]["extinction"] - 1)))
        ratio_errors.append(abs(ext[0] / ext[1] / (h["+"]["extinction"] / h["-"]["extinction"]) - 1))
    name = "chiral coated cylinder as NA -> 0 (lambda 3)"
    return [row(name, "plane-wave |C_ext,+ / C_ext,- - 1| (the dichroism resolved)", abs(h["+"]["extinction"] / h["-"]["extinction"] - 1), 1e-2, ">="),
            flag(name, "|extinction / (line |E|^2 C_ext,s) - 1| falls from NA 0.04 to 0.02", errors[1] < errors[0]),
            row(name, "|extinction / (line |E|^2 C_ext,s) - 1| at NA 0.02, both helicities", errors[1], 2e-3),
            flag(name, "|(ext_left / ext_right) / (C_ext,+ / C_ext,-) - 1| falls from NA 0.04 to 0.02", ratio_errors[1] < ratio_errors[0]),
            row(name, "|(ext_left / ext_right) / (C_ext,+ / C_ext,-) - 1| at NA 0.02", ratio_errors[1], 1e-3)]


def cylinder_koehler_narrow_cone():
    """Koehler as NA -> 0: each direction a plane wave filling the field stop G, the cylinder lit over the chord D:
    extinction -> C_ext,s D / G at normal incidence."""
    radii, n = CYLINDER
    lam, D = 3.0, 30.0
    from pystratify.chiral_cylinder import solve_chiral_cylinder
    h = ps.helicity_cross_widths(solve_chiral_cylinder(radii, n, CYLINDER_KAPPA, lam))
    G = np.pi * D * D / 4
    errors = []
    for na in (0.04, 0.02):
        r = F.focused_cylinders(radii, n, lam, ps.FocusedBeam(na, illumination="kohler", field_stop=D, polarization="left"), kappa=CYLINDER_KAPPA, tolerance=1e-10)
        bp = r.by_polarization
        errors.append(max(abs(bp["left"]["extinction"][0] / (h["+"]["extinction"] * D / G) - 1),
                          abs(bp["right"]["extinction"][0] / (h["-"]["extinction"] * D / G) - 1)))
    name = "chiral coated cylinder, Koehler (field stop 30 um) as NA -> 0"
    return [flag(name, "|extinction / (C_ext,s D / G) - 1| falls from NA 0.04 to 0.02", errors[1] < errors[0]),
            row(name, "|extinction / (C_ext,s D / G) - 1| at NA 0.02, both helicities", errors[1], 1e-3)]


def cylinder_lossless():
    radii, n, kappa = LOSSLESS_CYLINDER
    rows = []
    for label, beam in (("coherent NA 0.9, focus (0.5, 0, 0.3)", ps.FocusedBeam(0.9, 0.2, collection_na=0.95, offset=(0.5, 0.0, 0.3))),
                        ("Koehler NA 0.9", ps.FocusedBeam(0.9, 0.2, illumination="kohler", field_stop=20.0))):
        r = F.focused_cylinders(radii, n, [3.0, 4.5], beam, kappa=kappa, tolerance=1e-10)
        for pol in ("x", "y", "left", "right"):
            bp = r.by_polarization[pol]
            rows.append(row(f"lossless chiral cylinder, {label}", f"{pol}: max |absorption| / extinction", np.abs(bp["absorption"]) / bp["extinction"], 1e-8))
    return rows


def cylinder_symmetries():
    """kappa -> -kappa with the mirror y -> -y (the focus keeps x and z): left and right exchange, x and y stay."""
    radii, n = CYLINDER
    rows = []
    for label, kwargs in (("coherent, focus (0.4, 0, 0.3)", ROW_BEAM),
                          ("Koehler", dict(na=0.6, obscuration=0.2, collection_na=0.7, collection_obscuration=0.3, illumination="kohler", field_stop=30.0))):
        plus = F.focused_cylinders(radii, n, 3.0, ps.FocusedBeam(polarization="left", **kwargs), m_max=14, kappa=CYLINDER_KAPPA, tolerance=1e-10).by_polarization
        minus = F.focused_cylinders(radii, n, 3.0, ps.FocusedBeam(polarization="left", **kwargs), m_max=14, kappa=-CYLINDER_KAPPA, tolerance=1e-10).by_polarization
        get = lambda bp, p: flat(bp[p]["extinction"], bp[p]["scattering"], bp[p]["detected"])  # noqa: E731
        name = f"chiral cylinder: kappa -> -kappa, {label}"
        for a, b in (("left", "right"), ("right", "left"), ("x", "x"), ("y", "y")):
            rows.append(close(name, f"{a}(kappa) against {b}(-kappa): extinction, scattering, detected", get(plus, a), get(minus, b), 1e-8, 1e-12))
        rows.append(row(name, "|left - right| / |left| (the dichroism resolved)", np.max(np.abs(get(plus, "left") - get(plus, "right")) / np.abs(get(plus, "left"))), 1e-2, ">="))
        rows.append(close(name, "(x + y) / 2 against (left + right) / 2", get(plus, "x") + get(plus, "y"), get(plus, "left") + get(plus, "right"), 1e-12, 1e-14))
    return rows


def cylinder_koehler_reference(lam, D=30.0):
    """Koehler illumination of the chiral CYLINDER (NA 0.6/0.2, collection 0.7/0.3, field stop D) as a cone of plane
    waves, both signs of s_y solved: {pol: [extinction, detected - reference, reference]} for left and right."""
    from pystratify.chiral_cylinder import solve_chiral_cylinder
    radii, n = CYLINDER
    k = 2 * np.pi / lam
    G = np.pi * D * D / 4
    ill = (0.2, 0.6)
    totals = {p: np.zeros(3) for p in ("left", "right")}
    for a, b in F._cuts(0, 0.6, (0.2, 0.3)):
        sys_, wys = F._mapped_nodes(a, b, 30)
        for sy, wy in [(s * sign, w) for s, w in zip(sys_, wys) for sign in (1, -1)]:
            sol = solve_chiral_cylinder(radii, n, CYLINDER_KAPPA, lam, beta=k * sy, m_max=14)
            edges = [e for a_, b_ in F._row_intervals(abs(sy), 0.3, 0.7) for e in (a_, b_)]
            for lo, hi in [c for a_, b_ in F._row_intervals(abs(sy), *ill) for c in F._cuts(a_, b_, edges)]:
                al, wa = F._nodes(lo, hi, 30)
                u, e_n, e_m = F._row_basis(al, sy)
                for pol in ("left", "right"):
                    A = beam_on(u, ps.FocusedBeam(0.6, 0.2), ill, jones_of(pol), k)
                    power = np.sum(np.abs(A) ** 2, -1)
                    for ui, cn, cm, wai, pw in zip(u, np.sum(A * e_n, -1), np.sum(A * e_m, -1), wa, power):
                        cn, cm = cn / np.sqrt(pw), cm / np.sqrt(pw)  # the unit plane wave of this direction
                        b_ = sol.t @ np.array([cn, 1j * cm])
                        c_ext = -(4 / k) * np.real(np.sum(np.conj(cn) * b_[:, 0] - 1j * np.conj(cm) * b_[:, 1]))
                        alpha = np.arctan2(ui[0], ui[2])
                        landed = 0
                        for clo, chi in F._row_intervals(abs(sy), 0.3, 0.7):
                            ph, wp = F._nodes(clo, chi, 120)
                            amp = np.exp(1j * np.outer(ph - alpha, sol.orders)) @ (b_ * [1, -1j])
                            landed += (2 / (np.pi * k)) * np.sum(np.abs(amp) ** 2, 1) @ wp
                        s = np.hypot(ui[0], ui[1])
                        seen = 0.3 <= s <= 0.7
                        weight = wy * wai * pw  # dP of this direction
                        irradiance = weight / (G * ui[2]) * D
                        totals[pol] += [irradiance * c_ext, irradiance * (landed - seen * c_ext), weight * seen]
    return totals


def cylinder_koehler_cone():
    radii, n = CYLINDER
    lam, D = 3.0, 30.0
    beam = ps.FocusedBeam(0.6, 0.2, collection_na=0.7, collection_obscuration=0.3, illumination="kohler", field_stop=D, polarization="left")
    r = F.focused_cylinders(radii, n, lam, beam, m_max=14, kappa=CYLINDER_KAPPA, tolerance=1e-9)
    totals = cylinder_koehler_reference(lam, D)
    name = "chiral coated cylinder, Koehler (field stop 30 um): against a plane-wave cone, +-s_y solved"
    out = []
    for pol in ("left", "right"):
        bp = r.by_polarization[pol]
        out += [close(name, f"{pol}: extinction", bp["extinction"], totals[pol][0], 1e-8, 1e-8),
                close(name, f"{pol}: detected", bp["detected"], totals[pol][2] + totals[pol][1], 1e-8, 1e-8)]
    return out


CYLINDER_CHECKS = (cylinder_kappa_zero, cylinder_achiral_circular, cylinder_rows, cylinder_narrow_cone, cylinder_koehler_narrow_cone,
                   cylinder_lossless, cylinder_symmetries, cylinder_koehler_cone)


def all_rows():
    rows = []
    for check in FILM_CHECKS + SPHERE_CHECKS + FILL_CHECKS + CYLINDER_CHECKS:
        rows += check()
    try:
        import treams  # noqa: F401
    except ImportError:
        return rows
    return rows + sphere_against_treams()
    return rows


if __name__ == "__main__":
    report("Focused illumination of chiral samples, circular pupils and the Gaussian fill",
           "Generated by `python benchmarks/focused_chiral_checks.py`; `tests/test_focused_chiral.py` asserts every "
           "row (lengths and wavelengths in um). close rows are numpy's isclose / allclose: max |a - b| / (atol + "
           "rtol |b|) <= 1.", all_rows())
