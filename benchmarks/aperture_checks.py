"""A film under a coherent focused beam detected through a finite aperture (``FocusedBeam.aperture``).

    python benchmarks/aperture_checks.py        # prints APERTURE_CHECKS.md

What this script checks (lengths and wavelengths in um; a chiral film of kappa = 2e-4 + 5e-5i on a lossless
substrate, on a metal, and in front of a 400 um window):

* **the image plane by brute force**: the image field summed ray by ray over a pupil grid (Gauss-Legendre in
  u = sin^2 theta, uniform in the azimuth), each ray's Richards-Wolf Jones vector R(phi) (j_x, j_y) through the
  stack's (p, s) Jones matrix, and its z flux integrated over a 2-D grid of the disc or the square. This replaces
  the module's helicity split, its azimuthal orders and Bessel closure, and the closed-form azimuthal integrals
  of the square. Cases: transmission and reflection, a Cassegrain, NA 0.85, a Gaussian fill, left, right and x
  pupils, defocus, and a window crossed once with the condenser refocused;
* **the large-aperture limit**: under a Gaussian fill of 0.3 (no tails) a wide aperture collects the beam, so the
  power through it is the cone average of ``focused_films`` without an aperture (transmission, left, right and x;
  off a metal, defocused). Through a window crossed once it is the independent single-pass integral of
  T_into_window(u) T_back_face(u) over the pupil (``planar.coh_tmm``);
* **a mirror re-images the beam**: off a near-perfect conductor (n = 1e3 + 1e4 i) focused at depth z, the power
  through an aperture is that of the beam alone, imaged at -2z, through the same aperture (times the mirror's R):
  the sign conventions of the reflected p and s waves;
* **the radial profile**: ``aperture_flux`` integrates over the disc to the disc's power;
* **the plate's spherical aberration**: ``plate_aberration`` is the sin^4 coefficient of the exact plate path
  t (n_w cos theta_w - cos theta).

``tests/test_aperture.py`` asserts every row.
"""

from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy.integrate import quad

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pystratify as ps  # noqa: E402
from checks import close, report  # noqa: E402
from pystratify import aperture as AP  # noqa: E402
from pystratify.chiral_planar import solve_chiral_films  # noqa: E402
from pystratify.focused import _sine_weight  # noqa: E402
from pystratify.planar import coh_tmm  # noqa: E402

inf = np.inf
LAM = 1e4 / 1700.0
KAPPA = 2e-4 + 5e-5j
FILM_N, FILM_D = np.array([1.0, 1.5 + 0.05j, 1.43]), np.array([inf, 1.0, inf])
METAL_N = np.array([1.0, 1.5 + 0.05j, 12.0 + 60.0j])
WINDOW_N, WINDOW_D, WINDOW_C = np.array([1.0, 1.5 + 0.05j, 1.43, 1.0]), np.array([inf, 1.0, 400.0, inf]), "icii"
K3, K4 = np.array([0, KAPPA, 0]), np.array([0, KAPPA, 0, 0])
JONES = {"x": (1.0, 0.0), "y": (0.0, 1.0), "left": (1 / np.sqrt(2), 1j / np.sqrt(2)),
         "right": (1 / np.sqrt(2), -1j / np.sqrt(2))}


def _gl(a, b, n):
    x, w = np.polynomial.legendre.leggauss(n)
    return 0.5 * (b - a) * x + 0.5 * (b + a), 0.5 * (b - a) * w


def brute(n, kappa, d, lam, beam, pol, coherence=None, n_u=96, n_phi=48, n_img=56):
    """Power through ``beam.aperture`` by a ray sum over the pupil and a 2-D quadrature of the image plane."""
    n = np.asarray(n, complex)
    kappa = np.zeros_like(n) if kappa is None else np.asarray(kappa, complex)
    d = np.asarray(d, float)
    reflection = beam.mode == "reflection"
    window = None
    if coherence is not None and coherence[-2] == "i":
        w = len(coherence) - 2
        window = (d[w], n[-1])
        n, kappa, d = n[:w + 1], kappa[:w + 1], np.concatenate((d[:w], [inf]))
    n0, k0 = n[0].real, 2 * np.pi / lam
    u1, u2, s2 = (beam.obscuration / n0) ** 2, (beam.na / n0) ** 2, beam.na / n0
    lo, hi = (u1, u2) if reflection else (max(u1, (beam.collection[0] / n0) ** 2), min(u2, (beam.collection[1] / n0) ** 2))
    u, wu = _gl(lo, hi, n_u)
    phi = 2 * np.pi * np.arange(n_phi) / n_phi
    theta = np.arcsin(np.sqrt(u))
    ct, st = np.cos(theta), np.sin(theta)
    J = (lambda s: s.r_ps if reflection else s.t_ps)(solve_chiral_films(n, kappa, d, lam, theta)).reshape(u.size, 2, 2)
    jx, jy = JONES[pol]
    cp, sp = np.cos(phi)[None, :], np.sin(phi)[None, :]
    e_in = np.stack((jx * cp + jy * sp, -jx * sp + jy * cp), -1) * np.ones((u.size, 1, 1))  # (U, P, 2)
    e_out = np.einsum("uij,upj->upi", J, e_in)
    Ep, Es = e_out[..., 0], e_out[..., 1]
    z_f = beam.offset[2]
    z_c = z_f if beam.collection_focus is None else beam.collection_focus
    kz = k0 * n0 * ct
    d_coh = float(np.sum(d[1:-1]))
    if reflection:
        n_out, cz, sz = complex(n0), -ct, st
        phase = np.exp(-2j * kz * z_f)
    else:
        n_out = n[-1]
        sz = n0 * st / n_out
        cz = np.sqrt(1 - sz**2 + 0j)
        if window is None:
            phase = np.exp(-1j * kz * z_f + 1j * k0 * n_out * cz * (z_c - d_coh))
        else:
            t_w, n_e = window
            s_e = n0 * st / n_e
            c_e = np.sqrt(1 - s_e**2 + 0j)
            phase = np.exp(-1j * kz * z_f + 1j * k0 * n_out * cz * t_w + 1j * k0 * n_e * c_e * (z_c - d_coh - t_w))
            Ep = Ep * (2 * n_out * cz / (n_e * cz + n_out * c_e))[:, None]
            Es = Es * (2 * n_out * cz / (n_out * cz + n_e * c_e))[:, None]
            n_out, cz, sz = n_e, c_e, s_e
    amp = np.sqrt(_sine_weight(u, u1, u2, beam.fill, s2) * ct / np.pi) * np.ones_like(u)
    weight = (amp * phase * wu / (2 * ct))[:, None] * (2 * np.pi / n_phi)
    czb, szb = np.broadcast_to(cz, u.shape)[:, None], np.broadcast_to(sz, u.shape)[:, None]
    E = np.stack((Ep * czb * cp - Es * sp, Ep * czb * sp + Es * cp, -Ep * szb), 0) * weight   # (3, U, P)
    kx, ky = szb * cp, szb * sp
    Hx = n_out * (ky * E[2] - czb * E[1])
    Hy = n_out * (czb * E[0] - kx * E[2])
    rays = [c.ravel() for c in (E[0], E[1], Hx, Hy)]
    tx = (k0 * n0 * np.sqrt(u)[:, None] * cp).ravel()
    ty = (k0 * n0 * np.sqrt(u)[:, None] * sp).ravel()
    a = beam.aperture
    if beam.aperture_shape == "square":
        x, wx = _gl(-a, a, n_img)
        X, Y = np.meshgrid(x, x, indexing="ij")
        W = np.outer(wx, wx)
    else:
        r, wr = _gl(0.0, a, n_img)
        f = 2 * np.pi * np.arange(n_img) / n_img
        R, F = np.meshgrid(r, f, indexing="ij")
        X, Y, W = R * np.cos(F), R * np.sin(F), np.outer(wr * r, np.full(n_img, 2 * np.pi / n_img))
    X, Y, W = X.ravel(), Y.ravel(), W.ravel()
    total = 0.0
    for start in range(0, X.size, 256):
        part = slice(start, start + 256)
        plane = np.exp(1j * (np.outer(X[part], tx) + np.outer(Y[part], ty)))
        ex, ey, hx, hy = (plane @ c for c in rays)
        total += np.sum(W[part] * 0.5 * np.real(ex * np.conj(hy) - ey * np.conj(hx)))
    total /= 0.5 * n0 * lam**2
    return -total if reflection else total


def engine(n, kappa, d, lam, beam, pol, coherence=None, tolerance=1e-11):
    return AP._aperture_power(n, d, lam, replace(beam, polarization=pol), coherence, kappa=kappa, tolerance=tolerance)[0]


BRUTE_CASES = (
    ("transmission, Cassegrain 0.5/0.23, disc a = 3", (FILM_N, K3, FILM_D, None),
     ps.FocusedBeam(0.5, 0.23, aperture=3.0), ("left", "x")),
    ("transmission, NA 0.85, square a = 3, focus 2 um deep", (FILM_N, K3, FILM_D, None),
     ps.FocusedBeam(0.85, aperture=3.0, aperture_shape="square", offset=(0, 0, 2.0)), ("right", "x")),
    ("off a metal, NA 0.5 Gaussian fill 1, disc a = 4, focus 1.5 um above", (METAL_N, K3, FILM_D, None),
     ps.FocusedBeam(0.5, mode="reflection", fill=1.0, aperture=4.0, offset=(0, 0, -1.5)), ("left", "y")),
    ("off a metal, Cassegrain, square a = 2.5, focus 1 um deep", (METAL_N, K3, FILM_D, None),
     ps.FocusedBeam(0.5, 0.23, mode="reflection", aperture=2.5, aperture_shape="square", offset=(0, 0, 1.0)),
     ("right", "x")),
    ("off a metal, Cassegrain, square a = 20 (a pixel)", (METAL_N, K3, FILM_D, None),
     ps.FocusedBeam(0.5, 0.23, mode="reflection", aperture=20.0, aperture_shape="square"), ("left",)),
    ("through a 400 um window crossed once, NA 0.5, disc a = 5, condenser at 60 um", (WINDOW_N, K4, WINDOW_D, WINDOW_C),
     ps.FocusedBeam(0.5, aperture=5.0, collection_focus=60.0), ("left", "x")),
)


def image_plane_by_brute_force():
    out = []
    for title, (n, k, d, c), beam, pols in BRUTE_CASES:
        name = f"image plane by brute force: {title}"
        for pol in pols:
            out.append(close(name, f"{pol} pupil: power through the aperture", engine(n, k, d, LAM, beam, pol, c),
                             brute(n, k, d, LAM, beam, pol, c), 1e-11))
    return out


def large_aperture_limit():
    name = "large-aperture limit (Gaussian fill 0.3 on NA 0.5, a = 90 um): the cone average"
    out = []
    wide = dict(fill=0.3, aperture=90.0)
    for pol in ("left", "right", "x"):
        beam = ps.FocusedBeam(0.5, polarization=pol, **wide)
        cone = ps.focused_films(FILM_N, FILM_D, LAM, replace(beam, aperture=None), kappa=K3, tolerance=1e-12).detected[0]
        out.append(close(name, f"chiral film on a substrate, {pol} pupil", engine(FILM_N, K3, FILM_D, LAM, beam, pol),
                         cone, 1e-8))
    beam = ps.FocusedBeam(0.5, mode="reflection", polarization="left", offset=(0, 0, 4.0), **wide)
    cone = ps.focused_films(METAL_N, FILM_D, LAM, replace(beam, aperture=None, offset=(0, 0, 0)), kappa=K3,
                            tolerance=1e-12).detected[0]
    out.append(close(name, "off a metal, left pupil, focus 4 um deep", engine(METAL_N, K3, FILM_D, LAM, beam, "left"),
                     cone, 1e-8))
    # a window crossed once: the single-pass integral, the window lossless and the film achiral
    n, d = WINDOW_N, WINDOW_D
    beam = ps.FocusedBeam(0.5, polarization="x", **wide)

    def single_pass(u):
        theta = np.arcsin(np.sqrt(u))
        theta_w = np.arcsin(np.sin(theta) / n[2].real)
        out_ = 0.0
        for p in "sp":
            into = coh_tmm(p, n[:3], np.array([inf, 1.0, inf]), theta, LAM)["T"]
            back = coh_tmm(p, n[2:], np.array([inf, inf]), theta_w, LAM)["T"]
            out_ += 0.5 * into * back
        return out_ * _sine_weight(u, 0.0, 0.25, 0.3, 0.5)

    want = quad(single_pass, 0.0, 0.25, epsabs=0, epsrel=1e-12, limit=200)[0]
    for pol in ("x", "left"):
        out.append(close(name, f"achiral film before a lossless 400 um window crossed once, {pol} pupil",
                         engine(n, None, d, LAM, beam, pol, WINDOW_C), want, 1e-8))
    return out


def mirror_reimages_the_beam():
    name = "a near-perfect mirror (n = 1e3 + 1e4 i) re-images the beam: power through the aperture / that of the beam alone"
    mirror = np.array([1.0, 1e3 + 1e4j])
    R = coh_tmm("s", mirror, np.array([inf, inf]), 0.0, LAM)["R"]
    out = []
    for z, a, shape in ((0.0, 2.0, "disc"), (3.0, 4.0, "disc"), (-2.0, 3.0, "square")):
        for pol in ("left", "x"):
            refl = engine(mirror, None, np.array([inf, inf]), LAM,
                          ps.FocusedBeam(0.5, 0.23, mode="reflection", aperture=a, aperture_shape=shape,
                                         offset=(0, 0, z)), pol)
            alone = engine(np.array([1.0, 1.0]), None, np.array([inf, inf]), LAM,
                           ps.FocusedBeam(0.5, 0.23, aperture=a, aperture_shape=shape, collection_focus=-2 * z), pol)
            out.append(close(name, f"focus {z:g} um, {shape} a = {a:g}, {pol} pupil", refl, R * alone, 1e-5))
    return out


def radial_profile():
    name = "aperture_flux integrates over the disc to the disc's power (chiral film, Cassegrain, left)"
    beam = ps.FocusedBeam(0.5, 0.23, polarization="left", aperture=6.0, offset=(0, 0, 1.0))
    r, w = _gl(0.0, 6.0, 400)
    flux = ps.aperture_flux(FILM_N, FILM_D, LAM, beam, r, kappa=K3, nodes=512)
    total = 2 * np.pi * np.sum(w * r * sum(flux.values()))
    return [close(name, "2 pi Int rho sum_m S_m drho", total, engine(FILM_N, K3, FILM_D, LAM, beam, "left"), 1e-11)]


def plate_aberration_coefficient():
    name = "plate_aberration: the sin^4 coefficient of t (n_w cos theta_w - cos theta)"
    out = []
    for t, n_w in ((400.0, 1.43), (1000.0, 2.4)):
        # the exact path less its s^0 and s^2 terms, divided by s^4, written without cancellation:
        # sqrt(n^2 - s^2) - n + s^2 / (2n) = -s^4 / (2n (sqrt(n^2 - s^2) + n)^2)
        s = 1e-4
        c4 = t * (1 / (2 * (np.sqrt(1 - s**2) + 1) ** 2) - 1 / (2 * n_w * (np.sqrt(n_w**2 - s**2) + n_w) ** 2))
        out.append(close(name, f"t = {t:g}, n_w = {n_w:g} (s -> 0)", ps.plate_aberration(t, n_w, 1.0), c4, 1e-7))
    return out


CHECKS = (image_plane_by_brute_force, large_aperture_limit, mirror_reimages_the_beam, radial_profile,
          plate_aberration_coefficient)


def all_rows():
    rows = []
    for check in CHECKS:
        rows += check()
    return rows


if __name__ == "__main__":
    report("A film detected through a finite aperture",
           "Generated by `python benchmarks/aperture_checks.py`; `tests/test_aperture.py` asserts every row (lengths "
           "and wavelengths in um). close rows are numpy's isclose / allclose: max |a - b| / (atol + rtol |b|) <= 1.",
           all_rows())
