"""Two-point Green's dyadic of a multilayered sphere: energy transfer and dipole-dipole coupling.

For two points r1, r2 in the same lossless shell the scattered part of the radial Green's function of
order l and polarization p, with radial functionals F at r1 and G at r2 (F, G = a u + b u'), is for
r1 <= r2

    psi_1 xi_2 [sigma_2 F(A_1) G(A_2) + rho_1 sigma_2 F(B_1) G(A_2) + rho_1 F(B_1) G(B_2)
                + R S F(A_1) G(B_2)] / (1 - R S),

with psi_1 xi_2 = P(x_2) (x_1/x_2)^(l+1) jbar(x_1)/jbar(x_2) an explicit geometric factor times
quantities of order unity (and r1 <-> r2, F <-> G otherwise); R S = rho sigma at either point.  At
r1 = r2 it reduces to the forms S, S^m, S^d of :mod:`pystratify.normalized`.  For r1 in shell d1 and
r2 in a shell d2 > d1 (both lossless) the whole field is

    psi_1 C xi_2 [F(A_1) + rho_1 F(B_1)] [G(B_2) + sigma_2 G(A_2)] / (1 - R S),

R S at r1, where the outgoing solution carried through the interfaces between them,
psi_1 C xi_2 = P(x_2) (r1/r2)^(l+1) [jbar(x_1)/jbar(x_2)] prod_j [jbar(x~_j)/jbar(x_j)] [P(x_j)/P(x~_j)] c_j
with the continuity ratios c_j of the radiated amplitude, is again a geometric factor times
quantities of order unity; d1 > d2 follows by reciprocity.  The dyadic follows
from the source functionals of an electric dipole at r1 (local frame, r1 on z) and the M and N
fields at r2 of the axial families m = 0, 1e, 1o, with the conventions of :mod:`pystratify.rates`;
the free part is added in closed form.  Normalization: curl curl G - k^2 G = delta I with k the
wavenumber of the source's shell, so that (6 pi / k) u.G_s(r, r).u = i g of the decay rates.

Summed over m, the dyadic is five series in l whose radial factors depend on the radii of the two points only and
whose angular functions (P_l, P_l^1, pi_l, tau_l) depend on the angle between them only.  For an array of points r2
the points at one radius therefore share one radial computation, and the angular functions of all their angles
come from one recurrence in l.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .convergence import orders_needed, tail_estimate, truncation_order
from .emission import _local_frame
from .normalized import L_CAP, _Sweep
from .rates import _legendre_derivatives, _tetm_functionals
from .solver import TE, TM

__all__ = ["GreenDyadic", "green_dyadic"]

#: Points r2 whose radii agree to this relative difference share one radial computation: the norm of a point built
#: from a radius and two angles is that radius to a few units of the last place.
_SAME_RADIUS = 2e-15
#: Elements of one array of angular functions (orders times angles) evaluated at a time.
_ANGULAR_BLOCK = 2_000_000


@dataclass(frozen=True)
class GreenDyadic:
    """Green's dyadic G(r2, r1) (3, 3), global axes: ``total`` = ``free`` + ``scattered``, in inverse length
    units of the radii; the field of an electric dipole p at r1 is E(r2) = (omega^2 mu_0 mu_1) G p (SI),
    mu_1 that of the shell of r1.  For points in different shells there is no free part (``free`` = 0,
    ``scattered`` = ``total``).  ``k`` is the wavenumber of the shell of r1, ``orders`` the multipoles
    summed.  For an array (M, 3) of points r2 the dyadics are (M, 3, 3), and ``orders`` and ``converged`` are
    (M,), one entry per point."""

    r1: np.ndarray
    r2: np.ndarray
    total: np.ndarray
    scattered: np.ndarray
    free: np.ndarray
    k: float
    orders: int | np.ndarray
    converged: bool | np.ndarray


def _free_dyadic(k, r1, r2):
    """Closed-form free dyadic of a homogeneous medium of wavenumber k."""
    d = np.asarray(r2, float) - np.asarray(r1, float)
    R = np.linalg.norm(d)
    u = d / R
    kr = k * R
    a = 1 + 1j / kr - 1 / kr**2
    b = 1 + 3j / kr - 3 / kr**2
    return (a * np.eye(3) - b * np.outer(u, u)) * np.exp(1j * kr) / (4 * np.pi * R)


def _angular(L, gamma):
    """P_l, P_l^1, tau^0, pi^1, tau^1 at cos(gamma), l = 1..L (Bohren-Huffman, no Condon-Shortley phase): each
    (L,) for one angle, (L, G) for an array of G angles (one recurrence in l for all of them)."""
    gamma = np.asarray(gamma, float)
    ct, st = np.cos(gamma), np.sin(gamma)
    mu = np.atleast_1d(ct)
    p = np.zeros((L + 2, mu.size))
    p[0], p[1] = 1.0, mu
    for l in range(1, L + 1):
        p[l + 1] = ((2 * l + 1) * mu * p[l] - l * p[l - 1]) / (l + 1)
    d1, d2, _ = (v[1:] for v in _legendre_derivatives(L, mu))
    out = p[1 : L + 1], st * d1, -st * d1, d1, ct * d1 - st**2 * d2
    return out if gamma.ndim else tuple(v[:, 0] for v in out)


def _pair_radial(radii, n, mu, k, L, a, b, series_free=False):
    """The factors of the per-order terms that do not depend on the angle between the points: ``val`` and ``der``,
    each (3 sources, L, 3 families, 2 polarizations), the radial Green's function with the dipole's functionals at
    r1 and the value, respectively the derivative, taken at r2; and x2 = k r2.  Scattered part (the whole field if
    r2 is in an outer shell), or the free part as a series with ``series_free``.  They depend on the radii a, b of
    the two points only, so that one call serves every angular separation at these radii."""
    l = np.arange(1, L + 1)
    sweep = _Sweep(radii, n, mu, k, L)
    t = sweep.at(np.array([a, b]))
    x1, x2 = t["x"][0], t["x"][1]
    d, d2 = int(t["shell"][0]), int(t["shell"][1])
    kd, zd = k[d].real, (mu[d] / n[d]).real
    cv, cd = _tetm_functionals(np.array([x1]), np.array([kd]), zd, np.c_[np.eye(3), np.zeros((3, 3))][None], False, l)
    cv, cd = cv[0], cd[0]  # (3 sources, L, 3 families, 2 polarizations)
    pick = lambda name, i: np.moveaxis(t[name][:, i], 0, -1)[None, :, None, :]  # noqa: E731  -> (1, L, 1, 2)
    rho1, sig1, rho2, sig2 = pick("rho", 0), pick("sigma", 0), pick("rho", 1), pick("sigma", 1)
    rp1, rx1, rp2, rx2 = pick("rp", 0), pick("rx", 0), pick("rp", 1), pick("rx", 1)
    P1, P2, lj1, lj2 = pick("P", 0), pick("P", 1), pick("lj", 0), pick("lj", 1)
    rs = rho1 * sig1
    f_psi, f_xi = (cv - cd * rp1) / x1, (cv - cd * rx1) / x1  # source functionals per unit u, applied to psi, xi
    up = ((l + 1) / x2)[None, :, None, None]
    obs = {"val": (1.0, 1.0), "der": (up - rp2, up - rx2)}  # G applied to psi, xi at r2
    out = {}
    with np.errstate(all="ignore"):
        if a <= b:
            pref = P2 * np.exp(((l + 1) * np.log(a / b))[None, :, None, None] + lj1 - lj2)
        else:
            pref = P1 * np.exp(((l + 1) * np.log(b / a))[None, :, None, None] + lj2 - lj1)
        if d2 != d:  # r2 in an outer shell: carried through the interfaces d..d2-1
            log_c, chain = np.zeros((L, 2), complex), np.zeros((L, 2), complex)
            for p in (TM, TE):
                log_c[:, p], chain[:, p] = sweep.transmission(p, d, d2)
            pref = pref * np.exp(log_c)[None, :, None, :] * chain[None, :, None, :]
        for key, (g_psi, g_xi) in obs.items():
            if d2 != d:
                out[key] = pref * (f_psi + rho1 * f_xi) * (g_xi + sig2 * g_psi) / (1 - rs)
            elif series_free:
                out[key] = pref * (f_psi * g_xi if a <= b else g_psi * f_xi)
            elif a <= b:
                br = sig2 * f_psi * g_psi + rho1 * sig2 * f_xi * g_psi + rho1 * f_xi * g_xi + rs * f_psi * g_xi
                out[key] = pref * br / (1 - rs)
            else:
                br = sig1 * g_psi * f_psi + rho2 * sig1 * g_xi * f_psi + rho2 * g_xi * f_xi + rs * g_psi * f_xi
                out[key] = pref * br / (1 - rs)
    return out["val"], out["der"], x2  # (3 sources, L, 3 families, 2)


def _pair_assemble(val, der, x2, gamma):
    """Per-order contributions (L, 3, 3) to (6 pi/(i k_1)) G(r2, r1) at the angle gamma between the points, from the
    radial factors of :func:`_pair_radial`: rows r, theta, phi at r2 (local frame, r2 at polar angle gamma,
    azimuth 0), columns local x, y, z dipoles at r1."""
    L = val.shape[1]
    l = np.arange(1, L + 1)
    ll = (l * (l + 1)).astype(float)
    tai0, tai1 = (2 * l + 1) / ll, 2 * (2 * l + 1) / ll**2
    P_l, P1_l, tau0, pi1, tau1 = _angular(L, gamma)
    terms = np.zeros((L, 3, 3), dtype=complex)
    for j in range(3):
        e_r = tai0 * val[j, :, 0, TM] * ll / x2**2 * P_l + tai1 * val[j, :, 1, TM] * ll / x2**2 * P1_l
        e_t = (tai0 * der[j, :, 0, TM] * tau0 + tai1 * der[j, :, 1, TM] * tau1 + tai1 * val[j, :, 2, TE] * pi1) / x2
        e_p = (-tai0 * val[j, :, 0, TE] * tau0 - tai1 * val[j, :, 1, TE] * tau1 + tai1 * der[j, :, 2, TM] * pi1) / x2
        terms[:, 0, j], terms[:, 1, j], terms[:, 2, j] = 1.5 * e_r, 1.5 * e_t, 1.5 * e_p
    return terms


def _pair_sums(val, der, x2, gammas):
    """The terms of :func:`_pair_assemble` summed over the orders, for an array of G angles: (G, 3, 3).  The radial
    factors are the same for every angle; the angular functions of all the angles come from one recurrence in l."""
    L = val.shape[1]
    l = np.arange(1, L + 1)
    ll = (l * (l + 1)).astype(float)
    tai0, tai1 = (2 * l + 1) / ll, 2 * (2 * l + 1) / ll**2
    gammas = np.atleast_1d(np.asarray(gammas, float))
    sums = np.zeros((gammas.size, 3, 3), dtype=complex)
    step = max(1, _ANGULAR_BLOCK // L)  # the angular functions are (L, G) arrays: a block of angles at a time
    for s in range(0, gammas.size, step):
        P_l, P1_l, tau0, pi1, tau1 = _angular(L, gammas[s : s + step])
        for j in range(3):
            sums[s : s + step, 0, j] = (tai0 * val[j, :, 0, TM] * ll / x2**2) @ P_l + (
                tai1 * val[j, :, 1, TM] * ll / x2**2
            ) @ P1_l
            sums[s : s + step, 1, j] = (
                (tai0 * der[j, :, 0, TM]) @ tau0 + (tai1 * der[j, :, 1, TM]) @ tau1 + (tai1 * val[j, :, 2, TE]) @ pi1
            ) / x2
            sums[s : s + step, 2, j] = (
                -(tai0 * val[j, :, 0, TE]) @ tau0 - (tai1 * val[j, :, 1, TE]) @ tau1 + (tai1 * der[j, :, 2, TM]) @ pi1
            ) / x2
    return 1.5 * sums


def _pair_envelope(val, der, x2):
    """Envelope (L,) of the per-order terms: the same sums with the angular functions replaced by their bounds
    (|P_l| <= 1, |P_l^1|, |pi_l|, |tau_l| <= l(l+1)/2), which decreases monotonically where the terms oscillate in
    l.  It does not depend on the angle."""
    L = val.shape[1]
    l = np.arange(1, L + 1)
    ll = (l * (l + 1)).astype(float)
    tai0, tai1 = (2 * l + 1) / ll, 2 * (2 * l + 1) / ll**2
    m, h = np.abs, ll / 2
    env = sum(
        (tai0 * m(val[j, :, 0, TM]) + tai1 * h * m(val[j, :, 1, TM])) * ll / x2**2
        + (tai0 * (m(der[j, :, 0, TM]) + m(val[j, :, 0, TE])) + tai1 * m(der[j, :, 1, TM]) + tai1 * m(val[j, :, 1, TE]))
        * h
        / x2
        + tai1 * (m(val[j, :, 2, TE]) + m(der[j, :, 2, TM])) * h / x2
        for j in range(3)
    )
    return 1.5 * env


def _pair_terms(radii, n, mu, k, L, a, b, gamma, series_free=False):
    """Per-order contributions (L, 3, 3) to (6 pi/(i k_1)) G(r2, r1), rows r, theta, phi at r2 (local frame,
    r2 at polar angle gamma, azimuth 0), columns local x, y, z dipoles at r1; scattered part (the whole
    field if r2 is in an outer shell), or the free part as a series with ``series_free``; and their envelope
    (L,), the same sums with the angular functions replaced by their bounds (|P_l| <= 1, |P_l^1|, |pi_l|,
    |tau_l| <= l(l+1)/2), which decreases monotonically where the terms oscillate in l."""
    val, der, x2 = _pair_radial(radii, n, mu, k, L, a, b, series_free)
    return _pair_assemble(val, der, x2, gamma), _pair_envelope(val, der, x2)


def _pair_frame(src, fld):
    """Local axes (rows x, y, z, global coordinates) with ``src`` on z and ``fld`` in the xz-plane, and the angle
    between the two points."""
    frame = _local_frame(src)
    v = frame @ fld
    phi = np.arctan2(v[1], v[0])
    turn = np.array([[np.cos(phi), np.sin(phi), 0], [-np.sin(phi), np.cos(phi), 0], [0, 0, 1.0]])
    frame = turn @ frame
    return frame, float(np.arccos(np.clip((frame @ fld)[2] / np.linalg.norm(fld), -1, 1)))


def _to_global(frame, gamma, kd, summed):
    """G(fld, src) in global axes from the summed terms (rows r, theta, phi at the field point, columns the local
    x, y, z at the source), ``kd`` the wavenumber of the source's shell."""
    ct, st = np.cos(gamma), np.sin(gamma)
    basis = np.array([[st, ct, 0.0], [0.0, 0.0, 1.0], [ct, -st, 0.0]])  # columns r, theta, phi at the field point
    g_local = (1j * kd / (6 * np.pi)) * basis @ summed
    return frame.T @ g_local @ frame


def _start_orders(radii, n, wavelength, a, b, d1, d2, tol, l_cap):
    """Orders to start with for a source at the radius a (shell d1) and a field point at b (shell d2)."""
    if d1 != d2:  # the whole field: (r</r>)^l
        q = min(a, b) / max(a, b)
    else:  # reflections inside (r_in^2/(a b))^l and outside (a b/r_out^2)^l
        lo, hi = radii[d1 - 1] if d1 else 0.0, radii[d1] if d1 < radii.size else np.inf
        q = max(a * b / hi**2, lo**2 / (a * b))
    return int(
        min(
            l_cap,
            max(
                32,
                truncation_order(radii[-1], n[-1], wavelength, "near"),
                orders_needed(max(q, 1e-30) ** 0.5, tol, l_cap),
            ),
        )
    )


def _same_radius(shell, b):
    """Index arrays of the points that lie in one shell at one radius (to :data:`_SAME_RADIUS`)."""
    order = np.lexsort((b, shell))
    groups, start = [], 0
    for j in range(1, order.size + 1):
        first = order[start]
        if j == order.size or shell[order[j]] != shell[first] or b[order[j]] - b[first] > _SAME_RADIUS * b[order[j]]:
            groups.append(order[start:j])
            start = j
    return groups


def _green_dyadic_points(radii, n, wavelength, r1, r2, mu, l_max, tol, l_cap):
    """:func:`green_dyadic` for an array (M, 3) of points r2.  The points are grouped by shell and radius; a group
    takes one radial computation (:func:`_pair_radial`) and one recurrence of the angular functions for all its
    points, and as many orders as its most demanding point needs."""
    a, b = np.linalg.norm(r1), np.array([np.linalg.norm(p) for p in r2])
    if r1.shape != (3,) or not len(r2) or not (a > 0 and np.all(b > 0)) or any(np.allclose(r1, p) for p in r2):
        raise ValueError("r1 and r2 must be distinct, nonzero 3-vectors")
    d1, d2 = int(np.searchsorted(radii, a, side="right")), np.searchsorted(radii, b, side="right")
    shells = np.r_[d1, d2]
    if np.any(n[shells].imag != 0) or np.any(mu[shells].imag != 0):
        raise ValueError("the points' shells must be lossless")
    k = 2 * np.pi * n / wavelength
    scattered, free = np.zeros((len(r2), 3, 3), complex), np.zeros((len(r2), 3, 3), complex)
    orders, converged = np.zeros(len(r2), int), np.zeros(len(r2), bool)
    for idx in _same_radius(d2, b):
        bg, dg = b[idx[0]], int(d2[idx[0]])
        swap = d1 > dg  # reciprocity, mu_1 G(r2, r1) = mu_2 G(r1, r2)^T: the source is taken at r2
        frames = [_pair_frame(r2[i], r1) if swap else _pair_frame(r1, r2[i]) for i in idx]
        gammas = np.array([gamma for _, gamma in frames])
        sa, sb, sd, fd = (bg, a, dg, d1) if swap else (a, bg, d1, dg)  # source and field: radii, shells
        L = int(l_max) if l_max is not None else _start_orders(radii, n, wavelength, sa, sb, sd, fd, tol, l_cap)
        while True:
            val, der, x2 = _pair_radial(radii, n, mu, k, L, sa, sb)
            summed = _pair_sums(val, der, x2, gammas)
            scale = np.max(np.abs(summed), axis=(1, 2))
            ok = tail_estimate(_pair_envelope(val, der, x2)[-4:]) <= tol * np.maximum(scale, np.finfo(float).tiny)
            if l_max is not None or ok.all() or L >= l_cap:
                break
            L = min(2 * L, l_cap)
        kd = k[sd].real
        f = (mu[dg] / mu[d1]).real
        for (frame, gamma), sums, i in zip(frames, summed, idx):
            g = _to_global(frame, gamma, kd, sums)
            scattered[i] = f * g.T if swap else g
            if dg == d1:
                free[i] = _free_dyadic(kd, r1, r2[i])
        orders[idx], converged[idx] = L, ok
    return GreenDyadic(
        r1=r1, r2=r2, total=free + scattered, scattered=scattered, free=free, k=k[d1].real, orders=orders,
        converged=converged,
    )  # fmt: skip


def green_dyadic(radii, n, wavelength, r1, r2, mu=None, l_max=None, tol=1e-12, l_cap=L_CAP) -> GreenDyadic:
    """Green's dyadic G(r2, r1) between two points (Cartesian, length units of ``radii``) in lossless
    shells, the same or different ones, from the normalized formulation; geometry and materials as in
    :func:`~pystratify.decay_rates`.  ``l_max=None`` sums until the remainder meets ``tol`` relative to
    the largest element (doubling up to ``l_cap``).

    ``r2`` is one point or an array (M, 3) of points, for which the result holds (M, 3, 3) dyadics.  The points of
    the array that lie at one radius share one radial computation, so that the dyadic along an arc, or over a
    sphere, costs little more than at one point; each agrees with the dyadic of that point alone within ``tol``."""
    radii = np.atleast_1d(np.asarray(radii, float))
    n = np.atleast_1d(np.asarray(n, complex))
    mu = np.ones(n.size, complex) if mu is None else np.atleast_1d(np.asarray(mu, complex))
    r2 = np.asarray(r2, float)
    if r2.ndim == 2 and r2.shape[1] == 3:
        return _green_dyadic_points(radii, n, wavelength, np.asarray(r1, float).ravel(), r2, mu, l_max, tol, l_cap)
    r1, r2 = np.asarray(r1, float).ravel(), r2.ravel()
    a, b = np.linalg.norm(r1), np.linalg.norm(r2)
    if r1.shape != (3,) or r2.shape != (3,) or not (a > 0 and b > 0) or np.allclose(r1, r2):
        raise ValueError("r1 and r2 must be distinct, nonzero 3-vectors")
    d1, d2 = (int(np.searchsorted(radii, v, side="right")) for v in (a, b))
    if np.any(n[[d1, d2]].imag != 0) or np.any(mu[[d1, d2]].imag != 0):
        raise ValueError("the points' shells must be lossless")
    if d1 > d2:  # reciprocity: mu_1 G(r2, r1) = mu_2 G(r1, r2)^T
        g = green_dyadic(radii, n, wavelength, r2, r1, mu, l_max, tol, l_cap)
        f = (mu[d2] / mu[d1]).real
        k1 = 2 * np.pi * n[d1].real / wavelength
        return GreenDyadic(r1, r2, f * g.total.T, f * g.scattered.T, g.free.T, k1, g.orders, g.converged)
    k = 2 * np.pi * n / wavelength
    frame, gamma = _pair_frame(r1, r2)  # local axes with r1 on z and r2 in the xz-plane
    L = int(l_max) if l_max is not None else _start_orders(radii, n, wavelength, a, b, d1, d2, tol, l_cap)
    while True:
        terms, env = _pair_terms(radii, n, mu, k, L, a, b, gamma)
        scale = np.max(np.abs(terms.sum(axis=0)))
        ok = bool(tail_estimate(env[-4:]) <= tol * max(scale, np.finfo(float).tiny))
        if l_max is not None or ok or L >= l_cap:
            break
        L = min(2 * L, l_cap)
    kd = k[d1].real
    scattered = _to_global(frame, gamma, kd, terms.sum(axis=0))
    free = _free_dyadic(kd, r1, r2) if d1 == d2 else np.zeros((3, 3), complex)
    return GreenDyadic(
        r1=r1, r2=r2, total=free + scattered, scattered=scattered, free=free, k=kd, orders=L, converged=ok
    )
