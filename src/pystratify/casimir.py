"""Casimir-Polder potential of a ground-state atom in or near a multilayered sphere, or in a film stack.

For an isotropic electric polarizability alpha(i xi) (Buhmann & Welsch, Prog. Quantum Electron. 31,
51 (2007), Eq. (110)),

    U(r) = (hbar mu_0 / 2 pi) int_0^inf dxi xi^2 alpha(i xi) Tr G_s(r, r, i xi),

with the scattered Green's dyadic at imaginary frequency.  The trace is the dipole series of the
normalized formulation at k = i xi n(i xi)/c, Tr G_s = (i k / 6 pi)(g_perp + 2 g_par) (shell
normalization, as for the decay rates and the shift), and with alpha = 4 pi eps_0 alpha_V in volume
units

    U(r) = -(hbar / 3 pi c^3) int_0^inf dxi xi^3 n_d(i xi) alpha_V(i xi) [g_perp + 2 g_par](i xi).

At imaginary frequency every auxiliary function is real up to a fixed phase (P real, A and B
imaginary, jbar real), the Hankel-type solution decays like exp(-kappa r), and the normalized
series converge geometrically at the emitter as for real frequencies; nothing can overflow.
The integral is done by Gauss-Legendre quadrature in ln xi.

In a stack the trace is an integral over the in-plane wavenumber q, kappa = sqrt(q^2 + (n xi/c)^2), azimuth averaged:

    U = (hbar/(2 pi c^2)) int dxi xi^2 mu alpha_V int dq (q/kappa) Tr_E [ e_up (R_d D) + e_down (R_u U) ],

with the reflections R of the two sides, multiple ones summed in U and D, exactly the spectrum of
:mod:`pystratify.anisotropic_emission` with k0 -> i xi/c. The solver of :mod:`pystratify.anisotropic` holds there as it is,
so the layers may be any media and carry sheets.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .energy import gauss_legendre
from .normalized import L_CAP, _complex_converged, _dipole_series, _Sweep
from .convergence import orders_needed

__all__ = ["CasimirPolder", "casimir_polder", "casimir_polder_films"]

HBAR = 1.054571817e-34  # J s
C_NM = 2.99792458e17  # speed of light, nm/s


@dataclass(frozen=True)
class CasimirPolder:
    """Casimir-Polder potential ``energy`` (J) at the radii ``r``; ``xi`` and ``integrand`` (P, X) are the
    quadrature nodes (rad/s) and xi^3 n_d alpha_V [g_perp + 2 g_par], ``orders`` the most multipoles used."""

    r: np.ndarray
    energy: np.ndarray
    xi: np.ndarray
    integrand: np.ndarray
    orders: int
    converged: np.ndarray

    @property
    def frequency(self) -> np.ndarray:
        """U / h in Hz."""
        return self.energy / (2 * np.pi * HBAR)


def casimir_polder(radii, eps, r, polarizability, mu=None, xi_range=(1e9, 1e19), nodes=96, tol=1e-10, l_cap=L_CAP):
    """Casimir-Polder potential of an atom at radius (radii) ``r`` (nm), in any layer.

    ``eps(xi)`` and ``mu(xi)`` (optional) return the (N + 1,) permittivities and permeabilities of the
    layers at imaginary frequency i xi (xi in rad/s; real and >= 1 for passive media), host last.
    ``polarizability(xi)`` is the atom's isotropic polarizability alpha(i xi) / (4 pi eps_0) in nm^3.
    The integral over xi runs over ``xi_range`` with ``nodes`` Gauss-Legendre nodes in ln xi; every
    order sum meets ``tol`` (automatic truncation, at most ``l_cap`` orders).  Lengths in nm.
    """
    radii = np.atleast_1d(np.asarray(radii, dtype=float))
    r = np.atleast_1d(np.asarray(r, dtype=float))
    if np.any(~(r > 0)) or np.any(np.isin(r, radii)):
        raise ValueError("positions must be positive and off the interfaces")
    shells = np.searchsorted(radii, r, side="right")
    t, w = gauss_legendre(nodes)
    lo, hi = np.log(xi_range[0]), np.log(xi_range[1])
    ln_xi = 0.5 * (hi - lo) * t + 0.5 * (hi + lo)
    xi, w = np.exp(ln_xi), 0.5 * (hi - lo) * w * np.exp(ln_xi)  # d xi = xi d ln xi
    q = np.max(np.minimum(radii[None, :] / r[:, None], r[:, None] / radii[None, :]))
    integrand = np.zeros((r.size, xi.size))
    ok = np.ones(r.size, dtype=bool)
    used = 0
    for i, x in enumerate(xi):
        e = np.atleast_1d(np.asarray(eps(x), dtype=complex))
        m = np.ones_like(e) if mu is None else np.atleast_1d(np.asarray(mu(x), dtype=complex))
        if e.shape != (radii.size + 1,) or m.shape != e.shape:
            raise ValueError(f"eps and mu must return ({radii.size + 1},) arrays, host last")
        n = np.sqrt(e * m).real + 0j  # real at imaginary frequency for passive media
        k = 1j * (x / C_NM) * n
        L = int(min(l_cap, max(32, orders_needed(q, tol, l_cap))))
        while True:
            terms = _Sweep(radii, n, m, k, L).at(r)
            g, _ = _dipole_series(terms, "electric")
            good = _complex_converged(g, tol)
            if good.all() or L >= l_cap:
                break
            L = min(2 * L, l_cap)
        used = max(used, L)
        ok &= good
        trace = (g[:, :, 0] + 2 * g[:, :, 1]).sum(axis=1).real
        integrand[:, i] = x**3 * n[shells].real * polarizability(x) * trace
    energy = -HBAR / (3 * np.pi * C_NM**3) * integrand @ w
    return CasimirPolder(r=r, energy=energy, xi=xi, integrand=integrand, orders=used, converged=ok)


def casimir_polder_films(thickness, media, layer, depth, polarizability, sheets=None, xi_range=(1e9, 1e19), nodes=96,
                         wavenumbers=48, azimuths=None):
    """Casimir-Polder potential of an atom in region ``layer`` of a film stack, at ``depth`` (nm; scalar or (P,)) as
    :class:`~pystratify.AnisotropicFilmSource` counts it: negative in the first half-space, below the top of a layer.

    ``media(xi)``: the regions at imaginary frequency i xi (xi in rad/s), indices or :class:`~pystratify.Medium`; the
    atom's region and both half-spaces isotropic. ``sheets(xi)`` (optional): as in
    :func:`~pystratify.solve_anisotropic_films`. ``thickness`` in nm, inf for the half-spaces. ``polarizability(xi)``:
    alpha(i xi)/(4 pi eps_0) in nm^3, isotropic. ``azimuths``: directions of q averaged, by default 1 where every layer is
    axial about the normal and 16 otherwise. ``converged`` compares ``wavenumbers`` with 3/4 of them, to 1e-6."""
    depth = np.atleast_1d(np.asarray(depth, float))
    d = np.asarray(thickness, float)
    if not 12 <= wavenumbers <= 150:
        raise ValueError("wavenumbers must be in 12..150")
    if d.ndim != 1 or d.size < 2 or not (np.isinf(d[0]) and np.isinf(d[-1])) or not 0 <= layer < d.size:
        raise ValueError("the stack needs infinite half-spaces first and last, and the atom a region of it")
    if np.any(depth >= 0) if layer == 0 else np.any(depth <= 0) or np.any(depth >= d[layer]):
        raise ValueError("the atom must lie strictly inside its region")
    t, w = gauss_legendre(nodes)
    lo, hi = np.log(xi_range[0]), np.log(xi_range[1])
    xi = np.exp(0.5 * (hi - lo) * t + 0.5 * (hi + lo))
    w = 0.5 * (hi - lo) * w * xi
    integrand, coarse = (np.array([[_film_trace(d, media(x), layer, z, None if sheets is None else sheets(x), x / C_NM, count, azimuths)
                                    * x**2 * polarizability(x) for x in xi] for z in depth]) for count in (wavenumbers, 3 * wavenumbers // 4))
    energy, other = (HBAR / (2 * np.pi * C_NM**2) * v @ w for v in (integrand, coarse))
    return CasimirPolder(r=depth, energy=energy, xi=xi, integrand=integrand, orders=wavenumbers,
                         converged=np.abs(energy - other) <= 1e-6 * np.abs(energy))


def _film_trace(d, media, layer, depth, sheets, k, count, azimuths):
    """mu int dq (q/kappa) Tr_E [...] (1/nm) at k0 = i k."""
    from .anisotropic import _I2, _as_medium, _isotropic_modes, _rotation, _Stack
    from .chiral_planar import _inv2
    from .interfaces import Interface, insert_sheets

    media = [_as_medium(m) for m in media]
    if len(media) != d.size or not all(media[j].is_isotropic for j in (0, layer, d.size - 1)):
        raise ValueError("media must match the thicknesses, isotropic around the atom and in both half-spaces")
    axial = all(m.is_axial for m in media)
    media, sizes, regions = insert_sheets(media, d, sheets, 1j * k)
    layer = regions[layer]
    n, mu = float(media[layer].index.real), float(media[layer].mu[0, 0].real)
    gaps = (np.inf if layer == 0 else depth, -depth if layer == 0 else sizes[layer] - depth)
    # kappa = n k + s/(2 gap), Gauss-Laguerre in s for the slowest exponential
    s, w = np.polynomial.laguerre.laggauss(count)
    s, w = s[:, None], (w * np.exp(s))[:, None]
    scale = 2 * min(gaps)
    kappa = n * k + s / scale
    q = np.sqrt(kappa**2 - (n * k) ** 2)
    K, v = q / (1j * k), kappa / (n * k)                            # K = q/k0; v = k_z/(n k0), real
    turns = 2 * np.pi * np.arange(azimuths or (1 if axial else 16)) / (azimuths or (1 if axial else 16))
    R = []
    for side, gap in enumerate(gaps):
        if np.isinf(gap):
            R.append(np.zeros((1, 1, 2, 2), complex))
            continue
        order = range(layer - 1, -1, -1) if side == 0 else range(layer + 1, len(media))
        flip = np.diag([1.0, -1.0, -1.0]) if side == 0 else np.eye(3)
        inner = [media[j].rotated(flip) for j in order][:-1]
        tensors = [m if isinstance(m, Interface) else np.stack([m.rotated(_rotation(2, p if side == 0 else -p)).tensor for p in turns])[None]
                   for m in inner]
        exterior = media[order[-1]]
        shape = (count, turns.size)
        leaving = _isotropic_modes(exterior.index, exterior.mu[0, 0], K)[0]
        stack = _Stack(tensors, [1j * k * sizes[j] for j in order][:-1], np.broadcast_to(leaving, shape + (4, 2)), np.broadcast_to(K, shape))
        r = stack.enter(*_isotropic_modes(n, mu, K))[0]
        R.append(r * np.exp(-2 * kappa * gap)[..., None, None])
    u, zero, one = K / n, np.zeros_like(K), np.ones_like(K)
    up, down = (np.stack([np.stack([c, zero, -u], -1), np.stack([zero, one, zero], -1)], -2) for c in (-v, v))
    Ru, Rd = R
    U = _inv2(_I2 - Rd @ Ru) @ (up + Rd @ down)
    D = down + Ru @ U
    trace = np.sum(up * (Rd @ D) + down * (Ru @ U), (-2, -1)).mean(-1, keepdims=True).real
    return mu * float(np.sum(w * trace)) / scale
