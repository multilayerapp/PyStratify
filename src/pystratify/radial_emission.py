"""Point sources in cylinders and spheres of general media: electric, magnetic and chiral dipoles of any orientation.

The regions are those of :mod:`pystratify.anisotropic_radial`; the source region and the host are isotropic and lossless.
Moments are on the local axes at the source: (rho, phi, z) in a cylinder, (theta, phi, r) in a sphere, with m the dual
moment of the package (:func:`~pystratify.dipole_far_field`). Rates are 6 x 6 matrices over (p, m) as in films
(:class:`~pystratify.DipoleFilmRates`), relative to the source in its own infinite medium.

A source makes the tangential fields of every partial wave jump at its radius. The jump sends out an outgoing wave c_0
and inwards a regular one d_0; with R_i and R_o the reflections of the body inside and outside the source's radius,

    c = (1 - R_i R_o)^-1 (c_0 + R_i d_0),    d = d_0 + R_o c,

and the reflected field J R_o c + H R_i d at the source, never a difference of near fields, gives the total rate. The
escaping and absorbed powers are the fluxes of c and d through the interfaces: an independent path.

A cylinder integrates over the axial wavenumber, both signs. Without loss its guided modes are poles on the real axis: the
total is taken along a path around them, and the guided power is the total less the escape, as in films."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .anisotropic import _I2, _as_medium, _gram, _loss
from .anisotropic_emission import DipoleRates
from .anisotropic_radial import _checked
from .chiral_planar import _inv2
from .farfield import angular_functions
from .integration import integrate_batched
from .interfaces import Interface, insert_sheets
from .radial import _TURN, Body, Channels, _bessel_layer, _march

__all__ = ["DipoleRadialRates", "AnisotropicCylinderSource", "AnisotropicSphereSource"]

_CHANNELS = 3000                    # partial waves solved together


@dataclass(frozen=True)
class DipoleRadialRates(DipoleRates):
    """Rates of every dipole at one point of a cylinder or sphere, as 6 x 6 Hermitian matrices over (p, m) on the local
    axes: ``total``, ``escape``, ``guided`` (cylinders), ``absorbed``, and its parts ``absorbed_by_region`` (regions,
    6, 6) and ``absorbed_by_sheet`` (sheets, 6, 6).
    ``orders``: the largest m or l; ``converged`` covers the quadrature, the orders and the balance of the powers."""

    total: np.ndarray
    escape: np.ndarray
    guided: np.ndarray
    absorbed: np.ndarray
    absorbed_by_region: np.ndarray
    absorbed_by_sheet: np.ndarray
    shift: np.ndarray
    error: float
    balance_error: float
    evaluations: int
    orders: int
    converged: bool
    admittance: float


def _dagger(m):
    return np.conj(np.swapaxes(m, -1, -2))


class _Source:
    geometry = ""

    def __init__(self, radii, media, wavelength, radius, sheets):
        self.radii, media = _checked(radii, media, wavelength, self.geometry)
        self.wavelength, self.k0 = float(wavelength), 2 * np.pi / wavelength
        if not np.isfinite(radius) or radius < 0 or np.any(self.radii == radius):
            raise ValueError("the source radius must be nonnegative and off the interfaces")
        self.media, x, self.regions = insert_sheets(media, self.radii, sheets, self.k0, True)
        self.x = self.k0 * x
        self.layer = self.regions[int(np.searchsorted(self.radii, radius))]
        m = self.media[self.layer]
        if not m.is_isotropic or m.index.imag != 0 or m.mu[0, 0].imag != 0 or m.index.real <= 0 or m.mu[0, 0].real <= 0:
            raise ValueError("the source region must be isotropic and lossless, eps and mu positive")
        self.lossy = []
        for j, medium in enumerate(self.media[:-1]):
            if isinstance(medium, Interface):
                if medium.check_source():
                    self.lossy.append(j)
                continue
            loss, size = _loss(medium.tensor), np.max(np.abs(medium.tensor))
            if loss[0] < -1e-12 * size:
                raise ValueError("a point source needs passive media: (M - M^H)/2i >= 0 for the 6 x 6 tensor M of each region "
                                 "(a lossy kappa needs magnetic loss too, eps'' mu'' >= kappa''^2)")
            if np.any(loss > 1e-15 * size):
                self.lossy.append(j)
            elif np.linalg.eigvalsh(medium.tensor)[0] <= 0:
                raise ValueError("a lossless medium with a negative permittivity or permeability has undamped surface modes: "
                                 "give it a small loss")
        self.ns, self.mus = float(m.index.real), float(m.mu[0, 0].real)
        self.Y = self.ns / self.mus
        self.radius = float(radius)
        # on the axis or at the centre only the lowest orders act, and their limit is reached with an error (radius / R)^2
        self.x0 = self.k0 * max(self.radius, 1e-6 * self.radii[0])
        self.gap = self.k0 * float(np.min(np.abs(self.radii - self.radius)))

    def _jump(self, ch):
        """The jump of the scaled tangential fields (C, 4, 6) and the field (C, 6, 4) at the source, film axes."""
        K1, K2 = ch.K1 / self.x0, ch.K2
        eps, mu = self.ns * self.Y, self.mus
        zero, one = np.zeros_like(K1), np.ones_like(K1)
        i = 1j
        jump = np.stack([np.stack(v, -1) for v in (
            (zero, zero, -i * K1 / eps, zero, i * one, zero), (zero, zero, -i * K2 / eps, -i * one, zero, zero),
            (zero, -i * one, zero, zero, zero, -i * K1 / mu), (i * one, zero, zero, zero, zero, -i * K2 / mu))], -2)
        # E_n = -(K1 H2 - K2 H1)/eps, H_n = (K1 E2 - K2 E1)/mu
        field = np.stack([np.stack(v, -1) for v in (
            (one, zero, zero, zero), (zero, one, zero, zero), (zero, zero, K2 / eps, -K1 / eps),
            (zero, zero, one, zero), (zero, zero, zero, one), (-K2 / mu, K1 / mu, zero, zero))], -2)
        return jump, field

    def _solve(self, ch, powers=True):
        """(green (C, 6, 6), host amplitudes (C, 2, 6), flux lost in each region (regions, C, 6, 6))."""
        s, N, x0 = self.layer, len(self.x), self.x0
        body = Body(self.media, self.x, ch)
        own = body.columns[s]
        self._host_mix = body.columns[-1].mix(1) if self.geometry == "cylinders" else _I2
        J, H, lj, lh = own.at(x0)
        jump, field = self._jump(ch)
        # Psi(x0+) - Psi(x0-) = H c0 - J d0
        direct = np.linalg.solve(np.concatenate([H, -J], -1), jump)
        c0, d0 = direct[..., :2, :], direct[..., 2:, :]
        zero = np.zeros(J.shape[:1] + (2, 2), complex)
        Ri = Ro = zero
        with np.errstate(under="ignore", over="ignore", invalid="ignore"):    # evanescent waves at infinity: masked later
            if s > 0:
                J1, H1, lj1, lh1 = own.at(self.x[s - 1])
                (aj, bj), (ah, bh) = ch.waves(J1, self.x[s - 1]), ch.waves(H1, self.x[s - 1])
                G = body.inner[s - 1]
                raw_i = _inv2(ah - G @ bh) @ (G @ bj - aj)                      # outgoing per regular, scaled at x[s-1]
                Ri = np.exp(lh - lh1)[..., None] * raw_i * np.exp(lj1 - lj)[..., None, :]
            if s < N:
                J2, H2, lj2, lh2 = own.at(self.x[s])
                (Aj, Bj), (Ah, Bh) = ch.waves(J2, self.x[s]), ch.waves(H2, self.x[s])
                gamma = body.outer[s]
                raw_o = _inv2(Bj - gamma @ Aj) @ (gamma @ Ah - Bh)                # regular per outgoing, scaled at x[s]
                Ro = np.exp(lj - lj2)[..., None] * raw_o * np.exp(lh2 - lh)[..., None, :]
            c = _inv2(_I2 - Ri @ Ro) @ (c0 + Ri @ d0)
            d = d0 + Ro @ c
            green = field @ (J @ (Ro @ c) + H @ (Ri @ d))
            if not powers:
                return green, None, None
            lost = np.zeros((N,) + green.shape, complex)
            if s < N:
                a = (Ah + Aj @ raw_o) @ (np.exp(lh2 - lh)[..., None] * c)
                for j in range(s + 1, N):
                    T = body.shells[j]
                    after = _inv2(_I2 - T[1] @ body.outer[j]) @ T[0] @ a
                    if j in self.lossy:
                        lost[j] = _flux(a, body.outer[j - 1]) - _flux(after, body.outer[j])
                    a = after
                Hh, lhh = body.host[1], body.host[3]
                out = _inv2(ch.waves(Hh, self.x[-1])[0]) @ a * np.exp(-lhh)[..., None]
            else:
                out = np.exp(-lh)[..., None] * c
            if s > 0:
                b = (bj + bh @ raw_i) @ (np.exp(lj1 - lj)[..., None] * d)
                for j in range(s - 1, -1, -1):
                    if j == 0:
                        if 0 in self.lossy:
                            lost[0] = _flux(b, body.inner[0])
                        break
                    T = body.shells[j]
                    after = _inv2(_I2 - T[2] @ body.inner[j - 1]) @ T[3] @ b
                    if j in self.lossy:
                        lost[j] = _flux(b, body.inner[j]) - _flux(after, body.inner[j - 1])
                    b = after
        return green, out, lost

    def _package(self, green, escape, lost, error, evaluations, orders, tail, tolerance):
        """Rates from the integrated or summed matrices on the local axes; ``green`` without its homogeneous part."""
        total = np.diag(np.r_[np.ones(3), np.full(3, self.Y**2)]) + (green - _dagger(green)) / 2j
        hermitian = lambda m: (m + _dagger(m)) / 2                                        # noqa: E731
        escape, lost = hermitian(escape), hermitian(lost)
        absorbed = lost.sum(0)
        rest = total - escape - absorbed
        scale = np.outer(*(np.r_[np.ones(3), np.full(3, self.Y)],) * 2)
        size = max(1.0, float(np.max(np.abs(total) / scale)))
        if self.geometry == "cylinders" and not self.lossy:
            guided, balance = rest, np.nan
            sound = np.linalg.eigvalsh(guided / scale)[0] >= -tolerance * size
        else:
            guided, balance = np.zeros((6, 6), complex), float(np.max(np.abs(rest) / scale))
            sound = balance <= tolerance * size
        layers = self.regions[:-1]
        converged = bool(sound and error <= tolerance * size and tail <= tolerance * size)
        return DipoleRadialRates(total, escape, guided, absorbed, lost[layers], np.delete(lost, layers, 0), -hermitian(green) / 2, error + tail, balance, evaluations, orders, converged, self.Y)


def _flux(a, reflection):
    """|a|^2 - |b|^2, twice the power carried away from the source by the waves ``a``."""
    return _gram(a) - _gram(reflection @ a)


class AnisotropicCylinderSource(_Source):
    """A point dipole at ``radius`` in or beside concentric cylinders of general media (``media`` on (rho, phi, z), as
    :func:`~pystratify.solve_anisotropic_cylinder`, and ``sheets``)."""

    geometry = "cylinders"

    def __init__(self, radii, media, wavelength, radius, m_max=None, sheets=None):
        super().__init__(radii, media, wavelength, radius, sheets)
        bound = lambda M: np.sqrt(np.linalg.norm(M[:3, :3], 2) * np.linalg.norm(M[3:, 3:], 2)) + max(         # noqa: E731
            np.linalg.norm(M[:3, 3:], 2), np.linalg.norm(M[3:, :3], 2))
        self.slowest = max(bound(m.tensor) for m in self.media if not isinstance(m, Interface))
        self.plasmons = [k for m in self.media if isinstance(m, Interface) and (k := m.plasmon()) and k < self.slowest + 18 / self.gap]
        self.b_max = max(2 * self.ns, 1.5 * self.slowest) + 18 / self.gap
        self.m_max = None if m_max is None else int(m_max)
        if m_max is not None and not 1 <= m_max <= 1500:
            raise ValueError("m_max must be an integer in 1..1500")

    def _orders(self, tolerance):
        if self.m_max is not None:
            return self.m_max
        ratio = max(np.minimum(self.radii / max(self.radius, 1e-300), self.radius / self.radii)) if self.radius else 0.0
        if ratio == 0.0:
            return 2
        size = self.slowest * self.x[-1]
        return min(1500, max(int(np.ceil(size + 4 * size ** (1 / 3) + 4)), int(np.ceil((-np.log(tolerance) + 6) / (-2 * np.log(ratio)))) + 6))

    def _spectral(self, b, m_max, powers, green=True):
        """Integrands at axial wavenumbers b (B,): (B, 6 (green, tail, escape, regions...), 6, 6) on the local axes."""
        b = np.asarray(b, complex)
        lines = [m.index.real for m in self.media if m.is_isotropic and m.index.imag == 0]
        for line in lines:                                          # q = 0 exactly at a light line: step 1e-12 off it
            for sign in (1, -1):
                near = np.abs(b - sign * line) < 1e-12 * line
                b = np.where(near, sign * line * (1 + np.where(np.abs(b.real) >= line, 1e-12, -1e-12)), b)
        orders = np.arange(-m_max, m_max + 1)
        ch = Channels("cylinders", np.tile(orders, b.size), np.repeat(b, orders.size))
        g, out, lost = self._solve(ch, powers)
        shape = (b.size, orders.size, 6, 6)
        constant = 3 / (2 * np.pi * self.ns * self.mus * self.x0)
        g = constant * g.reshape(shape)
        edge = np.abs(orders) >= max(1, m_max - 2)
        parts = [g.sum(1), g[:, edge].sum(1) if self.radius else np.zeros((b.size, 6, 6))]
        if powers:
            host = self.media[-1]
            weight = np.array([host.eps[0, 0].real, host.mu[0, 0].real]) * 2 / np.pi
            radiating = np.abs(b.real) < host.index.real
            # evanescent waves carry no power away, and their amplitudes at infinity overflow
            out = self._host_mix @ np.where(np.repeat(radiating, orders.size)[:, None, None], out, 0)
            escape = _dagger(out) @ (weight[:, None] * out)
            parts.append(constant * escape.reshape(shape).sum(1))
            parts += [constant / 2 * v.reshape(shape).sum(1) for v in lost]
        # film axes (phi, z, rho) back to (rho, phi, z)
        return _TURN.T @ np.stack(parts, 1) @ _TURN

    def rates(self, tolerance=1e-6, max_evaluations=100000):
        """:class:`DipoleRadialRates` to ``tolerance`` (relative to the largest element of the total)."""
        m_max = self._orders(tolerance)
        batch = max(1, _CHANNELS // (2 * m_max + 1))
        N, host = len(self.x), self.media[-1].index.real
        lines = sorted({v for m in self.media if m.is_isotropic and (v := float(m.index.real)) < self.b_max})
        lines += self.plasmons
        both = lambda v: sorted({s * float(u) for u in v for s in (1, -1)})                    # noqa: E731
        if self.lossy:
            whole = integrate_batched(lambda b: self._spectral(b, m_max, True), both([0.0, *lines, self.b_max]), tolerance / 4,
                                      max_evaluations, batch)
            value, error, count = whole.value, whole.error, whole.evaluations
        else:
            turn = 1.2 * max(host, self.slowest)

            def path(t):
                # around the poles: below the real axis for b > 0, above it for b < 0
                sign = np.where(t < np.pi, -1.0, 1.0)
                s = np.where(t < np.pi, np.pi - t, t - np.pi)
                b = sign * (turn / 2 * (1 - np.cos(s)) - 0.25j * turn * np.sin(s))
                slope = turn / 2 * np.sin(s) - 0.25j * turn * np.cos(s)
                return self._spectral(b, m_max, False) * slope[:, None, None, None]
            end = max(self.b_max, 1.5 * turn)
            pieces = [integrate_batched(path, [0, np.pi, 2 * np.pi], tolerance / 4, max_evaluations, batch)]
            pieces += [integrate_batched(lambda b: self._spectral(b, m_max, False), ends, tolerance / 4, max_evaluations, batch)
                       for ends in ([-end, -turn], [turn, end])]
            real = integrate_batched(lambda b: self._spectral(b, m_max, True)[:, 2:], both([0.0, *(v for v in lines if v < host), host]),
                                     tolerance / 4, max_evaluations, batch)
            value = np.concatenate([sum(p.value for p in pieces), real.value])
            error, count = sum(p.error for p in pieces) + real.error, sum(p.evaluations for p in pieces) + real.evaluations
        scale = np.outer(*(np.r_[np.ones(3), np.full(3, self.Y)],) * 2)
        tail = float(np.max(np.abs(value[1]) / scale))
        return self._package(value[0], value[2], value[3:3 + N], error, count, m_max, tail, tolerance)

    def pattern(self, theta, phi=0.0, moment=(0, 0, 0), magnetic=(0, 0, 0), m_max=None):
        """Power per solid angle in the host, ``theta`` from the axis and ``phi`` from the source's azimuth, in units of
        the source's power in its infinite medium."""
        s, norm = _moments(moment, magnetic, self.Y)
        theta, phi = np.broadcast_arrays(np.asarray(theta, float), np.asarray(phi, float))
        m_max, host = m_max or self._orders(1e-10), self.media[-1]
        n = host.index.real
        cos = np.cos(np.clip(theta, 1e-6, np.pi - 1e-6))
        out = np.zeros(theta.shape)
        orders = np.arange(-m_max, m_max + 1)
        weight = np.array([host.eps[0, 0].real, host.mu[0, 0].real])
        for c in np.unique(cos):
            ch = Channels("cylinders", orders, n * c)
            amplitude = self._solve(ch)[1] @ (_TURN @ s)                                        # (orders, 2)
            amplitude = (self._host_mix @ amplitude[..., None])[..., 0]
            at = cos == c
            far = np.exp(1j * np.outer(phi[at] - np.pi / 2, orders)) @ amplitude
            out[at] = n * 3 / (2 * np.pi * self.ns * self.mus * self.x0) / np.pi**2 * (np.abs(far) ** 2 @ weight) / norm
        return out


def _moments(moment, magnetic, Y):
    s = np.concatenate([np.asarray(moment, complex), np.asarray(magnetic, complex)])
    norm = float(np.sum(np.abs(s[:3]) ** 2) + Y**2 * np.sum(np.abs(s[3:]) ** 2))
    if s.shape != (6,) or not norm > 0:
        raise ValueError("a source needs a nonzero electric or magnetic moment of three components")
    return s, norm


class AnisotropicSphereSource(_Source):
    """A point dipole at ``radius`` in or beside a sphere of general media (``media`` on (theta, phi, r), as
    :func:`~pystratify.solve_anisotropic_sphere`). The local axes at the source, on the polar axis, are (x, y, z)."""

    geometry = "spheres"

    def __init__(self, radii, media, wavelength, radius, l_max=None, sheets=None):
        super().__init__(radii, media, wavelength, radius, sheets)
        self.l_max = None if l_max is None else int(l_max)
        if l_max is not None and not 1 <= l_max <= 5000:
            raise ValueError("l_max must be an integer in 1..5000")

    @staticmethod
    def _projections():
        """(3, 6, 6): the moments on the film axes of the harmonics m = 0, +1, -1 at the pole."""
        out = np.zeros((3, 3, 3), complex)
        out[0, 2, 2] = 1
        for i, m in ((1, 1), (2, -1)):
            bra = np.array([1, -1j * m, 0]) / np.sqrt(2)
            out[i, 0], out[i, 1] = bra, 1j * m * bra
        return np.kron(np.eye(2), out)

    def _orders(self, tolerance):
        if self.l_max is not None:
            return self.l_max
        ratio = max(np.minimum(self.radii / max(self.radius, 1e-300), self.radius / self.radii)) if self.radius else 0.0
        if ratio == 0.0:
            return 2
        size = self.x[-1] * max(self.ns, self.media[-1].index.real)
        return min(5000, max(int(np.ceil(size + 4 * size ** (1 / 3) + 4)), int(np.ceil((-np.log(tolerance) + 6) / (-2 * np.log(ratio)))) + 6))

    def rates(self, tolerance=1e-8):
        """:class:`DipoleRadialRates`; the sum over the orders is extended until its tail is below ``tolerance``."""
        l_max, N = self._orders(tolerance), len(self.x)
        U = self._projections()
        weights = 3 / (4 * self.ns * self.mus * self.x0**2) * np.array([2.0, 1.0, 1.0])
        host = self.media[-1]
        carried = 2 / (host.index.real * host.mu[0, 0].real)
        total = np.zeros((3 + N, 6, 6), complex)
        for start in range(1, l_max + 1, _CHANNELS):
            orders = np.arange(start, min(l_max, start + _CHANNELS - 1) + 1)
            g, out, lost = self._solve(Channels("spheres", orders))
            escape = carried * _dagger(out) @ out
            parts = np.stack([g, g * (orders >= l_max - 2)[:, None, None], escape, *(v / 2 for v in lost)])
            summed = np.einsum("ql,qlij->qij", np.broadcast_to(2 * orders + 1.0, parts.shape[:2]), parts)
            total += np.einsum("m,mji,qjk,mkl->qil", weights, U.conj(), summed, U)
        scale = np.outer(*(np.r_[np.ones(3), np.full(3, self.Y)],) * 2)
        tail = float(np.max(np.abs(total[1]) / scale))
        return self._package(total[0], total[2], total[3:], 0.0, l_max, l_max, tail, tolerance)

    def pattern(self, theta, phi=0.0, moment=(0, 0, 0), magnetic=(0, 0, 0), l_max=None):
        """Power per solid angle in the host along (theta, phi) of the local axes (x, y, z) at the source, in units of
        the source's power in its infinite medium."""
        s, norm = _moments(moment, magnetic, self.Y)
        theta, phi = np.broadcast_arrays(np.asarray(theta, float), np.asarray(phi, float))
        l = np.arange(1, (l_max or self._orders(1e-10)) + 1)
        amplitude = self._solve(Channels("spheres", l))[1] @ (self._projections() @ s)[:, None, :, None]   # (m, l, 2, 1)
        n, mu = self.media[-1].index.real, self.media[-1].mu[0, 0].real
        # far away the outgoing column s = +-1 is (-i)^(l+1) (i s B - r x B)/n in the harmonics B of each m
        phase = (-1j) ** (l + 1) * (2 * l + 1) / np.sqrt(4 * np.pi)
        a = amplitude[..., 0] * np.array([-1j * np.sqrt(2), 1, 1])[:, None, None]
        along, across = phase * 1j * (a[..., 0] - a[..., 1]) / n, -phase * a.sum(-1) / n
        pi, tau = angular_functions(l, theta.ravel())
        flat = phi.ravel()
        axial = -np.sin(theta.ravel()) * pi / np.sqrt(l * (l + 1.0))[:, None]
        e_theta, e_phi = along[0] @ axial, across[0] @ axial
        pi, tau = (v / (l * (l + 1.0))[:, None] for v in (pi, tau))
        for i, m in ((1, 1), (2, -1)):
            turn = np.exp(1j * m * flat)
            e_theta = e_theta + turn * (along[i] @ tau - 1j * m * (across[i] @ pi))
            e_phi = e_phi + turn * (1j * m * (along[i] @ pi) + across[i] @ tau)
        power = (np.abs(e_theta) ** 2 + np.abs(e_phi) ** 2) * n / mu
        return (3 / (4 * self.ns * self.mus * self.x0**2) * power / norm).reshape(theta.shape)
