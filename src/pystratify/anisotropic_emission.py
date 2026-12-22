"""Point sources in planar stacks of general media: electric, magnetic and chiral dipoles of any orientation.

The layers are those of :mod:`pystratify.anisotropic` (crystals, magneto-optic, chiral, nonreciprocal and magnetic
media); the source layer and the two exteriors are isotropic and lossless. The source is s = (p, m), an electric
moment and a magnetic one in the package's dual convention (:func:`~pystratify.dipole_far_field`: its field towards
k_hat with polarization e is p . e + Y m . (k_hat x e), Y = n_s / mu_s; power -Im(p* . E + m* . H) up to a factor).

Every rate is a Hermitian form s^H Q s / (|p|^2 + Y^2 |m|^2), relative to the source in its own infinite medium, and one
integration gives the 6 x 6 matrices Q: every orientation, their average, and chiral sources follow at no cost. With
u = K/k_s, v = sqrt(1 - u^2), A_- and A_+ the (2, 6) projections of s on the (p, s) waves sent up and down, and R_u, R_d the
reflection matrices of the two half-stacks at the source plane,

    U = (1 - R_d R_u)^-1 (A_- + R_d A_+),   D = A_+ + R_u U,
    Q_total = Q_0 + 3/(4 pi) Herm of the integral of u du dphi / v (A_-^T R_d D + A_+^T R_u U),

while the power escaping on each side and that absorbed are the Poynting fluxes of U and D through the first and last
interfaces, weighted by 3/(8 pi) u du dphi / |v|^2: an independent path, whose sum is compared with the total.

A lossless stack guides light: its modes are poles on the real u axis. The total is then taken along a path below the
axis, on which the integrand is smooth, and the guided power is the total less the escaping power. With loss the
total is taken along the real axis, where the poles, whichever side they moved to, stay on their side; attenuated
modes count as absorption. Azimuths are summed by the trapezoidal rule, doubled until it converges; four are
exact when every layer is axially symmetric about the normal."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .anisotropic import _as_medium, _isotropic_modes, _loss, _Stack, _rotation, _gram
from .chiral_planar import _inv2
from .cylindrical import outgoing_root
from .integration import integrate_batched
from .interfaces import Interface, insert_sheets

__all__ = ["DipoleFilmRates", "AnisotropicFilmSource"]


class DipoleRates:
    """Evaluation of 6 x 6 rate matrices over (p, m) for one source; ``admittance`` is Y of the source layer."""

    CHANNELS = ("total", "escape", "guided", "absorbed", "shift")

    def rate(self, moment=(0, 0, 0), magnetic=(0, 0, 0), channel="total"):
        """Rate of a dipole with these moments (complex, laboratory axes) through one channel, relative to the same
        source in the infinite source medium; ``"shift"``: the shift of its frequency by the reflected field, in units
        of that rate (:func:`~pystratify.decay_rates`' ``shift``)."""
        s = np.concatenate([np.asarray(moment, complex), np.asarray(magnetic, complex)])
        norm = np.sum(np.abs(s[:3]) ** 2) + self.admittance**2 * np.sum(np.abs(s[3:]) ** 2)
        if s.shape != (6,) or not norm > 0:
            raise ValueError("a source needs a nonzero electric or magnetic moment of three components")
        return float(np.real(s.conj() @ self._matrix(channel) @ s) / norm)

    def isotropic(self, moment=(0, 0, 0), magnetic=(0, 0, 0), channel="total"):
        """:meth:`rate` averaged over every orientation of the source, its electric and magnetic moments turning
        together (a molecule in solution)."""
        p, m = np.asarray(moment, complex), np.asarray(magnetic, complex)
        Q = self._matrix(channel)
        trace = lambda i, j: np.trace(Q[3 * i:3 * i + 3, 3 * j:3 * j + 3]) / 3                    # noqa: E731
        norm = np.sum(np.abs(p) ** 2) + self.admittance**2 * np.sum(np.abs(m) ** 2)
        if not norm > 0:
            raise ValueError("a source needs a nonzero electric or magnetic moment")
        cross = trace(0, 1) * np.vdot(p, m)
        # <R p* . Q R m> keeps only the trace of Q: antisymmetric parts couple to p* x m and average to zero
        return float(np.real(trace(0, 0) * np.vdot(p, p) + trace(1, 1) * np.vdot(m, m) + 2 * cross) / norm)

    def _matrix(self, channel):
        if channel not in self.CHANNELS:
            raise ValueError("channel must be one of " + ", ".join(self.CHANNELS))
        return getattr(self, channel)


@dataclass(frozen=True)
class DipoleFilmRates(DipoleRates):
    """Rates of every dipole at one point of a stack, as 6 x 6 Hermitian matrices over (p, m) (laboratory axes):
    ``total``, ``upper`` and ``lower`` (escaping on the incident and the exit side), ``guided``, ``absorbed``.

    ``error``: the quadrature's estimate; ``balance_error``: total less all channels, NaN for a lossless stack, whose
    guided power is that difference. ``converged`` covers both. ``admittance``: Y of the source layer."""

    total: np.ndarray
    upper: np.ndarray
    lower: np.ndarray
    guided: np.ndarray
    absorbed: np.ndarray
    shift: np.ndarray
    error: float
    balance_error: float
    evaluations: int
    azimuths: int
    converged: bool
    admittance: float

    CHANNELS = ("total", "escape", "upper", "lower", "guided", "absorbed", "shift")

    @property
    def escape(self):
        return self.upper + self.lower


class _Half:
    """One side of the source: finite layers and exterior, as (6, 6) tensors in a frame whose z points away from it."""

    def __init__(self, media, thickness, gap, k0, flipped):
        turn = np.diag([1.0, -1.0, -1.0]) if flipped else np.eye(3)             # about x: K keeps its direction
        self.media = [m.rotated(turn) for m in media[:-1]]
        self.depths = [k0 * float(d) for d in thickness]                        # 0 at a sheet
        self.exit = media[-1] if media else None
        self.gap, self.flipped = k0 * gap, flipped

    def tensors(self, phi):
        """Per layer (P, 6, 6): the media in the frame of each azimuth phi (P,) of the wavevector."""
        out = []
        for m in self.media:
            if isinstance(m, Interface):
                out.append(m)
                continue
            rows = [m.rotated(_rotation(2, p if self.flipped else -p)).tensor for p in phi]
            out.append(np.stack(rows))
        return out


class AnisotropicFilmSource:
    """A point dipole in a stack of general media.

    ``media`` (one :class:`~pystratify.Medium` or index per region), ``thickness`` (infinite half-spaces first and
    last), ``wavelength``, ``layer`` (the source's region) and ``depth`` as in
    :class:`~pystratify.planar_emission.FilmSource`: below the top of a finite layer, negative in the incident
    half-space, positive in the exit one. ``sheets`` as in :func:`~pystratify.solve_anisotropic_films`."""

    def __init__(self, media, thickness, wavelength, layer, depth, sheets=None):
        media = [_as_medium(m) for m in media]
        d = np.asarray(thickness, float)
        N = len(media)
        if N < 2 or d.shape != (N,) or not np.isinf(d[0]) or not np.isinf(d[-1]) or np.any(~np.isfinite(d[1:-1])) or np.any(d[1:-1] < 0):
            raise ValueError("media and thickness must match, with infinite half-spaces first and last")
        if any(t.ndim != 2 for m in media for t in (m.eps, m.mu, m.xi, m.zeta)):
            raise ValueError("a source has one wavelength: media with a wavelength axis are refused")
        if not 0 <= int(layer) < N or int(layer) != layer or not np.isfinite(depth) or not np.isfinite(wavelength) or wavelength <= 0:
            raise ValueError("invalid source region, depth or wavelength")
        layer = int(layer)
        if (layer == 0 and depth >= 0) or (layer == N - 1 and depth <= 0) or (0 < layer < N - 1 and not 0 < depth < d[layer]):
            raise ValueError("the source must lie strictly inside its region")
        for j in {0, layer, N - 1}:
            m = media[j]
            if not m.is_isotropic or m.index.imag != 0 or m.mu[0, 0].imag != 0 or m.index.real <= 0 or m.mu[0, 0].real <= 0:
                raise ValueError("the source layer and both exteriors must be isotropic and lossless, eps and mu positive")
        finite = [m.tensor for m in media[1:-1]]
        loss = np.array([_loss(M) for M in finite]).reshape(-1, 6)
        size = np.array([np.max(np.abs(M)) for M in finite]).reshape(-1, 1)
        if np.any(loss < -1e-12 * size):
            raise ValueError("a point source needs passive media: (M - M^H)/2i >= 0 for the 6 x 6 tensor M of each layer "
                             "(a lossy kappa needs magnetic loss too, eps'' mu'' >= kappa''^2)")
        self.lossless = not np.any(loss > 1e-15 * size)
        if self.lossless and any(np.linalg.eigvalsh(M)[0] <= 0 for M in finite):
            raise ValueError("a lossless medium with a negative permittivity or permeability has undamped surface modes: "
                             "give it a small loss")
        media, d, regions = insert_sheets(media, d, sheets, 2 * np.pi / float(wavelength))
        N, layer = len(media), regions[layer]
        responses = [m for m in media if isinstance(m, Interface)]
        self.lossless = not any([m.check_source() for m in responses]) and self.lossless
        self.media, self.thickness, self.wavelength, self.layer, self.depth = media, d, float(wavelength), layer, float(depth)
        self.plasmons = [k for m in responses if (k := m.plasmon())]
        self.axial = all(m.is_axial for m in media[1:-1])
        self.ns, self.mus = float(media[layer].index.real), float(media[layer].mu[0, 0].real)
        self.Y = self.ns / self.mus
        k0 = 2 * np.pi / self.wavelength
        if layer == 0:
            above, below, gaps = [], media[1:], (np.inf, -depth)
        elif layer == N - 1:
            above, below, gaps = media[-2::-1], [], (depth, np.inf)
        else:
            above, below, gaps = media[layer - 1::-1], media[layer + 1:], (depth, d[layer] - depth)
        d_above = d[layer - 1:0:-1] if layer else []
        self.halves = (_Half(above, d_above, gaps[0], k0, True), _Half(below, d[layer + 1:-1], gaps[1], k0, False))
        bound = lambda M: np.sqrt(np.linalg.norm(M[:3, :3], 2) * np.linalg.norm(M[3:, 3:], 2)) + max(         # noqa: E731
            np.linalg.norm(M[:3, 3:], 2), np.linalg.norm(M[3:, :3], 2))
        self.slowest = max(bound(m.tensor) for m in media if not isinstance(m, Interface)) / self.ns
        self.u_max = max(2.0, 1.5 * self.slowest) + 18 / (k0 * self.ns * min(gaps))

    # ------------------------------------------------------------ spectrum

    def _response(self, half, u, v, tensors):
        """(R at the source plane, waves, stack) for amplitudes (p, s) sent into this side, batched (U, P)."""
        K = self.ns * u
        n = np.asarray(half.exit.index)
        leaving, _ = _isotropic_modes(n, half.exit.mu[0, 0], K)
        tensors = [t if isinstance(t, Interface) else t[None] for t in tensors]
        shape = np.broadcast_shapes(K.shape, *(t.shape[:2] for t in tensors if not isinstance(t, Interface)))
        stack = _Stack(tensors, half.depths, np.broadcast_to(leaving, shape + (4, 2)), np.broadcast_to(K, shape))
        forward, backward = _isotropic_modes(self.ns, self.mus, K)
        r, a = stack.enter(forward, backward)
        phase = np.exp(1j * self.ns * v * half.gap)[..., None, None]
        return phase**2 * r, a * phase, stack

    def _projections(self, u, v):
        """A_- (up) and A_+ (down), (U, 1, 2, 6), in the frame of the wavevector; z points down."""
        zero, one = np.zeros_like(v), np.ones_like(v)
        out = []
        for c in (-v, v):
            p = [c, zero, -u, zero, self.Y * one, zero]                                   # e1 = y x k; k x e1 = y
            s = [zero, one, zero, -self.Y * c, zero, self.Y * u]                          # y; k x y = -e1
            out.append(np.stack([np.stack(p, -1), np.stack(s, -1)], -2))
        return out

    def _amplitudes(self, u, tensors):
        u = np.asarray(u, complex)[:, None]
        v = outgoing_root(1 - u * u)
        up, down = self._projections(u, v)
        sides = [None if h.exit is None else self._response(h, u, v, t) for h, t in zip(self.halves, tensors)]
        zero = np.zeros((1, 1, 2, 2), complex)
        Ru, Rd = (zero if s is None else s[0] for s in sides)
        U = _inv2(np.eye(2) - Rd @ Ru) @ (up + Rd @ down)
        return u, v, up, down, sides, Ru, Rd, U, down + Ru @ U

    def _green(self, u, tensors, turns, jacobian=1.0):
        """The integrand of Q_total - Q_0, summed over the azimuths, (U, 6, 6); real or complex u."""
        u, v, up, down, _, Ru, Rd, U, D = self._amplitudes(u, tensors)
        T = lambda m: np.swapaxes(m, -1, -2)                                              # noqa: E731
        value = T(up) @ (Rd @ D) + T(down) @ (Ru @ U)
        value = np.broadcast_to(value, (len(u), len(turns), 6, 6))
        weight = (u / v)[:, 0, None, None] * (np.reshape(jacobian, (-1, 1, 1)) if np.ndim(jacobian) else jacobian)
        return 3 / (2 * len(turns)) * weight * np.einsum("pji,upjk,pkl->uil", turns, value, turns)

    def _channels(self, u, tensors, turns):
        """The integrands of (upper, lower, absorbed), (U, 3, 6, 6), at real u."""
        u, v, _, _, sides, _, _, U, D = self._amplitudes(u, tensors)
        out = np.zeros((len(u), 3, len(turns), 6, 6), complex)
        for k, (side, sent) in enumerate(zip(sides, (U, D))):
            if side is None:
                kernel = np.where(u.real < 1, self.Y * v.real, 0)[..., None, None] * np.eye(2)
                out[:, k] = np.conj(np.swapaxes(sent, -1, -2)) @ kernel @ sent
                continue
            _, a, stack = side
            entering = a @ sent
            leaving = stack.descend(entering)[-1]
            escaped = np.where(u.real * self.ns < self.halves[k].exit.index.real, 1.0, 0.0)[..., None, None] * stack.flux(leaving, -1)
            out[:, k] = escaped
            if not self.lossless:
                out[:, 2] += stack.flux(entering, 0) - escaped
        weight = 3 / (4 * len(turns)) * (u.real / np.abs(v) ** 2)[:, 0, None, None, None] / self.Y
        return weight * np.einsum("pji,ucpjk,pkl->ucil", turns, out, turns)

    # ------------------------------------------------------------ rates

    def _integrals(self, phi, tolerance, budget):
        tensors = [h.tensors(phi[:1] if self.axial else phi) for h in self.halves]
        turns = np.stack([np.kron(np.eye(2), _rotation(2, -p)) for p in phi])
        exits = [self.media[j].index.real / self.ns for j in (0, -1)]
        breaks = [0.0, 1.0, *exits]
        breaks += [np.real(m.index) / self.ns for m in self.media[1:-1] if m.is_isotropic] + [k / self.ns for k in self.plasmons]
        channels = integrate_batched(lambda u: self._channels(u, tensors, turns),
                                     [b for b in breaks if 0 <= b <= (max(1.0, *exits) if self.lossless else self.u_max)]
                                     + ([] if self.lossless else [self.u_max]), tolerance, budget)
        if not self.lossless:
            total = integrate_batched(lambda u: self._green(u, tensors, turns),
                                      [b for b in breaks if 0 <= b <= self.u_max] + [self.u_max], tolerance, budget)
            value, error, count = total.value, total.error, total.evaluations
        else:
            # below the real axis past every pole (they lie below the slowest wave of the media), then along it
            turn = 1.2 * max(1.0, self.slowest)

            def path(t):
                u = turn / 2 * (1 - np.cos(t)) - 0.25j * turn * np.sin(t)
                return self._green(u, tensors, turns, turn / 2 * np.sin(t) - 0.25j * turn * np.cos(t))
            first = integrate_batched(path, [0, np.pi], tolerance, budget)
            tail = integrate_batched(lambda u: self._green(u, tensors, turns), [turn, max(self.u_max, 1.5 * turn)], tolerance, budget)
            value, error, count = first.value + tail.value, first.error + tail.error, first.evaluations + tail.evaluations
        return np.concatenate([value[None], channels.value]), error + channels.error, count + channels.evaluations

    def rates(self, tolerance=1e-6, max_evaluations=200000, max_azimuths=512):
        """:class:`DipoleFilmRates` to ``tolerance`` (relative to the largest element of the total)."""
        count = 4 if self.axial else 16
        step = 2 * np.pi / count
        value, error, evaluations = self._integrals(np.arange(count) * step, tolerance / 4, max_evaluations)
        azimuthal, change = 0.0, np.inf
        settled = self.axial
        while not settled and count < max_azimuths:
            between, more, n = self._integrals((np.arange(count) + 0.5) * step, tolerance / 4, max_evaluations)
            finer = (value + between) / 2
            # the trapezoidal rule converges geometrically: the next change is about this one times their ratio, trusted
            # to 1/100 and only from the second doubling on
            before, change = change, float(np.max(np.abs(finer - value)))
            azimuthal = change * (min(1.0, max(0.01, change / before)) if np.isfinite(before) else 1.0)
            value, error, evaluations, count, step = finer, max(error, more), evaluations + n, 2 * count, step / 2
            settled = azimuthal <= tolerance / 4 * max(1.0, float(np.max(np.abs(value))))
        hermitian = (value + np.conj(np.swapaxes(value, -1, -2))) / 2
        reactive = (value[0] - np.conj(value[0].T)) / 2j
        total = np.diag(np.r_[np.ones(3), np.full(3, self.Y**2)]) + hermitian[0]
        upper, lower, absorbed = hermitian[1:]
        rest = total - upper - lower - absorbed
        scale = np.outer(*(np.r_[np.ones(3), np.full(3, self.Y)],) * 2)
        size = max(1.0, float(np.max(np.abs(total) / scale)))
        if self.lossless:
            guided, balance = rest, np.nan
            sound = np.linalg.eigvalsh(guided / scale)[0] >= -tolerance * size
        else:
            guided, balance = np.zeros((6, 6), complex), float(np.max(np.abs(rest) / scale))
            sound = balance <= tolerance * size
        error = error + azimuthal
        return DipoleFilmRates(total, upper, lower, guided, absorbed, reactive / 2, error, balance, evaluations, count,
                               bool(settled and sound and error <= tolerance * max(1.0, float(np.max(np.abs(total))))), self.Y)

    def pattern(self, theta, phi=0.0, moment=(0, 0, 0), magnetic=(0, 0, 0)):
        """Power per solid angle in the exteriors by helicity, (..., 2) with helicity +1 (left-circular) first, in
        units of the source's power in its infinite medium. ``theta`` from the upward normal (theta < pi/2: the incident
        side), ``phi`` from x towards y, broadcast together."""
        s = np.concatenate([np.asarray(moment, complex), np.asarray(magnetic, complex)])
        norm = np.sum(np.abs(s[:3]) ** 2) + self.Y**2 * np.sum(np.abs(s[3:]) ** 2)
        if s.shape != (6,) or not norm > 0:
            raise ValueError("a source needs a nonzero electric or magnetic moment of three components")
        theta, phi = np.broadcast_arrays(np.asarray(theta, float), np.asarray(phi, float))
        out = np.zeros(theta.shape + (2,))
        basis = np.array([[1, -1j], [1, 1j]]) / np.sqrt(2)
        for index in np.ndindex(theta.shape):
            k = 0 if theta[index] <= np.pi / 2 else 1
            medium = self.media[0 if k == 0 else -1]
            nh, muh = medium.index.real, medium.mu[0, 0].real
            angle = min(theta[index] if k == 0 else np.pi - theta[index], np.pi / 2 - 1e-7)
            u = nh / self.ns * np.sin(angle)
            if abs(u - 1) < 1e-10:
                u = 1 - 1e-10
            tensors = [h.tensors(np.array([phi[index]])) for h in self.halves]
            u_, v, _, _, sides, _, _, U, D = self._amplitudes(np.array([u]), tensors)
            sent = (U, D)[k] @ np.kron(np.eye(2), _rotation(2, -phi[index])) @ s
            if sides[k] is not None:
                _, a, stack = sides[k]
                sent = (stack.exit_a @ stack.descend(a @ sent[..., None])[-1])[..., 0]
            flux = nh / muh * np.cos(angle) * np.abs(sent[0, 0] @ basis.T) ** 2
            out[index] = 3 / (8 * np.pi) * (nh / self.ns) ** 2 * np.cos(angle) * flux / (self.Y * abs(v[0, 0]) ** 2) / norm
        return out
