"""Cylindrical and spherical layers of general media, solved as films.

With x = k0 r, tangential fields scaled by sqrt(x) (cylinders, order m and axial wavenumber beta = b k0) or by x
(spheres, order l), Maxwell's equations inside a layer are those of a film,

    d Psi/dx = i Delta(K) Psi,    Psi = (E_1, E_2, H_1, H_2),

with an in-plane wavevector that turns with the radius: K = (m/x, b) on (phi, z), or K = (sqrt(l(l+1))/x, 0) on the
vector harmonics (r grad Y, r_hat x r grad Y)/sqrt(l(l+1)). The normal is the radius. For the cylinder the scaling adds
diag(-1, 1, -1, 1)/(2x), for the sphere nothing; both conserve the flux E_1 H_2* - E_2 H_1* through the whole surface.
A medium therefore enters through the same 6 x 6 tensor as in :mod:`pystratify.anisotropic`, written in local axes:

* cylinders: any constant tensor on (rho, phi, z);
* spheres: any tensor unchanged by rotations about the radius (eps_t, eps_r, a radial gyration, chirality, ...).

The interior of a layer is crossed by the scattering matrix of power waves a (outwards) and b (inwards), as in films: a
contraction for passive media. It has two independent evaluations:

* ``_march``: short steps of the equation above, each a Taylor series about its midpoint, composed two by two. It
  takes any medium, and starts a core from the regular pair of the indicial equation at x -> 0;
* ``_columns``: Bessel functions, for layers whose waves have them: any medium axially symmetric about z in a cylinder
  (isotropic, chiral, uniaxial along the axis, magnetized along it), isotropic and chiral ones in a sphere."""

from __future__ import annotations

import numpy as np

from .anisotropic import _I2, _berreman
from .chiral_planar import _inv2, _star
from .cylindrical import outgoing_root
from .riccati import log_riccati
from .solver import _side
from .interfaces import Interface
from .special import cylinder_logs, cylinder_pair

_ORDER = 14                 # Taylor terms per step
_LOG_STEP = 1 / 8           # longest step in ln x: the series runs in (half step)/x < 1/16
_NORM_STEP = 1.0            # longest step in units of the generator's norm
_CHUNK = 60000              # 4 x 4 blocks per batch of steps
#: (rho, phi, z) tensors to the film frame (phi, z, rho), a cyclic permutation
_TURN = np.kron(np.eye(2), np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0]]))


class Channels:
    """The partial waves solved together: ``K1`` and ``K2`` with in-plane wavevector (K1/x, K2), (C,) each."""

    def __init__(self, geometry, orders, b=0.0):
        self.geometry, self.orders = geometry, np.asarray(orders)
        if geometry == "cylinders":
            self.b = np.broadcast_to(np.asarray(b, complex), self.orders.shape)
            self.K1, self.K2 = self.orders.astype(complex), self.b
            self.curvature = np.diag([-0.5, 0.5, -0.5, 0.5])
        else:
            self.b = np.zeros(self.orders.shape, complex)
            self.K1, self.K2 = np.sqrt(self.orders * (self.orders + 1.0)).astype(complex), self.b
            self.curvature = np.zeros((4, 4))

    def subset(self, mask):
        return Channels(self.geometry, self.orders[mask], self.b[mask])

    def tensor(self, medium):
        """The medium in the film frame whose normal is the radius."""
        return _TURN @ medium.tensor @ _TURN.T if self.geometry == "cylinders" else medium.tensor

    def gauge(self, x):
        """W (..., C, 2, 2) with a, b = (W e +- W^-T h)/sqrt 2: e and h along and across K, balanced as in films."""
        k1, k2 = (self.K1 / x).real, np.broadcast_to(self.K2.real, np.broadcast_shapes(np.shape(x), self.K1.shape))
        size = np.sqrt(1 + k1**2 + k2**2)
        length = np.hypot(k1, k2)
        c = np.where(length > 0, k1 / np.where(length > 0, length, 1), 1.0)
        s = np.where(length > 0, k2 / np.where(length > 0, length, 1), 0.0)
        root = np.sqrt(size)
        W = np.stack([np.stack([c / root, s / root], -1), np.stack([-s * root, c * root], -1)], -2)
        V = np.stack([np.stack([c * root, s * root], -1), np.stack([-s / root, c / root], -1)], -2)   # W^-T
        return W, V

    def waves(self, psi, x):
        """(a, b) of columns psi (..., C, 4, m) of scaled tangential fields at x."""
        W, V = self.gauge(x)
        e = W @ psi[..., :2, :]
        h = V @ np.stack([psi[..., 3, :], -psi[..., 2, :]], -2)
        return (e + h) / np.sqrt(2), (e - h) / np.sqrt(2)

    def fields(self, a, b, x):
        """The inverse of :meth:`waves`."""
        W, V = self.gauge(x)
        e = np.swapaxes(V, -1, -2) @ (a + b) / np.sqrt(2)
        h = np.swapaxes(W, -1, -2) @ (a - b) / np.sqrt(2)
        return np.concatenate([e, -h[..., 1:2, :], h[..., :1, :]], -2)

    def generator(self, medium):
        """(D0, D1, D2), (C, 4, 4) each: d Psi/dx = (D0 + D1/x + D2/x^2) Psi."""
        M = self.tensor(medium)
        plus, zero, minus = (1j * _berreman(M, s * self.K1, self.K2)[0] for s in (1, 0, -1))
        return zero, (plus - minus) / 2 + self.curvature, (plus + minus) / 2 - zero

    def normal(self, medium, x):
        """Z with (E_n, H_n) = Z Psi at x."""
        return _berreman(self.tensor(medium), self.K1 / x, self.K2)[1]


# ---------------------------------------------------------------- scattering matrices

def _solve_right(numerator, denominator):
    """numerator denominator^-1 for (..., 4, 4)."""
    return np.swapaxes(np.linalg.solve(np.swapaxes(denominator, -1, -2), np.swapaxes(numerator, -1, -2)), -1, -2)


def _from_columns(low, high):
    """(S11, S12, S21, S22), (a_high, b_low) = S (a_low, b_high), from (a, b) of four solutions at both ends."""
    into = np.concatenate([low[0], high[1]], -2)
    out = np.concatenate([high[0], low[1]], -2)
    S = _solve_right(out, into)
    return S[..., :2, :2], S[..., :2, 2:], S[..., 2:, :2], S[..., 2:, 2:]


def _compose(S):
    """The product, two by two, of the steps along the first axis."""
    while S[0].shape[0] > 1:
        count = S[0].shape[0]
        even = count - count % 2
        pairs = _star(tuple(s[0:even:2] for s in S), tuple(s[1:even:2] for s in S))
        S = tuple(np.concatenate([p, s[even:]]) for p, s in zip(pairs, S)) if count % 2 else pairs
    return tuple(s[0] for s in S)


def _nodes(ch, D, low, high):
    """Step ends (N + 1, C) from x = low to high (C,), as dense as the generator and 1/x need."""
    t = np.linspace(0, 1, 17)[:, None] * np.log(high / low) + np.log(low)
    x = np.exp(t)
    W, V = ch.gauge(x)
    generator = x[..., None, None] * D[0] + D[1] + D[2] / x[..., None, None]
    eye = np.broadcast_to(np.eye(4, dtype=complex), x.shape + (4, 4))
    ab = ch.waves(generator @ ch.fields(eye[..., :2, :], eye[..., 2:, :], x), x)
    size = np.max(np.sum(np.abs(np.concatenate(ab, -2)), -1), -1)
    density = 1 / _LOG_STEP + size / _NORM_STEP
    steps = np.diff(t, axis=0) * np.maximum(density[1:], density[:-1])
    total = np.concatenate([np.zeros((1, x.shape[1])), np.cumsum(steps, 0)])
    count = max(1, int(np.ceil(np.max(total[-1]))))
    out = np.empty((count + 1, x.shape[1]))
    for c in range(x.shape[1]):
        out[:, c] = np.exp(np.interp(np.linspace(0, total[-1, c], count + 1), total[:, c], t[:, c])) if total[-1, c] > 0 else low[c]
    out[0], out[-1] = low, high
    return out


def _march(ch, medium, low, high):
    """Scattering matrix of a layer of any medium between x = low and high (C,)."""
    D = ch.generator(medium)
    nodes = _nodes(ch, D, low, high)
    block = max(1, _CHUNK // nodes.shape[1])
    parts = []
    for start in range(0, len(nodes) - 1, block):
        lo, hi = nodes[start:-1][:block], nodes[start + 1:][:block]
        x0, h = (lo + hi) / 2, (hi - lo) / 2
        X, H = x0[..., None, None], h[..., None, None]
        # x^2 Psi' = (x^2 D0 + x D1 + D2) Psi at x = x0 + h s: a three-term recurrence for the powers of s
        P0, P1, P2 = H * (D[0] + D[1] / X + D[2] / X**2), (H / X) * H * (2 * D[0] + D[1] / X), (H / X) ** 2 * H * D[0]
        terms = [np.broadcast_to(np.eye(4, dtype=complex), P0.shape)]
        for k in range(_ORDER):
            value = P0 @ terms[k] - 2 * k * (H / X) * terms[k]
            if k > 0:
                value = value + P1 @ terms[k - 1] - (k - 1) * (H / X) ** 2 * terms[k - 1]
            if k > 1:
                value = value + P2 @ terms[k - 2]
            terms.append(value / (k + 1))
        even, odd = sum(terms[0::2]), sum(terms[1::2])
        parts.append(_compose(_from_columns(ch.waves(even - odd, lo), ch.waves(even + odd, hi))))
    return _compose(tuple(np.stack([p[i] for p in parts]) for i in range(4)))


def _march_core(ch, medium, high):
    """G with a = G b at the surface x = high of a core of any medium, for the fields finite at its centre."""
    D = ch.generator(medium)

    def indicial(x):
        """d(a, b)/d ln x at small x, the scaling of the gauge with x included."""
        eye = np.eye(4, dtype=complex)
        step = 1e-6
        F = [ch.fields(eye[:2], eye[2:], x * np.exp(s)) for s in (0.0, step, -step)]
        X = x[..., None, None]
        change = (X * D[0] + D[1] + D[2] / X) @ F[0] - (F[1] - F[2]) / (2 * step)
        return np.concatenate(ch.waves(change, x), -2)
    values, vectors = np.linalg.eig(indicial(1e-9 * high))
    order = np.argsort(-values.real, -1)
    ranked = np.take_along_axis(values.real, order, -1)
    gap = ranked[:, 1] - ranked[:, 2]
    if np.any(gap < 0.05):
        raise ValueError("a core whose radial and tangential parameters have opposite signs and little loss has no regular "
                         "field at its centre: give it an isotropic core")
    low = high * np.exp(-37.0 / (1 + gap))
    regular = np.take_along_axis(vectors, order[:, None, :2], -1)
    G = regular[:, :2] @ _inv2(regular[:, 2:])
    return _outwards(_march(ch, medium, low, high), G)


def _outwards(S, G):
    """a = G b carried from the inner to the outer side of a layer."""
    return S[1] + S[0] @ G @ _inv2(_I2 - S[2] @ G) @ S[3]


def _inwards(S, gamma):
    """b = Gamma a carried from the outer to the inner side of a layer."""
    return S[2] + S[3] @ gamma @ _inv2(_I2 - S[1] @ gamma) @ S[0]


# ---------------------------------------------------------------- Bessel columns

def has_columns(geometry, medium):
    """Whether :class:`Columns` solves a layer of this medium."""
    if geometry == "cylinders":
        return medium.is_axial
    eye = np.eye(3)
    scalar = all(np.array_equal(t, t[:1, :1] * eye) for t in (medium.eps, medium.mu, medium.xi, medium.zeta))
    return scalar and np.array_equal(medium.xi, -medium.zeta)


class Columns:
    """The regular and outgoing waves of one homogeneous medium in every channel, two of each.

    ``at(x)`` returns (regular, outgoing, log_regular, log_outgoing): scaled fields (C, 4, 2) and the logarithms (C, 2)
    of the factors left out.

    In a sphere the two waves are the helicities M +- N. In an isotropic region of a cylinder the TM and TE waves (E_z =
    q Z_m, H_z = q Z_m) become parallel where q -> 0, at the region's own light line. The two used here are combinations
    whose 1/q parts add in one and cancel in the other, with the remainder taken from the neighbouring order, so they
    stay independent; ``mix(kind)`` (C, 2, 2) gives their TM and TE amplitudes."""

    def __init__(self, ch, medium):
        self.ch, self.medium = ch, medium
        if ch.geometry == "spheres":
            n = outgoing_root(medium.eps[0, 0] * medium.mu[0, 0])
            kappa = medium.xi[0, 0] / 1j
            self.q = np.array([n + kappa, n - kappa])
            self.y = n / medium.mu[0, 0]
            return
        if medium.is_isotropic:
            q = outgoing_root(medium.eps[0, 0] * medium.mu[0, 0] - ch.K2**2)
            self.q = np.stack([q, q], -1)
            return
        delta, normal = _berreman(ch.tensor(medium), np.zeros_like(ch.K2), ch.K2)
        values, vectors = np.linalg.eig(delta)
        # +-q in pairs (a half turn about z): keep the outgoing one of each
        order = np.argsort(np.where(values.imag * np.sign(values.imag) > 1e-12 * np.abs(values), -np.sign(values.imag), -np.sign(values.real)), -1, kind="stable")[:, :2]
        self.q = np.take_along_axis(values, order, -1)
        psi = np.take_along_axis(vectors, order[:, None, :], -1)
        across = normal @ psi
        # (E_y', E_z, H_y', H_z) and (E_x', H_x') to (E_x', E_y', E_z, H_x', H_y', H_z)
        self.plane = np.stack([across[:, 0], psi[:, 0], psi[:, 1], across[:, 1], psi[:, 2], psi[:, 3]], 1)

    def at(self, x):
        if self.ch.geometry == "spheres":
            return self._sphere(x)
        return self._isotropic_cylinder(x) if self.medium.is_isotropic else self._cylinder(x)

    @property
    def weak(self):
        """Channels where a radial wavenumber of an anisotropic cylinder nearly vanishes, and with it the independence
        of its columns."""
        if self.ch.geometry == "spheres" or self.medium.is_isotropic:
            return np.zeros(self.ch.orders.shape, bool)
        return np.min(np.abs(self.q), -1) ** 2 < 1e-3 * np.max(np.abs(self.medium.tensor)) ** 2

    def _sense(self, kind):
        """s with Z_m' = s (m/z) Z_m - G: +sign(m) for the regular, -sign(m) for the outgoing function."""
        return np.where(self.ch.orders == 0, 0, np.sign(self.ch.orders)) * (1 if kind == 0 else -1)

    def mix(self, kind):
        s, b, q = self._sense(kind), self.ch.K2, self.q[:, 0]
        eps, mu = self.medium.eps[0, 0], self.medium.mu[0, 0]
        axis = s == 0
        first = np.stack([np.where(axis, 0, b * q), np.where(axis, 1, -1j * eps * s * q)], -1)
        second = np.stack([np.where(axis, 1, -1j * mu * s / q), np.where(axis, 0, b / q)], -1)
        return np.stack([first, second], -1)

    def _isotropic_cylinder(self, x):
        ch, m = self.ch, self.ch.orders
        eps, mu, b, q = self.medium.eps[0, 0], self.medium.mu[0, 0], ch.K2, self.q[:, 0]
        columns, logs = [], []
        f = np.empty((2, m.size), complex)
        df, G, log = np.empty_like(f), np.empty_like(f), np.empty_like(f)
        order = np.abs(m)
        for value in np.unique(q):
            use = np.flatnonzero(q == value)
            lj, lh, dj, dh = cylinder_logs(value * x, int(order[use].max()) + 1)
            k = order[use]
            for kind, (l, d) in enumerate(((lj, dj), (lh, dh))):
                f[kind, use], df[kind, use], log[kind, use] = 1.0, d[k], l[k]
                with np.errstate(all="ignore"):
                    G[kind, use] = np.exp(lj[k + 1] - lj[k]) if kind == 0 else -np.exp(lh[np.maximum(k - 1, 0)] - lh[k])
        zero = np.zeros(m.size, complex)
        for kind in (0, 1):
            s, axis = self._sense(kind), m == 0
            Z, dZ, g = f[kind], df[kind], G[kind]
            turn = m / x                                                                # q times (m/z)
            # q (b TM - i eps s TE)
            first = [-b * b * turn * Z - eps * mu * s * q * dZ, b * q * q * Z,
                     1j * eps * b * q * dZ + 1j * eps * s * b * turn * Z, -1j * eps * s * q * q * Z]
            # (-i mu s TM + b TE)/q, the 1/q parts cancelled
            second = [1j * mu * b * g / q, -1j * mu * s * Z, turn * Z - eps * mu * s * g / q, b * Z]
            te, tm = [-1j * mu * dZ, zero, zero, q * Z], [zero, q * Z, 1j * eps * dZ, zero]
            F = np.stack([np.stack([np.where(axis, a0, a) for a0, a in zip(te, first)], -1),
                          np.stack([np.where(axis, a0, a) for a0, a in zip(tm, second)], -1)], -1)
            size = np.max(np.abs(F), axis=1)
            columns.append(np.sqrt(x) * F / size[:, None, :])
            logs.append(log[kind][:, None] + np.where((m % 2 != 0) & (m < 0), 1j * np.pi, 0)[:, None] + np.log(size))
        return (*columns, *logs)

    def _sphere(self, x):
        l = self.ch.orders
        out = [np.zeros((l.size, 4, 2), complex) for _ in range(2)]
        logs = [np.zeros((l.size, 2), complex) for _ in range(2)]
        for c, s in enumerate((1, -1)):
            z = np.array([self.q[c] * x])
            lp, lx, _, _, d1, d3 = (v[0] for v in _side(z, *log_riccati(z, int(l.max()) + 1), l))
            for kind, (log, d) in enumerate(((lp, d1), (lx, d3))):
                # W_s = M + s N: x E on (r grad Y, r_hat x r grad Y) is (s f', -f)/q_s up to a constant; H = -i y s E
                size = np.maximum(1.0, np.abs(d))
                e1, e2 = s * d / size, -1 / size
                out[kind][:, :, c] = np.stack([e1, e2, -1j * self.y * s * e1, -1j * self.y * s * e2], -1) / self.q[c]
                logs[kind][:, c] = log + np.log(size)
        # the harmonics are (i x_hat, i y_hat) of the film: a common factor, dropped
        return (*out, *logs)

    def _cylinder(self, x):
        ch, m = self.ch, self.ch.orders
        out = [np.zeros((m.size, 4, 2), complex) for _ in range(2)]
        logs = [np.zeros((m.size, 2), complex) for _ in range(2)]
        for c in range(2):
            for b in np.unique(ch.b):
                use = np.flatnonzero(ch.b == b)
                for q in np.unique(self.q[use, c]):
                    rows = use[self.q[use, c] == q]
                    for kind, (f, df, log) in enumerate(cylinder_pair(q, x, m[rows])):
                        P = self.plane[rows, :, c]
                        turn = m[rows] * f / (q * x)
                        for offset in (0, 3):
                            out[kind][rows, 2 * (offset // 3), c] = P[:, offset] * turn - 1j * P[:, offset + 1] * df
                            out[kind][rows, 2 * (offset // 3) + 1, c] = P[:, offset + 2] * f
                        logs[kind][rows, c] = log
        root = np.sqrt(x)
        return root * out[0], root * out[1], logs[0], logs[1]


def _bessel_layer(ch, columns, low, high):
    """Scattering matrix of a layer between x = low and high from its Bessel columns."""
    (J1, H1, lj1, lh1), (J2, H2, lj2, lh2) = columns.at(low), columns.at(high)
    with np.errstate(under="ignore"):
        J1 = J1 * np.exp(lj1 - lj2)[:, None, :]                          # J scaled at the outer, H at the inner radius
        H2 = H2 * np.exp(lh2 - lh1)[:, None, :]
    return _from_columns(ch.waves(np.concatenate([J1, H1], -1), low), ch.waves(np.concatenate([J2, H2], -1), high))


# ---------------------------------------------------------------- the layered body

class Body:
    """Concentric layers in a set of channels: the scattering matrix of every shell, the reflections
    ``inner[j]`` (a = G b, looking inwards) and ``outer[j]`` (b = Gamma a, looking outwards) at every interface j.

    ``march``: solve every layer but the host by steps, Bessel functions or not (a check)."""

    def __init__(self, media, x, channels, march=False):
        self.media, self.x, self.ch = media, np.asarray(x, float), channels
        ch, N, self.march = channels, len(self.x), march
        self.columns = [Columns(ch, m) if not isinstance(m, Interface) and has_columns(ch.geometry, m) and (not march or j == N) else None
                        for j, m in enumerate(media)]
        self.shells = [None] + [self._layer(j, self.x[j - 1], self.x[j]) for j in range(1, N)]   # [j]: region j
        G = self._core(self.x[0])
        self.inner = [G]
        for j in range(1, N):
            self.inner.append(_outwards(self.shells[j], self.inner[-1]))
        self.host = self.columns[-1].at(self.x[-1])
        a, b = ch.waves(self.host[1], self.x[-1])
        self.outer = [b @ _inv2(a)]
        for j in range(N - 1, 0, -1):
            self.outer.insert(0, _inwards(self.shells[j], self.outer[0]))

    def t_columns(self):
        """T (C, 2, 2): outgoing per regular column of the host."""
        J, H, lj, lh = self.host
        aj, bj = self.ch.waves(J, self.x[-1])
        ah, bh = self.ch.waves(H, self.x[-1])
        G = self.inner[-1]
        T = _inv2(ah - G @ bh) @ (G @ bj - aj)
        with np.errstate(under="ignore"):
            return T * np.exp(lj[:, None, :] - lh[:, :, None])

    def b_host(self, T):
        """Waves b at the outer surface for unit regular host columns, with T from :meth:`t_columns`."""
        J, H, lj, lh = self.host
        x = self.x[-1]
        with np.errstate(under="ignore"):
            return (self.ch.waves(J, x)[1] * np.exp(lj)[:, None, :]
                    + self.ch.waves(H, x)[1] @ (np.exp(lh)[:, :, None] * T))

    def descend(self, b):
        """b on every interface, from b on the outermost."""
        out = [b]
        for j in range(len(self.x) - 1, 0, -1):
            S = self.shells[j]
            out.insert(0, _inv2(_I2 - S[2] @ self.inner[j - 1]) @ S[3] @ out[0])
        return out

    def _either(self, j, exact, stepped):
        """A quantity (tuple of (C, 2, 2)) of region j from its columns, or by steps in the channels without good ones."""
        columns = self.columns[j]
        if columns is None:
            return stepped(self.ch)
        weak = columns.weak
        if not np.any(weak):
            return exact(columns)
        if np.all(weak):
            return stepped(self.ch)
        with np.errstate(all="ignore"):
            out = exact(columns)
        for part, value in zip(out, stepped(self.ch.subset(weak))):
            part[weak] = value
        return out

    def _layer(self, j, low, high):
        if isinstance(self.media[j], Interface):
            eye = np.eye(4, dtype=complex)
            psi = self.ch.fields(eye[:2], eye[2:], low)
            jump = self.media[j].jump(self.ch.K1 / low, self.ch.K2)
            return _from_columns(self.ch.waves(psi, low), self.ch.waves(jump @ psi, low))
        return self._either(j, lambda c: _bessel_layer(self.ch, c, low, high),
                            lambda ch: _march(ch, self.media[j], low * np.ones(ch.orders.size), high * np.ones(ch.orders.size)))

    def _core(self, x):
        def exact(columns):
            a, b = self.ch.waves(columns.at(x)[0], x)
            return (a @ _inv2(b),)
        return self._either(0, exact, lambda ch: (_march_core(ch, self.media[0], x * np.ones(ch.orders.size)),))[0]

    def inside(self, j, x, b):
        """Scaled fields (C, 6, m) on (E_1, E_2, E_n, H_1, H_2, H_n) at x in region j < N, for ``b`` (C, 2, m) on its
        outer interface."""
        if j:
            G = _outwards(self._layer(j, self.x[j - 1], x), self.inner[j - 1]) if x > self.x[j - 1] else self.inner[j - 1]
        else:
            G = self._core(x)
        if x < self.x[j]:
            S = self._layer(j, x, self.x[j])
            b = _inv2(_I2 - S[2] @ G) @ S[3] @ b
        return self.complete(j, x, self.ch.fields(G @ b, b, x))

    def complete(self, j, x, psi):
        normal = self.ch.normal(self.media[j], x) @ psi
        return np.concatenate([psi[:, :2], normal[:, :1], psi[:, 2:], normal[:, 1:]], 1)
