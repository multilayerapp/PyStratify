"""Plane waves on planar stacks of any linear medium: anisotropic, magneto-optic, chiral, nonreciprocal.

Constitutive relations (Gaussian units, time dependence exp(-i omega t)), with 3 x 3 tensors in every layer:

    D = eps E + xi H,     B = zeta E + mu H.

:class:`Medium` holds them; its constructors cover isotropic, uniaxial and biaxial crystals in any orientation,
gyrotropic (Faraday, Kerr) media, and Pasteur chirality in the package-wide convention (xi = i kappa,
zeta = -i kappa, as :mod:`pystratify.chiral`). xi = zeta = chi is a Tellegen (nonreciprocal) medium.

With fields ~ exp(i k0 K x), eliminating E_z and H_z leaves Berreman's system for the tangential fields,
d Psi / dz = i k0 Delta Psi, Psi = (E_x, E_y, H_x, H_y) (D. W. Berreman, J. Opt. Soc. Am. 62, 502 (1972)).

Formulation. The usual next step expands Psi in the four eigenmodes of Delta and sorts them into two forward and two
backward ones. The modes coincide at a layer's critical angle, on the optic axes of a crystal and at its exceptional
points, where the expansion is singular or its sorting ambiguous. Here no layer is expanded in modes. With
e = (E_x, E_y), h = (H_y, -H_x) and a real positive g per component, the waves

    a = (g^1/2 e + g^-1/2 h) / sqrt(2),     b = (g^1/2 e - g^-1/2 h) / sqrt(2)

carry the normal Poynting flux as |a|^2 - |b|^2 = 2 Re(e . h*), whatever the medium, so the scattering matrix of a
passive slab in (a, b) is a contraction: its elements stay bounded at any thickness, absorption and wavenumber. That
of a slab thin enough for a Taylor series of exp(i k0 Delta d) is computed directly and doubled up to the layer
(Redheffer star products). The stack is then a recursion for the reflection Gamma (b = Gamma a) from the exit up and
one for a from the top down; the fields at every interface, and inside every layer, follow without growing factors.
g follows the vacuum admittances of p and s waves at large K, so evanescent waves keep their digits.

(p, s) amplitudes are those of :func:`pystratify.planar.coh_tmm` and :mod:`pystratify.chiral_planar`: E = A_p e1 +
A_s y, e1 = y x k_hat, for each wave's own direction k_hat.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .chiral_planar import ChiralFilmSolution, _inv2, _star, _window_reflections
from .cylindrical import outgoing_root
from .energy import gauss_legendre
from .interfaces import Interface, insert_sheets

__all__ = ["Medium", "AnisotropicFilmSolution", "solve_anisotropic_films"]

_I2 = np.eye(2)


# ---------------------------------------------------------------- media

def _rotation(axis, angle):
    """Active rotation by ``angle`` about the coordinate axis 0, 1 or 2."""
    c, s = np.cos(angle), np.sin(angle)
    i, j = (axis + 1) % 3, (axis + 2) % 3
    out = np.eye(3)
    out[i, i] = out[j, j] = c
    out[i, j], out[j, i] = -s, s
    return out


def _tensor(value, name):
    """A (..., 3, 3) tensor from a scalar or a tensor (leading axis: wavelength)."""
    a = np.asarray(value, complex)
    if a.ndim < 2:
        a = a[..., None, None] * np.eye(3)
    if a.ndim > 3 or a.shape[-2:] != (3, 3) or not np.all(np.isfinite(a)):
        raise ValueError(f"{name} must be a finite scalar, (W,), (3, 3) or (W, 3, 3)")
    return a


@dataclass(frozen=True)
class Medium:
    """A homogeneous linear medium: D = eps E + xi H, B = zeta E + mu H (Gaussian units, exp(-i omega t)).

    Every parameter is a scalar, one value per wavelength (W,), a tensor (3, 3) or one per wavelength (W, 3, 3), in
    the laboratory frame: z along the stack normal, from the incident to the exit medium, x in the plane of incidence
    at azimuth 0. ``eps`` is the relative permittivity, not the index."""

    eps: object
    mu: object = 1.0
    xi: object = 0.0
    zeta: object = 0.0

    def __post_init__(self):
        for name in ("eps", "mu", "xi", "zeta"):
            object.__setattr__(self, name, _tensor(getattr(self, name), name))

    @classmethod
    def isotropic(cls, n, *, mu=1.0, kappa=0.0):
        """Index n = sqrt(eps mu), permeability and Pasteur chirality ``kappa`` (helicity +-1 sees n +- kappa)."""
        n, mu, kappa = np.asarray(n, complex), np.asarray(mu, complex), np.asarray(kappa, complex)
        return cls(n * n / mu, mu, 1j * kappa, -1j * kappa)

    @classmethod
    def uniaxial(cls, n_o, n_e, *, tilt=0.0, azimuth=0.0, mu=1.0):
        """Ordinary and extraordinary index; the optic axis at ``tilt`` from the normal z, towards ``azimuth``."""
        return cls.biaxial(n_o, n_o, n_e, tilt=tilt, azimuth=azimuth, mu=mu)

    @classmethod
    def biaxial(cls, n1, n2, n3, *, twist=0.0, tilt=0.0, azimuth=0.0, mu=1.0):
        """Principal indices along the crystal axes 1, 2, 3, which start along x, y, z and turn by ``twist`` about z,
        then ``tilt`` about y, then ``azimuth`` about z (fixed laboratory axes, radians)."""
        n = np.stack(np.broadcast_arrays(*(np.asarray(v, complex) for v in (n1, n2, n3))), -1)
        eps = n[..., None] ** 2 * np.eye(3)
        turn = _rotation(2, azimuth) @ _rotation(1, tilt) @ _rotation(2, twist)
        return cls(eps, mu).rotated(turn)

    @classmethod
    def gyrotropic(cls, n, gyration, *, mu=1.0):
        """Magneto-optic medium D = n^2 E + i g x E for a gyration vector ``gyration`` (3,). Along g, helicity +-1
        (+1: left-circular in the optics convention) sees eps = n^2 +- |g|; against g, n^2 -+ |g|."""
        n, g = np.asarray(n, complex), np.asarray(gyration, complex)
        if g.shape != (3,):
            raise ValueError("gyration must be a vector of three components")
        cross = np.array([[0, -g[2], g[1]], [g[2], 0, -g[0]], [-g[1], g[0], 0]])      # (g x E)_i = cross_ij E_j
        return cls(n[..., None, None] ** 2 * np.eye(3) + 1j * cross, mu)

    def rotated(self, matrix):
        """The medium turned by a proper rotation ``matrix`` (3, 3)."""
        R = np.asarray(matrix, float)
        if R.shape != (3, 3) or not np.allclose(R @ R.T, np.eye(3), atol=1e-12) or np.linalg.det(R) < 0:
            raise ValueError("a medium is turned by a proper rotation matrix")
        return Medium(*(R @ t @ R.T for t in (self.eps, self.mu, self.xi, self.zeta)))

    @property
    def tensor(self):
        """The 6 x 6 matrix of (D, B) = M (E, H)."""
        parts = np.broadcast_arrays(self.eps, self.xi, self.zeta, self.mu)
        return np.block([[parts[0], parts[1]], [parts[2], parts[3]]])

    @property
    def is_isotropic(self):
        """Scalar eps and mu, no magnetoelectric coupling: a medium with an index."""
        eye = np.eye(3)
        return (all(np.array_equal(t, t[..., :1, :1] * eye) for t in (self.eps, self.mu))
                and not np.any(self.xi) and not np.any(self.zeta))

    @property
    def is_axial(self):
        """Unchanged by rotations about the stack normal, so that no azimuth is special."""
        turn = _rotation(2, 1.0)
        return all(np.allclose(turn @ t @ turn.T, t, rtol=0, atol=1e-14 * (1 + np.max(np.abs(t))))
                   for t in (self.eps, self.mu, self.xi, self.zeta))

    @property
    def index(self):
        """n = sqrt(eps mu) of an isotropic medium (the root with Im n >= 0; Re n > 0 where n is real)."""
        if not self.is_isotropic:
            raise ValueError("only an isotropic medium has one index")
        return outgoing_root(self.eps[..., 0, 0] * self.mu[..., 0, 0])


def _as_medium(value):
    return value if isinstance(value, Medium) else Medium.isotropic(value)


def _loss(M):
    """The smallest eigenvalue of (M - M^H) / 2i: >= 0 for a passive medium, 0 (with the largest) if lossless."""
    H = (M - np.conj(np.swapaxes(M, -1, -2))) / 2j
    return np.linalg.eigvalsh(H)


# ---------------------------------------------------------------- one layer

def _berreman(M, K, Ky=0.0):
    """(Delta, Z) of d Psi/dz = i k0 Delta Psi, Psi = (E_x, E_y, H_x, H_y), and (E_z, H_z) = Z Psi, for the in-plane
    wavevector (K, Ky) in units of k0; ``M`` (..., 6, 6) and ``K``, ``Ky`` (...) broadcast."""
    K, Ky = np.asarray(K, complex), np.asarray(Ky, complex)
    shape = np.broadcast_shapes(M.shape[:-2], K.shape, Ky.shape)
    M = np.broadcast_to(M, shape + (6, 6))
    tangential = [0, 1, 3, 4]
    normal = [2, 5]
    # D_z = -(K H_y - Ky H_x), B_z = K E_y - Ky E_x: the normal fields in terms of the tangential ones
    rows = -M[..., normal, :][..., tangential]
    rows[..., 0, 3] -= K
    rows[..., 1, 1] += K
    rows[..., 0, 2] += Ky
    rows[..., 1, 0] -= Ky
    Z = _inv2(M[..., normal, :][..., normal]) @ rows                                   # (E_z, H_z) = Z Psi
    DB = M[..., tangential, :][..., tangential] + M[..., tangential, :][..., normal] @ Z  # (D_x, D_y, B_x, B_y)
    out = np.empty(shape + (4, 4), complex)
    out[..., 0, :] = DB[..., 3, :] + K[..., None] * Z[..., 0, :]
    out[..., 1, :] = -DB[..., 2, :] + Ky[..., None] * Z[..., 0, :]
    out[..., 2, :] = -DB[..., 1, :] + K[..., None] * Z[..., 1, :]
    out[..., 3, :] = DB[..., 0, :] + Ky[..., None] * Z[..., 1, :]
    return out, Z


def _gauge(K):
    """g per component (p-like, s-like): the size of the vacuum admittances 1/k_z and k_z at large K."""
    size = np.sqrt(1.0 + np.abs(K) ** 2)
    return np.stack([1 / size, size], -1)


def _to_waves(F, g):
    """(a, b) of columns of tangential fields F (..., 4, m) with rows (E_x, E_y, H_x, H_y)."""
    root = np.sqrt(g)[..., None]
    e = root * F[..., :2, :]
    h = np.stack([F[..., 3, :], -F[..., 2, :]], -2) / root
    return (e + h) / np.sqrt(2), (e - h) / np.sqrt(2)


def _to_fields(a, b, g):
    """The inverse of :func:`_to_waves`."""
    root = np.sqrt(g)[..., None]
    e, h = (a + b) / (np.sqrt(2) * root), (a - b) * root / np.sqrt(2)
    return np.concatenate([e, -h[..., 1:2, :], h[..., :1, :]], -2)


def _scattering(T):
    """(S11, S12, S21, S22) from a transfer matrix (a, b)_below = T (a, b)_above."""
    T11, T12, T21, T22 = T[..., :2, :2], T[..., :2, 2:], T[..., 2:, :2], T[..., 2:, 2:]
    inv = _inv2(T22)
    S21 = -inv @ T21
    return T11 + T12 @ S21, T12 @ inv, S21, inv


def _generator(delta, g):
    """i Delta in the (a, b) basis: d(a, b)/d(k0 z) = X (a, b)."""
    eye = np.broadcast_to(np.eye(4, dtype=complex), delta.shape)
    columns = delta @ _to_fields(eye[..., :2, :], eye[..., 2:, :], g)
    return 1j * np.concatenate(_to_waves(columns, g), -2)


def _slab(X, depth):
    """Scattering matrix of a slab of optical depth ``depth`` = k0 d with generator X."""
    X = X * depth
    size = float(np.max(np.sum(np.abs(X), -1), initial=0.0))
    if not np.isfinite(size):
        raise ValueError("a layer's fields are undefined (eps_zz mu_zz = xi_zz zeta_zz)")
    doublings = max(0, int(np.ceil(np.log2(size / 0.25)))) if size > 0 else 0
    X = X / 2.0 ** doublings
    T = np.eye(4) + X / 12
    for k in range(11, 0, -1):                                     # Taylor to order 12: 0.25^13 / 13! < 1e-17
        T = np.eye(4) + X @ T / k
    S = _scattering(T)
    for _ in range(doublings):
        S = _star(S, S)
    return S


# ---------------------------------------------------------------- half-spaces

def _isotropic_modes(n, mu, K):
    """Tangential fields of the forward and backward (p, s) waves of unit amplitude, (..., 4, 2) each."""
    c, Y = np.broadcast_arrays(outgoing_root(n * n - K * K) / n, n / mu)
    out = []
    for sign in (1, -1):
        F = np.zeros(c.shape + (4, 2), complex)
        F[..., 0, 0], F[..., 3, 0] = sign * c, Y
        F[..., 1, 1], F[..., 2, 1] = 1, -sign * c * Y
        out.append(F)
    return out


def _outgoing_modes(delta):
    """Tangential fields of the two waves of a general half-space that leave the stack: decaying where they decay,
    carrying power away where they do not."""
    q, V = np.linalg.eig(delta)
    flux = np.real(V[..., 0, :] * np.conj(V[..., 3, :]) - V[..., 1, :] * np.conj(V[..., 2, :]))
    decaying = np.abs(q.imag) > 1e-10 * np.max(np.abs(q), -1, keepdims=True)
    order = np.argsort(-np.where(decaying, np.sign(q.imag) * 2, np.sign(flux)), -1, kind="stable")[..., :2]
    return np.take_along_axis(V, order[..., None, :], -1)


# ---------------------------------------------------------------- the stack

class _Stack:
    """A stack for a batch of in-plane wavenumbers K (units of k0): reflections looking down at every interface.

    ``tensors``: one (..., 6, 6) or :class:`~pystratify.interfaces.Interface` per finite layer; ``depths``: k0 d per finite layer; ``exit_fields``: tangential
    fields (..., 4, 2) of the two outgoing waves of the exit medium."""

    def __init__(self, tensors, depths, exit_fields, K):
        self.K, self.g = np.asarray(K, complex), _gauge(K)
        self.generators, self.normal, self.slabs = [], [], []
        for M, depth in zip(tensors, depths):
            if isinstance(M, Interface):
                eye = np.eye(4, dtype=complex)
                psi = M.jump(self.K, 0.0) @ _to_fields(eye[:2], eye[2:], self.g)
                self.generators.append(None)
                self.normal.append(None)
                self.slabs.append(_scattering(np.concatenate(_to_waves(psi, self.g), -2)))
                continue
            delta, Z = _berreman(M, self.K)
            X = _generator(delta, self.g)
            self.generators.append(X)
            self.normal.append(Z)
            self.slabs.append(_slab(X, depth))
        self.depths = depths
        a, self.exit_b = _to_waves(exit_fields, self.g)
        self.exit_a = _inv2(a)
        self.exit_fields = exit_fields
        gamma = self.exit_b @ self.exit_a
        self.gamma = [gamma]                                        # [j]: at interface j, looking down
        for S in reversed(self.slabs):
            self.gamma.insert(0, _reflect(S, self.gamma[0]))

    def enter(self, forward, backward):
        """(r, a): the reflection matrix for incident unit columns ``forward``, and the waves a at interface 0."""
        fa, fb = _to_waves(forward, self.g)
        ba, bb = _to_waves(backward, self.g)
        # b = Gamma a at the interface, with a = fa + ba r, b = fb + bb r
        r = _inv2(bb - self.gamma[0] @ ba) @ (self.gamma[0] @ fa - fb)
        return r, fa + ba @ r

    def descend(self, a):
        """The waves a at every interface, from those at interface 0."""
        out = [a]
        for S, gamma in zip(self.slabs, self.gamma[1:]):
            out.append(_inv2(_I2 - S[1] @ gamma) @ S[0] @ out[-1])
        return out

    def flux(self, a, j):
        """Hermitian kernel of Re(e . h*) at interface j for the columns of ``a`` there."""
        b = self.gamma[j] @ a
        return 0.5 * (_gram(a) - _gram(b))

    def inside(self, j, a, fraction):
        """(E, H) at a fraction of finite layer j (0-based), for the waves ``a`` at its top interface: (..., 6, m)."""
        X, depth = self.generators[j], self.depths[j]
        gamma = _reflect(_slab(X, depth * (1 - fraction)), self.gamma[j + 1])
        S = _slab(X, depth * fraction)
        here = _inv2(_I2 - S[1] @ gamma) @ S[0] @ a
        psi = _to_fields(here, gamma @ here, self.g)
        return _complete(psi, self.normal[j])


def _panels(low, high, size):
    """Gauss-Legendre nodes and weights on (low, high) for fields that change by a factor exp(size) across it."""
    count = max(1, int(np.ceil(size / 3)))
    t, w = gauss_legendre(16)
    edges = np.linspace(low, high, count + 1)
    half = (high - low) / (2 * count)
    return ((edges[:-1] + half)[:, None] + half * t).ravel(), np.tile(half * w, count)


def _energy_weight(medium, prefactors):
    """G (..., 6, 6) of the energy density F^H G F / 2, F = (E, H): the Hermitian part of the medium's tensor, or
    ``prefactors`` = (G_e, G_m)."""
    if prefactors is None:
        M = medium.tensor
        return (M + np.conj(np.swapaxes(M, -1, -2))) / 2
    g_e, g_m = (np.asarray(g, float)[..., None] * np.ones(3) for g in prefactors)
    return np.concatenate([g_e, g_m], -1)[..., None] * np.eye(6)


def _gram(a):
    return np.conj(np.swapaxes(a, -1, -2)) @ a


def _reflect(S, gamma):
    return S[2] + S[3] @ gamma @ _inv2(_I2 - S[1] @ gamma) @ S[0]


def _complete(psi, Z):
    """(E_x, E_y, E_z, H_x, H_y, H_z) from the tangential fields."""
    normal = Z @ psi
    return np.concatenate([psi[..., :2, :], normal[..., :1, :], psi[..., 2:, :], normal[..., 1:, :]], -2)


# ---------------------------------------------------------------- the plane-wave solution

@dataclass(frozen=True)
class AnisotropicFilmSolution(ChiralFilmSolution):
    """Plane-wave response of a stack of general media: the matrices, powers and circular dichroism of
    :class:`~pystratify.ChiralFilmSolution`, and what the general solver adds.

    Leading axes (W, A) as there. ``t`` and ``t_ps`` are NaN when the exit medium is anisotropic, which has no
    (p, s) waves; the transmitted power is defined all the same. ``absorption_kernel`` (..., layers, 2, 2): the
    power each finite layer absorbs, as a Hermitian form of the incident (p, s) Jones vector, like
    ``reflectance_kernel``; None with a window. ``sheet_absorption_kernel``: the same for the sheets, in the order of
    their interfaces."""

    azimuth: float
    absorption_kernel: np.ndarray | None
    sheet_absorption_kernel: np.ndarray | None
    _layers: list
    _state: tuple

    def absorption(self, jones, sheets=False):
        """Power absorbed in every finite layer (last axis), or in every sheet, for an incident (p, s) Jones vector."""
        kernel = self.sheet_absorption_kernel if sheets else self.absorption_kernel
        if kernel is None:
            raise ValueError("the absorption of each layer needs a coherent stack")
        j = np.asarray(jones, complex)
        return np.einsum("i,...ij,j->...", j.conj(), kernel, j).real / np.sum(np.abs(j) ** 2)

    def energy_by_region(self, jones, prefactors=None):
        """Energy stored in every finite layer (last axis) over that of the incident wave in the same volume of the
        incident medium, for an incident (p, s) Jones vector: :func:`~pystratify.shell_energy`'s ``total``.

        The density is (E^* . D + H^* . B)/2 with the Hermitian part of the tensors, right for media without dispersion;
        ``prefactors`` {region: (G_e, G_m)} replaces it by (G_e |E|^2 + G_m |H|^2)/2, scalars or one per wavelength
        (:func:`~pystratify.electric_prefactor` for a metal). Region 0 is the incident half-space."""
        stack, thickness, waves, _, k0, n0, _, shape, coherent = self._state
        if not coherent:
            raise ValueError("fields need a coherent stack")
        j, out = np.asarray(jones, complex)[:, None], []
        turn = np.kron(np.eye(2), _rotation(2, self.azimuth))
        for region, (layer, medium) in enumerate(self._layers, start=1):
            G = turn.T @ _energy_weight(medium, (prefactors or {}).get(region)) @ turn
            G = G[:, None] if G.ndim == 3 else G
            size = float(np.max(np.sum(np.abs(stack.generators[layer] * stack.depths[layer]), -1)))
            total = 0.0
            for s, w in zip(*_panels(0.0, 1.0, size)):
                F = stack.inside(layer, waves[layer], s) @ j
                total = total + w * np.real(np.conj(np.swapaxes(F, -1, -2)) @ G @ F)[..., 0, 0]
            out.append(total / (2 * n0**2 * np.sum(np.abs(j) ** 2)))
        return shape(np.stack(out, -1)) if out else np.zeros(np.shape(self.wavelength) + np.shape(self.angle) + (0,))

    def field(self, depth, jones):
        """(E, H) at ``depth`` below the first interface (negative: in the incident medium), at x = y = 0, for an
        incident wave of (p, s) Jones vector ``jones``, |E_0| = |jones|: arrays (..., 3) with leading axes (W, A).
        Laboratory axes; H in units of E (Gaussian)."""
        stack, thickness, waves, r, k0, n0, exit_n, shape, coherent = self._state
        if not coherent:
            raise ValueError("fields need a coherent stack")
        j = np.asarray(jones, complex)[:, None]
        total = float(np.sum(thickness))
        if depth < 0:
            forward, backward = _isotropic_modes(n0, 1.0, stack.K)
            kz = k0 * outgoing_root(n0 * n0 - stack.K**2)
            up, down = np.exp(-1j * kz * depth)[..., None, None], np.exp(1j * kz * depth)[..., None, None]
            psi = forward @ j * down + backward @ (r @ j) * up
            out = _complete(psi, _berreman(Medium.isotropic(n0[..., 0]).tensor[..., None, :, :], stack.K)[1])
        elif depth >= total:
            if exit_n is None:
                raise ValueError("fields below the stack need an isotropic exit medium")
            c = stack.exit_a @ waves[-1] @ j
            kz = k0 * outgoing_root(exit_n**2 - stack.K**2)
            psi = stack.exit_fields @ c * np.exp(1j * kz * (depth - total))[..., None, None]
            out = _complete(psi, _berreman(Medium.isotropic(exit_n[..., 0]).tensor[..., None, :, :], stack.K)[1])
        else:
            edges = np.concatenate(([0.0], np.cumsum(thickness)))
            layer = int(np.searchsorted(edges, depth, side="right") - 1)
            out = stack.inside(layer, waves[layer], (depth - edges[layer]) / thickness[layer]) @ j
        turn = _rotation(2, self.azimuth)
        out = shape(out[..., 0])
        return out[..., :3] @ turn.T, out[..., 3:] @ turn.T


def solve_anisotropic_films(media, thickness, wavelength, angle=0.0, azimuth=0.0, *, sheets=None, window=None):
    """Plane-wave response of a planar stack of general media.

    ``media``: one :class:`Medium`, or a refractive index (scalar or (W,)), per region, incident half-space first
    and exit half-space last. The incident medium is isotropic, lossless and non-magnetic; the exit medium is any passive one.
    ``thickness``: (N,), inf for the half-spaces, in the unit of ``wavelength`` (vacuum; scalar or (W,)).
    ``angle``: angle of incidence in radians, scalar or (A,). ``azimuth``: the direction of the plane of incidence,
    radians from the laboratory x axis towards y, in which the media are given; (p, s) refer to that plane.

    ``sheets``: 2D materials and Feibelman surfaces, {interface: :class:`~pystratify.Sheet`, a conductivity or
    :class:`~pystratify.Feibelman`}, interface 0 the first one met; "inner" is the side of incidence.

    ``window=(d_w, n_exit)``: as in :func:`~pystratify.solve_chiral_films`, the last region is a thick isotropic
    layer of thickness d_w crossed incoherently (polarization kept), with a medium of index ``n_exit`` behind it.

    Results carry the leading axes (W, A), each dropped for a scalar. An isotropic stack gives
    :func:`~pystratify.planar.coh_tmm`'s results and a chiral one :func:`~pystratify.solve_chiral_films`'."""
    media = [_as_medium(m) for m in media]
    d = np.asarray(thickness, float)
    lam_in, angle_in = np.asarray(wavelength, float), np.asarray(angle, float)
    if len(media) < 2 or d.shape != (len(media),) or not (np.isinf(d[0]) and np.isinf(d[-1])):
        raise ValueError("media and thickness must match, with infinite half-spaces first and last")
    if np.any(~np.isfinite(d[1:-1])) or np.any(d[1:-1] < 0):
        raise ValueError("layer thicknesses must be finite and non-negative")
    if lam_in.ndim > 1 or angle_in.ndim > 1 or np.any(~np.isfinite(lam_in)) or np.any(lam_in <= 0):
        raise ValueError("wavelength (positive) and angle must be scalars or 1-D")
    if np.any(~(np.abs(angle_in) < np.pi / 2)) or not np.isfinite(azimuth):
        raise ValueError("the angle of incidence must lie in (-pi/2, pi/2) and the azimuth be finite")
    lam, th = np.atleast_1d(lam_in), np.atleast_1d(angle_in)
    W = lam.size
    if any(t.ndim == 3 and t.shape[0] not in (1, W) for m in media for t in (m.eps, m.mu, m.xi, m.zeta)):
        raise ValueError("a medium's leading axis must match the wavelengths")
    if not media[0].is_isotropic or np.any(media[0].index.imag != 0) or np.any(media[0].mu != np.eye(3)):
        raise ValueError("the incident medium must be isotropic, lossless and non-magnetic")

    media, d, regions = insert_sheets(media, d, sheets, 2 * np.pi / lam)
    column = lambda v: np.broadcast_to(np.atleast_1d(v), (W,))[:, None]                # noqa: E731
    k0 = (2 * np.pi / lam)[:, None]
    n0 = column(media[0].index).real
    K = n0 * np.sin(th)[None, :]                                                       # (W, A)
    turn = _rotation(2, -float(azimuth))
    tensors = [m if isinstance(m, Interface) else np.broadcast_to(m.rotated(turn).tensor, (W, 6, 6))[:, None] for m in media]
    exit_n, exit_mu, exit_back = None, 1.0, None
    if media[-1].is_isotropic:
        exit_n, exit_mu = column(media[-1].index), column(media[-1].mu[..., 0, 0])
        exit_fields, exit_back = _isotropic_modes(exit_n, exit_mu, K)
    else:
        exit_fields = _outgoing_modes(_berreman(tensors[-1], K)[0])
    # k0 varies with the wavelength: a layer's depth joins its generator, slab by slab
    depths = [(k0 * v)[..., None, None] for v in d[1:-1]]
    stack = _Stack(tensors[1:-1], depths, exit_fields, K)
    forward, backward = _isotropic_modes(n0, 1.0, K)
    r_ps, a = stack.enter(forward, backward)
    waves = stack.descend(a)
    incident = (n0 * np.cos(th)[None, :])[..., None, None]
    t_ps = stack.exit_a @ waves[-1] if exit_n is not None else np.full(r_ps.shape, np.nan + 0j)
    K_R = _gram(r_ps)
    absorbed = in_sheets = None
    if window is None:
        flux = [stack.flux(w, j) / incident for j, w in enumerate(waves)]
        K_T = flux[-1]
        absorbed = np.stack([top - bottom for top, bottom in zip(flux[:-1], flux[1:])], -3) if len(flux) > 1 \
            else np.zeros(K_R.shape[:-2] + (0, 2, 2), complex)
        layers = np.array(regions[1:-1], int) - 1
        in_sheets, absorbed = np.delete(absorbed, layers, -3), absorbed[..., layers, :, :]
    else:
        if exit_n is None or np.any(exit_mu != 1):
            raise ValueError("the incoherent window must be isotropic and non-magnetic")
        entry = _scattering(np.concatenate([np.concatenate(_to_waves(F, stack.g), -2) for F in (forward, backward)], -1))
        leave = np.concatenate([np.concatenate(_to_waves(F, stack.g), -2) for F in (exit_fields, exit_back)], -1)
        S = entry
        for piece in (*stack.slabs, _scattering(np.linalg.inv(leave))):
            S = _star(S, piece)
        K_R, K_T = _window_reflections(exit_n, window, k0, k0 * K, incident[..., 0, 0], r_ps, t_ps, S[1], S[3])

    def shape(v):
        v = v if lam_in.ndim else v[0]
        return v if angle_in.ndim else (v[:, 0] if lam_in.ndim else v[0])

    basis = np.array([[1, -1j], [1, 1j]]) / np.sqrt(2)                                  # helicity from (p, s)
    helicity = lambda m: basis @ m @ basis.conj().T                                    # noqa: E731
    return AnisotropicFilmSolution(
        wavelength=lam_in, angle=angle_in, r=shape(helicity(r_ps)), t=shape(helicity(t_ps)), r_ps=shape(r_ps),
        t_ps=shape(t_ps), reflectance_kernel=shape(K_R), transmittance_kernel=shape(K_T), azimuth=float(azimuth),
        absorption_kernel=None if absorbed is None else shape(absorbed),
        sheet_absorption_kernel=None if in_sheets is None else shape(in_sheets),
        _layers=[(j - 1, media[j]) for j in regions[1:-1]],
        _state=(stack, d[1:-1], waves, r_ps, k0, n0, exit_n if np.all(exit_mu == 1) else None, shape, window is None))
