"""Plane waves on concentric cylinders and spheres whose regions are general media (:mod:`pystratify.radial`).

A :class:`~pystratify.Medium` is read in the local axes of the body:

* **cylinders**: (rho, phi, z), z the axis. ``Medium.uniaxial(n_o, n_e)`` is a wire crystal with its optic axis along the
  wire, ``Medium.uniaxial(n_o, n_e, tilt=pi/2)`` a rolled film with the axis along the radius, ``Medium.gyrotropic(n,
  (0, 0, g))`` a wire magnetized along itself. Any constant tensor is allowed.
* **spheres**: (theta, phi, r), the third axis the radius, as the normal of a film: ``Medium.uniaxial(n_t, n_r)`` is a
  radially anisotropic shell (a membrane, a nested-shell fullerene). Only tensors unchanged by rotations about the
  radius keep the spherical symmetry; others are refused.

A *uniform* crystal that is not symmetric about the cylinder's axis, or any uniform crystal sphere, couples the partial
waves and is not a stratified body in this sense: it is out of scope."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .anisotropic import _as_medium, _energy_weight, _gram, _panels
from .chiral import HELICITY_TO_TMTE, _TMTE_TO_HELICITY
from .chiral_cylinder import _AXIAL_TO_HELICITY, HELICITY_TO_AXIAL, _incident
from .convergence import truncation_order
from .interfaces import insert_sheets
from .radial import _TURN, Body, Channels

__all__ = ["AnisotropicSphereSolution", "AnisotropicCylinderSolution", "solve_anisotropic_sphere", "solve_anisotropic_cylinder"]


def _checked(radii, media, wavelength, geometry):
    radii = np.atleast_1d(np.asarray(radii, float))
    media = [_as_medium(m) for m in media]
    if radii.ndim != 1 or not np.all(np.isfinite(radii)) or radii[0] <= 0 or np.any(np.diff(radii) <= 0):
        raise ValueError("radii must be positive, finite and strictly increasing")
    if len(media) != radii.size + 1:
        raise ValueError("one medium per region, host last, is required")
    if any(t.ndim != 2 for m in media for t in (m.eps, m.mu, m.xi, m.zeta)):
        raise ValueError("one wavelength at a time: media with a wavelength axis are refused")
    if np.ndim(wavelength) or not np.isfinite(wavelength) or wavelength <= 0:
        raise ValueError("wavelength must be one positive, finite number")
    if geometry == "spheres" and not all(m.is_axial for m in media):
        raise ValueError("a sphere's media must be unchanged by rotations about the radius (their third axis)")
    host = media[-1]
    if not host.is_isotropic or host.index.imag != 0 or host.index.real <= 0 or host.mu[0, 0].imag != 0 or host.mu[0, 0].real <= 0:
        raise ValueError("the host must be isotropic and lossless")
    return radii, media


class _Radial:
    """What cylinders and spheres share: fluxes and fields from the waves on every interface."""

    @property
    def _b(self):
        return self._body.descend(self._body.b_host(self._columns_t))

    def _absorbed(self, columns, sheets):
        """|b|^2 - |a|^2 lost in each region, or each sheet, (count, C) for host columns (C, 2)."""
        flux = []
        for G, b in zip(self._body.inner, self._b):
            v = b @ columns[..., None]
            flux.append(np.real(_gram(v) - _gram(G @ v))[..., 0, 0])
        lost = np.diff(np.stack([np.zeros_like(flux[0]), *flux]), axis=0)
        return np.delete(lost, self._regions[:-1], 0) if sheets else lost[self._regions[:-1]]

    def _stored(self, columns, prefactors):
        """Integral of F^H G F over the scaled fields in x, (regions, C), for host columns (C, 2)."""
        body, waves, out = self._body, self._b, []
        for region, j in enumerate(self._regions[:-1]):
            low, high, medium = body.x[j - 1] if j else 0.0, body.x[j], self.media[region]
            G = _energy_weight(medium, (prefactors or {}).get(region))
            G = _TURN @ G @ _TURN.T if body.ch.geometry == "cylinders" else G
            index = np.sqrt(np.linalg.norm(medium.eps, 2) * np.linalg.norm(medium.mu, 2))
            # 16 nodes a panel; the highest orders of a core rise as x^(2 l)
            size = 2 * (high - low) * index + np.max(np.abs(body.ch.orders)) * (1.0 if j == 0 else np.log(high / low))
            total = 0.0
            nodes, weights = _panels(low, high, size)
            if j == 0 and body.columns[0] is None:              # fractional powers of x at the centre of a crystal
                s = nodes / high
                nodes, weights = high * s**4, weights * 4 * s**3
            for x, w in zip(nodes, weights):
                F = body.inside(j, x, waves[j] @ columns[..., None])
                total = total + w * np.real(np.conj(np.swapaxes(F, -1, -2)) @ G @ F)[..., 0, 0]
            out.append(total)
        return np.stack(out)

    def _tangential(self, rho, columns):
        """Unscaled local fields (C, 6) at radius rho, scattered part only in the host, for host columns (C, 2)."""
        k0, body = 2 * np.pi / self.wavelength_scalar, self._body
        x = k0 * rho
        j = int(np.searchsorted(body.x, x))
        if j < body.x.size:
            out = body.inside(j, x, self._b[j] @ columns[..., None])
        else:
            _, H, _, lh = body.columns[-1].at(x)
            with np.errstate(under="ignore", over="ignore"):
                c = np.exp(lh)[..., None] * (self._columns_t @ columns[..., None])
            out = body.complete(j, x, H @ c)
        return out[..., 0] / (np.sqrt(x) if body.ch.geometry == "cylinders" else x)


@dataclass(frozen=True)
class AnisotropicSphereSolution(_Radial):
    """A sphere of general media at one wavelength: ``t_matrix`` (1, L, 2, 2) in the (TM, TE) basis and ``t_helicity``
    as :class:`~pystratify.ChiralSolution` has them, so that ``helicity_cross_sections``, ``scattering_pattern``,
    ``amplitude_matrix`` and ``mueller_matrix`` take it. ``n`` holds the host's index and NaN elsewhere."""

    radii: np.ndarray
    media: tuple
    wavelength: np.ndarray
    orders: np.ndarray
    t_helicity: np.ndarray
    _body: Body
    _regions: list

    @property
    def wavelength_scalar(self):
        return float(self.wavelength[0])

    @property
    def n(self):
        return np.array([[np.nan] * self.radii.size + [self.media[-1].index]], complex)

    @property
    def mu(self):
        return np.array([[np.nan] * self.radii.size + [self.media[-1].mu[0, 0]]], complex)

    @property
    def k(self):
        return 2 * np.pi * self.n / self.wavelength[:, None]

    @property
    def t_matrix(self):
        return HELICITY_TO_TMTE @ self.t_helicity @ _TMTE_TO_HELICITY

    @property
    def _columns_t(self):
        return self.t_helicity[0]

    def absorption_by_region(self, sheets=False):
        """Absorption cross sections (regions, 2) of the core and every shell, or of every sheet, for incident
        helicity +1 and -1."""
        host = self.media[-1]
        k = 2 * np.pi * host.index.real / self.wavelength_scalar
        weight = np.pi * (2 * self.orders + 1) / k**2 * (host.index * host.mu[0, 0]).real
        ones = np.ones(self.orders.size)
        return np.stack([self._absorbed(ones[:, None] * v, sheets) @ weight for v in np.eye(2)], -1)

    def energy_by_region(self, prefactors=None):
        """Energy (regions, 2) stored in the core and every shell for incident helicity +1 and -1, over that of the
        incident wave in the same volume of host: :func:`~pystratify.shell_energy`'s ``total`` for any media.

        The density is (E^* . D + H^* . B)/2 with the Hermitian part of the tensors, right for media without dispersion;
        ``prefactors`` {region: (G_e, G_m)} replaces it by (G_e |E|^2 + G_m |H|^2)/2
        (:func:`~pystratify.electric_prefactor` for a metal), region 0 the core."""
        k0, host = 2 * np.pi / self.wavelength_scalar, self.media[-1]
        volume = np.diff(np.r_[0, self.radii**3]) / 3 * k0**3
        ones = np.ones(self.orders.size)
        stored = np.stack([self._stored(ones[:, None] * v, prefactors) @ (2 * self.orders + 1.0) for v in np.eye(2)], -1)
        return stored / volume[:, None] / (4 * host.eps[0, 0].real)

    def field(self, points, jones=(1.0, 0.0)):
        """Total (E, H) at ``points`` (..., 3), Cartesian, for the incident wave (jones_x, jones_y, 0) exp(ikz)."""
        points = np.asarray(points, float)
        flat, host = points.reshape(-1, 3), self.media[-1]
        n, y = host.index.real, (host.index / host.mu[0, 0]).real
        jx, jy = np.asarray(jones, complex)
        out = np.zeros((flat.shape[0], 6), complex)
        r = np.maximum(np.linalg.norm(flat, axis=1), 1e-9 * self.radii[0])
        from .farfield import angular_functions
        l = self.orders
        weight = 1j**l * (2 * l + 1) / (l * (l + 1.0))
        for radius in np.unique(r):
            at = np.flatnonzero(r == radius)
            cos = np.clip(flat[at, 2] / radius, -1, 1)
            theta, phi = np.arccos(cos), np.arctan2(flat[at, 1], flat[at, 0])
            pi, tau = angular_functions(l, theta)                                       # (L, points)
            radial = np.sqrt(l * (l + 1.0))[:, None] * np.sin(theta) * pi
            for index, sigma in enumerate((1, -1)):
                amplitude = -1j * sigma * (jx - 1j * sigma * jy) / 2                     # (x + i sigma y) exp(ikz) / 2
                if amplitude == 0:
                    continue
                F = self._tangential(radius, np.eye(2)[index] * np.ones((l.size, 1))) * weight[:, None]
                turn = amplitude * np.exp(1j * sigma * phi)
                for offset in (0, 3):
                    e1, e2, en = F[:, offset], F[:, offset + 1], F[:, offset + 2]
                    e_theta = e1 @ tau - 1j * sigma * (e2 @ pi)
                    e_phi = 1j * sigma * (e1 @ pi) + e2 @ tau
                    e_r = 1j * (en @ radial)
                    local = np.stack([e_theta, e_phi, e_r]) * turn
                    ct, st, cp, sp = cos, np.sin(theta), np.cos(phi), np.sin(phi)
                    out[at, offset] += local[0] * ct * cp - local[1] * sp + local[2] * st * cp
                    out[at, offset + 1] += local[0] * ct * sp + local[1] * cp + local[2] * st * sp
                    out[at, offset + 2] += -local[0] * st + local[2] * ct
        outside = np.linalg.norm(flat, axis=1) > self.radii[-1]
        wave = np.exp(2j * np.pi * n / self.wavelength_scalar * flat[outside, 2])[:, None]
        out[outside] += wave * np.array([jx, jy, 0, -y * jy, y * jx, 0])
        return out[:, :3].reshape(points.shape), out[:, 3:].reshape(points.shape)


@dataclass(frozen=True)
class AnisotropicCylinderSolution(_Radial):
    """A cylinder of general media at one wavelength and axial wavenumber: ``t`` (orders, 2, 2) in the axial
    (electric, magnetic) basis and ``t_helicity`` as :class:`~pystratify.ChiralCylinderSolution` has them, so that
    ``cross_widths``, ``helicity_cross_widths`` and ``cylinder_pattern`` take it."""

    radii: np.ndarray
    media: tuple
    wavelength: float
    beta: complex
    orders: np.ndarray
    t: np.ndarray
    _columns_t: np.ndarray
    _body: Body
    _regions: list

    @property
    def wavelength_scalar(self):
        return self.wavelength

    @property
    def n(self):
        return np.array([np.nan] * self.radii.size + [self.media[-1].index], complex)

    @property
    def mu(self):
        return np.array([np.nan] * self.radii.size + [self.media[-1].mu[0, 0]], complex)

    @property
    def t_helicity(self):
        return _AXIAL_TO_HELICITY @ self.t @ HELICITY_TO_AXIAL

    def _host_columns(self, incident):
        return np.linalg.solve(self._body.columns[-1].mix(0), (_incident(incident) / _basis(self.media[-1]))[None, :, None])[..., 0]

    def absorption_by_region(self, incident="axial-electric", sheets=False):
        """Absorption widths (regions,) of the core and every shell, or of every sheet, for an incident wave as
        ``field`` takes it."""
        k = 2 * np.pi * self.media[-1].index.real / self.wavelength
        y = (self.media[-1].index / self.media[-1].mu[0, 0]).real
        return np.sum(self._absorbed(self._host_columns(incident), sheets), -1) * np.pi / (k / self.media[-1].index.real) / y

    def energy_by_region(self, incident="axial-electric", prefactors=None):
        """Energy (regions,) stored in the core and every shell over that of the incident wave in the same volume of
        host; ``prefactors`` as in :meth:`AnisotropicSphereSolution.energy_by_region`."""
        k0, host = 2 * np.pi / self.wavelength, self.media[-1]
        area = np.diff(np.r_[0, self.radii**2]) / 2 * k0**2
        return np.sum(self._stored(self._host_columns(incident), prefactors), -1) / area / (2 * host.eps[0, 0].real)

    def field(self, points, incident="axial-electric"):
        """Total (E, H), Cartesian, at ``points`` (..., 3); ``incident`` as in ``ChiralCylinderSolution.field``."""
        points = np.asarray(points, float)
        flat = points.reshape(-1, 3)
        rho, phi = np.hypot(flat[:, 0], flat[:, 1]), np.arctan2(flat[:, 1], flat[:, 0])
        rho = np.maximum(rho, 1e-9 * self.radii[0])
        columns, out = self._host_columns(incident), np.zeros((flat.shape[0], 6), complex)
        for radius in np.unique(rho):
            at = np.flatnonzero(rho == radius)
            F = self._tangential(radius, columns)                                       # (phi, z, rho) order
            if radius > self.radii[-1]:
                J, _, lj, _ = self._body.columns[-1].at(2 * np.pi / self.wavelength * radius)
                x = 2 * np.pi / self.wavelength * radius
                wave = self._body.complete(self._body.x.size, x, (J * np.exp(lj)[:, None, :]) @ columns[..., None])
                F = F + wave[..., 0] / np.sqrt(x)
            phase = 1j ** self.orders * np.exp(1j * np.outer(phi[at], self.orders) + 1j * self.beta * flat[at, 2:3])
            local = phase @ F
            c, s = np.cos(phi[at]), np.sin(phi[at])
            for offset in (0, 3):
                e_phi, e_z, e_rho = local[:, offset], local[:, offset + 1], local[:, offset + 2]
                out[at, offset] = c * e_rho - s * e_phi
                out[at, offset + 1] = s * e_rho + c * e_phi
                out[at, offset + 2] = e_z
        return out[:, :3].reshape(points.shape), out[:, 3:].reshape(points.shape)


def _basis(host):
    """(N, M) amplitudes of the kernel's (E_z, H_z) host columns."""
    return np.array([host.index, 1j * host.mu[0, 0]])


def solve_anisotropic_sphere(radii, media, wavelength, *, l_max=None, sheets=None):
    """Solve a sphere of general media at one wavelength.

    ``radii``: outer radii of the core and shells; ``media``: a :class:`~pystratify.Medium` or an index per region, host
    last, their third axis the radius (see the module). ``l_max`` and ``sheets`` (2D materials, Feibelman surfaces): as
    :func:`~pystratify.solve`."""
    radii, media = _checked(radii, media, wavelength, "spheres")
    l_max = truncation_order(radii[-1], media[-1].index, wavelength) if l_max is None else int(l_max)
    if l_max < 1:
        raise ValueError("l_max must be >= 1")
    channels = Channels("spheres", np.arange(1, l_max + 1))
    layers, x, regions = insert_sheets(media, radii, sheets, 2 * np.pi / wavelength, True)
    body = Body(layers, 2 * np.pi / wavelength * x, channels)
    return AnisotropicSphereSolution(radii, tuple(media), np.array([float(wavelength)]), channels.orders, body.t_columns()[None], body,
                                     regions)


def solve_anisotropic_cylinder(radii, media, wavelength, *, beta=0.0, m_max=None, sheets=None):
    """Solve concentric cylinders of general media at one wavelength and axial wavenumber ``beta``.

    ``media``: a :class:`~pystratify.Medium` or an index per region, host last, on (rho, phi, z). ``m_max``: orders
    -m_max..m_max, by default from the largest index. ``sheets``: as :func:`~pystratify.solve`."""
    radii, media = _checked(radii, media, wavelength, "cylinders")
    k0 = 2 * np.pi / wavelength
    host = media[-1].index.real * k0
    if abs(host * host - complex(beta) ** 2) < 1e-20 * k0**2:
        raise ValueError("exact axial incidence needs its limiting form")
    if m_max is None:
        size = k0 * radii[-1] * max(np.sqrt(np.linalg.norm(m.tensor[:3, :3], 2) * np.linalg.norm(m.tensor[3:, 3:], 2)) for m in media)
        m_max = max(8, int(np.ceil(size + 4 * size ** (1 / 3) + 8)))
    if int(m_max) != m_max or not 1 <= m_max <= 1500:
        raise ValueError("m_max must be an integer in 1..1500")
    channels = Channels("cylinders", np.arange(-int(m_max), int(m_max) + 1), complex(beta) / k0)
    layers, x, regions = insert_sheets(media, radii, sheets, k0, True)
    body = Body(layers, k0 * x, channels)
    T, host = body.t_columns(), body.columns[-1]
    D = _basis(media[-1])
    axial = host.mix(1) @ T @ np.linalg.inv(host.mix(0))
    return AnisotropicCylinderSolution(radii, tuple(media), float(wavelength), complex(beta), channels.orders,
                                       D[:, None] * axial / D, T, body, regions)
