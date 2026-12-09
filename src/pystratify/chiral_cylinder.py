"""Concentric infinite circular cylinders with chiral (Pasteur) layers.

Constitutive relations and time dependence are the package-wide ones of
:mod:`pystratify.chiral` (Gaussian units, exp(-i omega t)):

    D = eps E + i kappa H,     B = mu H - i kappa E.

In a layer the field splits into the Beltrami fields Q_s = E + s i Z H
(s = +-1, Z = mu/n), curl Q_s = s k_s Q_s with k_s = k0 (n + s kappa).  With
the vector cylindrical harmonics of :func:`pystratify.cylindrical.vectors`
(M = curl(z psi)/q, N = curl M / k, psi = Z_m(q rho) exp(i m phi + i beta z)),
curl M = k N and curl N = k M, so

    W_s = M + s N,   built with k = k_s and q_s = sqrt(k_s^2 - beta^2),

is a Beltrami field of helicity s.  A layer carries

    E = sum_s c_s W_s,      H = -i (n/mu) sum_s s c_s W_s,

which for kappa = 0 is the achiral solver's E = c_N N + c_M M,
H = -i (n/mu)(c_N M + c_M N) with c_N = c_+ - c_-, c_M = c_+ + c_-
(``HELICITY_TO_AXIAL``).  The host must be achiral.

Per azimuthal order m and interface, E_z, H_z, E_phi, H_phi are matched with
four channels per side, [regular +, regular -, outgoing +, outgoing -], each
carried as a *scaled* amplitude (the true amplitude times the scale of its own
Bessel or Hankel function, as returned by
:func:`pystratify.special.cylinder_pair`).  The interface map C = T_out^-1 T_in
(4 x 4) is composed by the projective sweep of
:func:`pystratify.response.block_sweep`, except that the two channels of a
chiral layer have different radial wavenumbers q_+ != q_-: carrying a 2 x 2
reflection rho (outgoing per regular, scaled) across layer j multiplies its
element (c, e) by exp(dlh_c - dlj_e), with dlh, dlj the changes of the
logarithmic Hankel and Bessel scales of channel c, e across the layer (and the
inward sweep by the transposed pattern).  For an achiral layer this is the
achiral solver's scalar factor.  For passive layers these factors do not grow
exponentially (both exponents fall across absorbing shells and at orders
beyond the size parameter) and merely underflow to zero where the far side
is invisible; the amplitudes are recovered as element-wise logarithms, so
thick absorbing shells and high orders neither overflow nor lose them.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .cylindrical import log_apply, outgoing_root, vectors
from .response import Response, right_solve
from .special import cylinder_pair

__all__ = ["ChiralCylinderSolution", "solve_chiral_cylinder", "helicity_cross_widths", "HELICITY_TO_AXIAL"]

#: (N, M) = (axial-electric, axial-magnetic) coefficients of W_+ = M + N and W_- = M - N, as columns
HELICITY_TO_AXIAL = np.array([[1.0, -1.0], [1.0, 1.0]])
_AXIAL_TO_HELICITY = np.linalg.inv(HELICITY_TO_AXIAL)
_SIGN = np.array([1.0, -1.0])

#: incident (N, M) coefficient vectors of unit plane waves, the convention of ``CylinderSolution.field``;
#: the helicity waves are W_+ and W_- normalised (established numerically in benchmarks/chiral_cylinder_checks.py)
INCIDENT = {
    "axial-electric": np.array([1, 0], complex),
    "axial-magnetic": np.array([0, 1j], complex),
    "helicity+": np.array([1, 1], complex) / np.sqrt(2),
    "helicity-": np.array([-1, 1], complex) / np.sqrt(2),
}


def _layer_pairs(q, radius, orders):
    """cylinder_pair per channel, [(regular, outgoing) for s = +1, -1]; one evaluation if q_+ = q_-."""
    first = cylinder_pair(q[0], radius, orders)
    return [first, first if q[1] == q[0] else cylinder_pair(q[1], radius, orders)]


def _logs(pairs, kind):
    """Logarithmic scales (orders, 2) of the regular (kind 0) or outgoing (kind 1) functions per channel."""
    return np.stack([pairs[c][kind][2] for c in range(2)], axis=-1)


def _traces(q, k, y, beta, radius, orders, pairs):
    """(orders, 4, 4): rows E_z, H_z, E_phi, H_phi; columns regular +, regular -, outgoing +, outgoing -."""
    columns = []
    for kind in (0, 1):
        for c, s in enumerate(_SIGN):
            M, N = vectors(q[c], k[c], beta, radius, orders, pairs[c][kind])
            w = M + s * N
            columns.append(np.stack((w[:, 2], -1j * y * s * w[:, 2], w[:, 1], -1j * y * s * w[:, 1]), axis=-1))
    return np.stack(columns, axis=-1)


def _sweep(transfers, carry):
    """Two-sided projective composition with channel-dependent propagation.

    ``carry[j]`` (orders, 2, 2) multiplies, element-wise, an outer-side reflection of interface j into the
    inner-side reflection of interface j + 1; its transpose carries the inward reflection back.
    """
    count = len(transfers)
    shape = transfers.shape[:-2] + (2, 2)
    ri, ro, si, so = (np.zeros(shape, complex) for _ in range(4))
    c11, c12, c21, c22 = (transfers[..., a:a + 2, b:b + 2] for a in (0, 2) for b in (0, 2))
    for j in range(count):
        if j:
            ri[j] = carry[j - 1] * ro[j - 1]
        ro[j] = right_solve(c21[j] + c22[j] @ ri[j], c11[j] + c12[j] @ ri[j])
    for j in range(count - 1, -1, -1):
        if j < count - 1:
            so[j] = np.swapaxes(carry[j], -1, -2) * si[j + 1]
        si[j] = np.linalg.solve(c11[j] - so[j] @ c21[j], so[j] @ c22[j] - c12[j])
    return Response(ri, ro, si, so)


@dataclass
class ChiralCylinderSolution:
    """T-matrix and layer amplitudes of concentric cylinders with chiral layers, one wavelength.

    ``t`` (orders, 2, 2) is in the host basis of :class:`~pystratify.cylindrical.CylinderSolution`
    ([out, in], index 0 = axial-electric N, 1 = axial-magnetic M); ``t_helicity`` is the same block for
    the waves W_+ = M + N, W_- = M - N (index 0 = +1, 1 = -1), t = A t_helicity A^-1 with
    A = ``HELICITY_TO_AXIAL``.  ``log_a``/``log_b`` (layers, orders, 2, 2) [layer, m, channel, incident
    helicity] are the logarithms of the regular (J) and outgoing (H) amplitudes c_s of each layer for a unit
    regular wave W_h in the host (log_a = log I and log_b = log t_helicity in the host, log_b = -inf in the
    core).  ``q``, ``k`` (layers, 2) are the radial and full wavenumbers of the two helicities.
    """

    radii: np.ndarray
    n: np.ndarray
    mu: np.ndarray
    kappa: np.ndarray
    wavelength: float
    beta: complex
    orders: np.ndarray
    k: np.ndarray
    q: np.ndarray
    response: object
    transfers: np.ndarray
    log_a: np.ndarray
    log_b: np.ndarray
    t_helicity: np.ndarray
    t: np.ndarray

    def amplitudes(self, layer, incident="axial-electric"):
        """Regular and outgoing helicity amplitudes (orders, 2) of one layer for an incident (N, M) vector."""
        v = _AXIAL_TO_HELICITY @ _incident(incident)
        with np.errstate(under="ignore", over="ignore"):
            return np.exp(self.log_a[layer]) @ v, np.exp(self.log_b[layer]) @ v

    def field(self, points, incident="axial-electric"):
        """Total (E, H), Cartesian components, at ``points`` (..., 3); ``incident`` a name of ``INCIDENT``
        or an (N, M) coefficient vector as in ``CylinderSolution.field`` (axial-electric [1, 0],
        axial-magnetic [0, 1j])."""
        points = np.asarray(points, float)
        v = _AXIAL_TO_HELICITY @ _incident(incident)
        rho, phi, z = np.hypot(points[..., 0], points[..., 1]), np.arctan2(points[..., 1], points[..., 0]), points[..., 2]
        out_e, out_h = np.zeros(points.shape, complex), np.zeros(points.shape, complex)
        y = self.n / self.mu
        for idx in np.ndindex(rho.shape):
            radius = max(rho[idx], 1e-12 * self.wavelength)
            layer = int(np.searchsorted(self.radii, radius))
            pairs = _layer_pairs(self.q[layer], radius, self.orders)
            phase = (1j ** self.orders) * np.exp(1j * self.orders * phi[idx] + 1j * self.beta * z[idx])
            E, H = np.zeros(3, complex), np.zeros(3, complex)
            for kind, logs in enumerate((self.log_a[layer], self.log_b[layer])):
                with np.errstate(under="ignore", over="ignore"):
                    coefficient = np.exp(logs + _logs(pairs, kind)[:, :, None]) @ v  # scaled, (orders, 2)
                for c, s in enumerate(_SIGN):
                    M, N = vectors(self.q[layer, c], self.k[layer, c], self.beta, radius, self.orders, pairs[c][kind])
                    w = np.sum((phase * coefficient[:, c])[:, None] * (M + s * N), axis=0)
                    E += w
                    H += -1j * y[layer] * s * w
            c_, s_ = np.cos(phi[idx]), np.sin(phi[idx])
            out_e[idx] = c_ * E[0] - s_ * E[1], s_ * E[0] + c_ * E[1], E[2]
            out_h[idx] = c_ * H[0] - s_ * H[1], s_ * H[0] + c_ * H[1], H[2]
        return out_e, out_h


def _incident(incident):
    if isinstance(incident, str):
        if incident not in INCIDENT:
            raise ValueError(f"incident must be one of {sorted(INCIDENT)} or an (N, M) vector")
        return INCIDENT[incident]
    v = np.asarray(incident, complex)
    if v.shape != (2,):
        raise ValueError("an incident vector has two (N, M) coefficients")
    return v


def solve_chiral_cylinder(radii, n, kappa, wavelength, *, mu=None, beta=0, m_max=None):
    """Solve concentric cylinders whose layers may be chiral, at one wavelength.

    radii : (N,) outer radii, strictly increasing.  n, kappa, mu : (N + 1,) refractive index
    n = sqrt(eps mu), Pasteur parameter and permeability per region, host last (kappa = 0 there; mu
    default 1).  beta : axial wavenumber of the incident wave (0 = normal incidence), as
    :func:`~pystratify.solve_cylinder`.  m_max : orders -m_max..m_max; default from the largest |q_s| R.
    With kappa = 0 everywhere ``t`` equals ``solve_cylinder(...).t``.
    """
    radii, n = np.asarray(radii, float), np.asarray(n, complex)
    mu = np.ones_like(n) if mu is None else np.asarray(mu, complex)
    kappa = np.asarray(kappa, complex)
    if radii.ndim != 1 or not len(radii) or radii[0] <= 0 or np.any(np.diff(radii) <= 0):
        raise ValueError("radii must be positive and strictly increasing")
    if n.shape != (len(radii) + 1,) or mu.shape != n.shape or not np.all(np.isfinite(n)) or np.any(n == 0):
        raise ValueError("one finite nonzero index per radial region, host last, is required")
    if kappa.shape != n.shape or not np.all(np.isfinite(kappa)):
        raise ValueError("one finite chirality parameter per radial region, host last, is required")
    if kappa[-1] != 0:
        raise ValueError("the host must be achiral (kappa = 0 in the last entry)")
    helicity_n = n[:, None] + _SIGN * kappa[:, None]
    if np.any(helicity_n == 0) or np.any((helicity_n.imag == 0) & (helicity_n.real < 0)):
        raise ValueError("n +- kappa must not be zero or negative real (a lossless backward-wave helicity is not supported)")
    if not np.isfinite(wavelength) or wavelength <= 0:
        raise ValueError("wavelength must be positive and finite")
    beta = complex(beta)
    k = 2 * np.pi * helicity_n / wavelength  # (layers, 2)
    q = outgoing_root(k * k - beta * beta)
    if np.any(np.abs(q) < 1e-13 / wavelength):
        raise ValueError("exact axial incidence/light-line evaluation needs its limiting form")
    if m_max is None:
        size = np.max(np.abs(q * radii[-1]))
        m_max = max(8, int(np.ceil(size + 4 * size ** (1 / 3) + 8)))
    if int(m_max) != m_max or not 1 <= m_max <= 1500:
        raise ValueError("m_max must be an integer in 1..1500")
    orders = np.arange(-int(m_max), int(m_max) + 1)
    y = n / mu
    inner = [_layer_pairs(q[j], r, orders) for j, r in enumerate(radii)]  # layer j at r_j
    outer = [_layer_pairs(q[j + 1], r, orders) for j, r in enumerate(radii)]  # layer j + 1 at r_j
    transfers = np.array([
        np.linalg.solve(_traces(q[j + 1], k[j + 1], y[j + 1], beta, r, orders, outer[j]),
                        _traces(q[j], k[j], y[j], beta, r, orders, inner[j]))
        for j, r in enumerate(radii)
    ])
    carry = []
    for j in range(len(radii) - 1):  # across layer j + 1, from r_j to r_{j+1}
        dlj = _logs(inner[j + 1], 0) - _logs(outer[j], 0)
        dlh = _logs(inner[j + 1], 1) - _logs(outer[j], 1)
        with np.errstate(under="ignore", over="ignore"):
            carry.append(np.exp(dlh[:, :, None] - dlj[:, None, :]))
    with np.errstate(all="ignore"):
        response = _sweep(transfers, np.array(carry).reshape(len(radii) - 1, len(orders), 2, 2))
        log_a = np.full((len(n), len(orders), 2, 2), -np.inf + 0j)
        log_a[-1, :, 0, 0] = log_a[-1, :, 1, 1] = 0
        for j in range(len(radii) - 1, -1, -1):
            C = transfers[j]
            inverse = np.linalg.inv(C[:, :2, :2] + C[:, :2, 2:] @ response.regular_in[j])
            log_a[j] = log_apply(inverse, log_a[j + 1] + _logs(outer[j], 0)[:, :, None]) - _logs(inner[j], 0)[:, :, None]
        log_b = np.full_like(log_a, -np.inf)
        for j in range(1, len(n)):
            log_b[j] = (log_apply(response.regular_out[j - 1], log_a[j] + _logs(outer[j - 1], 0)[:, :, None])
                        - _logs(outer[j - 1], 1)[:, :, None])
        t_helicity = np.exp(log_b[-1])
    if not np.all(np.isfinite(t_helicity)):
        raise ArithmeticError("cylindrical response exceeded numerical precision")
    t = HELICITY_TO_AXIAL @ t_helicity @ _AXIAL_TO_HELICITY
    return ChiralCylinderSolution(radii, n, mu, kappa, float(wavelength), beta, orders, k, q, response, transfers,
                                  log_a, log_b, t_helicity, t)


def helicity_cross_widths(solution):
    """Widths per unit length for an incident plane wave of helicity +1 and -1 at the solution's beta.

    Returns ``{"+": widths, "-": widths, "circular_dichroism": absorption_+ - absorption_-}``, each
    ``widths`` with the keys and normalisation of :func:`~pystratify.cross_widths`.  The incident wave of
    helicity s is W_s, the (N, M) vector ``INCIDENT["helicity+"]`` or ``["helicity-"]``.
    """
    if solution.n[-1].imag != 0 or abs(np.imag(solution.beta)) > 0:
        raise ValueError("cross widths require a lossless exterior and real incidence")
    th = solution.t_helicity
    factor = 4 / (2 * np.pi * solution.n[-1].real / solution.wavelength)
    out = {}
    for c, name in enumerate("+-"):
        ext = -factor * np.real(np.sum(th[:, c, c]))
        sca = factor * np.sum(np.abs(th[:, :, c]) ** 2)
        d = 2 * solution.radii[-1]
        out[name] = dict(extinction=ext, scattering=sca, absorption=ext - sca, efficiency_extinction=ext / d,
                         efficiency_scattering=sca / d, efficiency_absorption=(ext - sca) / d)
    out["circular_dichroism"] = out["+"]["absorption"] - out["-"]["absorption"]
    return out
