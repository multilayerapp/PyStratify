"""Plane waves on planar stacks whose layers may be chiral (Pasteur) or isotropic, at any angle of incidence.

Constitutive relations (time dependence exp(-i omega t), H in units of E, i.e. Z0 = 1):

    D = eps E + i kappa H,     B = mu H - i kappa E,

the convention of :mod:`pystratify.chiral` (chiral spheres) and of treams. With n = sqrt(eps mu) and the impedance
Z = sqrt(mu/eps) = mu/n (admittance Y = n/mu), the field in a layer splits into two Beltrami (circular) waves of
helicity s = +-1 and wavenumber k_s = k0 (n + s kappa), sharing the impedance Z. For a transverse wavenumber k_x
(conserved) and a signed normal wavenumber k_z, the helicity-s wave has

    E = e1 + i s y,   H = -i s Y E,   e1 = y x k_hat = (k_z, 0, -k_x) / k_s,

so its tangential fields are (E_x, E_y, H_x, H_y) = (q, i s, -i s Y q, Y) with q = k_z / k_s. Helicity +1 is
counter-clockwise seen by the receiver: left-circular in the optics convention, and Im kappa > 0 absorbs it more.
The forward k_z is the branch continuous with k_s (Re(k_z / k_s) > 0; the decaying one for a lossless evanescent
wave): in a passive medium it decays downwards (Im k_z > 0), negative-index and Re(n + s kappa) < 0 waves included.

(p, s) amplitudes are those of :func:`pystratify.planar.coh_tmm` for every wave, forward or backward: E = A_p e1 +
A_s y with e1 = y x k_hat, so that at normal incidence r_p = -r_s. The helicity amplitudes of the same wave are

    (a_+, a_-) = U (A_p, A_s),   U = [[1, -i], [1, i]] / sqrt(2)   (unitary),

so a pure helicity s has the (p, s) Jones vector (1, i s) / sqrt(2) and every helicity-basis matrix M maps to the
(p, s) basis as U^H M U.

Each interface is a 4 x 4 field-matching problem solved in closed form (the inverse of a layer's field matrix is
written out), turned into a 2 x 2-block scattering matrix and chained by Redheffer star products, with the forward
amplitudes in a layer referenced to its top and the backward ones to its bottom: no factor exp(+Im k_z d) ever
appears, so thick absorbing layers and evanescent layers underflow to zero instead of overflowing. All of it is
batched numpy algebra over (wavelength, angle); only the layers are looped over. The incident and exit half-spaces
must be achiral; the incident one also lossless, the exit one may absorb (a metal mirror).

A thick ``window`` (an achiral layer before the exit medium, treated incoherently) is handled with coherency
matrices: the phases between successive round trips in the window are discarded while the polarization is kept,
J = J0 + g^2 M J M^H with M the round-trip reflection matrix and g = |exp(i k_z d)|^2 the single-pass power
attenuation. Powers are linear in the incident coherency matrix rho = j j^H, R = Re tr(K_R rho), and the
solution stores the two 2 x 2 kernels K_R, K_T in the (p, s) basis of the incident medium.

A layer at its own critical angle (k_z = 0 in it: its forward and backward waves coincide) has no plane-wave basis:
there the error grows as the rounding error over |k_z / k_s| (about 1e-9 in R at the closest double to the angle;
1e-13 a microradian away), and a point exactly at k_z = 0 gives nan. planar.coh_tmm switches such a layer to its
characteristic matrix; this module does not.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = ["HELICITY_FROM_PS", "ChiralFilmSolution", "helicity_jones", "solve_chiral_films"]

#: (a_+, a_-) = HELICITY_FROM_PS @ (A_p, A_s): helicity amplitudes of a wave from its (p, s) amplitudes.
HELICITY_FROM_PS = np.array([[1.0, -1.0j], [1.0, 1.0j]]) / np.sqrt(2.0)
_PS_FROM_HELICITY = HELICITY_FROM_PS.conj().T
_SIGN = (1.0, -1.0)


def helicity_jones(s):
    """(p, s) Jones vector of unit power and helicity s = +1 or -1 (+1: left-circular in the optics convention)."""
    return np.array([1.0, 1.0j * s]) / np.sqrt(2.0)


def _window_index(kappa, coherence, what="chiral films"):
    """Check that a film stack has the layout :func:`solve_chiral_films` takes and return the region index of its
    incoherent window, or None when it is all coherent. ``kappa`` (..., L): per region, achiral half-spaces;
    ``coherence``: the film's 'c'/'i' column or None. ``what`` names the caller in the error."""
    kappa = np.asarray(kappa)
    if np.any(kappa[..., 0] != 0) or np.any(kappa[..., -1] != 0):
        raise ValueError("the ambient and exit half-spaces must be achiral (kappa = 0)")
    if coherence is None or all(c == "c" for c in tuple(coherence)[1:-1]):
        return None
    c = tuple(coherence)
    if len(c) < 3 or c[-2] != "i" or any(v != "c" for v in c[1:-2]):
        raise ValueError(f"{what} take an all-coherent stack or one incoherent layer directly before the exit medium "
                         "(coherence ('i', 'c', ..., 'c', 'i', 'i'))")
    if np.any(kappa[..., -2] != 0):
        raise ValueError("the incoherent layer before the exit medium must be achiral (kappa = 0)")
    return len(c) - 2


def _window_args(n, kappa, thickness, window):
    """``(n, kappa, thickness, window)`` as :func:`solve_chiral_films` takes them for one wavelength's row, the
    stack cut at the incoherent ``window`` region (from :func:`_window_index`; None: the stack as given)."""
    if window is None:
        return n, kappa, thickness, None
    return (n[:window + 1], kappa[:window + 1], np.concatenate((thickness[:window], [np.inf])),
            (float(thickness[window]), complex(n[-1])))


# ---------------------------------------------------------------- batched 2 x 2 algebra

def _inv2(m):
    a, b, c, d = m[..., 0, 0], m[..., 0, 1], m[..., 1, 0], m[..., 1, 1]
    det = a * d - b * c
    out = np.empty(np.broadcast_shapes(m.shape), complex)
    out[..., 0, 0], out[..., 0, 1], out[..., 1, 0], out[..., 1, 1] = d / det, -b / det, -c / det, a / det
    return out


def _to_ps(m):
    return _PS_FROM_HELICITY @ m @ HELICITY_FROM_PS


# ---------------------------------------------------------------- one layer

def _forward_kz(ks, kx):
    """Normal wavenumber of the forward wave: the branch continuous with k_s as k_x -> 0 (Re(k_z / k_s) > 0), and the
    decaying one where that is a tie (a lossless evanescent wave). In a passive medium this is the wave that decays
    downwards, whatever the signs of Re k_s; in a medium that amplifies one helicity it is the one that grows with
    its phase, so the two waves of a layer never swap roles (which would make an interface block singular)."""
    kz = np.sqrt(ks * ks - kx * kx + 0j)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = kz / ks
    tie = np.abs(ratio.real) <= 1e-12 * np.abs(ratio)
    forward = np.where(tie, kz.imag >= 0, ratio.real > 0)
    return np.where(forward, kz, -kz)


class _Layer:
    """Field matrix F (rows E_x, E_y, H_x, H_y; columns forward +, forward -, backward +, backward -), its inverse
    in closed form, and the forward normal wavenumbers, batched over (W, A)."""

    def __init__(self, n, kappa, mu, k0, kx):
        self.Y = n / mu
        self.kz = []
        q = []
        for s in _SIGN:
            ks = k0 * (n + s * kappa)
            kz = _forward_kz(ks, kx)
            self.kz.append(kz)
            q.append(kz / ks)
        self.q = q

    def F(self):
        Y = self.Y
        shape = np.broadcast_shapes(self.q[0].shape, Y.shape)
        F = np.empty(shape + (4, 4), complex)
        for j, (s, sign) in enumerate([(1, 1), (-1, 1), (1, -1), (-1, -1)]):
            qq = sign * self.q[0 if s == 1 else 1]
            F[..., 0, j] = qq
            F[..., 1, j] = 1j * s
            F[..., 2, j] = -1j * s * Y * qq
            F[..., 3, j] = Y
        return F

    def F_inv(self):
        Y, qp, qm = self.Y, self.q[0], self.q[1]
        shape = np.broadcast_shapes(qp.shape, Y.shape)
        G = np.empty(shape + (4, 4), complex)
        with np.errstate(divide="ignore", invalid="ignore"):
            for row, (q, s, sign) in enumerate([(qp, 1, 1), (qm, -1, 1), (qp, 1, -1), (qm, -1, -1)]):
                G[..., row, 0] = sign / (4 * q)
                G[..., row, 1] = -1j * s / 4
                G[..., row, 2] = sign * 1j * s / (4 * Y * q)
                G[..., row, 3] = 1 / (4 * Y)
        return G


# ---------------------------------------------------------------- scattering matrices

def _interface(above, below):
    """(S11, S12, S21, S22) of an interface, amplitudes referenced at it: a_out = S11 a_in + S12 b_out,
    b_in = S21 a_in + S22 b_out (a: downward amplitudes, b: upward; 'in' above, 'out' below)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        T = below.F_inv() @ above.F()
        T11, T12, T21, T22 = T[..., :2, :2], T[..., :2, 2:], T[..., 2:, :2], T[..., 2:, 2:]
        inv22 = _inv2(T22)
        return T11 - T12 @ inv22 @ T21, T12 @ inv22, -inv22 @ T21, inv22


def _star(A, B):
    """Redheffer star product: A, then B along the propagation direction."""
    A11, A12, A21, A22 = A
    B11, B12, B21, B22 = B
    eye = np.eye(2)
    with np.errstate(divide="ignore", invalid="ignore"):
        inv1 = _inv2(eye - A12 @ B21)
        inv2 = _inv2(eye - B21 @ A12)
        return (B11 @ inv1 @ A11, B12 + B11 @ inv1 @ A12 @ B22, A21 + A22 @ inv2 @ B21 @ A11, A22 @ inv2 @ B22)


def _propagate(S, layer, d):
    """S followed by a homogeneous layer of thickness d (forward amplitudes at its top, backward at its bottom)."""
    P = np.stack([np.exp(1j * kz * d) for kz in layer.kz], axis=-1)       # (..., 2), |P| <= 1
    S11, S12, S21, S22 = S
    return P[..., :, None] * S11, P[..., :, None] * S12 * P[..., None, :], S21, S22 * P[..., None, :]


def _stack(layers, thickness):
    S = None
    for j in range(1, len(layers)):
        piece = _interface(layers[j - 1], layers[j])
        S = piece if S is None else _star(S, piece)
        if j < len(layers) - 1:
            S = _propagate(S, layers[j], thickness[j])
    return S


def _flux_ps(layer, n, k0):
    """Downward flux per unit |A_p|^2 and |A_s|^2 (up to the common factor 1/2) of an achiral half-space, (..., 2)."""
    cos = layer.kz[0] / (k0 * n)
    return np.stack([(cos * np.conj(layer.Y)).real, (layer.Y * cos).real], axis=-1)


# ---------------------------------------------------------------- inputs

def _per_layer(value, name, n_shape, default=None):
    if value is None:
        value = default
    a = np.asarray(value, complex)
    try:
        return np.broadcast_to(a, n_shape)
    except ValueError:
        raise ValueError(f"{name} must have the shape of n, (N,) or (W, N), or be a scalar") from None


# ---------------------------------------------------------------- the solution

@dataclass(frozen=True)
class ChiralFilmSolution:
    """Plane-wave response of a planar (chiral) stack, leading axes (W, A) as described in
    :func:`solve_chiral_films`.

    ``r``, ``t``: helicity-basis amplitude matrices [out, in] (index 0 = helicity +1, 1 = helicity -1, each wave's
    helicity relative to its own direction) of the coherent stack: ``t`` into the exit medium, or into the window
    when there is one. ``r_ps``, ``t_ps``: the same in the (p, s) basis, field amplitudes as
    :func:`pystratify.planar.coh_tmm` returns them (at kappa = 0, diag(r_p, r_s) and diag(t_p, t_s)); index 0 = p,
    1 = s. A Pasteur stack is reciprocal, r_ps[1, 0] = -r_ps[0, 1], so that R_+ - R_- = -2 Im[(r_pp + r_ss)* r_ps]
    with r_ps = r_ps[0, 1] (out p, in s).
    ``reflectance_kernel``, ``transmittance_kernel``: Hermitian K with R = j^H K j / j^H j for an incident (p, s)
    Jones vector j (window included).
    """

    wavelength: np.ndarray
    angle: np.ndarray
    r: np.ndarray
    t: np.ndarray
    r_ps: np.ndarray
    t_ps: np.ndarray
    reflectance_kernel: np.ndarray
    transmittance_kernel: np.ndarray

    def powers(self, jones):
        """(R, T) for an incident (p, s) Jones vector ``jones`` (shape (2,), or broadcastable to (..., 2))."""
        j = np.asarray(jones, complex)
        norm = np.sum(np.abs(j) ** 2, axis=-1)
        quad = lambda K: np.einsum("...i,...ij,...j->...", j.conj(), K, j).real / norm  # noqa: E731
        return quad(self.reflectance_kernel), quad(self.transmittance_kernel)

    def _pair(self, vectors):
        out = [self.powers(v) for v in vectors]
        return np.stack([o[0] for o in out], -1), np.stack([o[1] for o in out], -1)

    @property
    def R(self):
        """Reflectance for incident helicity (+1, -1), last axis."""
        return self._pair((helicity_jones(1), helicity_jones(-1)))[0]

    @property
    def T(self):
        """Transmittance (power into the exit medium) for incident helicity (+1, -1), last axis."""
        return self._pair((helicity_jones(1), helicity_jones(-1)))[1]

    @property
    def A(self):
        """1 - R - T for incident helicity (+1, -1): the power absorbed in the finite layers (and the window); with an
        absorbing exit medium the power it absorbs is T."""
        return 1.0 - self.R - self.T

    @property
    def R_ps(self):
        """Reflectance for incident p and s, last axis."""
        return self._pair(((1.0, 0.0), (0.0, 1.0)))[0]

    @property
    def T_ps(self):
        """Transmittance for incident p and s, last axis."""
        return self._pair(((1.0, 0.0), (0.0, 1.0)))[1]

    @property
    def A_ps(self):
        """1 - R - T for incident p and s, last axis."""
        return 1.0 - self.R_ps - self.T_ps

    @property
    def delta_A(self):
        """Circular dichroism in absorption, A_+ - A_- (> 0 when the stack absorbs left-circular light more)."""
        A = self.A
        return A[..., 0] - A[..., 1]

    @property
    def cd_transmission(self):
        """Apparent (decadic) circular dichroism in transmission, -log10(T_+ / T_-)."""
        T = self.T
        return -np.log10(T[..., 0] / T[..., 1])

    @property
    def cd_reflection(self):
        """Apparent (decadic) circular dichroism in reflection, -log10(R_+ / R_-)."""
        R = self.R
        return -np.log10(R[..., 0] / R[..., 1])


def solve_chiral_films(n, kappa, thickness, wavelength, angle=0.0, *, mu=None, window=None):
    """Plane-wave response of a planar stack of chiral (Pasteur) and isotropic layers.

    ``n``, ``kappa``, ``mu`` (default 1): refractive index n = sqrt(eps mu), chirality and permeability of each
    layer, incident half-space first and exit half-space last, shape (N,) or (W, N) (or scalars, for kappa and mu);
    both half-spaces must be achiral and the incident one lossless. ``thickness``: (N,), inf for the half-spaces, in
    the unit of ``wavelength`` (vacuum, scalar or (W,)). ``angle``: angle of incidence in radians in the incident
    medium, scalar or (A,).

    ``window=(d_w, n_exit)``: the last entry of the stack is then not a half-space but a thick achiral layer of
    thickness d_w treated incoherently (polarization kept, see the module docstring), behind which lies the exit
    medium of index ``n_exit`` (scalar or (W,), mu = 1). The coherent amplitudes ``r``, ``t`` then end in the window.

    Every result has the leading axes (W, A); the W axis is dropped when ``wavelength`` is a scalar and the A axis
    when ``angle`` is a scalar. Matrices then carry (2, 2) [out, in], per-polarization powers a last axis of 2.
    """
    wavelength_arr = np.asarray(wavelength, float)
    angle_arr = np.asarray(angle, float)
    if wavelength_arr.ndim > 1 or angle_arr.ndim > 1:
        raise ValueError("wavelength and angle must be scalars or 1-D")
    lam = np.atleast_1d(wavelength_arr)
    th = np.atleast_1d(angle_arr)
    W = lam.size

    n_arr = np.asarray(n, complex)
    if n_arr.ndim == 1:
        n_arr = np.broadcast_to(n_arr, (W, n_arr.size))
    elif n_arr.ndim != 2 or n_arr.shape[0] != W:
        raise ValueError("n must have shape (N,) or (W, N) with W the number of wavelengths")
    N = n_arr.shape[1]
    if N < 2:
        raise ValueError("the stack needs an incident and an exit medium")
    kappa_arr = _per_layer(kappa, "kappa", n_arr.shape)
    mu_arr = _per_layer(mu, "mu", n_arr.shape, default=1.0)
    d = np.asarray(thickness, float)
    if d.shape != (N,):
        raise ValueError("thickness must have shape (N,)")
    if not (np.isinf(d[0]) and np.isinf(d[-1])):
        raise ValueError("thickness must start and end with inf (the half-spaces)")
    if np.any(kappa_arr[:, 0] != 0) or np.any(kappa_arr[:, -1] != 0):
        raise ValueError("the incident and exit half-spaces must be achiral (kappa = 0)")
    if np.any(n_arr[:, 0].imag != 0) or np.any(mu_arr[:, 0].imag != 0) or np.any(n_arr[:, 0].real <= 0):
        raise ValueError("the incident medium must be lossless with a positive index")
    if np.any(np.abs(th) >= np.pi / 2):
        raise ValueError("the angle of incidence must lie in (-pi/2, pi/2)")

    k0 = (2 * np.pi / lam)[:, None]                                     # (W, 1)
    kx = k0 * n_arr[:, :1].real * np.sin(th)[None, :]                   # (W, A)
    col = lambda a, j: a[:, j][:, None]                                 # noqa: E731
    layers = [_Layer(col(n_arr, j), col(kappa_arr, j), col(mu_arr, j), k0, kx) for j in range(N)]

    S11, S12, S21, S22 = _stack(layers, d)
    f_in = _flux_ps(layers[0], col(n_arr, 0), k0)[..., 0]               # p and s alike in the lossless medium
    r_ps, t_ps = _to_ps(S21), _to_ps(S11)

    if window is None:
        D = _flux_ps(layers[-1], col(n_arr, -1), k0) / f_in[..., None]
        K_R = np.conj(np.swapaxes(r_ps, -1, -2)) @ r_ps
        K_T = np.conj(np.swapaxes(t_ps, -1, -2)) @ (D[..., :, None] * t_ps)
    else:
        K_R, K_T = _window_reflections(col(n_arr, -1), window, k0, kx, f_in, r_ps, t_ps, _to_ps(S12), _to_ps(S22),
                                       mu=col(mu_arr, -1))

    def shape(a):
        a = a if wavelength_arr.ndim else a[0]
        return a if angle_arr.ndim else (a[:, 0] if wavelength_arr.ndim else a[0])

    return ChiralFilmSolution(wavelength=wavelength_arr, angle=angle_arr, r=shape(S21), t=shape(S11),
                              r_ps=shape(r_ps), t_ps=shape(t_ps),
                              reflectance_kernel=shape(K_R), transmittance_kernel=shape(K_T))


def _window_reflections(n_window, window, k0, kx, f_in, r_ps, t1, r1_below, t_up, *, mu=1.0):
    """Reflectance and transmittance kernels with an incoherent window of index ``n_window`` (W, 1) before the exit
    medium, from the coherent stack's (p, s) matrices seen from above (r_ps, t1) and from the window (r1_below, t_up)."""
    d_w, n_exit = window
    d_w = float(d_w)
    if not np.isfinite(d_w) or d_w < 0:
        raise ValueError("the window thickness must be finite and non-negative")
    n_exit = np.broadcast_to(np.asarray(n_exit, complex), (n_window.shape[0],))[:, None]
    win = _Layer(n_window, 0.0, mu, k0, kx)
    exit_layer = _Layer(n_exit, 0.0, 1.0, k0, kx)
    B11, _, B21, _ = _interface(win, exit_layer)
    t2, r2 = _to_ps(B11), _to_ps(B21)
    g = np.exp(-2 * win.kz[0].imag * d_w)                                # single-pass power attenuation, (W, A)
    D = _flux_ps(exit_layer, n_exit, k0) / f_in[..., None]

    M = r1_below @ r2                                                    # round trip, amplitudes
    eye4 = np.eye(4)
    A = eye4 - (g * g)[..., None, None] * np.einsum("...ac,...bd->...abcd", np.conj(M), M).reshape(M.shape[:-2] + (4, 4))
    # J0 for the incident coherency E_ij is outer(t1[:, i], conj(t1[:, j])); column-major vec, one column per (i, j)
    J0 = np.einsum("...ai,...bj->...ijba", t1, np.conj(t1))             # [i, j, b(col), a(row)] -> vec index a + 2b
    rhs = J0.reshape(J0.shape[:-4] + (4, 4))                             # rows: (i, j); columns: vec index
    rhs = np.swapaxes(rhs, -1, -2)                                       # columns: (i, j)
    J = np.linalg.solve(A, rhs)                                          # (..., 4 vec, 4 basis)
    J = np.swapaxes(J, -1, -2).reshape(J.shape[:-2] + (2, 2, 2, 2))      # [i, j, b, a] = J_ij[a, b]
    J = np.swapaxes(J, -1, -2)                                           # [i, j, a, b]

    eH = lambda m: np.conj(np.swapaxes(m, -1, -2))                       # noqa: E731
    ex = (Ellipsis, None, None, slice(None), slice(None))
    reflected_back = t_up[ex] @ r2[ex] @ J @ eH(r2)[ex] @ eH(t_up)[ex]
    coherent = np.einsum("...ai,...aj->...ij", r_ps, np.conj(r_ps))      # tr(r E_ij r^H) = sum_a r_ai conj(r_aj)
    R_lin = coherent + (g * g)[..., None, None] * np.trace(reflected_back, axis1=-2, axis2=-1)
    T_lin = g[..., None, None] * np.einsum("...b,...ijb->...ij", D,
                                           np.diagonal(t2[ex] @ J @ eH(t2)[ex], axis1=-2, axis2=-1))
    # R = sum_ij K_ji rho_ij: K = (R_lin)^T
    return np.swapaxes(R_lin, -1, -2), np.swapaxes(T_lin, -1, -2)
