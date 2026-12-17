"""A film under a coherent focused beam with a finite detector aperture (confocal microscopy, a pixel).

With the detector collecting everything, a film's detected power is the cone average of plane-wave powers
(:func:`~pystratify.focused_films`) and the focus drops out. With a finite aperture (a pinhole, a field stop, a
focal-plane-array pixel) of radius (or half-side) ``a`` in the plane conjugate to the focus, referred to the sample,
the collected plane waves interfere in the image plane: the phase of the stack's Jones matrix and the focus matter,
and a coherent spot no longer gives the cone average (Koehler illumination, every direction filling the field
uniformly, does; it is refused here).

Model. An aplanatic objective focuses the beam (pupil weight and Jones vector of :class:`~pystratify.FocusedBeam`)
at depth z_f = ``offset[2]`` below the first interface. The stack turns each plane wave into a transmitted
(reflected) plane wave of the same transverse wavevector, through its 2 x 2 (p, s) Jones matrix
(:func:`~pystratify.solve_chiral_films`; chiral layers mix p and s). Identical aplanatic optics relay the plane
z = z_c (``collection_focus``, default z_f) onto the detector at unit sample-referred magnification, so that the image
field is the angular-spectrum integral of the collected plane waves,

    E(rho) = Int_C A(u) J(u) exp(i Phi(u)) exp(i k_t . rho) dOmega,   H likewise (H = n' k' x E per plane wave),

Phi = -k_z z_f + k_z' (z_c - d) in transmission (d the thickness of the coherent stack, k_z' in the exit medium),
-2 k_z z_f in reflection, where the objective collects. A thick incoherent window before the exit medium (the
coherence column ``('i', 'c', ..., 'c', 'i', 'i')``) is a plate crossed once: the amplitude into the window, its
back face's Fresnel transmission at the same transverse wavevector, and the phase k_zw t_w + k_z'' (z_c - d - t_w) of
a relay corrected for the exit medium, so that focusing through it carries its spherical aberration (see
:func:`plate_aberration`, :func:`best_collection_focus`). Light reflected inside the window returns defocused by
2 t_w / n_w and is neglected, in transmission and in reflection. The detected power is the z flux
(1/2) Re(E x H*)_z over the aperture, as a fraction of the beam's power.

Numerics. A pupil Jones vector splits into helicities sigma = +-1, each ray carrying exp(i sigma phi); with the
lab-frame unit vectors only the azimuthal orders m = 0, +-2 occur, and Int exp(i m phi) exp(i chi cos(phi - phi_rho))
dphi = 2 pi i^m J_m(chi) exp(i m phi_rho) does the azimuth in closed form. A disc keeps the m = m' products; a
square of half-side a keeps m - m' = 0 and +-4, whose azimuthal integrals over the part of the circle of radius
rho inside the square are 2 pi - 8 alpha and -2 sin 4 alpha, alpha = arccos(a / rho) beyond rho = a. The u integral
is Gauss-Legendre on the collection cone split at the pupil's and the condenser's edges and every lossless critical
angle, the rho integral Gauss-Legendre on [0, a] (and, for a square, on beta = alpha in [0, pi/4], rho = a / cos
beta); both node counts double until the power changes by less than the tolerance.
"""

import numpy as np
from scipy.special import jv

from .chiral_planar import _window_args, _window_index, helicity_jones, solve_chiral_films

__all__ = ["aperture_flux", "best_collection_focus", "plate_aberration"]

_ORDERS = (-2, 0, 2)
_PUPIL = {"x": (1.0, 0.0), "y": (0.0, 1.0), "left": tuple(helicity_jones(1)), "right": tuple(helicity_jones(-1))}
_CHUNK = 2 ** 22    # nodes x radii per Bessel block: 64 MB of complex values


def _gl(a, b, n):
    x, w = np.polynomial.legendre.leggauss(n)
    return 0.5 * (b - a) * x + 0.5 * (b + a), 0.5 * (b - a) * w


def _cone_nodes(breaks, n):
    nodes, weights = zip(*(_gl(a, b, n) for a, b in zip(breaks[:-1], breaks[1:], strict=True)), strict=True)
    return np.concatenate(nodes), np.concatenate(weights)


class _Setup:
    """One wavelength of one stack under one beam, checked: the stack as solve_chiral_films takes it, the cone's
    breaks (None: nothing collected), the pupil weight and the pupil Jones vectors averaged."""

    def __init__(self, n, thickness, wavelength, beam, coherence, kappa):
        from .focused import _sine_weight
        from .problem import FocusedBeam, check_focused

        if not isinstance(beam, FocusedBeam) or beam.illumination != "coherent" or beam.model != "vector":
            raise ValueError("a detector aperture takes a coherent, vector FocusedBeam")
        n = np.asarray(n, complex)
        check_focused("films", n, beam)
        kappa = np.zeros_like(n) if kappa is None else np.asarray(kappa, complex)
        thickness = np.asarray(thickness, float)
        window = _window_index(kappa, coherence, "a detector aperture")
        self.stack = _window_args(n, kappa, thickness, window)
        self.wavelength, self.beam = float(wavelength), beam
        self.ambient = ambient = n[0].real
        u1, u2, s2 = (beam.obscuration / ambient) ** 2, (beam.na / ambient) ** 2, beam.na / ambient
        self.weight = lambda u: np.broadcast_to(_sine_weight(u, u1, u2, beam.fill, s2), u.shape)
        if beam.mode == "reflection":
            lo, hi = u1, u2
        else:
            c1, c2 = ((v / ambient) ** 2 for v in beam.collection)
            lo, hi = max(u1, c1), min(u2, c2)
        media, k = self.stack[0], self.stack[1]
        kinks = [(v.real / ambient) ** 2 for v in np.concatenate((media + k, media - k))[1:] if v.imag == 0]
        self.breaks = sorted({lo, hi, *(v for v in kinks if lo < v < hi)}) if hi > lo else None
        self.pupils = [_PUPIL[p] for p in (("left", "right") if beam.polarization == "unpolarized"
                                            else (beam.polarization,))]


def _rays(setup, u, z_c):
    """Per cone node u, the collected plane wave of a unit pupil ray of each helicity sigma: ``{sigma: (Ep, Es)}``
    after the stack (one solve for both), with the common phase and weight ``pref`` and the exit (n, cos, sin)."""
    media, kappa, d, window = setup.stack
    lam, beam = setup.wavelength, setup.beam
    n0 = media[0].real
    k0 = 2 * np.pi / lam
    reflection = beam.mode == "reflection"
    z_f = beam.offset[2]
    theta = np.arcsin(np.sqrt(u))
    ct, st = np.cos(theta), np.sin(theta)
    sol = solve_chiral_films(media, kappa, d, lam, theta)
    J = (sol.r_ps if reflection else sol.t_ps).reshape(u.size, 2, 2)
    E = {sigma: J @ helicity_jones(sigma) for sigma in (1, -1)}
    kz_in = k0 * n0 * ct
    d_coherent = float(np.sum(d[1:-1]))
    if reflection:
        n_out, cz, sz = complex(n0), -ct, st
        phase = np.exp(-2j * kz_in * z_f)
    else:
        n_out = media[-1]
        sz = n0 * st / n_out
        cz = np.sqrt(1 - sz**2 + 0j)
        cz = np.where(cz.imag >= 0, cz, -cz)
        if window is None:
            phase = np.exp(-1j * kz_in * z_f + 1j * k0 * n_out * cz * (z_c - d_coherent))
        else:
            t_w, n_exit = window
            s_exit = n0 * st / n_exit
            c_exit = np.sqrt(1 - s_exit**2 + 0j)
            c_exit = np.where(c_exit.imag >= 0, c_exit, -c_exit)
            phase = np.exp(-1j * kz_in * z_f + 1j * k0 * n_out * cz * t_w
                           + 1j * k0 * n_exit * c_exit * (z_c - d_coherent - t_w))
            fresnel = np.array([2 * n_out * cz / (n_exit * cz + n_out * c_exit),
                                2 * n_out * cz / (n_out * cz + n_exit * c_exit)]).T
            E = {sigma: e * fresnel for sigma, e in E.items()}
            n_out, cz, sz = n_exit, c_exit, s_exit
    return E, phase, n_out, cz, sz


def _fields(setup, u, wu, rho, jones, rays):
    """E_x, E_y, H_x, H_y of the image field per azimuthal order m (``{m: (4, R)}``) on the radii ``rho``, for the
    pupil Jones vector ``jones`` of unit power; ``rays`` from :func:`_rays` on the nodes ``u``."""
    E, phase, n_out, cz, sz = rays
    k0n0 = 2 * np.pi / setup.wavelength * setup.stack[0][0].real
    ct = np.sqrt(1 - u)
    pref = np.sqrt(setup.weight(u) * ct / np.pi) * phase * wu / (2 * ct)
    # E = Ep e1' + Es phi_hat, e1' = (cz cos phi, cz sin phi, -sz), H = n' k' x E, k' = (sz cos phi, sz sin phi, cz);
    # each component as sum over dm = +-1 of f exp(i dm phi) about the ray's own exp(i sigma phi): order sigma + dm
    terms = {}
    for sigma in (1, -1):
        amplitude = np.vdot(helicity_jones(sigma), jones)       # the pupil's helicity-sigma part
        if amplitude == 0:
            continue
        Ep, Es = amplitude * E[sigma][:, 0], amplitude * E[sigma][:, 1]
        Ez = -Ep * sz
        Ex = {1: 0.5 * (Ep * cz + 1j * Es), -1: 0.5 * (Ep * cz - 1j * Es)}
        Ey = {1: 0.5 * (Ep * cz / 1j + Es), -1: 0.5 * (-Ep * cz / 1j + Es)}
        Hx = {1: n_out * (sz * Ez / 2j - cz * Ey[1]), -1: n_out * (-sz * Ez / 2j - cz * Ey[-1])}
        Hy = {1: n_out * (cz * Ex[1] - 0.5 * sz * Ez), -1: n_out * (cz * Ex[-1] - 0.5 * sz * Ez)}
        for dm in (1, -1):
            m = sigma + dm
            terms.setdefault(m, []).append(pref[:, None] * np.stack([c[dm] for c in (Ex, Ey, Hx, Hy)], -1))
    out = {m: np.zeros((4, rho.size), complex) for m in _ORDERS}
    chunk = max(1, _CHUNK // max(1, rho.size))
    for start in range(0, u.size, chunk):
        part = slice(start, start + chunk)
        chi = k0n0 * np.sqrt(u[part])[:, None] * rho[None, :]
        j0, j2 = jv(0, chi), jv(2, chi)                         # J_-2 = J_2
        bessel = {0: 2 * np.pi * j0, 2: -2 * np.pi * j2, -2: -2 * np.pi * j2}     # 2 pi i^m J_m
        for m, blocks in terms.items():
            out[m] += sum(b[part] for b in blocks).T @ bessel[m]
    return out


def _cross(a, b):
    """E_x,m H_y,m'* - E_y,m H_x,m'* for the image orders a (m) and b (m')."""
    return a[0] * np.conj(b[3]) - a[1] * np.conj(b[2])


def _power(setup, nodes, z_c):
    """Power through the aperture, averaged over the setup's pupils, as a fraction of the beam's power."""
    beam = setup.beam
    u, wu = _cone_nodes(setup.breaks, nodes)
    a = beam.aperture
    square = beam.aperture_shape == "square"
    rho_in, w_in = _gl(0.0, a, nodes)
    if square:
        beta, w_beta = _gl(0.0, np.pi / 4, nodes)
        rho = np.concatenate((rho_in, a / np.cos(beta)))
    else:
        rho = rho_in
    rays = _rays(setup, u, z_c)        # one stack solve for every pupil and both helicities
    total = 0.0
    for jones in setup.pupils:
        fields = _fields(setup, u, wu, rho, jones, rays)
        inner = sum(_cross(fields[m][:, :nodes], fields[m][:, :nodes]) for m in _ORDERS)
        power = 2 * np.pi * np.sum(w_in * rho_in * 0.5 * inner.real)
        if square:
            f = {m: v[:, nodes:] for m, v in fields.items()}
            same = sum(_cross(f[m], f[m]) for m in _ORDERS)
            swap = _cross(f[2], f[-2]) + _cross(f[-2], f[2])
            density = 0.5 * np.real(same * (2 * np.pi - 8 * beta) - 2 * np.sin(4 * beta) * swap)
            power += np.sum(w_beta * a**2 * np.tan(beta) / np.cos(beta) ** 2 * density)
        total += power
    total /= len(setup.pupils) * 0.5 * setup.ambient * setup.wavelength**2
    return -total if beam.mode == "reflection" else total


def _collection_focus(beam, collection_focus=None):
    if collection_focus is not None:
        return float(collection_focus)
    return beam.offset[2] if beam.collection_focus is None else beam.collection_focus


def _aperture_power(n, thickness, wavelength, beam, coherence=None, *, kappa=None, tolerance=1e-8, max_nodes=2048):
    """Power through ``beam.aperture`` at one wavelength (a fraction of the beam's power), with its quadrature
    diagnostics: ``(power, dict(error, nodes, converged))``, ``error`` the change over the last doubling of the node
    count relative to the power. ``n``, ``kappa`` (L,); see the module. The public route is
    :func:`~pystratify.focused_films` with ``beam.aperture``."""
    if beam.aperture is None:
        raise ValueError("the beam has no detector aperture")
    setup = _Setup(n, thickness, wavelength, beam, coherence, kappa)
    if setup.breaks is None:
        return 0.0, dict(error=0.0, nodes=0, converged=True)
    z_c = _collection_focus(beam)
    nodes = 32
    previous = _power(setup, nodes, z_c)
    while True:
        nodes *= 2
        value = _power(setup, nodes, z_c)
        error = abs(value - previous) / abs(value) if value != 0 else abs(value - previous)
        converged = bool(error <= tolerance)
        if converged or nodes >= max_nodes:
            return float(value), dict(error=float(error), nodes=nodes, converged=converged)
        previous = value


def aperture_flux(n, thickness, wavelength, beam, radii, coherence=None, *, kappa=None, collection_focus=None,
                  nodes=512):
    """The image-plane flux density per azimuthal order at ``radii``, azimuthally averaged, per unit beam power:
    ``{m: (R,)}`` for m = -2, 0, 2 (2 pi Int rho sum_m S_m drho over [0, a] is the disc's power). One wavelength of
    a coherent, vector beam; ``beam.aperture`` is not read; ``collection_focus`` overrides the beam's (default: the
    beam's focus depth); ``nodes`` Gauss-Legendre nodes per interval of the cone."""
    setup = _Setup(n, thickness, wavelength, beam, coherence, kappa)
    rho = np.asarray(radii, float)
    out = {m: np.zeros(rho.size) for m in _ORDERS}
    if setup.breaks is None:
        return out
    u, wu = _cone_nodes(setup.breaks, nodes)
    z_c = _collection_focus(beam, collection_focus)
    scale = (-1 if beam.mode == "reflection" else 1) / (len(setup.pupils) * 0.5 * setup.ambient * setup.wavelength**2)
    rays = _rays(setup, u, z_c)
    for jones in setup.pupils:
        fields = _fields(setup, u, wu, rho, jones, rays)
        for m in _ORDERS:
            out[m] += scale * 0.5 * _cross(fields[m], fields[m]).real
    return out


def plate_aberration(thickness, n_plate, sine, n_ambient=1.0):
    """Primary spherical aberration (length) of a plane-parallel plate for a marginal ray of ``sine`` in the ambient:
    the sin^4 term of thickness (n_plate cos t_plate - n_ambient cos t) once its sin^2 (defocus) term is refocused;
    the balanced peak wavefront error is about a quarter of it."""
    return thickness * sine**4 * (n_ambient - n_ambient**4 / n_plate**3) / 8.0


def best_collection_focus(n, thickness, wavelength, beam, focuses, coherence=None, *, kappa=None, tolerance=1e-8):
    """The collection focus z_c (in ``focuses``) that maximizes the power through ``beam.aperture`` for this stack,
    as an operator peaks the single-beam signal on the reference: ``(z_c, powers)``."""
    from dataclasses import replace

    focuses = np.asarray(focuses, float)
    if focuses.ndim != 1 or not focuses.size or not np.all(np.isfinite(focuses)):
        raise ValueError("focuses are finite depths")
    powers = np.array([_aperture_power(n, thickness, wavelength, replace(beam, collection_focus=float(z)), coherence,
                                       kappa=kappa, tolerance=tolerance)[0] for z in focuses])
    return float(focuses[int(np.argmax(powers))]), powers
