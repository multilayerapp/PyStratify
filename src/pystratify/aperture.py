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

from .chiral_planar import solve_chiral_films

_ORDERS = (-2, 0, 2)
_JONES = {"x": (1.0, 0.0), "y": (0.0, 1.0), "left": (1 / np.sqrt(2), 1j / np.sqrt(2)),
          "right": (1 / np.sqrt(2), -1j / np.sqrt(2))}


def _gl(a, b, n):
    x, w = np.polynomial.legendre.leggauss(n)
    return 0.5 * (b - a) * x + 0.5 * (b + a), 0.5 * (b - a) * w


def _cone_nodes(breaks, n):
    nodes, weights = zip(*(_gl(a, b, n) for a, b in zip(breaks[:-1], breaks[1:])))
    return np.concatenate(nodes), np.concatenate(weights)


def _layout(n_row, kappa_row, thickness, coherence):
    """(media, kappa, d, window): the coherent stack ending in its exit medium, or in the window material when the
    stack has the window form, with the window's (thickness, exit index) or None."""
    if coherence is None or all(c == "c" for c in tuple(coherence)[1:-1]):
        return n_row, kappa_row, thickness, None
    c = tuple(coherence)
    if len(c) < 3 or c[-2] != "i" or any(v != "c" for v in c[1:-2]):
        raise ValueError("an aperture takes an all-coherent stack or one incoherent layer directly before the exit "
                         "medium (coherence ('i', 'c', ..., 'c', 'i', 'i'))")
    if kappa_row[-2] != 0:
        raise ValueError("the incoherent layer before the exit medium must be achiral (kappa = 0)")
    w = len(c) - 2
    return (n_row[:w + 1], kappa_row[:w + 1], np.concatenate((thickness[:w], [np.inf])),
            (float(thickness[w]), complex(n_row[-1])))


def _image_orders(stack, lam, beam, u, wu, rho, weight, sigma):
    """E_x, E_y, H_x, H_y of the image field per azimuthal order m (rows), on the radii ``rho``, for a pupil of
    helicity ``sigma`` and unit amplitude."""
    media, kappa, d, window = stack
    n0 = media[0].real
    k0 = 2 * np.pi / lam
    reflection = beam.mode == "reflection"
    z_f = beam.offset[2]
    z_c = z_f if beam.collection_focus is None else beam.collection_focus
    theta = np.arcsin(np.sqrt(u))
    ct, st = np.cos(theta), np.sin(theta)
    sol = solve_chiral_films(media, kappa, d, lam, theta)
    J = (sol.r_ps if reflection else sol.t_ps).reshape(u.size, 2, 2)
    E = J @ (np.array([1.0, 1j * sigma]) / np.sqrt(2))
    Ep, Es = E[:, 0], E[:, 1]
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
            Ep = Ep * 2 * n_out * cz / (n_exit * cz + n_out * c_exit)
            Es = Es * 2 * n_out * cz / (n_out * cz + n_exit * c_exit)
            n_out, cz, sz = n_exit, c_exit, s_exit
    pref = np.sqrt(weight * ct / np.pi) * phase * wu / (2 * ct)
    # E = Ep e1' + Es phi_hat, e1' = (cz cos phi, cz sin phi, -sz), H = n' k' x E, k' = (sz cos phi, sz sin phi, cz);
    # each component as sum_m f_m exp(i m phi) about the ray's own exp(i sigma phi)
    Ez = -Ep * sz
    Ex = {1: 0.5 * (Ep * cz + 1j * Es), -1: 0.5 * (Ep * cz - 1j * Es)}
    Ey = {1: 0.5 * (Ep * cz / 1j + Es), -1: 0.5 * (-Ep * cz / 1j + Es)}
    Hx = {1: n_out * (sz * Ez / 2j - cz * Ey[1]), -1: n_out * (-sz * Ez / 2j - cz * Ey[-1])}
    Hy = {1: n_out * (cz * Ex[1] - 0.5 * sz * Ez), -1: n_out * (cz * Ex[-1] - 0.5 * sz * Ez)}
    out = {m: np.zeros((4, rho.size), complex) for m in _ORDERS}
    chunk = max(1, 2 ** 22 // max(1, rho.size))
    for start in range(0, u.size, chunk):
        part = slice(start, start + chunk)
        chi = k0 * n0 * np.sqrt(u[part])[:, None] * rho[None, :]
        for dm in (1, -1):
            m = sigma + dm
            bes = 2 * np.pi * 1j**m * jv(m, chi)
            for row, comp in enumerate((Ex, Ey, Hx, Hy)):
                out[m][row] += (pref[part] * comp[dm][part]) @ bes
    return out


def _cross(a, b):
    """E_x,m H_y,m'* - E_y,m H_x,m'* for the image orders a (m) and b (m')."""
    return a[0] * np.conj(b[3]) - a[1] * np.conj(b[2])


def _power(stack, lam, beam, jones, breaks, n_u, n_rho, weight_fn):
    """Power through the aperture for the pupil Jones vector ``jones``, as a fraction of the beam's power."""
    u, wu = _cone_nodes(breaks, n_u)
    weight = weight_fn(u)
    a = beam.aperture
    n0 = stack[0][0].real
    square = beam.aperture_shape == "square"
    rho_in, w_in = _gl(0.0, a, n_rho)
    if square:
        beta, w_beta = _gl(0.0, np.pi / 4, n_rho)
        rho_out = a / np.cos(beta)
        rho = np.concatenate((rho_in, rho_out))
    else:
        rho = rho_in
    fields = {m: np.zeros((4, rho.size), complex) for m in _ORDERS}
    c = {1: (jones[0] - 1j * jones[1]) / np.sqrt(2), -1: (jones[0] + 1j * jones[1]) / np.sqrt(2)}
    for sigma, amplitude in c.items():
        if amplitude == 0:
            continue
        for m, value in _image_orders(stack, lam, beam, u, wu, rho, weight, sigma).items():
            fields[m] += amplitude * value
    inner = sum(_cross(fields[m][:, :n_rho], fields[m][:, :n_rho]) for m in _ORDERS)
    power = 2 * np.pi * np.sum(w_in * rho_in * 0.5 * inner.real)
    if square:
        f = {m: v[:, n_rho:] for m, v in fields.items()}
        same = sum(_cross(f[m], f[m]) for m in _ORDERS)
        swap = _cross(f[2], f[-2]) + _cross(f[-2], f[2])
        density = 0.5 * np.real(same * (2 * np.pi - 8 * beta) - 2 * np.sin(4 * beta) * swap)
        power += np.sum(w_beta * a**2 * np.tan(beta) / np.cos(beta) ** 2 * density)
    power /= 0.5 * n0 * lam**2
    return -power if beam.mode == "reflection" else power


def _breaks(beam, media, kappa, ambient):
    u1, u2 = (beam.obscuration / ambient) ** 2, (beam.na / ambient) ** 2
    if beam.mode == "reflection":
        lo, hi = u1, u2
    else:
        c1, c2 = ((v / ambient) ** 2 for v in beam.collection)
        lo, hi = max(u1, c1), min(u2, c2)
    kinks = [(v.real / ambient) ** 2 for v in np.concatenate((media + kappa, media - kappa))[1:] if v.imag == 0]
    return sorted({lo, hi, *(k for k in kinks if lo < k < hi)}) if hi > lo else None


def aperture_power(n, kappa, thickness, wavelength, beam, coherence=None, *, tolerance=1e-8, max_nodes=2048):
    """Power through ``beam.aperture`` at one wavelength (a fraction of the beam's power), with its quadrature
    diagnostics: ``(power, dict(error, nodes, converged))``. ``n``, ``kappa`` (L,); see the module."""
    from .focused import _sine_weight

    n = np.asarray(n, complex)
    kappa = np.zeros_like(n) if kappa is None else np.asarray(kappa, complex)
    thickness = np.asarray(thickness, float)
    stack = _layout(n, kappa, thickness, coherence)
    ambient = n[0].real
    breaks = _breaks(beam, stack[0], stack[1], ambient)
    if breaks is None:
        return 0.0, dict(error=0.0, nodes=0, converged=True)
    u1, u2, s2 = (beam.obscuration / ambient) ** 2, (beam.na / ambient) ** 2, beam.na / ambient

    def weight_fn(u):
        return np.broadcast_to(_sine_weight(u, u1, u2, beam.fill, s2), u.shape)

    pupils = [_JONES[p] for p in (("left", "right") if beam.polarization == "unpolarized" else (beam.polarization,))]

    def power(nodes):
        return np.mean([_power(stack, wavelength, beam, j, breaks, nodes, nodes, weight_fn) for j in pupils])

    nodes = 32
    previous = power(nodes)
    while True:
        nodes *= 2
        value = power(nodes)
        error = abs(value - previous)
        converged = bool(error <= tolerance * abs(value))
        if converged or nodes >= max_nodes:
            return float(value), dict(error=float(error), nodes=nodes, converged=converged)
        previous = value


def aperture_flux(n, thickness, wavelength, beam, radii, coherence=None, *, kappa=None, nodes=512):
    """The image-plane flux density per azimuthal order at ``radii``, azimuthally averaged, per unit beam power:
    ``{m: (R,)}`` for m = -2, 0, 2 (2 pi Int rho sum_m S_m drho over [0, a] is the disc's power). One wavelength;
    ``beam.aperture`` is ignored; ``nodes`` Gauss-Legendre nodes per interval of the cone."""
    from .focused import _sine_weight

    n = np.asarray(n, complex)
    kappa = np.zeros_like(n) if kappa is None else np.asarray(kappa, complex)
    stack = _layout(n, kappa, np.asarray(thickness, float), coherence)
    ambient = n[0].real
    breaks = _breaks(beam, stack[0], stack[1], ambient)
    rho = np.asarray(radii, float)
    out = {m: np.zeros(rho.size) for m in _ORDERS}
    if breaks is None:
        return out
    u, wu = _cone_nodes(breaks, nodes)
    u1, u2, s2 = (beam.obscuration / ambient) ** 2, (beam.na / ambient) ** 2, beam.na / ambient
    weight = np.broadcast_to(_sine_weight(u, u1, u2, beam.fill, s2), u.shape)
    pupils = [_JONES[p] for p in (("left", "right") if beam.polarization == "unpolarized" else (beam.polarization,))]
    sign = -1 if beam.mode == "reflection" else 1
    for jones in pupils:
        fields = {m: np.zeros((4, rho.size), complex) for m in _ORDERS}
        c = {1: (jones[0] - 1j * jones[1]) / np.sqrt(2), -1: (jones[0] + 1j * jones[1]) / np.sqrt(2)}
        for sigma, amplitude in c.items():
            if amplitude != 0:
                for m, value in _image_orders(stack, wavelength, beam, u, wu, rho, weight, sigma).items():
                    fields[m] += amplitude * value
        for m in _ORDERS:
            out[m] += sign * 0.5 * _cross(fields[m], fields[m]).real / (0.5 * ambient * wavelength**2) / len(pupils)
    return out


def plate_aberration(thickness, n_plate, sine, n_ambient=1.0):
    """Primary spherical aberration (length) of a plane-parallel plate for a marginal ray of ``sine`` in the ambient:
    the sin^4 term of thickness (n_plate cos t_plate - n_ambient cos t) once its sin^2 (defocus) term is refocused;
    the balanced peak wavefront error is about a quarter of it."""
    return thickness * sine**4 * (n_ambient - n_ambient**4 / n_plate**3) / 8.0


def best_collection_focus(n, thickness, wavelength, beam, focuses, coherence=None, *, kappa=None, tolerance=1e-8):
    """The collection focus z_c (in ``focuses``) that maximizes the power through the aperture for this stack, as an
    operator peaks the single-beam signal on the reference: ``(z_c, powers)``."""
    from dataclasses import replace

    powers = np.array([aperture_power(n, kappa, thickness, wavelength, replace(beam, collection_focus=float(z)),
                                      coherence, tolerance=tolerance)[0] for z in focuses])
    return float(np.asarray(focuses)[int(np.argmax(powers))]), powers
