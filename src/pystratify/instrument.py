"""Photometric and sample artifacts of an absorbance measurement, in closed form (provisional).

A spectrometer records the absorbance A_app = -log10(V / V_ref) of a sample whose true absorbance is A. Each
artifact below turns A into A_app through a map f that does not depend on the polarization, so that for circular
dichroism (A_left, A_right) each helicity goes through the same map: the recorded VCD is
f(A_left) - f(A_right), to first order f'(A) Delta A, and the dissymmetry g = Delta A / A is scaled by
A f'(A) / f(A) = d ln f / d ln A.

Artifacts (each a parameter of :func:`photometric_absorbance`; zero is absent):

* ``spread``, ``distribution``: the thickness varies over the illuminated area as d = d_mean x, x uniform on
  [1 - w, 1 + w] (``"uniform"``, a wedge) or Gaussian of relative rms w cut at zero thickness (``"gaussian"``,
  roughness): the area-averaged transmission <10^(-A x)> (Duysens' absorption flattening), in closed form,
  e^(-a) sinh(a w)/(a w) and exp(-a + a^2 w^2 / 2) Phi((1 - a w^2) / w) / Phi(1 / w), a = A ln 10, Phi the normal
  distribution function (the cut matters once a w^2 nears 1);
* ``pinholes``: an area fraction p of the beam misses the sample (voids, cracks): p + (1 - p) T;
* ``stray``: a fraction s of the reference power reaches the detector without crossing the sample, in the sample
  and the reference measurement alike: (T + s) / (1 + s);
* ``compression``: a detector whose response to the (monochromatic) power is quadratic, V = I (1 - beta I), with
  b = beta I_ref its compression at the reference level (a QCL or dispersive instrument): V / V_ref =
  T (1 - b T) / (1 - b). In an FT-IR the detector acts on the interferogram instead: see
  :func:`interferogram_absorbance`.

They compose in that order: the sample's area average, the bypass, the detector. Other helpers: the path factor
of a tilted film, and a lognormal size average of particle cross sections.

Oriented films through a polarization-modulation (PEM) VCD instrument, at normal incidence, interfaces left out
(Jones calculus). A film's in-plane response is Jones's N-matrix, N = sqrt(eps) + kappa K, K = [[0, -i], [i, 0]]
(J. Opt. Soc. Am. 38, 671 (1948)), so that its linear dichroism (LD) and birefringence (LB) and its chirality act
together: J = exp(i k0 d N) (:func:`oriented_film_jones`; a cone of rays, :func:`oriented_film_cone`; the film
seen from its back face, :func:`back_face`; on a mirror, :func:`transflection`). The instrument is a polarizer at
+45 degrees, the PEM at 0 degrees, a static retarder (residual strain), the sample, a strained window and a
polarization-sensitive detector, demodulated at dc, 1f and 2f (:func:`pem_signals`, :func:`pem_apparent`). To first
order, for a film with one in-plane axis at phi, of linear dichroism LD = A_par - A_perp (decadic) and birefringence
LB = 2 pi d (n_par - n_perp) / lambda (radians), both the film's own (in an absorbing film a real birefringence is
dichroic too),

    Delta A_app = Delta A + beta LD sin 2(phi - alpha_beta) + (2 / ln 10) p LB sin 2(phi - alpha_d) + ...
    A_app       = mean A + (1/2) LD J0(delta0) sin 2 phi - (ln 10 / 8) LD^2 + ...

for a static retardance beta at alpha_beta and a detector of polarization sensitivity p at alpha_d; a film with two
axes, (LD_1, LB_1) at phi_1 and (LD_2, LB_2) at phi_2, adds (1/2)(LD_1 LB_2 - LD_2 LB_1) sin 2(phi_1 - phi_2) to the
VCD of an ideal instrument, which changes sign when the film is turned over (``benchmarks/instrument_checks.py``
checks them against the full calculation).
"""

import numpy as np
from scipy.integrate import trapezoid
from scipy.special import log_ndtr, ndtr

__all__ = ["photometric_absorbance", "interferogram_absorbance", "tilt_factor", "lognormal_average", "axis_tensor",
           "oriented_film_jones", "oriented_film_cone", "back_face", "transflection", "retarder", "pem_signals",
           "pem_apparent"]

LN10 = np.log(10.0)


def _mean_transmission(A, spread, distribution):
    """<10^(-A x)> over the thickness distribution, and its derivative in A."""
    a = A * LN10
    if spread == 0:
        m = np.exp(-a)
        return m, -LN10 * m
    if distribution == "gaussian":
        # x ~ N(1, w^2) cut at x = 0: log m = -a + (a w)^2 / 2 + log Phi(z) - log Phi(1 / w), z = (1 - a w^2) / w
        z = (1 - a * spread**2) / spread
        m = np.exp(-a + 0.5 * (a * spread) ** 2 + log_ndtr(z) - log_ndtr(1 / spread))
        mills = np.exp(-0.5 * z**2 - 0.5 * np.log(2 * np.pi) - log_ndtr(z))       # phi(z) / Phi(z)
        return m, LN10 * m * (-1 + a * spread**2 - spread * mills)
    if distribution != "uniform":
        raise ValueError("the thickness distribution is uniform or gaussian")
    u = a * spread
    small = np.abs(u) < 1e-4
    us = np.where(small, 1.0, u)
    shape = np.where(small, 1 + u**2 / 6, np.sinh(us) / us)                     # sinh(u) / u
    dshape = np.where(small, u / 3, (np.cosh(us) - np.sinh(us) / us) / us)       # d/du of sinh(u) / u
    m = np.exp(-a) * shape
    return m, LN10 * np.exp(-a) * (-shape + spread * dshape)


def photometric_absorbance(A, *, spread=0.0, distribution="uniform", pinholes=0.0, stray=0.0, compression=0.0,
                           slope=False):
    """The recorded absorbance of a sample of true (decadic) absorbance ``A`` under the artifacts of the module,
    elementwise; with ``slope=True``, ``(A_app, dA_app/dA)``."""
    A = np.asarray(A, float)
    for name, value, top in (("spread", spread, 1.0), ("pinholes", pinholes, 1.0), ("stray", stray, np.inf),
                             ("compression", compression, 1.0)):
        if isinstance(value, bool) or not (np.isfinite(value) and 0 <= value < top):
            raise ValueError(f"{name} must lie in [0, {top:g})")
    m, dm = _mean_transmission(A, spread, distribution)
    T = (pinholes + (1 - pinholes) * m + stray) / (1 + stray)
    dT = (1 - pinholes) * dm / (1 + stray)
    V = T * (1 - compression * T) / (1 - compression)
    out = -np.log10(V)
    if not slope:
        return out
    dV = dT * (1 - 2 * compression * T) / (1 - compression)
    return out, -dV / (V * LN10)


def tilt_factor(angle, n_film, n_ambient=1.0):
    """The path factor 1 / cos(theta_f) of a film tilted by ``angle`` (radians, in the ambient): its absorbance and
    its VCD both scale by it (Snell: n_ambient sin(angle) = n_film sin(theta_f), real parts)."""
    s = n_ambient * np.sin(np.asarray(angle, float)) / np.real(n_film)
    if np.any(~np.isfinite(s)) or np.any(np.abs(s) >= 1):
        raise ValueError("the refracted ray must enter the film: n_ambient |sin(angle)| < Re(n_film)")
    return 1 / np.sqrt(1 - s**2)


def interferogram_absorbance(spectrum, absorbance, compression):
    """The absorbance recorded by an FT-IR whose detector is quadratic in the interferogram, V = I - beta I^2.

    ``spectrum``: the single-beam reference spectrum B on a uniform wavenumber grid starting at 0 (bins 0 ... N);
    ``absorbance``: the sample's true absorbance on the same grid; ``compression``: b = beta I_ref(0), the
    compression at the reference's centre burst. The double-sided interferogram I(x) = sum B + sum B cos(2 pi nu x)
    of each single beam goes through the detector and back to a spectrum; returns -log10(sample / reference) on the
    grid: NaN where the reference is zero, and where the detector's distortion drives a weak bin's recorded spectrum
    negative."""
    B = np.asarray(spectrum, float)
    A = np.asarray(absorbance, float)
    if B.ndim != 1 or A.shape != B.shape or B.size < 3:
        raise ValueError("spectrum and absorbance are one grid of bins 0 ... N")
    if not (np.all(np.isfinite(B)) and np.all(B >= 0) and B.sum() > 0 and np.all(np.isfinite(A))):
        raise ValueError("the spectrum is finite, non-negative and not all zero; the absorbance finite")
    if isinstance(compression, bool) or not (np.isfinite(compression) and 0 <= compression < 1):
        raise ValueError("the compression lies in [0, 1)")
    n = 2 * (B.size - 1)

    def interferogram(b):
        return b.sum() - b[0] / 2 + np.fft.irfft(b, n=n) * n / 2

    reference = interferogram(B)
    beta = compression / reference[0]

    def recorded(i):
        return np.fft.rfft(i - beta * i**2).real / (B.size - 1)

    with np.errstate(divide="ignore", invalid="ignore"):
        out = -np.log10(recorded(interferogram(B * 10 ** (-A))) / recorded(reference))
    out[B == 0] = np.nan     # the detector's harmonics put power there in both beams: no absorbance to record
    return out


def lognormal_average(radii, values, median, sigma):
    """The ensemble average of a per-particle quantity ``values`` (a cross section; radius on its first axis) over a
    lognormal number distribution of radii (``median``, width ``sigma`` in ln R), by the trapezoid rule on the
    given radii: ``(average, area, tail)``, with ``area`` the mean geometric cross section pi <R^2> over the same
    grid (average / area is the ensemble efficiency) and ``tail`` the fraction of the area weight beyond the
    grid."""
    R = np.asarray(radii, float)
    Q = np.asarray(values)
    if R.ndim != 1 or R.size < 2 or not np.all(np.isfinite(R)) or R[0] <= 0 or np.any(np.diff(R) <= 0):
        raise ValueError("radii are positive and increasing")
    if Q.ndim < 1 or Q.shape[0] != R.size:
        raise ValueError("values carry the radius on their first axis")
    if not (np.isfinite(median) and median > 0 and np.isfinite(sigma) and sigma > 0):
        raise ValueError("a lognormal needs median > 0 and sigma > 0 (sigma -> 0 is the radius ``median``)")
    number = np.exp(-0.5 * ((np.log(R) - np.log(median)) / sigma) ** 2) / (R * sigma * np.sqrt(2 * np.pi))
    Qr = np.moveaxis(Q, 0, -1)
    total = trapezoid(number, R)
    average = trapezoid(Qr * number, R, axis=-1) / total
    area = np.pi * trapezoid(R**2 * number, R) / total
    # R^2 n(R) is a lognormal about ln(median) + 2 sigma^2: the area weight inside the grid in closed form
    centre = np.log(median) + 2 * sigma**2
    inside = ndtr((np.log(R[-1]) - centre) / sigma) - ndtr((np.log(R[0]) - centre) / sigma)
    return average, area, float(1 - inside)


# ---------------------------------------------------------------- oriented films and the PEM instrument

_K = np.array([[0, -1j], [1j, 0]])          # K (1, i) = (1, i): helicity +1 is the eigenwave of n + kappa
_Q = np.diag([1.0, -1.0]).astype(complex)   # y -> -y: the back face's frame, and the ideal mirror (up to sign)
_MIRROR = np.diag([-1.0, 1.0]).astype(complex)


def _rotation(a):
    a = np.asarray(a, float)
    c, s = np.cos(a), np.sin(a)
    return np.stack((np.stack((c, -s), -1), np.stack((s, c), -1)), -2)


def axis_tensor(angle):
    """cos 2a sigma_z + sin 2a sigma_x: the traceless symmetric 2 x 2 tensor of an in-plane axis at ``angle``
    (radians from x), R(a) diag(1, -1) R(-a); add d_eps * axis_tensor(a) to an isotropic eps * I for a uniaxial
    in-plane anisotropy along a."""
    c, s = np.cos(2 * np.asarray(angle, float)), np.sin(2 * np.asarray(angle, float))
    return np.stack((np.stack((c, s), -1), np.stack((s, -c), -1)), -2)


def _expm2(M):
    """exp of a stack of 2 x 2 matrices: exp(a) (cosh q + sinh(q)/q B), B = M - a I, q^2 = -det B."""
    a = 0.5 * (M[..., 0, 0] + M[..., 1, 1])
    B = M - a[..., None, None] * np.eye(2)
    q = np.sqrt(-(B[..., 0, 0] * B[..., 1, 1] - B[..., 0, 1] * B[..., 1, 0]) + 0j)
    small = np.abs(q) < 1e-6
    qs = np.where(small, 1.0, q)
    sh = np.where(small, 1.0 + q**2 / 6 + q**4 / 120, np.sinh(qs) / qs)
    return np.exp(a)[..., None, None] * (np.cosh(q)[..., None, None] * np.eye(2) + sh[..., None, None] * B)


def _sqrtm2(E):
    """Principal square root of a stack of 2 x 2 matrices from their eigenvalues l1, l2: (E + s I) / t, s = r1 r2,
    t = r1 + r2, r = sqrt(l) principal (t vanishes only for E = 0). sqrt(det E) alone is not r1 r2 once an
    eigenvalue has a negative real part (a metal or reststrahlen band)."""
    E = np.asarray(E, complex)
    half = 0.5 * (E[..., 0, 0] + E[..., 1, 1])
    det = E[..., 0, 0] * E[..., 1, 1] - E[..., 0, 1] * E[..., 1, 0]
    disc = np.sqrt(half**2 - det)
    l1 = np.where(np.abs(half + disc) >= np.abs(half - disc), half + disc, half - disc)    # the larger in modulus
    l2 = np.where(l1 != 0, det / np.where(l1 != 0, l1, 1), 0)                             # no cancellation
    r1, r2 = np.sqrt(l1), np.sqrt(l2)
    return (E + (r1 * r2)[..., None, None] * np.eye(2)) / (r1 + r2)[..., None, None]


def _film_inputs(eps, thickness, wavelength):
    wavelength = np.atleast_1d(np.asarray(wavelength, float))
    if wavelength.ndim != 1 or not np.all(np.isfinite(wavelength)) or np.any(wavelength <= 0):
        raise ValueError("wavelengths are positive")
    if isinstance(thickness, bool) or not (np.isfinite(thickness) and thickness >= 0):
        raise ValueError("the thickness is finite and non-negative")
    eps = np.asarray(eps, complex)
    if eps.shape not in ((2, 2), (wavelength.size, 2, 2)) or not np.all(np.isfinite(eps)):
        raise ValueError("eps is one finite 2 x 2 tensor or one per wavelength, (W, 2, 2)")
    return wavelength, np.broadcast_to(eps, (wavelength.size, 2, 2))


def oriented_film_jones(eps, thickness, wavelength, kappa=None):
    """Jones matrix of a homogeneous film at normal incidence, interfaces left out (Jones's N-matrix,
    J. Opt. Soc. Am. 38, 671 (1948)): J = exp(i k0 d N), N = sqrt(eps) + kappa K.

    ``eps`` (W, 2, 2) or (2, 2): the in-plane dielectric tensor in the beam's (x, y) frame (symmetric: build it as
    eps_iso I + d_eps axis_tensor(a) + ...); ``kappa`` (W,) or scalar, the isotropic Pasteur chirality in the
    package's convention (K (1, i) = (1, i): helicity +1 sees n + kappa); the beam runs along +z, e^(-i omega t).
    A purely chiral film (eps isotropic) gives Delta A = 8 pi d Im(kappa) / (lambda ln 10) exactly. Returns (W, 2, 2).
    """
    wavelength, eps = _film_inputs(eps, thickness, wavelength)
    N = _sqrtm2(eps)
    if kappa is not None:
        N = N + np.broadcast_to(np.asarray(kappa, complex), wavelength.shape)[:, None, None] * _K
    return _expm2(1j * (2 * np.pi * thickness / wavelength)[:, None, None] * N)


def oriented_film_cone(eps, thickness, wavelength, na, obscuration=0.0, kappa=None, *, index=None, n_u=8, n_psi=16):
    """Pupil-to-pupil Jones matrices of the rays of an aplanatic cone through an oriented film, interfaces left out:
    ``(J (W, R, 2, 2), weights (R,))``, rays uniform in u = sin^2(theta) (air) between ``obscuration`` and ``na``,
    to be added in power (a laterally invariant film; :func:`pem_signals` takes ``weights``); 0 <= ``obscuration``
    < ``na`` < 1.

    A ray at polar angle theta and azimuth psi carries the pupil field into its local (p, s) basis, R(-psi), and back,
    and inside the film travels at sin(theta_f) = sin(theta) / ``index`` (default Re sqrt of the mean of eps's
    diagonal) over d / cos(theta_f); to first order in the anisotropy it sees the transverse projection
    eps_iso I + C R(-psi) d_eps R(psi) C, C = diag(cos theta_f, 1), d_eps the traceless in-plane part of ``eps`` (the
    out-of-plane response equal to the in-plane mean); the isotropic chirality is the same in every transverse
    basis."""
    wavelength, eps = _film_inputs(eps, thickness, wavelength)
    if not 0 <= obscuration < na < 1 or int(n_u) != n_u or int(n_psi) != n_psi or n_u < 1 or n_psi < 1:
        raise ValueError("the cone runs 0 <= obscuration < na < 1 (in air), with n_u, n_psi positive integers")
    eps_iso = 0.5 * (eps[:, 0, 0] + eps[:, 1, 1])
    d_eps = eps - eps_iso[:, None, None] * np.eye(2)
    index = np.sqrt(eps_iso).real if index is None else np.broadcast_to(np.asarray(index, float), wavelength.shape)
    if np.any(na >= index):
        raise ValueError("every ray must enter the film: na < its index")
    x, wx = np.polynomial.legendre.leggauss(int(n_u))
    u = obscuration**2 + (na**2 - obscuration**2) * (x + 1) / 2
    n_psi = int(n_psi)
    psi = 2 * np.pi * (np.arange(n_psi) + 0.5) / n_psi
    U, PSI = np.meshgrid(u, psi, indexing="ij")
    weights = np.repeat(wx / 2, n_psi) / n_psi
    cf = np.sqrt(1 - U.ravel()[None, :] / index[:, None] ** 2)                    # (W, R)
    R = _rotation(PSI.ravel())                                                     # (R, 2, 2)
    C = np.zeros(cf.shape + (2, 2))
    C[..., 0, 0], C[..., 1, 1] = cf, 1.0
    proj = C @ np.swapaxes(R, -1, -2)[None]                                        # (W, R, 2, 2): C R(-psi)
    eps_t = eps_iso[:, None, None, None] * np.eye(2) + proj @ d_eps[:, None] @ np.swapaxes(proj, -1, -2)
    N = _sqrtm2(eps_t)
    if kappa is not None:
        N = N + np.broadcast_to(np.asarray(kappa, complex), wavelength.shape)[:, None, None, None] * _K
    J = _expm2(1j * (2 * np.pi * thickness / wavelength[:, None] / cf)[..., None, None] * N)
    return R[None] @ J @ np.swapaxes(R, -1, -2)[None], weights


def back_face(jones):
    """The Jones matrix of the same film seen from its back face (flipped about y, every in-plane axis a -> -a,
    kappa unchanged): Q J^T Q, Q = diag(1, -1) (reciprocity)."""
    return _Q @ np.swapaxes(np.asarray(jones), -1, -2) @ _Q


def transflection(jones, back=None):
    """Film, ideal mirror at normal incidence, film again: J_back M J, in the frame (x, -y) of the reversed beam,
    where the mirror is M = diag(-1, 1) (the helicity flips) and the return pass is :func:`back_face` of ``jones``
    unless ``back`` is given."""
    jones = np.asarray(jones)
    return (back_face(jones) if back is None else np.asarray(back)) @ _MIRROR @ jones


def retarder(retardance, axis=0.0):
    """Jones matrix of a linear retarder of ``retardance`` (radians), slow axis at ``axis``: phase +retardance/2
    along it."""
    retardance = np.asarray(retardance, float)
    D = np.zeros(retardance.shape + (2, 2), complex)
    D[..., 0, 0] = np.exp(0.5j * retardance)
    D[..., 1, 1] = np.exp(-0.5j * retardance)
    R = _rotation(axis)
    return R @ D @ np.swapaxes(R, -1, -2)


def _detector(dichroism, axis):
    R = _rotation(axis)
    return R @ np.diag([np.sqrt(1 + dichroism), np.sqrt(1 - dichroism)]).astype(complex) @ np.swapaxes(R, -1, -2)


def pem_signals(jones, wavelength, set_wavelength, *, static=(0.0, 0.0), window=(0.0, 0.0), detector=(0.0, 0.0),
                mirror=False, weights=None, steps=64):
    """The demodulated detector signal of a polarization-modulation (PEM) VCD instrument.

    The chain: a linear polarizer at +45 degrees, the PEM with its axis at 0 and retardation delta0 sin(omega t),
    delta0 = (pi/2) ``set_wavelength`` / wavelength (a quarter wave at the set wavelength), a static retarder
    ``static`` = (retardance, axis) (the PEM's residual strain or a strained window in front), the sample
    ``jones`` (W, 2, 2), or (W, R, 2, 2) rays added in power with ``weights``, or None (the empty instrument, or
    the bare mirror with ``mirror``), a retarder ``window`` after it, and a detector whose power responsivity is
    1 +- p along and across its axis, ``detector`` = (p, axis) (the axis is mirrored in the reversed beam with
    ``mirror``). The intensity over one period is sampled at ``steps`` times and returned as its Fourier
    coefficients ``dc``, ``f1`` (sin omega t) and ``f2`` (cos 2 omega t), with ``delta0`` and the calibrated VCD
    ``vcd`` = (2 / ln 10) artanh(f1 / (2 dc J1(delta0))), exact for a purely circular dichroic sample."""
    from scipy.special import jv

    wavelength = np.atleast_1d(np.asarray(wavelength, float))
    if wavelength.ndim != 1 or not np.all(np.isfinite(wavelength)) or np.any(wavelength <= 0) or not set_wavelength > 0:
        raise ValueError("wavelengths and the set wavelength are positive")
    if int(steps) != steps or steps < 8:
        raise ValueError("sample the period at 8 or more steps")
    if not 0 <= detector[0] < 1:
        raise ValueError("the detector's polarization sensitivity p lies in [0, 1)")
    if (weights is None) != (jones is None or np.ndim(jones) != 4):
        raise ValueError("weights go with rays, jones (W, R, 2, 2), and only with them")
    steps = int(steps)
    delta0 = 0.5 * np.pi * set_wavelength / wavelength
    t = 2 * np.pi * (np.arange(steps) + 0.5) / steps
    field = retarder(delta0[:, None] * np.sin(t)[None, :], 0.0) @ (np.array([1.0, 1.0]) / np.sqrt(2))   # (W, T, 2)
    chain = retarder(static[0], static[1])
    if jones is None and mirror:
        jones = _MIRROR
    if jones is not None:
        chain = np.asarray(jones) @ chain
    chain = _detector(detector[0], -detector[1] if mirror else detector[1]) @ retarder(window[0], window[1]) @ chain
    if weights is None:
        chain = np.broadcast_to(chain, (wavelength.size, 2, 2))
        intensity = np.sum(np.abs(np.einsum("wij,wtj->wti", chain, field)) ** 2, axis=-1)
    else:
        out = np.einsum("wrij,wtj->wrti", chain, field)
        intensity = np.einsum("r,wrt->wt", np.asarray(weights), np.sum(np.abs(out) ** 2, axis=-1))
    dc = intensity.mean(1)
    f1 = 2 * (intensity * np.sin(t)).mean(1)
    f2 = 2 * (intensity * np.cos(2 * t)).mean(1)
    with np.errstate(divide="ignore", invalid="ignore"):
        vcd = 2 / LN10 * np.arctanh(f1 / (2 * dc * jv(1, delta0)))
    return dict(dc=dc, f1=f1, f2=f2, vcd=vcd, delta0=delta0)


def pem_apparent(jones, wavelength, set_wavelength, **instrument):
    """:func:`pem_signals` of the sample with the apparent absorbance -log10(dc / dc_empty) against the empty
    instrument (the bare mirror in transflection) and the VCD less the empty instrument's (its baseline)."""
    sample = pem_signals(jones, wavelength, set_wavelength, **instrument)
    empty = pem_signals(None, wavelength, set_wavelength, **{k: v for k, v in instrument.items() if k != "weights"})
    sample["absorbance"] = -np.log10(sample["dc"] / empty["dc"])
    sample["vcd"] = sample["vcd"] - empty["vcd"]
    return sample
