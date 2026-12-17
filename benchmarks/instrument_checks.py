"""Photometric and sample artifacts, and oriented films through a PEM VCD instrument (``pystratify.instrument``).

    python benchmarks/instrument_checks.py        # prints INSTRUMENT_CHECKS.md

What this script checks:

* **each artifact against its definition**: the thickness spread against an adaptive quadrature (scipy's ``quad``)
  of 10^(-A x) over the uniform and the Gaussian distribution of x (cut at x = 0, also where A ln 10 w^2 > 1 and the
  uncut average would turn over); pinholes, stray light and the detector's
  compression against their transmission formulas; stray light is pinholes of area s / (1 + s); the artifacts
  compose as the area average, the bypass, the detector;
* **slopes**: the analytic dA_app/dA against a central difference, for each artifact and all four together;
* **first order**: a small thickness spread lowers the absorbance by (ln 10 / 2) A^2 Var(x);
* **the FT-IR detector on the interferogram**: no compression returns the true absorbance; NaN wherever the
  reference is zero; the FFT pipeline equals
  the same recording written out as explicit cosine sums; a single-line source reproduces the monochromatic
  compression -log10[T (1 - b T) / (1 - b)] (the quadratic detector's cos term of a one-line interferogram);
* **the tilt factor** against ``planar.coh_tmm`` through an index-matched, weakly absorbing film, and Snell's law;
* **the lognormal size average** against the lognormal's moments <R^k> = m^k exp(k^2 sigma^2 / 2) and the exact
  tail of its area weight;
* **the oriented film's Jones matrix**: the closed-form 2 x 2 square root and exponential against scipy's ``sqrtm``
  and ``expm`` (anisotropic, nearly and exactly isotropic, and metal-like, Re(eps) < 0); an isotropic chiral film's Delta A = 8 pi d Im(kappa) /
  (lambda ln 10) from the Jones matrix, from ``solve_chiral_films`` at normal incidence (interfaces included) and
  from the PEM's calibrated 1f / dc;
* **the PEM instrument**: an ideal one shows no VCD for an achiral uniaxial film at any orientation; the first-order
  formulas of the module docstring against the full calculation, with LD and LB the film's own along each axis
  (an absorbing film's real birefringence is dichroic too), their error falling tenfold with the anisotropy; the
  LD LB term's sign under ``back_face``; on a mirror an isotropic chiral film's VCD cancels and an achiral film shows
  the LD LB term of a film of twice the thickness; 64 samples per modulation period against 1024;
* **a cone of rays**: a vanishing NA reproduces normal incidence; an isotropic film's cone-averaged path, and each
  helicity's for a chiral one, against ``quad``.

``tests/test_instrument.py`` asserts every row.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy.integrate import quad
from scipy.linalg import expm, sqrtm
from scipy.special import jv

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pystratify import instrument as inst  # noqa: E402
from pystratify import solve_chiral_films  # noqa: E402
from checks import close, flag, report, row  # noqa: E402
from pystratify.planar import coh_tmm, snell  # noqa: E402

A_GRID = np.array([0.01, 0.1, 0.5, 1.0, 2.0])
LN10 = np.log(10.0)


def spread_against_quadrature():
    name = "thickness spread: -log10 <10^(-A x)> against a quadrature over x"
    out = []
    for w in (0.05, 0.2, 0.5):
        uniform = [-np.log10(quad(lambda x: 10 ** (-A * x), 1 - w, 1 + w, epsabs=0, epsrel=1e-13)[0] / (2 * w))
                   for A in A_GRID]
        out.append(close(name, f"uniform on [1 - {w:g}, 1 + {w:g}]",
                         inst.photometric_absorbance(A_GRID, spread=w), uniform, 1e-12))
    def gauss(A, s):
        # x ~ N(1, s^2) cut at x = 0: the weight renormalized over x >= 0
        density = lambda x: np.exp(-0.5 * ((x - 1) / s) ** 2) / (s * np.sqrt(2 * np.pi))  # noqa: E731
        top, cut = 1 + 12 * s, max(0.0, 1 - 12 * s)
        mass = quad(density, cut, top, epsabs=0, epsrel=1e-13, points=[1])[0]
        return -np.log10(quad(lambda x: 10 ** (-A * x) * density(x), cut, top, epsabs=0, epsrel=1e-13,
                              points=[1])[0] / mass)

    for s, grid in ((0.05, A_GRID), (0.1, A_GRID), (0.3, A_GRID), (0.3, np.array([4.0, 6.0, 10.0])),
                    (0.6, A_GRID)):
        out.append(close(name, f"Gaussian cut at x = 0, relative rms {s:g}, A = {grid[0]:g} ... {grid[-1]:g}",
                         inst.photometric_absorbance(grid, spread=s, distribution="gaussian"),
                         [gauss(A, s) for A in grid], 1e-12))
    return out


def bypass_and_detector():
    name = "pinholes, stray light, detector compression: their transmission formulas"
    T = 10 ** (-A_GRID)
    p, s, b = 0.02, 0.01, 0.05
    out = [close(name, "pinholes p = 0.02", inst.photometric_absorbance(A_GRID, pinholes=p), -np.log10(p + (1 - p) * T),
                 1e-14),
           close(name, "stray s = 0.01", inst.photometric_absorbance(A_GRID, stray=s), -np.log10((T + s) / (1 + s)), 1e-14),
           close(name, "stray s is pinholes of area s / (1 + s)", inst.photometric_absorbance(A_GRID, stray=s),
                 inst.photometric_absorbance(A_GRID, pinholes=s / (1 + s)), 1e-13),
           close(name, "compression b = 0.05", inst.photometric_absorbance(A_GRID, compression=b),
                 A_GRID - np.log10((1 - b * T) / (1 - b)), 1e-13)]
    w = 0.2
    m = np.exp(-A_GRID * LN10) * np.sinh(A_GRID * LN10 * w) / (A_GRID * LN10 * w)
    t = (p + (1 - p) * m + s) / (1 + s)
    out.append(close(name, "all four: area average, then bypass, then detector",
                     inst.photometric_absorbance(A_GRID, spread=w, pinholes=p, stray=s, compression=b),
                     -np.log10(t * (1 - b * t) / (1 - b)), 1e-13))
    return out


def slopes():
    name = "slopes: dA_app/dA against a central difference (h = 1e-5)"
    out = []
    for label, kw in (("uniform spread 0.2", dict(spread=0.2)), ("Gaussian spread 0.1", dict(spread=0.1, distribution="gaussian")),
                      ("small uniform spread 1e-6", dict(spread=1e-6)), ("pinholes 0.02", dict(pinholes=0.02)),
                      ("stray 0.01", dict(stray=0.01)), ("compression 0.05", dict(compression=0.05)),
                      ("all four", dict(spread=0.2, pinholes=0.02, stray=0.01, compression=0.05))):
        h = 1e-5
        numeric = (inst.photometric_absorbance(A_GRID + h, **kw) - inst.photometric_absorbance(A_GRID - h, **kw)) / (2 * h)
        out.append(close(name, label, inst.photometric_absorbance(A_GRID, slope=True, **kw)[1], numeric, 1e-8))
    return out


def first_order_spread():
    name = "first order: A - A_app -> (ln 10 / 2) A^2 Var(x) as the spread -> 0"
    out = []
    for distribution, var in (("uniform", lambda w: w**2 / 3), ("gaussian", lambda w: w**2)):
        w = 1e-3
        drop = A_GRID - inst.photometric_absorbance(A_GRID, spread=w, distribution=distribution)
        out.append(close(name, distribution, drop, LN10 / 2 * A_GRID**2 * var(w), 1e-4))
    return out


def _cosine_sum_recording(B, A, b):
    """The FT-IR pipeline written out without an FFT: I_j = sum B + sum_k B_k cos(pi k j / N) on the 2N samples of
    one period, V = I - beta I^2 with beta = b / I_0, and back by explicit cosine sums (B_0 = B_N = 0)."""
    N = B.size - 1
    k, j = np.arange(N + 1), np.arange(2 * N)
    C = np.cos(np.pi * np.outer(k, j) / N)                      # (bins, samples)

    def recorded(spectrum, beta):
        I = spectrum.sum() + spectrum @ C
        return C @ (I - beta * I**2) / N

    beta = b / (2 * B.sum())
    with np.errstate(divide="ignore", invalid="ignore"):
        return -np.log10(recorded(B * 10 ** (-A), beta) / recorded(B, beta))


def interferogram():
    name = "FT-IR detector on the interferogram"
    nu = np.arange(4097) * 2.0
    source = np.exp(-0.5 * ((nu - 2500.0) / 900.0) ** 2) * (nu > 600) * (nu < 8000)
    A = 0.8 * np.exp(-0.5 * ((nu - 1700.0) / 15.0) ** 2) + 0.05
    seen = source > 1e-2                                # an FFT round trip loses ~1e-16 of the peak in each bin
    out = [close(name, "no compression returns the true absorbance (bins above 1 % of the peak)",
                 inst.interferogram_absorbance(source, A, 0.0)[seen], A[seen], 0, 1e-12)]
    recorded = inst.interferogram_absorbance(source, A, 0.2)
    out.append(flag(name, "b = 0.2: NaN wherever the reference spectrum is zero",
                    np.all(np.isnan(recorded[source == 0]))))
    small = np.arange(129) * 64.0
    B = np.exp(-0.5 * ((small - 2500.0) / 900.0) ** 2) * (small > 600) * (small < 8000)
    a = 0.8 * np.exp(-0.5 * ((small - 1700.0) / 150.0) ** 2) + 0.05
    ok = B > 0.05 * B.max()     # weaker edge bins record a negative spectrum: the squared interferogram's own spectrum
    for b in (0.05, 0.1):
        out.append(close(name, f"b = {b:g}: the FFT pipeline against explicit cosine sums (128 bins)",
                         inst.interferogram_absorbance(B, a, b)[ok], _cosine_sum_recording(B, a, b)[ok], 1e-10))
    line = np.zeros_like(nu)
    line[850] = 1.0
    for b in (0.05, 0.2):
        got = inst.interferogram_absorbance(line, A, b)[850]
        out.append(close(name, f"a single line, b = {b:g}: the monochromatic compression -log10[T(1 - bT)/(1 - b)]",
                         got, inst.photometric_absorbance(A[850], compression=b), 1e-12))
    return out


def tilt():
    name = ("tilt factor against coh_tmm (s) through an index-matched, weakly absorbing film (n = 1.5 + 1e-6 i, d = 2e4, "
            "lambda = 5), where the interfaces' reflections and the path's O(k^2) correction stay below 1e-10")
    out = []
    n = np.array([1.5, 1.5 + 1e-6j, 1.5])
    d = np.array([np.inf, 2e4, np.inf])
    A0 = -np.log10(coh_tmm("s", n, d, 0.0, 5.0)["T"])
    for angle in (0.2, 0.6, 1.0):
        A = -np.log10(coh_tmm("s", n, d, angle, 5.0)["T"])
        out.append(close(name, f"angle {angle:g} rad in the matched ambient", A / A0,
                         inst.tilt_factor(angle, 1.5, n_ambient=1.5), 1e-9))
    out.append(close(name, "in air, the factor is 1 / cos(theta_f) with Snell's theta_f (planar.snell)",
                     inst.tilt_factor(0.6, 1.5), 1 / np.cos(snell(1.0, 1.5, 0.6)), 1e-15))
    return out


def lognormal():
    name = "lognormal size average against the lognormal's moments (median 1.5, trapezoid on 4001 radii)"
    out = []
    for sigma in (0.15, 0.3, 0.5):
        R = np.geomspace(1.5 * np.exp(-9 * sigma), 1.5 * np.exp(9 * sigma), 4001)
        avg, area, tail = inst.lognormal_average(R, np.stack((R**3, R**4), -1), 1.5, sigma)
        out += [close(name, f"sigma {sigma:g}: <R^3>, <R^4>", avg, [1.5**k * np.exp(k**2 * sigma**2 / 2) for k in (3, 4)],
                      1e-6),
                close(name, f"sigma {sigma:g}: pi <R^2>", area, np.pi * 1.5**2 * np.exp(2 * sigma**2), 1e-6),
                row(name, f"sigma {sigma:g}: tail of the area weight on a +-9 sigma grid", tail, 1e-12)]
    R = np.geomspace(1.0, 2.0, 201)
    _, _, tail = inst.lognormal_average(R, R**2, 1.5, 0.3)
    centre = np.log(1.5) + 2 * 0.3**2
    want = quad(lambda x: np.exp(-0.5 * ((x - centre) / 0.3) ** 2), -np.inf, np.inf)[0]
    inside = quad(lambda x: np.exp(-0.5 * ((x - centre) / 0.3) ** 2), np.log(1.0), np.log(2.0))[0]
    out.append(close(name, "tail on [1, 2] against a quadrature in ln R", tail, 1 - inside / want, 1e-10))
    return out


# ---------------------------------------------------------------- oriented films and the PEM instrument

LAM = 1e4 / np.array([1660.0, 1690.0, 1700.0, 1710.0, 1740.0])     # um; the PEM is set at 1700 cm^-1
SET = 1e4 / 1700.0
D = 1.0
N_ISO = 1.5 + 0.03j
KAPPA = 1.5e-3 + 4e-4j
_K = np.array([[0, -1j], [1j, 0]])
_HEL = np.array([[1, 1j], [1, -1j]]) / np.sqrt(2)                   # helicity +1, -1 Jones vectors


def film_eps(band=0.0, background=0.0, phi_d=0.0, phi_b=0.0):
    """An isotropic film n = 1.5 + 0.03i with an anisotropic band (complex, along phi_d) and a background
    birefringence (real, along phi_b) in its in-plane dielectric tensor."""
    return (N_ISO**2 * np.eye(2) + band * inst.axis_tensor(phi_d) + background * inst.axis_tensor(phi_b)).astype(complex)


def principal(delta_eps):
    """LD (decadic, A_par - A_perp) and LB (radians) of one in-plane axis carrying delta_eps: from the eigenvalues
    sqrt(eps_iso +- delta_eps) of sqrt(eps). In an absorbing film a real delta_eps is dichroic as well."""
    k0d = 2 * np.pi * D / LAM
    split = np.sqrt(N_ISO**2 + delta_eps) - np.sqrt(N_ISO**2 - delta_eps)
    return 2 * k0d * split.imag / LN10, k0d * split.real


def helicity_absorbance(J):
    T = np.sum(np.abs(np.einsum("...ij,hj->...hi", J, _HEL)) ** 2, axis=-1)
    return -np.log10(T[..., 0]), -np.log10(T[..., 1]), T


def matrix_functions():
    name = "oriented film: the closed-form 2 x 2 sqrt and exp against scipy's sqrtm and expm"
    rng = np.random.default_rng(7)
    out = []
    for label, de in (("anisotropic", 0.05 + 0.02j), ("nearly isotropic (|q| ~ 1e-8)", 1e-8 + 1e-9j), ("isotropic", 0.0)):
        eps = np.array([film_eps(de * rng.uniform(0.5, 1.5), 0.03 * rng.uniform(), rng.uniform(0, np.pi),
                                 rng.uniform(0, np.pi)) for _ in LAM])
        if de == 0.0:
            eps = np.array([N_ISO**2 * np.eye(2)] * LAM.size, complex)
        want = np.array([expm(1j * 2 * np.pi * D / lam * (sqrtm(e) + KAPPA * _K)) for e, lam in zip(eps, LAM)])
        out.append(close(name, label, inst.oriented_film_jones(eps, D, LAM, KAPPA), want, 1e-12))
    # metal-like: an eigenvalue with Re < 0, where sqrt(det eps) is not the product of the principal roots
    thin = 0.02
    for label, metal in (("metal-like, anisotropic: eps = R diag(-10 + 1i, -12 + 1i) R^T", np.diag([-10 + 1j, -12 + 1j])),
                         ("metal-like, isotropic: eps = (-10 + 1i) I", (-10 + 1j) * np.eye(2))):
        rot = np.array([[np.cos(0.4), -np.sin(0.4)], [np.sin(0.4), np.cos(0.4)]])
        eps = rot @ metal @ rot.T
        want = np.array([expm(1j * 2 * np.pi * thin / lam * sqrtm(eps)) for lam in LAM])
        out.append(close(name, label, inst.oriented_film_jones(eps, thin, LAM), want, 1e-12, 1e-15))
    return out


def chiral_film():
    name = "isotropic chiral film (n = 1.5 + 0.03i, kappa = 1.5e-3 + 4e-4i, d = 1): Delta A = 8 pi d Im(kappa) / (lambda ln 10)"
    exact = 8 * np.pi * D * KAPPA.imag / (LAM * LN10)
    J = inst.oriented_film_jones(film_eps(), D, LAM, KAPPA)
    a_plus, a_minus, T = helicity_absorbance(J)
    sol = solve_chiral_films(np.array([1.0, N_ISO, 1.0]), np.array([0.0, KAPPA, 0.0]), np.array([np.inf, D, np.inf]), LAM)
    m = inst.pem_apparent(J, LAM, SET)
    return [close(name, "the Jones matrix's helicity absorbances", a_plus - a_minus, exact, 1e-12),
            close(name, "solve_chiral_films at normal incidence, interfaces included", np.ravel(sol.cd_transmission), exact,
                  1e-10),
            close(name, "the PEM's calibrated 1f / dc", m["vcd"], exact, 1e-10),
            close(name, "the PEM's dc: -log10 of the mean helicity transmission", m["absorbance"],
                  -np.log10(T.mean(-1)), 1e-12)]


def ideal_instrument():
    name = "an ideal instrument shows no VCD for an achiral uniaxial film, at every orientation"
    vcd = [inst.pem_apparent(inst.oriented_film_jones(film_eps(0.05 + 0.02j, 0.03, phi, phi), D, LAM), LAM, SET)["vcd"]
           for phi in np.linspace(0, np.pi, 13)]
    return [row(name, "max |Delta A_app| over 13 orientations", np.abs(vcd), 1e-14)]


def _first_order_deviations(scale):
    band, background = (0.02 + 0.01j) * scale, 0.03 * scale
    LD, LB = principal(band + background)                            # one axis: the film's own LD and LB
    worst = {"beta": 0.0, "p": 0.0, "A": 0.0, "ldlb": 0.0, "flip": 0.0}
    for phi in np.radians([22.5, 45.0, 67.5, 112.5, 135.0]):
        J = inst.oriented_film_jones(film_eps(band, background, phi, phi), D, LAM)
        for alpha in (0.0, np.radians(30.0)):
            got = inst.pem_apparent(J, LAM, SET, static=(1e-3, alpha))["vcd"]
            want = 1e-3 * LD * np.sin(2 * (phi - alpha))
            worst["beta"] = max(worst["beta"], np.max(np.abs(got - want)) / np.max(np.abs(want)))
            got = inst.pem_apparent(J, LAM, SET, detector=(5e-3, alpha))["vcd"]
            want = 2 / LN10 * 5e-3 * LB * np.sin(2 * (phi - alpha))
            worst["p"] = max(worst["p"], np.max(np.abs(got - want)) / np.max(np.abs(want)))
        got = inst.pem_apparent(J, LAM, SET)["absorbance"]
        mean = -np.log10(np.abs(np.linalg.det(J)))
        want = 0.5 * LD * jv(0, 0.5 * np.pi * SET / LAM) * np.sin(2 * phi) - LN10 * LD**2 / 8
        worst["A"] = max(worst["A"], np.max(np.abs(got - mean - want)) / np.max(np.abs(want)))
    (LD_d, LB_d), (LD_b, LB_b) = principal(band), principal(background)
    for psi in np.radians([5.0, 15.0, 30.0]):
        J = inst.oriented_film_jones(film_eps(band, background, psi, 0.0), D, LAM)
        got = inst.pem_apparent(J, LAM, SET)["vcd"]
        want = 0.5 * (LD_d * LB_b - LD_b * LB_d) * np.sin(2 * psi)
        worst["ldlb"] = max(worst["ldlb"], np.max(np.abs(got - want)) / np.max(np.abs(want)))
        turned = inst.pem_apparent(inst.back_face(J), LAM, SET)["vcd"]
        worst["flip"] = max(worst["flip"], np.max(np.abs(got + turned)) / np.max(np.abs(got)))
    return worst, np.max(np.abs(LD)), np.max(np.abs(LB))


FIRST_ORDER = {
    "beta": ("static retardance beta = 1e-3: beta LD sin 2(phi - alpha_beta)", 5e-3),
    "p": ("detector sensitivity p = 5e-3: (2 / ln 10) p LB sin 2(phi - alpha_d) (the deviation is of order p)", 1e-2),
    "A": ("dc: mean A + (1/2) LD J0(delta0) sin 2 phi - (ln 10 / 8) LD^2", 3e-3),
    "ldlb": ("band and background on two axes: (1/2)(LD_D LB_B - LD_B LB_D) sin 2(phi_D - phi_B)", 5e-3),
    "flip": ("that term changes sign when the film is turned over (back_face): max |sum| / max |term|", 1e-2),
}


def first_order():
    name = ("first-order formulas against the full calculation (achiral film; LD, LB the film's own along each axis); "
            "max relative deviation")
    out = []
    full, LD, LB = _first_order_deviations(1.0)
    tenth, _, _ = _first_order_deviations(0.1)
    for key, (label, tol) in FIRST_ORDER.items():
        out.append(row(name, f"{label}; LD ~ {LD:.1e}, LB ~ {LB:.1e}", full[key], tol))
        # a first-order formula's error falls with the anisotropy; the detector's is of order p and stays
        out.append(row(name, f"{label}; a tenth of the anisotropy", tenth[key], tol if key == "p" else tol / 10))
    return out


def faces_and_mirror():
    name = "the back face and the film on a mirror"
    band, background, psi = 0.02 + 0.01j, 0.03, np.radians(20.0)
    eps = film_eps(band, background, psi, 0.0)
    Q = np.diag([1.0, -1.0])
    J = inst.oriented_film_jones(eps, D, LAM, KAPPA)
    out = [close(name, "back_face(J) is the film with its axes mirrored (Q eps Q), kappa kept", inst.back_face(J),
                 inst.oriented_film_jones(Q @ eps @ Q, D, LAM, KAPPA), 1e-13)]
    iso = inst.transflection(inst.oriented_film_jones(film_eps(), D, LAM, KAPPA))
    out.append(row(name, "an isotropic chiral film on a mirror: |Delta A_app| / Delta A (the double pass cancels it)",
                   np.abs(inst.pem_apparent(iso, LAM, SET, mirror=True)["vcd"]) / (8 * np.pi * D * KAPPA.imag / (LAM * LN10)),
                   1e-12))
    double = inst.pem_apparent(inst.transflection(inst.oriented_film_jones(eps, D, LAM)), LAM, SET, mirror=True)["vcd"]
    twice = inst.pem_apparent(inst.oriented_film_jones(eps, 2 * D, LAM), LAM, SET)["vcd"]
    out.append(close(name, "an achiral two-axis film on a mirror shows the LD LB term of a film of 2d", double, twice,
                     1e-10))
    return out



def cone():
    name = "a cone of rays (aplanatic, uniform in sin^2)"
    band, background, psi = 0.02 + 0.01j, 0.03, np.radians(20.0)
    eps = film_eps(band, background, psi + np.pi / 4, np.pi / 4)
    J, w = inst.oriented_film_cone(eps, D, LAM, 1e-3, 0.0, KAPPA)
    narrow = inst.pem_apparent(J, LAM, SET, static=(1e-3, 0.3), weights=w)["vcd"]
    normal = inst.pem_apparent(inst.oriented_film_jones(eps, D, LAM, KAPPA), LAM, SET, static=(1e-3, 0.3))["vcd"]
    out = [close(name, "NA 1e-3 reproduces normal incidence (VCD)", narrow, normal, 1e-6)]
    s1, s2 = 0.2, 0.6
    J, w = inst.oriented_film_cone(film_eps(), D, LAM, s2, s1, n_u=32)
    got = inst.pem_apparent(J, LAM, SET, weights=w)["absorbance"]
    want = [-np.log10(quad(lambda u: np.exp(-4 * np.pi * D * N_ISO.imag / (lam * np.sqrt(1 - u / N_ISO.real**2))),
                           s1**2, s2**2, epsabs=0, epsrel=1e-13)[0] / (s2**2 - s1**2)) for lam in LAM]
    out.append(close(name, "an isotropic film between NA 0.2 and 0.6: -log10 of the cone-averaged path, against quad",
                     got, want, 1e-12))
    J, w = inst.oriented_film_cone(film_eps(), D, LAM, s2, s1, KAPPA, n_u=32)
    a_plus, a_minus, _ = helicity_absorbance(J)
    want = [-np.log10(quad(lambda u: np.exp(-4 * np.pi * D * (N_ISO + h * KAPPA).imag / (lam * np.sqrt(1 - u / N_ISO.real**2))),
                           s1**2, s2**2, epsabs=0, epsrel=1e-13)[0] / (s2**2 - s1**2)) for lam in LAM for h in (1, -1)]
    T = np.einsum("r,wrh->wh", w, 10 ** (-np.stack((a_plus, a_minus), -1)))
    out.append(close(name, "an isotropic chiral film: each helicity's cone-averaged transmission, against quad",
                     -np.log10(T).ravel(), want, 1e-12))
    return out


def demodulation():
    name = "demodulation: 64 samples per period against 1024"
    eps = film_eps(0.02 + 0.01j, 0.03, 0.4, -0.2)
    J = inst.oriented_film_jones(eps, D, LAM, KAPPA)
    kw = dict(static=(2e-3, 0.3), window=(1e-3, 0.9), detector=(5e-3, 0.5))
    a = inst.pem_signals(J, LAM, SET, **kw)
    b = inst.pem_signals(J, LAM, SET, steps=1024, **kw)
    return [close(name, f"{k} relative to dc", a[k] / a["dc"], b[k] / b["dc"], 0, 1e-14) for k in ("dc", "f1", "f2")]



CHECKS = (spread_against_quadrature, bypass_and_detector, slopes, first_order_spread, interferogram, tilt, lognormal,
          matrix_functions, chiral_film, ideal_instrument, first_order, faces_and_mirror, cone, demodulation)


def all_rows():
    rows = []
    for check in CHECKS:
        rows += check()
    return rows


if __name__ == "__main__":
    report("Photometric and sample artifacts; oriented films through a PEM VCD instrument",
           "Generated by `python benchmarks/instrument_checks.py`; `tests/test_instrument.py` asserts every row. close "
           "rows are numpy's isclose / allclose: max |a - b| / (atol + rtol |b|) <= 1.", all_rows())
