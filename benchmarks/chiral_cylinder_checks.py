"""Concentric cylinders with chiral (Pasteur) layers: limits, references and symmetries.

    python benchmarks/chiral_cylinder_checks.py        # prints CHIRAL_CYLINDER_CHECKS.md

``pystratify.chiral_cylinder.solve_chiral_cylinder`` is checked against

1. the achiral solver: with kappa = 0 its T equals ``solve_cylinder``'s (normal and oblique incidence,
   homogeneous, core-shell and four-layer cylinders, absorbing, mu != 1);
2. treams (Beutel, Fernandez-Corbaton & Rockstuhl, CPC 297, 109076 (2024)), ``TMatrixC.cylinder`` in its
   helicity basis: element for element, after the map below (skipped without treams);
3. a brute-force reference written here: the boundary conditions of all interfaces of one order assembled into
   one dense linear system with plain scipy Bessel and Hankel functions and solved directly.  It is formulated
   on the z-components of the Beltrami fields Q_s = E + s i Z H, not on the solver's M, N basis (transverse
   components from curl Q_s = s k_s Q_s), and imports nothing of the new module;
4. its own interior amplitudes: tangential E and H continuous at every interface;
5. energy: lossless chiral layers absorb nothing, for either helicity and either axial polarisation;
6. symmetries: kappa -> -kappa (a mirror image) exchanges the helicities, and the order relations of T;
7. the weak-chirality limit: circular dichroism linear in kappa, and its sign for a thin cylinder;
8. robustness: a 50 um fibre at 6 um and a thick absorbing shell stay finite and equal the achiral solver at
   kappa = 0;
9. the achiral consumers ``cross_widths`` and ``cylinder_pattern`` read the new solution unchanged.

Bases.  A layer carries E = sum_s c_s W_s, W_s = M + s N with k_s = k0 (n + s kappa); in the host
(N, M) = A (c_+, c_-), A = [[1, -1], [1, 1]].  The package's unit plane waves (``CylinderSolution.field``)
are axial-electric (N, M) = (1, 0), E = exp(i k x) z, and axial-magnetic (0, i), E = exp(i k x) y, at normal
incidence; ``incident_helicity`` below confirms numerically that (1, 1)/sqrt 2, E = (z - i y) exp(i k x)/sqrt 2,
obeys curl E = +k E (helicity +1) and (-1, 1)/sqrt 2 obeys curl E = -k E.  treams' helicity T-matrix (pol 1 =
+1, pol 0 = -1, same m and k_z) equals ``t_helicity`` with the off-diagonal (helicity-mixing) elements negated:
treams' negative-helicity waves differ from W_- by a sign, as for spheres (benchmarks/mie_codes.py).

Symmetries (derived, then asserted; D = diag(1, -1) in (N, M), X swaps the helicities):
reciprocity t_m = t_m^T (both bases); the rotation by pi about an axis normal to the cylinder,
t(-beta)_m = t(beta)_{-m}, so t_{-m} = t_m at normal incidence; the mirror in a plane through the axis,
t(-kappa)_m = D t(kappa)_{-m} D, i.e. t_helicity(-kappa)_m = X t_helicity(kappa)_{-m} X, which at kappa = 0 is
the achiral t_{-m} = D t_m D.  A chiral cylinder at oblique incidence has no relation between t_m and t_{-m}
at one beta.  Lengths in um.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy.special import h1vp, hankel1, jv, jvp

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from checks import flag, report, row  # noqa: E402
from pystratify.chiral_cylinder import helicity_cross_widths, solve_chiral_cylinder  # noqa: E402
from pystratify.cylindrical import cross_widths, cylinder_pattern, solve_cylinder, vectors  # noqa: E402
from pystratify.special import cylinder_pair  # noqa: E402

LAM = 0.6
D = np.diag([1.0, -1.0])
X = np.array([[0.0, 1.0], [1.0, 0.0]])


def k_host(n):
    return 2 * np.pi * np.real(n[-1]) / LAM


# (name, radii, n, kappa, mu); host last, kappa = 0 there
ACHIRAL = [
    ("homogeneous, absorbing", [0.3], [1.5 + 0.02j, 1.0], None),
    ("core-shell, metal shell", [0.2, 0.25], [1.45, 0.2 + 3.5j, 1.33], None),
    ("four layers, mu != 1", [0.1, 0.2, 0.25, 0.4], [2.0, 1.4 + 0.1j, 3.5 + 0.01j, 1.2, 1.0], [1, 1.3, 1, 0.8 + 0.01j, 1]),
]
CHIRAL = [
    ("homogeneous chiral, absorbing", [0.3], [1.5 + 0.02j, 1.0], [0.05 + 0.01j, 0], None),
    ("homogeneous chiral, lossless", [0.3], [1.5, 1.0], [0.1, 0], None),
    ("chiral shell on achiral core, absorbing", [0.15, 0.3], [2.0 + 0.05j, 1.45 + 0.01j, 1.0], [0, 0.06 + 0.005j, 0], None),
    ("chiral shell on achiral core, lossless", [0.15, 0.3], [2.0, 1.45, 1.0], [0, 0.06, 0], None),
    ("achiral metal shell on chiral core", [0.2, 0.24], [1.6 + 0.01j, 0.3 + 3j, 1.33], [0.08 + 0.01j, 0, 0], None),
    ("four layers, two chiral, mu != 1", [0.1, 0.2, 0.25, 0.4], [1.5, 2 + 0.1j, 1.4, 1.7 + 0.02j, 1.0],
     [0.1, 0, -0.05 + 0.02j, 0.03, 0], [1, 1.2, 1, 1.1, 1]),
]
BETAS = [0.0, 0.5, 0.85]  # beta / k_host


def relative(a, b):
    return np.max(np.abs(a - b)) / np.max(np.abs(b))


# ---------------------------------------------------------------- 1. kappa = 0 is the achiral solver

def achiral_limit():
    rows = []
    for name, radii, n, mu in ACHIRAL:
        for fraction in BETAS:
            beta = fraction * k_host(n)
            ref = solve_cylinder(radii, n, LAM, mu=mu, beta=beta)
            got = solve_chiral_cylinder(radii, n, np.zeros(len(n)), LAM, mu=mu, beta=beta)
            rows.append(row(f"kappa = 0, {name}, beta = {fraction} k", "max |T - T_solve_cylinder| / max |T|",
                            relative(got.t, ref.t), 1e-12))
    return rows


# ---------------------------------------------------------------- 2. treams

def treams_helicity(radii, n, kappa, mu, beta, m_max):
    """treams' helicity T-matrix as (orders, 2, 2) blocks [out, in], index 0 = +1, mapped to our W_-."""
    import treams

    mu = np.ones(len(n)) if mu is None else np.asarray(mu, complex)
    materials = [treams.Material(complex(v) ** 2 / m, m, k) for v, k, m in zip(n, kappa, mu)]
    tm = treams.TMatrixC.cylinder([beta], m_max, 2 * np.pi / LAM, radii, materials)
    basis, block = tm.basis, np.asarray(tm)
    out = []
    for m in range(-m_max, m_max + 1):
        plus, minus = (int(np.flatnonzero((basis.m == m) & (basis.pol == pol))[0]) for pol in (1, 0))
        out.append([[block[plus, plus], -block[plus, minus]], [-block[minus, plus], block[minus, minus]]])
    return np.array(out), tm


def against_treams():
    try:
        import treams  # noqa: F401
    except ImportError:
        return []
    rows = []
    for name, radii, n, kappa, mu in CHIRAL:
        for fraction in BETAS[:2]:
            beta = fraction * k_host(n)
            ours = solve_chiral_cylinder(radii, n, kappa, LAM, mu=mu, beta=beta)
            m_max = int(ours.orders[-1])
            theirs, tm = treams_helicity(radii, n, kappa, mu, beta, m_max)
            rows.append(row(f"treams, {name}, beta = {fraction} k", "max |T_hel - T_treams| / max |T|",
                            relative(ours.t_helicity, theirs), 1e-11))
            w = cross_widths(ours)
            rows.append(row(f"treams, {name}, beta = {fraction} k", "|ext, sca (polarisation average) / treams - 1|",
                            max(abs(w["extinction"] / tm.xw_ext_avg - 1), abs(w["scattering"] / tm.xw_sca_avg - 1)), 1e-11))
    return rows


# ---------------------------------------------------------------- 3. brute force

def beltrami_traces(m, rho, n, kappa, mu, beta, kind):
    """(4, 2): rows E_z, E_phi, H_z, H_phi of Q_s with Q_s,z = Z_m(q_s rho) (s = +1, -1), from curl Q = s k Q;
    E = (Q_+ + Q_-)/2, H = (Q_+ - Q_-)/(2 i Z)."""
    k0, Z = 2 * np.pi / LAM, mu / n
    out = np.zeros((4, 2), complex)
    for c, s in enumerate((1, -1)):
        k = k0 * (n + s * kappa)
        q = np.sqrt(complex(k * k - beta * beta))
        q = -q if q.imag < 0 or (q.imag == 0 and q.real < 0) else q
        f, df = (jv(m, q * rho), jvp(m, q * rho)) if kind == 0 else (hankel1(m, q * rho), h1vp(m, q * rho))
        q_rho = (s * k * 1j * m / rho * f + 1j * beta * q * df) / q ** 2
        q_phi = (1j * beta * q_rho - q * df) / (s * k)
        out[:, c] = np.array([f, q_phi, s * f / (1j * Z), s * q_phi / (1j * Z)]) / 2
    return out


def brute_force_t(radii, n, kappa, mu, beta, orders):
    """Helicity T per order from one dense system of all interfaces (amplitudes of Q_s,z)."""
    mu = np.ones(len(n)) if mu is None else mu
    N = len(radii)
    out = []
    for m in orders:
        size = 4 * N
        A, rhs = np.zeros((size, size), complex), np.zeros((size, 2), complex)
        # unknowns: core regular (2), then per shell regular, outgoing (4), then host outgoing (2)
        def column(layer, kind):
            return 0 if layer == 0 else (2 + 4 * (layer - 1) + 2 * kind if layer < N else size - 2)
        for j, r in enumerate(radii):
            rows = slice(4 * j, 4 * j + 4)
            for kind in (0, 1):
                if not (j == 0 and kind == 1):
                    A[rows, column(j, kind):column(j, kind) + 2] += beltrami_traces(m, r, n[j], kappa[j], mu[j], beta, kind)
                if j + 1 < N or kind == 1:
                    A[rows, column(j + 1, kind):column(j + 1, kind) + 2] -= beltrami_traces(m, r, n[j + 1], kappa[j + 1], mu[j + 1], beta, kind)
                else:
                    rhs[rows] += beltrami_traces(m, r, n[j + 1], kappa[j + 1], mu[j + 1], beta, 0)
        out.append(np.linalg.solve(A, rhs)[-2:])
    return np.array(out)


def against_brute_force():
    rows = []
    for name, radii, n, kappa, mu in CHIRAL:
        for fraction in BETAS:
            beta = fraction * k_host(n)
            ours = solve_chiral_cylinder(radii, n, kappa, LAM, mu=mu, beta=beta, m_max=12)
            brute = brute_force_t(radii, n, kappa, mu, beta, ours.orders)
            # host amplitudes of Q_s,z are 2 s c_s q/k: T in that basis is s s' t_helicity
            sign = np.array([[1, -1], [-1, 1]])
            rows.append(row(f"brute force, {name}, beta = {fraction} k", "max |T_hel - T_dense| / max |T|",
                            relative(ours.t_helicity, sign * brute), 1e-11))
    return rows


# ---------------------------------------------------------------- 4. boundary conditions from the interior amplitudes

def boundary_residual():
    rng = np.random.default_rng(7)
    rows = []
    for name, radii, n, kappa, mu in CHIRAL:
        for fraction in BETAS[:2]:
            sol = solve_chiral_cylinder(radii, n, kappa, LAM, mu=mu, beta=fraction * k_host(n))
            worst = 0.0
            for incident in ("helicity+", "helicity-", "axial-electric", "axial-magnetic"):
                for r in radii:
                    phi, z = rng.uniform(-np.pi, np.pi, 6), rng.uniform(-1, 1, 6)
                    inside = np.stack([r * np.cos(phi), r * np.sin(phi), z], -1)
                    rho_out = np.nextafter(r, np.inf)
                    outside = np.stack([rho_out * np.cos(phi), rho_out * np.sin(phi), z], -1)
                    (ei, hi), (eo, ho) = sol.field(inside, incident), sol.field(outside, incident)
                    phat = np.stack([-np.sin(phi), np.cos(phi), np.zeros_like(phi)], -1)
                    for a, b in ((ei, eo), (hi, ho)):
                        tangential = np.stack([np.sum(a * phat, -1) - np.sum(b * phat, -1), a[:, 2] - b[:, 2]], -1)
                        worst = max(worst, np.max(np.abs(tangential)) / np.max(np.abs(np.concatenate([a, b]))))
            rows.append(row(f"interior amplitudes, {name}, beta = {fraction} k",
                            "max |[E_t], [H_t]| / max |E|, |H| over every interface, 4 incident waves", worst, 1e-10))
    return rows


# ---------------------------------------------------------------- incident helicity, established numerically

def incident_field(v, point, n_host, beta, orders=np.arange(-40, 41)):
    """E of the regular expansion sum_m i^m exp(i m phi + i beta z)(v_N N + v_M M), Cartesian."""
    k = 2 * np.pi * n_host / LAM
    q = np.sqrt(k * k - beta * beta)
    x, y, z = point
    rho, phi = np.hypot(x, y), np.arctan2(y, x)
    pair = cylinder_pair(q, rho, orders)[0]
    M, N = vectors(q, k, beta, rho, orders, pair)
    phase = (1j ** orders) * np.exp(1j * orders * phi + 1j * beta * z + pair[2])
    F = np.sum(phase[:, None] * (v[0] * N + v[1] * M), axis=0)
    return np.array([np.cos(phi) * F[0] - np.sin(phi) * F[1], np.sin(phi) * F[0] + np.cos(phi) * F[1], F[2]])


def numerical_curl(field, point, h):
    J = np.zeros((3, 3), complex)  # J[i, j] = d E_i / d x_j, fourth-order differences
    for j in range(3):
        e = np.eye(3)[j] * h
        J[:, j] = (8 * (field(point + e) - field(point - e)) - (field(point + 2 * e) - field(point - 2 * e))) / (12 * h)
    return np.array([J[2, 1] - J[1, 2], J[0, 2] - J[2, 0], J[1, 0] - J[0, 1]])


def incident_helicity():
    rows = []
    point = np.array([0.13, 0.21, 0.05])
    for n_host, fraction in ((1.0, 0.0), (1.33, 0.6)):
        k = 2 * np.pi * n_host / LAM
        beta = fraction * k
        for s, v in ((1, np.array([1, 1]) / np.sqrt(2)), (-1, np.array([-1, 1]) / np.sqrt(2))):
            E = incident_field(v, point, n_host, beta)
            curl = numerical_curl(lambda p: incident_field(v, p, n_host, beta), point, 2e-3 * LAM)
            name = f"incident (N, M) = ({v[0] * np.sqrt(2):+.0f}, {v[1] * np.sqrt(2):+.0f})/sqrt 2, host {n_host}, beta = {fraction} k"
            rows.append(row(name, f"|curl E - ({s:+d}) k E| / |k E|", np.linalg.norm(curl - s * k * E) / np.linalg.norm(k * E), 1e-8))
            rows.append(row(name, f"|curl E - ({-s:+d}) k E| / |k E| (the other helicity)",
                            np.linalg.norm(curl + s * k * E) / np.linalg.norm(k * E), 1.9, ">="))
    # the package's unit waves at normal incidence: axial-electric exp(ikx) z, axial-magnetic exp(ikx) y
    k = 2 * np.pi / LAM
    plane = np.exp(1j * k * point[0])
    rows.append(row("unit plane waves, host 1, normal incidence",
                    "|E_N - exp(ikx) z|, |E_M(0, i) - exp(ikx) y|",
                    max(np.linalg.norm(incident_field([1, 0], point, 1.0, 0.0) - plane * np.array([0, 0, 1])),
                        np.linalg.norm(incident_field([0, 1j], point, 1.0, 0.0) - plane * np.array([0, 1, 0]))), 1e-12))
    return rows


# ---------------------------------------------------------------- 5. energy

def lossless_absorbs_nothing():
    rows = []
    for name, radii, n, kappa, mu in CHIRAL:
        if "lossless" not in name:
            continue
        for fraction in BETAS:
            sol = solve_chiral_cylinder(radii, n, kappa, LAM, mu=mu, beta=fraction * k_host(n))
            h = helicity_cross_widths(sol)
            values = [abs(h[s]["absorption"]) / h[s]["extinction"] for s in "+-"]
            for pol in ("axial-electric", "axial-magnetic"):
                w = cross_widths(sol, pol)
                values.append(abs(w["absorption"]) / w["extinction"])
            rows.append(row(f"{name}, beta = {fraction} k", "max |absorption| / extinction (+, -, N, M)", max(values), 1e-12))
    sol = solve_chiral_cylinder([0.2, 0.5, 0.9, 1.4], [1.5, 2.2, 1.3, 1.8, 1.0], [0.1, 0.04, -0.2, 0.15, 0], LAM, beta=0.3 * k_host([1.0]))
    h = helicity_cross_widths(sol)
    rows.append(row("lossless 4-layer chiral, x = 14.7, beta = 0.3 k", "max |absorption| / extinction (+, -)",
                    max(abs(h[s]["absorption"]) / h[s]["extinction"] for s in "+-"), 1e-12))
    return rows


# ---------------------------------------------------------------- 6. symmetries

def symmetries():
    rows = []
    for name, radii, n, kappa, mu in CHIRAL:
        kappa = np.asarray(kappa, complex)
        for fraction in BETAS[:2]:
            beta = fraction * k_host(n)
            sol = solve_chiral_cylinder(radii, n, kappa, LAM, mu=mu, beta=beta)
            mirror = solve_chiral_cylinder(radii, n, -kappa, LAM, mu=mu, beta=beta)
            flipped = solve_chiral_cylinder(radii, n, kappa, LAM, mu=mu, beta=-beta)
            t, reverse = sol.t, sol.t[::-1]
            label = f"{name}, beta = {fraction} k"
            a, b = helicity_cross_widths(sol), helicity_cross_widths(mirror)
            rows.append(row(label, "kappa -> -kappa: max |W_+/-(kappa) - W_-/+(-kappa)| / ext (ext, sca, abs)",
                            max(abs(a[s][key] - b[o][key]) / a[s]["extinction"] for s, o in (("+", "-"), ("-", "+"))
                                for key in ("extinction", "scattering", "absorption")), 1e-13))
            rows.append(row(label, "mirror: max |t(-kappa)_m - D t(kappa)_-m D| / max |t|", relative(mirror.t, D @ reverse @ D), 1e-13))
            rows.append(row(label, "mirror: max |t_hel(-kappa)_m - X t_hel(kappa)_-m X| / max |t|",
                            relative(mirror.t_helicity, X @ sol.t_helicity[::-1] @ X), 1e-13))
            rows.append(row(label, "reciprocity: max |t_m - t_m^T| / max |t|", relative(t, np.swapaxes(t, 1, 2)), 1e-13))
            rows.append(row(label, "rotation: max |t(-beta)_m - t(beta)_-m| / max |t|", relative(flipped.t, reverse), 1e-13))
            if fraction == 0:
                rows.append(row(label, "normal incidence: max |t_-m - t_m| / max |t|", relative(reverse, t), 1e-13))
            else:
                rows.append(row(label, "oblique: t_-m != t_m and != D t_m D (no such relation)",
                                min(relative(reverse, t), relative(reverse, D @ t @ D)), 1e-3, ">="))
    return rows


# ---------------------------------------------------------------- 7. weak chirality

def weak_chirality():
    rows = []
    radii, n = [0.2, 0.3], [1.5 + 0.05j, 1.6 + 0.02j, 1.0]
    for fraction in BETAS[:2]:
        beta = fraction * k_host(n)
        cd = [helicity_cross_widths(solve_chiral_cylinder(radii, n, [0, scale * (1 + 1j), 0], LAM, beta=beta))["circular_dichroism"]
              for scale in (2e-4, 1e-4, 5e-5)]
        rows.append(row(f"chiral shell, kappa = (1 + i) 1e-4 / 2^j, beta = {fraction} k",
                        "max |CD(kappa) / CD(kappa/2) - 2|", max(abs(cd[0] / cd[1] - 2), abs(cd[1] / cd[2] - 2)), 1e-3))
    # thin, weakly absorbing: Im kappa > 0 absorbs helicity +1 more
    for kappa in (1e-3j, 1e-3 + 1e-3j, 2e-3j):
        h = helicity_cross_widths(solve_chiral_cylinder([0.012], [1.5 + 0.01j, 1.0], [kappa, 0], LAM))
        rows.append(flag(f"thin cylinder R = lambda/50, n = 1.5 + 0.01i, kappa = {kappa}", "absorption_+ > absorption_-",
                         h["circular_dichroism"] > 0))
        h = helicity_cross_widths(solve_chiral_cylinder([0.012], [1.5 + 0.01j, 1.0], [-kappa, 0], LAM))
        rows.append(flag(f"thin cylinder R = lambda/50, n = 1.5 + 0.01i, kappa = {-kappa}", "absorption_+ < absorption_-",
                         h["circular_dichroism"] < 0))
    return rows


# ---------------------------------------------------------------- 8. robustness

def robustness():
    rows = []
    cases = [
        ("50 um fibre at 6 um, n = 1.5 + 0.3i", [50.0], [1.5 + 0.3j, 1.0], 1e-3 * (1 + 1j), 6.0),
        ("20 um absorbing chiral shell, n = 2 + 4i (Im k d ~ 830)", [0.1, 20.0, 20.3], [1.5, 2 + 4j, 1.4, 1.0], 0.05 + 0.02j, LAM),
    ]
    for name, radii, n, kappa_value, wavelength in cases:
        kappa = [kappa_value] * (len(n) - 1) + [0]
        for fraction in BETAS[:2]:
            beta = fraction * 2 * np.pi * n[-1].real / wavelength
            sol = solve_chiral_cylinder(radii, n, kappa, wavelength, beta=beta)
            h = helicity_cross_widths(sol)
            finite = np.all(np.isfinite(sol.t)) and all(np.isfinite(h[s][key]) for s in "+-" for key in h[s])
            rows.append(flag(f"{name}, beta = {fraction} k (m_max {sol.orders[-1]})", "T and helicity widths finite", finite))
            rows.append(row(f"{name}, beta = {fraction} k", "absorption_+/- >= 0 (min / ext)",
                            min(h[s]["absorption"] / h[s]["extinction"] for s in "+-"), -1e-12, ">="))
            ref = solve_cylinder(radii, n, wavelength, beta=beta)
            got = solve_chiral_cylinder(radii, n, np.zeros(len(n)), wavelength, beta=beta)
            rows.append(row(f"{name}, kappa = 0, beta = {fraction} k", "max |T - T_solve_cylinder| / max |T|", relative(got.t, ref.t), 1e-12))
    # the core sits e^-830 behind the shell: the cylinder without it is the same scatterer, and the core keeps
    # its (tiny) amplitudes as logarithms
    radii, n, kappa = [0.1, 20.0, 20.3], [1.5, 2 + 4j, 1.4, 1.0], [0.05 + 0.02j] * 3 + [0]
    sol = solve_chiral_cylinder(radii, n, kappa, LAM)
    bare = solve_chiral_cylinder(radii[1:], n[1:], kappa[1:], LAM, m_max=int(sol.orders[-1]))
    rows.append(row("20 um absorbing chiral shell: with and without the hidden core", "max |T - T_no core| / max |T|",
                    relative(sol.t, bare.t), 1e-14))
    rows.append(flag("20 um absorbing chiral shell: core amplitudes", "log |a_core| finite (exp underflows)",
                     np.all(np.isfinite(sol.log_a[0])) and np.max(sol.log_a[0].real) < -400))
    return rows


# ---------------------------------------------------------------- 9. consumers of the achiral solution

def consumers():
    rows = []
    phi = np.linspace(0, 2 * np.pi, 37)
    for name, radii, n, mu in ACHIRAL:
        for fraction in BETAS[:2]:
            beta = fraction * k_host(n)
            ref = solve_cylinder(radii, n, LAM, mu=mu, beta=beta)
            got = solve_chiral_cylinder(radii, n, np.zeros(len(n)), LAM, mu=mu, beta=beta)
            worst = 0.0
            for pol in ("unpolarized", "axial-electric", "axial-magnetic"):
                a, b = cross_widths(got, pol), cross_widths(ref, pol)
                worst = max(worst, max(abs(a[key] - b[key]) / abs(b["extinction"]) for key in a))
                worst = max(worst, relative(cylinder_pattern(got, phi, pol), cylinder_pattern(ref, phi, pol)))
            rows.append(row(f"kappa = 0, {name}, beta = {fraction} k", "cross_widths, cylinder_pattern: max relative difference",
                            worst, 1e-12))
            points = np.array([[0.05, 0.02, 0.1], [0.3, -0.2, 0.0], [0.6, 0.4, -0.3]])
            for pol, vector in (("axial-electric", [1, 0]), ("axial-magnetic", [0, 1j])):
                e1, h1 = got.field(points, vector)
                e2, h2 = ref.field(points, pol)
                rows.append(row(f"kappa = 0, {name}, beta = {fraction} k, {pol}", "field(): max |E, H - CylinderSolution.field| / max",
                                max(relative(e1, e2), relative(h1, h2)), 1e-11))
    return rows


def all_rows():
    return (achiral_limit() + against_treams() + against_brute_force() + boundary_residual() + incident_helicity()
            + lossless_absorbs_nothing() + symmetries() + weak_chirality() + robustness() + consumers())


if __name__ == "__main__":
    report("Cylinders with chiral layers: the achiral limit, treams, a dense reference, symmetries",
           "Generated by `python benchmarks/chiral_cylinder_checks.py`; `tests/test_chiral_cylinder.py` asserts every "
           "row (lengths in um, wavelength 0.6 unless stated; beta as a fraction of the host wavenumber).", all_rows())
