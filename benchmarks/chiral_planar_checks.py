"""Chiral planar stacks (`pystratify.chiral_planar`): the achiral limit, closed forms, symmetries, a direct integration of
Maxwell's equations and treams.

    python benchmarks/chiral_planar_checks.py        # prints CHIRAL_PLANAR_CHECKS.md (~5 s)

What this script checks (lengths and wavelengths in um, angles in the incident medium):

* **kappa = 0 against `planar.coh_tmm`**: the (p, s) amplitude matrices are diag(r_p, r_s), diag(t_p, t_s) with
  coh_tmm's own r and t, and R, T for p and s and both helicities, on random lossy stacks with metal exits, beyond
  the critical angle under a prism, and with magnetic layers (mu); an incoherent window against
  `planar.layered_response` with an 'i' layer (lossless and absorbing windows);
* **normal incidence, closed forms**: an absorbing chiral film on a substrate has -log10(T_+/T_-) = 8 pi d Im(kappa)
  / (lambda ln 10) exactly (the slab's round trip runs through k_+ + k_- = 2 k0 n, so kappa leaves the fringes); on
  a metal mirror R_+ = R_- (the mirror reverses the helicity);
* **symmetries**: R + T = 1 for lossless chiral stacks at oblique incidence (both helicities, p, s, an elliptical
  state); kappa -> -kappa exchanges the helicities' powers; reciprocity: the flux-normalised helicity transmission
  from above is the transpose of that from below (the reversed stack at the exit angle; helicities relative to each
  wave's own direction);
* **a direct integration of Maxwell's equations** (passive stacks, a layer with Re(n - kappa) < 0, and one that
  amplifies a helicity): d/dz (E_x, E_y, H_x, H_y) = k0 Delta (...) with the 4 x 4
  Berreman matrix of D = eps E + i kappa H, B = mu H - i kappa E written here from the curl equations and
  integrated through each layer by scipy's matrix exponential: no Beltrami waves, no S-matrices. The complex r_ps,
  t_ps and every power are compared at oblique incidence;
* **treams** (skipped without it): helicity-resolved R and T of chiral slabs and a two-layer stack from treams'
  planar S-matrices (`treams.SMatrices.slab` with `treams.Material(eps, mu, kappa)`);
* **the reflection identity** R_+ - R_- = -2 Im[(r_pp + r_ss)* r_ps] for the (p, s) matrix of coh_tmm's
  convention, r_ps = r_ps[p, s] (out p, in s); it rests on r_sp = -r_ps, checked too.

``tests/test_chiral_planar.py`` asserts every row.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
from numpy import inf
from scipy.linalg import expm

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from checks import flag, report, row  # noqa: E402
from pystratify.chiral_planar import helicity_jones, solve_chiral_films  # noqa: E402
from pystratify.planar import coh_tmm, layered_response  # noqa: E402

TOL = 1e-12
LAM = 0.6


def _worst(*values):
    return float(max(np.max(np.abs(v)) for v in values))


# ---------------------------------------------------------------- 1. kappa = 0

def _against_coh_tmm(n, d, lam, angles, mu=None):
    sol = solve_chiral_films(n, 0.0, d, lam, angles, mu=mu)
    amp, power = 0.0, 0.0
    for k, th in enumerate(angles):
        for i, pol in enumerate("ps"):
            c = coh_tmm(pol, np.asarray(n, complex), np.asarray(d, float), th, lam, mu_list=mu)
            amp = max(amp, _worst(sol.r_ps[k, i, i] - c["r"], sol.t_ps[k, i, i] - c["t"]))
            power = max(power, _worst(sol.R_ps[k, i] - c["R"], sol.T_ps[k, i] - c["T"]))
        amp = max(amp, _worst(sol.r_ps[k, 0, 1], sol.r_ps[k, 1, 0], sol.t_ps[k, 0, 1], sol.t_ps[k, 1, 0]))
        cs = [coh_tmm(pol, np.asarray(n, complex), np.asarray(d, float), th, lam, mu_list=mu) for pol in "ps"]
        mean_R, mean_T = 0.5 * (cs[0]["R"] + cs[1]["R"]), 0.5 * (cs[0]["T"] + cs[1]["T"])
        power = max(power, _worst(sol.R[k] - mean_R, sol.T[k] - mean_T))
    return amp, power


def achiral_limit():
    rng = np.random.default_rng(1)
    rows = []
    angles = np.array([0.0, 0.3, 0.8, 1.2, 1.45])
    amp = power = 0.0
    for _ in range(20):
        m = int(rng.integers(1, 6))
        n = np.r_[1.0, rng.uniform(1.2, 2.6, m) + 1j * rng.uniform(0, 0.3, m), rng.uniform(0.1, 1.6) + 1j * rng.uniform(0, 4)]
        d = np.r_[inf, rng.uniform(0.02, 1.5, m), inf]
        a, p = _against_coh_tmm(n, d, LAM, angles)
        amp, power = max(amp, a), max(power, p)
    name = "20 random lossy stacks, metal or dielectric exits, 0-83 deg"
    rows += [row(name, "max |r_ps, t_ps - diag(coh_tmm r, t)|", amp, TOL),
             row(name, "max |R, T (p, s, +, -) - coh_tmm|", power, TOL)]
    a, p = _against_coh_tmm([1.5, 1.0, 2.0, 1.0 + 0.2j, 1.5], [inf, 0.4, 0.13, 0.3, inf], 0.55, np.deg2rad([30, 45, 60, 80]))
    name = "glass / air gap / n = 2 / lossy / glass, beyond the critical angle"
    rows += [row(name, "max |amplitudes - coh_tmm|", a, TOL), row(name, "max |powers - coh_tmm|", p, TOL)]
    a, p = _against_coh_tmm([1.0, 1.8 + 0.05j, 1.3, 1.5], [inf, 0.3, 0.5, inf], LAM, np.array([0.0, 0.5, 1.1]),
                            mu=[1.0, 1.6 + 0.1j, 0.7, 1.2])
    name = "magnetic layers and exit (mu = 1.6 + 0.1i, 0.7, 1.2)"
    rows += [row(name, "max |amplitudes - coh_tmm(mu_list)|", a, TOL), row(name, "max |powers - coh_tmm(mu_list)|", p, TOL)]
    for label, n_w in (("lossless", 1.4), ("absorbing", 1.4 + 2e-4j)):
        worst = 0.0
        for th in (0.0, 0.3, 0.7, 1.2):
            ref = {pol: layered_response(pol, [1.0, 1.5 + 0.1j, n_w, 1.0], [inf, 2.0, 400.0, inf], ["i", "c", "i", "i"], th, LAM)
                   for pol in "ps"}
            sol = solve_chiral_films([1.0, 1.5 + 0.1j, n_w], 0.0, [inf, 2.0, inf], LAM, th, window=(400.0, 1.0))
            worst = max(worst, *(abs(sol.R_ps[i] - ref[pol]["R"]) for i, pol in enumerate("ps")),
                        *(abs(sol.T_ps[i] - ref[pol]["T"]) for i, pol in enumerate("ps")))
        rows.append(row(f"film on a 400 um {label} incoherent window, 0-69 deg", "max |R, T - layered_response 'i'|", worst, TOL))
    return rows


# ---------------------------------------------------------------- 2-3. normal incidence closed forms

def normal_incidence():
    kappa = 0.02 + 0.004j
    rows = []
    worst_t, worst_m = 0.0, 0.0
    for d in (0.05, 1.3, 7.0):
        sol = solve_chiral_films([1.0, 1.5 + 0.1j, 1.4], [0, kappa, 0], [inf, d, inf], LAM)
        exact = 8 * np.pi * d * kappa.imag / (LAM * np.log(10))
        worst_t = max(worst_t, abs(sol.cd_transmission - exact) / exact)
        mirror = solve_chiral_films([1.0, 1.5 + 0.1j, 0.15 + 3.6j], [0, kappa, 0], [inf, d, inf], LAM)
        worst_m = max(worst_m, abs(mirror.R[0] - mirror.R[1]))
    rows.append(row("absorbing chiral film (d = 0.05, 1.3, 7 um) on a substrate, normal incidence",
                    "max |-log10(T+/T-) - 8 pi d Im kappa / (lambda ln 10)| / exact", worst_t, 1e-12))
    rows.append(row("the same films on a metal mirror (n = 0.15 + 3.6i), normal incidence", "max |R+ - R-|", worst_m, 1e-13))
    return rows


# ---------------------------------------------------------------- 4-6. symmetries

def _random_lossless(rng):
    n = [1.0, rng.uniform(1.2, 2.0), rng.uniform(1.2, 2.0), rng.uniform(1.0, 1.6)]
    kappa = [0.0, rng.uniform(-0.3, 0.3), rng.uniform(-0.3, 0.3), 0.0]
    d = [inf, rng.uniform(0.1, 5), rng.uniform(0.1, 5), inf]
    return n, kappa, d


def symmetries():
    rng = np.random.default_rng(2)
    angles = np.linspace(0.0, 1.4, 8)
    energy = swap = 0.0
    for _ in range(20):
        n, kappa, d = _random_lossless(rng)
        sol = solve_chiral_films(n, kappa, d, LAM, angles)
        R_e, T_e = sol.powers(np.array([0.6, 0.8j]))
        energy = max(energy, _worst(sol.R + sol.T - 1, sol.R_ps + sol.T_ps - 1, R_e + T_e - 1))
        mirror = solve_chiral_films(n, [-k for k in kappa], d, LAM, angles)
        swap = max(swap, _worst(sol.R[..., ::-1] - mirror.R, sol.T[..., ::-1] - mirror.T))
    rows = [row("20 lossless chiral stacks (|kappa| <= 0.3), 0-80 deg", "max |R + T - 1| (+, -, p, s, elliptical)", energy, TOL),
            row("20 lossless chiral stacks, kappa -> -kappa", "max |R_+-(kappa) - R_-+(-kappa)|, same for T", swap, TOL)]
    n = [1.0, 1.6 + 0.05j, 1.3 + 0.02j, 1.4]
    kappa = [0, 0.1 + 0.02j, -0.05 + 0.01j, 0]
    d = [inf, 0.8, 2.5, inf]
    worst = 0.0
    for th in (0.0, 0.4, 0.9):
        down = solve_chiral_films(n, kappa, d, LAM, th)
        th_exit = np.arcsin(n[0] * np.sin(th) / n[-1])
        up = solve_chiral_films(n[::-1], kappa[::-1], d[::-1], LAM, th_exit)
        flux = lambda m, n_a, th_a, n_b, th_b: np.abs(m) ** 2 * (n_b * np.cos(th_b)) / (n_a * np.cos(th_a))  # noqa: E731
        worst = max(worst, _worst(flux(down.t, n[0], th, n[-1], th_exit) - flux(up.t, n[-1], th_exit, n[0], th).T))
    rows.append(row("absorbing two-layer chiral stack, 0, 23, 52 deg", "max |T_down[a, b] - T_up[b, a]| (helicity, flux-normalised)",
                    worst, TOL))
    return rows


# ---------------------------------------------------------------- 7. direct integration of Maxwell's equations

def berreman_matrix(n, kappa, mu, beta):
    """Delta with d/dz' psi = Delta psi, psi = (E_x, E_y, H_x, H_y), z' = k0 z, fields ~ exp(i k0 beta x), from
    curl E = i k0 B, curl H = -i k0 D with D = eps E + i kappa H, B = mu H - i kappa E (H in units of E)."""
    eps = n * n / mu
    # z components: beta E_y = mu H_z - i kappa E_z,  beta H_y = -eps E_z - i kappa H_z  ->  (E_z, H_z) = C (E_y, H_y)
    C = np.linalg.solve(np.array([[-1j * kappa, mu], [-eps, -1j * kappa]]), np.array([[beta, 0], [0, beta]]))
    Ez = np.array([0, C[0, 0], 0, C[0, 1]])
    Hz = np.array([0, C[1, 0], 0, C[1, 1]])
    Ex, Ey, Hx, Hy = np.eye(4)
    return np.array([
        1j * mu * Hy + kappa * Ey + 1j * beta * Ez,           # E_x' =  i B_y + i beta E_z
        -1j * mu * Hx - kappa * Ex,                           # E_y' = -i B_x
        -1j * eps * Ey + kappa * Hy + 1j * beta * Hz,         # H_x' = -i D_y + i beta H_z
        1j * eps * Ex - kappa * Hx,                           # H_y' =  i D_x
    ], dtype=complex)


def _half_space_waves(n, beta):
    """Tangential fields of the p and s plane waves of an achiral half-space (mu = 1), coh_tmm's amplitudes: columns
    forward p, forward s, backward p, backward s; cos theta on the branch that decays or propagates downwards."""
    c = np.lib.scimath.sqrt(1 - (beta / n) ** 2 + 0j)
    if (n * c).imag < 0 or ((n * c).imag == 0 and (n * c).real < 0):
        c = -c
    return np.array([[c, 0, -c, 0], [0, 1, 0, 1], [0, -n * c, 0, n * c], [n, 0, n, 0]], dtype=complex), c


def maxwell_rt(n, kappa, d, lam, th, mu=None):
    """(r_ps, t_ps, R_ps, T_ps) by integrating Maxwell's equations through each layer (scipy.linalg.expm)."""
    mu = [1.0] * len(n) if mu is None else mu
    k0 = 2 * np.pi / lam
    beta = n[0] * np.sin(th)
    M = np.eye(4, dtype=complex)
    for j in range(1, len(n) - 1):
        M = expm(k0 * d[j] * berreman_matrix(complex(n[j]), complex(kappa[j]), complex(mu[j]), beta)) @ M
    F0, c0 = _half_space_waves(complex(n[0]), beta)
    FN, cN = _half_space_waves(complex(n[-1]), beta)
    # M (F0_fwd A + F0_bwd r) = FN_fwd t  ->  [M F0_bwd, -FN_fwd] (r; t) = -M F0_fwd A, for A = p and A = s
    sol = np.linalg.solve(np.hstack([M @ F0[:, 2:], -FN[:, :2]]), -M @ F0[:, :2])
    r, t = sol[:2], sol[2:]
    f_in = (n[0] * c0).real
    D = np.array([(cN * np.conj(n[-1])).real, (n[-1] * cN).real]) / f_in
    R = np.sum(np.abs(r) ** 2, axis=0)
    T = np.sum(D[:, None] * np.abs(t) ** 2, axis=0)
    return r, t, R, T


MAXWELL_STACKS = {
    "absorbing chiral film on glass": ([1.0, 1.55 + 0.08j, 1.45], [0, 0.12 + 0.03j, 0], [inf, 0.7, inf]),
    "two chiral layers, opposite kappa, metal exit": ([1.0, 1.7 + 0.02j, 1.35 + 0.03j, 0.2 + 3.4j],
                                                      [0, 0.25 + 0.01j, -0.15 + 0.02j, 0], [inf, 0.4, 0.9, inf]),
    "Re(n - kappa) < 0: helicity -1 refracts negatively": ([1.0, 1.3 + 0.02j, 1.5], [0, 1.6 + 0.01j, 0], [inf, 0.35, inf]),
    "Im kappa > Im n: helicity -1 amplified (active)": ([1.0, 1.35 + 0.01j, 1.45], [0, -0.15 + 0.02j, 0], [inf, 0.9, inf]),
    "chiral / achiral / chiral on a high-index substrate": ([1.0, 1.6, 2.2 + 0.05j, 1.4 + 0.02j, 2.0],
                                                            [0, 0.3, 0, 0.1 + 0.05j, 0], [inf, 0.25, 0.3, 0.6, inf]),
}


def maxwell_integration():
    rows = []
    angles = np.deg2rad([0.0, 25.0, 50.0, 75.0])
    for label, (n, kappa, d) in MAXWELL_STACKS.items():
        sol = solve_chiral_films(n, kappa, d, LAM, angles)
        amp = power = 0.0
        for k, th in enumerate(angles):
            r, t, R, T = maxwell_rt(n, kappa, d, LAM, th)
            amp = max(amp, _worst(sol.r_ps[k] - r, sol.t_ps[k] - t))
            power = max(power, _worst(sol.R_ps[k] - R, sol.T_ps[k] - T))
            Rh = [np.sum(np.abs(r @ helicity_jones(s)) ** 2) for s in (1, -1)]
            power = max(power, _worst(sol.R[k] - Rh))
        rows += [row(f"{label}, 0-75 deg: Maxwell ODE (expm)", "max |r_ps, t_ps - ODE|", amp, TOL),
                 row(f"{label}, 0-75 deg: Maxwell ODE (expm)", "max |R, T - ODE| (p, s, +, -)", power, TOL)]
    n, kappa, d, mu = [1.0, 1.7 + 0.03j, 1.4], [0, 0.2 + 0.02j, 0], [inf, 0.5, inf], [1.0, 1.5 + 0.05j, 1.0]
    sol = solve_chiral_films(n, kappa, d, LAM, angles, mu=mu)
    amp = max(_worst(sol.r_ps[k] - maxwell_rt(n, kappa, d, LAM, th, mu)[0], sol.t_ps[k] - maxwell_rt(n, kappa, d, LAM, th, mu)[1])
              for k, th in enumerate(angles))
    rows.append(row("magnetic chiral film (mu = 1.5 + 0.05i) on glass, 0-75 deg: Maxwell ODE", "max |r_ps, t_ps - ODE|", amp, TOL))
    return rows


# ---------------------------------------------------------------- 8. treams

TREAMS_STACKS = {
    "absorbing chiral slab": ([1.0, 1.5 + 0.05j, 1.4], [0, 0.05 + 0.01j, 0], [inf, 0.3, inf]),
    "strongly chiral lossless slab": ([1.0, 1.6, 1.0], [0, 0.35, 0], [inf, 0.8, inf]),
    "two chiral layers on glass": ([1.0, 1.7 + 0.02j, 1.35, 1.52], [0, 0.2 + 0.01j, -0.1, 0], [inf, 0.4, 0.6, inf]),
}


def treams_rt(n, kappa, d, lam, th):
    """((R_+, R_-), (T_+, T_-)) from treams' planar S-matrices (helicity basis, illumination from below)."""
    import treams

    k0 = 2 * np.pi / lam
    kx = k0 * n[0] * np.sin(th)
    basis = treams.PlaneWaveBasisByComp.default([kx, 0])
    materials = [treams.Material(complex(m) ** 2, 1, complex(k)) for m, k in zip(n, kappa, strict=True)]
    smat = treams.SMatrices.slab(list(d[1:-1]), basis, k0, materials, poltype="helicity")
    R, T = [], []
    for amplitudes in ([0, 1], [1, 0]):          # basis entries (pol 1, pol 0): helicity +1, then -1
        illu = treams.plane_wave([kx, 0], amplitudes, k0=k0, basis=basis, material=materials[0], poltype="helicity",
                                 modetype="up")
        t, r = smat.tr(illu)
        R.append(float(np.real(r)))
        T.append(float(np.real(t)))
    return np.array(R), np.array(T)


def treams_comparison():
    try:
        import treams  # noqa: F401
    except ImportError:
        return []
    rows = []
    angles = np.deg2rad([0.0, 30.0, 60.0])
    for label, (n, kappa, d) in TREAMS_STACKS.items():
        sol = solve_chiral_films(n, kappa, d, LAM, angles)
        worst = 0.0
        for k, th in enumerate(angles):
            R, T = treams_rt(n, kappa, d, LAM, th)
            worst = max(worst, _worst(sol.R[k] - R, sol.T[k] - T))
        rows.append(row(f"{label}, 0, 30, 60 deg: treams SMatrices.slab", "max |R, T (+, -) - treams|", worst, 1e-10))
    return rows


# ---------------------------------------------------------------- 9. reflection identity

def reflection_identity():
    rng = np.random.default_rng(3)
    worst = recip = 0.0
    angles = np.linspace(0.0, 1.4, 6)
    for _ in range(20):
        n = [1.0, rng.uniform(1.3, 2.2) + 1j * rng.uniform(0.05, 0.2), rng.uniform(1.3, 2.2) + 1j * rng.uniform(0.05, 0.2),
             rng.uniform(0.1, 1.8) + 1j * rng.uniform(0, 4)]                       # passive: Im n >= |Im kappa|
        kappa = [0, rng.uniform(-0.3, 0.3) + 1j * rng.uniform(0, 0.05), rng.uniform(-0.3, 0.3) + 1j * rng.uniform(0, 0.05), 0]
        d = [inf, rng.uniform(0.05, 2), rng.uniform(0.05, 2), inf]
        sol = solve_chiral_films(n, kappa, d, LAM, angles)
        r = sol.r_ps
        identity = -2 * np.imag(np.conj(r[..., 0, 0] + r[..., 1, 1]) * r[..., 0, 1])
        worst = max(worst, _worst(sol.R[..., 0] - sol.R[..., 1] - identity))
        recip = max(recip, _worst(r[..., 1, 0] + r[..., 0, 1]))
    return [row("20 random absorbing chiral stacks, metal exits, 0-80 deg", "max |R+ - R- + 2 Im[(r_pp + r_ss)* r_ps]|", worst, TOL),
            row("the same", "max |r_sp + r_ps|", recip, TOL)]


# ---------------------------------------------------------------- robustness and timing

def robustness():
    rows = []
    sol = solve_chiral_films([1.0, 2.0 + 0.5j, 1.52], [0, 0.05 + 0.02j, 0], [inf, 120.0, inf], 0.5, np.deg2rad([0.0, 40.0]))
    rows += [flag("120 um of n = 2 + 0.5i, kappa = 0.05 + 0.02i at 0.5 um", "R and T finite", np.all(np.isfinite(sol.R)) and np.all(np.isfinite(sol.T))),
             row("the same", "T", np.max(sol.T), 1e-30, "<")]
    sol = solve_chiral_films([1.5, 1.0, 1.6, 1.5], [0, 0, 0.1, 0], [inf, 30.0, 0.2, inf], 0.55, np.deg2rad([60.0, 80.0]))
    rows.append(row("30 um evanescent air gap under a prism, 60 and 80 deg", "max |R - 1| (finite)", np.max(np.abs(sol.R - 1)), 1e-12))
    th_c = np.arcsin(1 / 1.5)
    worst = 0.0
    for offset in (0.0, 1e-9, 1e-6):
        sol = solve_chiral_films([1.5, 1.0, 1.5], 0.0, [inf, 0.3, inf], 0.55, th_c + offset)
        for i, pol in enumerate("ps"):
            c = coh_tmm(pol, np.array([1.5, 1.0, 1.5]), np.array([inf, 0.3, inf]), th_c + offset, 0.55)
            worst = max(worst, abs(sol.R_ps[i] - c["R"]), abs(sol.T_ps[i] - c["T"]))
    rows.append(row("air gap between glass at its own critical angle (+0, 1e-9, 1e-6 rad): the floor, eps / |cos theta|",
                    "max |R, T - coh_tmm (characteristic matrix there)|", worst, 1e-8))
    lam = np.linspace(0.4, 1.0, 500)
    angles = np.linspace(0.0, 1.3, 32)
    n = np.stack([np.ones_like(lam)] + [np.full(lam.shape, v, complex) for v in (1.5 + 0.01j, 2.0, 1.6 + 0.02j, 1.45)], 1)
    kappa = np.zeros_like(n)
    kappa[:, 1], kappa[:, 3] = 0.01 + 0.002j, -0.02
    elapsed = []
    for _ in range(3):
        start = time.perf_counter()
        sol = solve_chiral_films(n, kappa, [inf, 1.0, 0.3, 0.5, inf], lam, angles)
        powers = sol.R, sol.T
        elapsed.append(time.perf_counter() - start)
    assert all(np.all(np.isfinite(p)) for p in powers)
    rows.append(row("500 wavelengths x 32 angles, three layers (two chiral) on a substrate",
                    "median wall time [s] (solve, R and T of both helicities)", float(np.median(elapsed)), 2.0))
    return rows


CHECKS = (achiral_limit, normal_incidence, symmetries, maxwell_integration, treams_comparison, reflection_identity, robustness)


def all_rows():
    return [r for check in CHECKS for r in check()]


if __name__ == "__main__":
    report("Chiral planar stacks: the achiral limit, closed forms, symmetries, Maxwell's equations and treams",
           "Generated by `python benchmarks/chiral_planar_checks.py`; `tests/test_chiral_planar.py` asserts every row "
           "(lengths and wavelengths in um; treams rows are absent when treams is not installed).", all_rows())
