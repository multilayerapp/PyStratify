"""Films of general media (`pystratify.anisotropic`): limits, closed forms, conservation laws, extended precision, pyElli.

    python benchmarks/anisotropic_checks.py        # prints ANISOTROPIC_CHECKS.md

What this script checks (lengths in nm unless noted, angles in the incident medium):

* **limits**: isotropic stacks against `planar.coh_tmm`, chiral ones (with mu, with an incoherent window) against
  `solve_chiral_films`, and a uniaxial film with its axis along the normal against `stable.stable_tmm`;
* **a 40-digit transfer matrix** (mpmath): the 6 x 6 Maxwell system is solved for d/dz of the tangential fields one
  unit field at a time, exponentiated as it is and matched to the half-spaces: no S-matrices, no doubling, no gauge.
  Random stacks of tilted biaxial, absorbing gyrotropic, chiral, magnetic and nonreciprocal (Tellegen) layers, with
  isotropic and with tilted crystalline exit media, below and beyond critical angles; amplitudes, powers, the fields
  inside the layers;
* **closed forms**: the surface of a uniaxial crystal with its axis along the normal (J. Lekner, J. Phys.: Condens.
  Matter 3, 6121 (1991)); the retardation of a wave plate; the rotation of a Faraday medium; a Tellegen
  half-space's cross-polarized reflection; the continuous helix of a cholesteric (H. de Vries, Acta Cryst. 4, 219
  (1951)), solved exactly in the rotating frame, as the limit of a staircase of uniaxial slices;
* **conservation laws**: R + T = 1 without loss; the absorption of each layer from the flux against the volume
  integral of its dissipation; reciprocity, which for a magneto-optic layer holds with the magnetization reversed
  and fails without;
* **degenerate points**, where an expansion in eigenmodes is singular: a layer at its critical angle, light along an
  optic axis of a biaxial crystal, the singular axis of an absorbing one;
* **pyElli** (skipped without it): its Berreman solver on tilted uniaxial and biaxial films.

``tests/test_anisotropic.py`` asserts every row.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from numpy import inf

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from checks import report, row  # noqa: E402
from pystratify import planar, solve_chiral_films, stable  # noqa: E402
from pystratify.anisotropic import Medium, solve_anisotropic_films  # noqa: E402

DEG = np.pi / 180


def _worst(*values):
    return float(max(np.max(np.abs(v)) for v in values))


# ---------------------------------------------------------------- 1. limits

def limits():
    rng = np.random.default_rng(1)
    amplitude = power = chiral = window = 0.0
    for _ in range(60):
        N = int(rng.integers(1, 5))
        inner = rng.uniform(0.2, 4, N) + 1j * rng.choice([0, 1], N) * rng.uniform(0, 3, N)
        n = np.r_[rng.uniform(1, 2), inner, rng.uniform(1, 3.5)]
        d = np.r_[inf, rng.uniform(1, 400, N), inf]
        angle, azimuth = rng.uniform(0, 1.45), rng.uniform(0, 6)
        s = solve_anisotropic_films(list(n), d, 600.0, angle, azimuth)
        for j, pol in enumerate("ps"):
            c = planar.coh_tmm(pol, n, d, angle, 600.0)
            amplitude = max(amplitude, _worst(c["r"] - s.r_ps[j, j], c["t"] - s.t_ps[j, j], s.r_ps[0, 1], s.t_ps[1, 0]))
            power = max(power, _worst(c["R"] - s.R_ps[j], c["T"] - s.T_ps[j]))
        kappa, mu = np.r_[0, rng.uniform(-0.1, 0.1, N), 0], np.r_[1, rng.uniform(0.5, 2, N), 1]
        media = [Medium.isotropic(*v[:1], mu=v[1], kappa=v[2]) for v in zip(n, mu, kappa)]
        for w in (None, (5e4, 1.0)):
            a = solve_chiral_films(n, kappa, d, 600.0, angle, mu=mu, window=w)
            b = solve_anisotropic_films(media, d, 600.0, angle, azimuth, window=w)
            value = _worst(a.r - b.r, a.t - b.t, a.R - b.R, a.T - b.T)
            chiral, window = (max(chiral, value), window) if w is None else (chiral, max(window, value))
    uniaxial = 0.0
    for angle in np.linspace(0, 1.4, 8):
        no, ne = 1.6 + 0.02j, 2.1 + 0.1j
        s = solve_anisotropic_films([1.5, Medium.uniaxial(no, ne), 0.2 + 3j, 1.3], [inf, 150.0, 20.0, inf], 600.0, angle, 0.4)
        for j, pol in enumerate("ps"):
            c = stable.stable_tmm(pol, [stable.Layer(no, 150.0, ne), stable.Layer(0.2 + 3j, 20.0)], 1.5, 1.3, angle, 600.0)
            uniaxial = max(uniaxial, _worst(c["r"] - s.r_ps[j, j], c["R"] - s.R_ps[j], c["T"] - s.T_ps[j]))
    return [
        row("60 random isotropic stacks (metals included), 0-83 deg, any azimuth", "max |r, t (p, s) - coh_tmm|", amplitude, 5e-12),
        row("the same", "max |R, T - coh_tmm|", power, 5e-12),
        row("60 random chiral magnetic stacks", "max |r, t, R, T - solve_chiral_films|", chiral, 5e-12),
        row("the same on a 50 um incoherent window", "max |r, t, R, T - solve_chiral_films|", window, 5e-12),
        row("uniaxial film (axis along the normal) on 20 nm of metal, 0-80 deg", "max |r, R, T - stable_tmm|", uniaxial, 1e-12),
    ]


# ---------------------------------------------------------------- 2. extended precision

def _mp_system(mp, M, K):
    """d Psi/d(k0 z) by columns: for each unit tangential field, the normal fields from D_z and B_z, then the curls."""
    M = [[mp.mpc(complex(v)) for v in line] for line in M]
    A = mp.matrix(4)
    for col in range(4):
        E, H = [mp.mpf(0)] * 3, [mp.mpf(0)] * 3
        (E if col < 2 else H)[col % 2] = mp.mpf(1)
        F = E + H
        known = lambda i: mp.fsum(M[i][j] * F[j] for j in (0, 1, 3, 4))          # noqa: E731
        # (curl H)_z = i K H_y = -i D_z and (curl E)_z = i K E_y = i B_z
        rhs = mp.matrix([-K * H[1] - known(2), K * E[1] - known(5)])
        normal = mp.lu_solve(mp.matrix([[M[2][2], M[2][5]], [M[5][2], M[5][5]]]), rhs)
        E[2], H[2] = normal[0], normal[1]
        F = E + H
        D = [mp.fsum(M[i][j] * F[j] for j in range(6)) for i in range(6)]
        # curl E = i B: -E_y' = i B_x, E_x' - i K E_z = i B_y;  curl H = -i D: -H_y' = -i D_x, H_x' - i K H_z = -i D_y
        A[0, col], A[1, col] = mp.j * (D[4] + K * E[2]), -mp.j * D[3]
        A[2, col], A[3, col] = mp.j * (K * H[2] - D[1]), mp.j * D[0]
    return A


def _mp_waves(mp, n, K, sign):
    c = mp.sqrt(1 - (K / n) ** 2)
    c = -c if mp.im(c * n) < 0 or (mp.im(c * n) == 0 and mp.re(c * n) < 0) else c
    return [[sign * c, 0, 0, n], [0, 1, -sign * c * n, 0]]


def _into_plane(azimuth):
    """Laboratory components to those in the frame of the plane of incidence."""
    c, s = np.cos(azimuth), np.sin(azimuth)
    return np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])


def mp_solve(media, d, lam, angle, azimuth, depth=None):
    """(r_ps, transmitted power kernel, Psi(depth)) from 40-digit transfer matrices."""
    import mpmath as mp
    with mp.workdps(40 + int(sum(d[1:-1]) / lam * 12)):
        turn = _into_plane(azimuth)
        n0 = mp.mpf(float(media[0].index.real))
        K = n0 * mp.sin(mp.mpf(float(angle)))
        big = np.block([[turn, np.zeros((3, 3))], [np.zeros((3, 3)), turn]])
        systems = [_mp_system(mp, big @ m.tensor @ big.T, K) for m in media[1:]]
        k0 = 2 * mp.pi / mp.mpf(lam)
        total, partial, z = mp.eye(4), None, 0.0
        for A, thickness in zip(systems, d[1:-1]):
            if depth is not None and partial is None and z + thickness >= depth:
                partial = mp.expm(A * k0 * mp.mpf(depth - z), method="taylor") * total
            total = mp.expm(A * k0 * mp.mpf(float(thickness)), method="taylor") * total
            z += thickness
        if media[-1].is_isotropic:
            leaving = _mp_waves(mp, mp.mpc(complex(media[-1].index)), K, 1)
        else:
            values, vectors = mp.eig(systems[-1])
            leaving = []
            for q, i in sorted(((v / mp.j, i) for i, v in enumerate(values)), key=lambda p: -mp.im(p[0])):
                psi = [vectors[k, i] for k in range(4)]
                flux = mp.re(psi[0] * mp.conj(psi[3]) - psi[1] * mp.conj(psi[2]))
                if mp.im(q) > mp.mpf(10) ** -20 or (abs(mp.im(q)) < mp.mpf(10) ** -20 and flux > 0):
                    leaving.append(psi)
        forward, backward = _mp_waves(mp, n0, K, 1), _mp_waves(mp, n0, K, -1)
        r, power, inner = np.zeros((2, 2), complex), np.zeros((2, 2), complex), []
        fields = []
        for i in range(2):
            down, up = total * mp.matrix(forward[i]), [total * mp.matrix(b) for b in backward]
            S = mp.matrix(4)
            for k in range(4):
                S[k, 0], S[k, 1], S[k, 2], S[k, 3] = up[0][k], up[1][k], -leaving[0][k], -leaving[1][k]
            x = mp.lu_solve(S, -down)
            r[:, i] = complex(x[0]), complex(x[1])
            fields.append([leaving[0][k] * x[2] + leaving[1][k] * x[3] for k in range(4)])
            if partial is not None:
                start = mp.matrix([forward[i][k] + backward[0][k] * x[0] + backward[1][k] * x[1] for k in range(4)])
                inner.append([complex(v) for v in partial * start])
        for i in range(2):
            for j in range(2):
                e, h = fields[i], fields[j]
                sesqui = lambda a, b: mp.conj(a[0]) * b[3] - mp.conj(a[1]) * b[2]                    # noqa: E731
                power[i, j] = complex((sesqui(e, h) + mp.conj(sesqui(h, e))) / 2 / (n0 * mp.cos(mp.mpf(float(angle)))))
        return r, power, np.array(inner).T if inner else None


def _random_medium(rng, kind):
    n = rng.uniform(1.2, 2.6, 3)
    angles = dict(twist=rng.uniform(0, 3), tilt=rng.uniform(0, 3), azimuth=rng.uniform(0, 6))
    crystal = Medium.biaxial(*n, **angles)
    loss = np.diag(rng.uniform(0, 0.5, 3)) * 1j
    if kind == "biaxial":
        return crystal
    if kind == "absorbing biaxial":
        return Medium(crystal.eps + loss)
    if kind == "gyrotropic metal":
        return Medium.gyrotropic(0.3 + 2.5j, rng.uniform(-0.2, 0.2, 3))
    if kind == "bianisotropic":
        X = rng.uniform(-0.15, 0.15, (3, 3))
        chi = rng.uniform(-0.2, 0.2)
        return Medium(crystal.eps + loss, np.eye(3) * 1.3 + 0.1j * np.eye(3), chi + 1j * X, chi - 1j * X.T)
    raise ValueError(kind)


STACKS = (("tilted biaxial layers", ["biaxial"] * 3, False),
          ("absorbing biaxial and gyrotropic metal layers", ["absorbing biaxial", "gyrotropic metal"], False),
          ("magnetic, chiral and nonreciprocal (Tellegen) crystals", ["bianisotropic", "biaxial", "bianisotropic"], False),
          ("films on a tilted biaxial crystal", ["absorbing biaxial", "gyrotropic metal"], True))


def extended_precision(repeats=4):
    rng = np.random.default_rng(7)
    rows = []
    for name, kinds, crystal_exit in STACKS:
        amplitude = power = field = 0.0
        for k in range(repeats):
            n0 = rng.choice([1.0, 2.2])
            leave = _random_medium(rng, "biaxial") if crystal_exit else Medium.isotropic(rng.uniform(1, 1.7))
            media = [Medium.isotropic(n0)] + [_random_medium(rng, kind) for kind in kinds] + [leave]
            d = np.r_[inf, rng.uniform(10, 150, len(kinds)), inf]
            angle, azimuth = (0.0, 0.3, 0.8, 1.3)[k % 4], rng.uniform(0, 6)
            depth = 0.6 * float(np.sum(d[1:-1]))
            r, K_T, psi = mp_solve(media, d, 550.0, angle, azimuth, depth)
            s = solve_anisotropic_films(media, d, 550.0, angle, azimuth)
            amplitude = max(amplitude, _worst(r - s.r_ps))
            power = max(power, _worst(K_T - s.transmittance_kernel))
            for i in range(2):
                E, H = s.field(depth, np.eye(2)[i])
                E, H = _into_plane(azimuth) @ E, _into_plane(azimuth) @ H
                field = max(field, _worst(np.r_[E[:2], H[:2]] - psi[:, i]))
        rows += [row(f"{name}, 0-74 deg, any azimuth: 40-digit transfer matrix", "max |r_ps - reference|", amplitude, 1e-12),
                 row("the same", "max |transmitted power kernel - reference|", power, 1e-12),
                 row("the same", "max |E_t, H_t inside the stack - reference|", field, 1e-12)]
    return rows


# ---------------------------------------------------------------- 3. closed forms

def _helix(n_o, n_e, pitch, turns, lam, ambient):
    """Exact (r_ps, t_ps) at normal incidence of a continuous right-handed helix, from the rotating frame, in which
    d Psi/dz = (i k0 Delta - q J) Psi has constant coefficients (J generates the rotation of the x and y pairs)."""
    from scipy.linalg import expm
    k0, q = 2 * np.pi / lam, 2 * np.pi / pitch
    delta = np.zeros((4, 4), complex)
    delta[0, 3], delta[1, 2], delta[2, 1], delta[3, 0] = 1, -1, -n_o**2, n_e**2
    J = np.kron(np.eye(2), np.array([[0, -1], [1, 0]]))
    step = expm((1j * k0 * delta - q * J) * pitch / 8)                  # turns is a multiple of 1/8: rotated back below
    count = int(round(turns * 8))
    P = np.linalg.matrix_power(expm(q * J * pitch / 8), count) @ np.linalg.matrix_power(step, count)
    Fp, Fm = (np.array([[s, 0], [0, 1], [0, -s * ambient], [ambient, 0]], complex) for s in (1, -1))
    x = np.linalg.solve(np.hstack([P @ Fm, -Fp]), -P @ Fp)
    return x[:2], x[2:]


def cholesteric(slices_per_turn, turns=8, n_o=1.5, n_e=1.7, pitch=350.0, lam=560.0, ambient=1.6):
    phase = 2 * np.pi * (np.arange(int(slices_per_turn * turns)) + 0.5) / slices_per_turn
    media = [ambient] + [Medium.uniaxial(n_o, n_e, tilt=np.pi / 2, azimuth=a) for a in phase] + [ambient]
    d = [inf] + [pitch / slices_per_turn] * phase.size + [inf]
    return solve_anisotropic_films(media, d, lam)


def closed_forms():
    rows = []
    no, ne, n0 = 1.658, 1.486, 1.0
    th = np.linspace(0, 1.5, 40)
    s = solve_anisotropic_films([n0, Medium.uniaxial(no, ne)], [inf, inf], 600.0, th)
    # H_y admittance of the extraordinary wave: n_o n_e / sqrt(n_e^2 - n0^2 sin^2)
    root = np.sqrt(ne**2 - (n0 * np.sin(th)) ** 2)
    rp = (no * ne * np.cos(th) - n0 * root) / (no * ne * np.cos(th) + n0 * root)
    cs = np.sqrt(no**2 - (n0 * np.sin(th)) ** 2)
    rs = (n0 * np.cos(th) - cs) / (n0 * np.cos(th) + cs)
    rows.append(row("calcite surface, axis along the normal, 0-86 deg: Lekner", "max |r_p, r_s - closed form|",
                    _worst(s.r_ps[:, 0, 0] - rp, s.r_ps[:, 1, 1] - rs), 1e-13))
    n1, n2, d = 1.54, 1.55, 12345.0
    s = solve_anisotropic_films([1.0, Medium.uniaxial(n1, n2, tilt=np.pi / 2), 1.0], [inf, d, inf], 589.0)
    slab = lambda n: 4 * n / ((1 + n) ** 2 * np.exp(-2j * np.pi * n * d / 589) - (1 - n) ** 2 * np.exp(2j * np.pi * n * d / 589))  # noqa: E731
    rows.append(row("quartz plate, axis in the plane, normal incidence", "max |t_x, t_y - Airy(n_e), Airy(n_o)|",
                    _worst(s.t_ps[0, 0] - slab(n2), s.t_ps[1, 1] - slab(n1)), 2e-12))
    n, g, d = 2.2, 0.01, 5000.0
    s = solve_anisotropic_films([1.0, Medium.gyrotropic(n, [0, 0, g]), 1.0], [inf, d, inf], 1000.0)
    slab = lambda n: 4 * n / ((1 + n) ** 2 * np.exp(-2j * np.pi * n * d / 1000) - (1 - n) ** 2 * np.exp(2j * np.pi * n * d / 1000))  # noqa: E731
    rows.append(row("Faraday medium (n = 2.2, g = 0.01), 5 um, normal incidence", "max |t_+, t_- - Airy(sqrt(n^2 +- g))|",
                    _worst(s.t[0, 0] - slab(np.sqrt(n * n + g)), s.t[1, 1] - slab(np.sqrt(n * n - g))), 1e-12))
    eps, chi = 3.0, 0.4
    s = solve_anisotropic_films([1.0, Medium(eps, 1.0, chi, chi)], [inf, inf], 600.0)
    # normal incidence on D = eps E + chi H, B = chi E + H: waves H = Y_+- E rotated by the angle asin(chi / n)
    n, sine = np.sqrt(eps), chi / np.sqrt(eps)
    cosine = np.sqrt(1 - sine**2)
    co = (1 - n * n) / (1 + n * n + 2 * n * cosine)
    cross = 2 * n * sine / (1 + n * n + 2 * n * cosine)
    rows.append(row("Tellegen half-space (eps = 3, chi = 0.4), normal incidence", "max |abs r_pp, r_sp - closed form|",
                    _worst(abs(s.r_ps[0, 0]) - abs(co), abs(s.r_ps[1, 0]) - cross, abs(s.r_ps[0, 1]) - cross), 1e-14))
    r, t = _helix(1.5, 1.7, 350.0, 8, 560.0, 1.6)
    errors = []
    for slices in (32, 64, 128):
        s = cholesteric(slices)
        errors.append(_worst(s.R_ps - np.sum(np.abs(r) ** 2, 0), s.T_ps - np.sum(np.abs(t) ** 2, 0)))
    s = [cholesteric(k) for k in (64, 128)]
    R = np.sum(np.abs(r) ** 2, 0)
    extrapolated = (4 * s[1].R_ps - s[0].R_ps) / 3
    rows += [row("cholesteric helix, 8 turns, in its reflection band: 32 to 64 to 128 slices a turn", "error ratio per doubling (2nd order: 4)",
                 min(errors[0] / errors[1], errors[1] / errors[2]), 3.9, ">"),
             row("the same, extrapolated from 64 and 128 slices", "max |R_p, R_s - de Vries' continuous helix|", _worst(extrapolated - R), 1e-6),
             row("the same", "circular selectivity: |R_+ - R_-|", abs(float(s[1].R[0] - s[1].R[1])), 0.9, ">")]
    return rows


# ---------------------------------------------------------------- 4. conservation laws

def conservation():
    rng = np.random.default_rng(11)
    energy = volume = onsager = 0.0
    broken = inf
    for _ in range(12):
        X = rng.uniform(-0.2, 0.2, (3, 3))
        chi, g = rng.uniform(-0.2, 0.2), rng.uniform(-0.3, 0.3, 3)
        crystal = _random_medium(rng, "biaxial")
        lossless = Medium(crystal.eps + Medium.gyrotropic(1.0, g).eps - np.eye(3), 1.2, chi + 1j * X, chi - 1j * X.T)
        d = [inf, *rng.uniform(20, 400, 2), inf]
        angle, azimuth = rng.uniform(0, 1.4), rng.uniform(0, 6)
        s = solve_anisotropic_films([1.0, lossless, _random_medium(rng, "biaxial"), _random_medium(rng, "biaxial")], d, 500.0, angle, azimuth)
        energy = max(energy, _worst(s.reflectance_kernel + s.transmittance_kernel - np.eye(2)))
        media = [1.0, _random_medium(rng, "absorbing biaxial"), _random_medium(rng, "bianisotropic"), 1.5]
        s = solve_anisotropic_films(media, d, 500.0, angle, azimuth)
        jones = np.array([0.6, 0.8j])
        x, w = np.polynomial.legendre.leggauss(40)
        for j in (1, 2):
            z0 = sum(d[1:j])
            H = media[j].tensor
            H = (H - H.conj().T) / 2j
            total = 0.0
            for xi, wi in zip(x, w):
                F = np.concatenate(s.field(z0 + d[j] * (xi + 1) / 2, jones))
                total += wi / 2 * d[j] * np.real(F.conj() @ H @ F)
            volume = max(volume, abs(2 * np.pi / 500.0 * total / np.cos(angle) - s.absorption(jones)[j - 1]))
        # reciprocity: the transposed media (g -> -g), entered from below, exchange input and output
        up = [1.0, Medium.gyrotropic(0.4 + 1.5j, g), _random_medium(rng, "absorbing biaxial"), 1.0]
        flip = np.diag([-1.0, 1.0, -1.0])                                            # turn about y: the wave runs back
        base = solve_anisotropic_films(up, d, 500.0, angle).t_ps
        for sign in (1, -1):
            turned = [1.0, up[2].rotated(flip), Medium.gyrotropic(0.4 + 1.5j, -sign * g).rotated(flip), 1.0]
            back = solve_anisotropic_films(turned, [inf, d[2], d[1], inf], 500.0, angle).t_ps
            # turned about y, the reversed wave runs along +x again; its e1 = y x k_hat is the opposite of the first one's
            mismatch = _worst(base - flip[:2, :2] @ back.T @ flip[:2, :2])
            if sign == 1:
                onsager = max(onsager, mismatch)
            else:
                broken = min(broken, mismatch)
    return [
        row("12 lossless stacks of gyrotropic, chiral, Tellegen and biaxial media on a biaxial crystal", "max |K_R + K_T - 1|", energy, 2e-12),
        row("12 absorbing anisotropic magnetoelectric stacks", "max |layer absorption (flux) - volume dissipation|", volume, 1e-11),
        row("gyrotropic metal and absorbing crystal, 12 stacks", "max |t(g) - D t_reversed(-g)^T D|, D = diag(-1, 1)", onsager, 1e-12),
        row("the same without reversing the magnetization", "min |t(g) - t_reversed(g)^T| (nonreciprocal; the reciprocal error is at rounding)", broken, 1e-6, ">"),
    ]


# ---------------------------------------------------------------- 5. degenerate points

def degenerate():
    rows = []
    media = [1.5, Medium.uniaxial(1.0, 1.2, tilt=np.pi / 2), 1.5]
    angle = np.arcsin(1 / 1.5)
    r, K_T, _ = mp_solve([m if isinstance(m, Medium) else Medium.isotropic(m) for m in media], [inf, 300.0, inf], 550.0, angle, 0.0)
    s = solve_anisotropic_films(media, [inf, 300.0, inf], 550.0, angle)
    rows.append(row("crystal film at the critical angle of its ordinary wave: 40-digit transfer matrix", "max |r_ps, K_T - reference|",
                    _worst(r - s.r_ps, K_T - s.transmittance_kernel), 1e-12))
    n1, n2, n3 = 1.5, 1.6, 1.8
    axis = np.arctan(np.sqrt((n1**-2 - n2**-2) / (n2**-2 - n3**-2)))                 # optic axis from crystal axis 3, in the 1-3 plane
    for name, loss in (("light along an optic axis of a biaxial film", 0.0), ("the same near the singular axis of an absorbing one", 0.02)):
        media = [1.0, Medium(Medium.biaxial(n1, n2, n3, tilt=axis).eps + 1j * np.diag([0, loss, 0])), 1.5]
        r, K_T, _ = mp_solve([m if isinstance(m, Medium) else Medium.isotropic(m) for m in media], [inf, 700.0, inf], 550.0, 0.0, 0.0)
        s = solve_anisotropic_films(media, [inf, 700.0, inf], 550.0)
        rows.append(row(name + ": 40-digit transfer matrix", "max |r_ps, K_T - reference|", _worst(r - s.r_ps, K_T - s.transmittance_kernel), 1e-12))
    s = solve_anisotropic_films([1.0, Medium.uniaxial(0.2 + 3j, 0.4 + 2j, tilt=0.5), 1.5], [inf, 1e5, inf], 550.0, 0.7, 0.3)
    rows.append(row("100 um of anisotropic metal", "T (finite, no overflow)", float(np.max(s.T)), 1e-30, "<"))
    return rows


# ---------------------------------------------------------------- 6. pyElli

def pyelli():
    import elli
    from scipy.spatial.transform import Rotation

    worst = 0.0
    for indices, tilt, azimuth, angle in (((1.5, 1.5, 1.8), 0.6, 0.9, 50.0), ((1.5, 1.65, 1.9), 1.1, 0.4, 65.0), ((2.3, 1.7, 1.4), 0.3, 2.0, 30.0)):
        crystal = elli.BiaxialMaterial(*(elli.Cauchy(v) for v in indices))
        turn = Rotation.from_euler("yz", [tilt, azimuth]).as_matrix()
        crystal.set_rotation(turn)
        air, glass = elli.IsotropicMaterial(elli.Cauchy(1.0)), elli.IsotropicMaterial(elli.Cauchy(1.52))
        result = elli.Structure(air, [elli.Layer(crystal, 180.0)], glass).evaluate(np.array([600.0]), angle, solver=elli.Solver4x4)
        s = solve_anisotropic_films([1.0, Medium.biaxial(*indices, tilt=tilt, azimuth=azimuth), 1.52], [inf, 180.0, inf], 600.0, angle * DEG)
        theirs = np.array([[result.R_pp, result.R_ps], [result.R_sp, result.R_ss]], float).reshape(2, 2)
        worst = max(worst, _worst(np.abs(s.r_ps) ** 2 - theirs))
    return [row("three tilted uniaxial and biaxial films on glass, 30-65 deg: pyElli's Berreman solver", "max |R_pp, R_ps, R_sp, R_ss - pyElli|", worst, 1e-10)]


def pymoosh():
    """Complex r and t. PyMoosh's reflected p has the opposite sign, and its exit medium takes the angle of incidence
    unrefracted, so both half-spaces are the same here."""
    import contextlib
    import io

    from PyMoosh.anisotropic import AniMaterial, AniStructure, coefficients_ani, rotate_permittivity

    worst = 0.0
    for indices, axis, turn, angle in (((1.5, 1.5, 1.8), [0, 1, 0], 0.6, 50.0), ((1.5, 1.65, 1.9), [0, 0, 1], 0.7, 50.0),
                                       ((1.5, 1.65, 1.9), [1, 2, 0.5], 0.8, 23.0), ((1.5, 1.65 + 0.02j, 1.9 + 0.05j), [1, 2, 0.5], 0.8, 23.0)):
        eps = [complex(v) ** 2 for v in indices]
        with contextlib.redirect_stdout(io.StringIO()):
            stack = AniStructure([1.69, AniMaterial(eps)], [0, 1, 0], [0.0, 180.0, 0.0], [0.0, turn, 0.0], ["z", np.array(axis), "z"], verbose=False)
            c = np.reshape(coefficients_ani(stack, 600.0, angle * DEG), (2, 2, 2))
        s = solve_anisotropic_films([1.3, Medium(rotate_permittivity(np.diag(eps), turn, np.array(axis))), 1.3], [inf, 180.0, inf], 600.0, angle * DEG)
        worst = max(worst, _worst(s.t_ps - c[0], s.r_ps - np.array([[-1], [1]]) * c[1]))
    return [row("four tilted crystals, one absorbing, between equal media: PyMoosh's Berreman solver", "max |r, t - PyMoosh|", worst, 1e-10)]


CHECKS = (limits, extended_precision, closed_forms, conservation, degenerate, pyelli, pymoosh)

if __name__ == "__main__":
    rows = []
    for check in CHECKS:
        try:
            rows += check()
        except ImportError as error:
            print(f"skipped {check.__name__}: {error}", file=sys.stderr)
    report("Films of general media: limits, extended precision, closed forms, conservation laws and pyElli",
           "Generated by `python benchmarks/anisotropic_checks.py`; `tests/test_anisotropic.py` asserts every row "
           "(the pyElli row is absent when pyElli is not installed).", rows)
