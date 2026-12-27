"""Film emitters against an independent Sommerfeld reference, the image dipole and smuthi (benchmarks/MATRIX.md).

    python benchmarks/emitter_references.py        # prints a Markdown report (EMITTER_REFERENCES.md)

**Sommerfeld reference.** Written without ``pystratify``: the decay rates of a dipole at height d above
a stack are the classical integrals over s = k_rho / k_1 (Chance, Prock & Silbey, Adv. Chem. Phys. 37,
1 (1978); in the form of Novotny & Hecht, Principles of Nano-Optics, ch. 10), s_z = sqrt(1 - s^2):

    perpendicular  1 + (3/2) Re  int  s^3 / s_z  r_p                e^{2 i k_1 d s_z} ds
    parallel       1 + (3/4) Re  int  s   / s_z  (r_s - s_z^2 r_p)  e^{2 i k_1 d s_z} ds

r_p is the ratio of the magnetic fields (+1 at a perfect electric conductor, where r_s = -1); the
stack's r_s, r_p come from Parratt's recursion. A magnetic dipole in nonmagnetic media exchanges r_s
and r_p. s = sin(theta) and s = cosh(t) remove the 1/s_z singularity.

**Image dipole.** At a perfect mirror the reference must reduce to an image dipole at x = 2 k_1 d
(Drexhage; Chance, Prock & Silbey): perpendicular 1 + 3 [sin x / x^3 - cos x / x^2], parallel
1 - 3/2 [sin x / x + cos x / x^2 - sin x / x^3].

**smuthi** (Egel et al., T-matrix code with its own Sommerfeld contour): ``DipoleSource.dissipated_power``
over the homogeneous-medium power. It integrates through lossless guides, where the plain quadrature
above cannot: their poles lie on the real axis. Optional; it builds only on Python <= 3.10 with
NumPy < 2 (``numpy.distutils``), a Fortran compiler and an OpenMP-capable C compiler, e.g. on macOS
``CC=gcc-16 LDSHARED="gcc-16 -bundle -undefined dynamic_lookup" pip install --no-build-isolation smuthi``.
Its contour resolution sets its accuracy (~1e-6 here); its field chunks are sized from a memory
budget, so a very fine resolution or a source closer than ~30 nm can exhaust it.

**Guided-mode continuity.** A lossless guide is the limit of a weakly absorbing one, so the rates of a
source outside the guide must be continuous as the core's k -> 0. Before 0.10.3 they were not: from an
exterior half-space ``FilmSource.guided_poles`` found no poles and the guided power was dropped.

**Leaky and weakly damped modes.** A guide on a low-index buffer on a high-index substrate has no
guided mode: every mode leaks through the buffer, the more slowly the thicker it is, and is a resonance
of half width 1e-4 (300 nm of buffer here) to below 1e-26 (2000 nm) in k_rho / k_source. A mode damped
by a weak absorption is the same object. Through 1.0.0 a resonance narrower than about 1e-9 exhausted
the evaluation budget and, narrower still, was stepped over: its power was dropped and the result still
reported convergence. The total fell from 0.87 to 0.17 for a dipole in the guide once the buffer reached
2000 nm, and likewise for a core absorption k = 1e-10.
Four checks, each blind to a different part of the repair: the Sommerfeld reference with breakpoints
around each resonance, as long as it can resolve them; smuthi, whose deflected contour does not see
how narrow they are; PyStratify's own deformed contour (``AnisotropicFilmSource``, another
integration of the same total) for a source inside the guide; and the limit k -> 0 of a guide with an
absorbing skin, whose absorbed power must become the lossless guide's guided power.

**Modes that do not oscillate where the source is.** Through 1.0.0 the guided modes were searched as zeros
of 1 - r_up r_down at the source plane (from an exterior: in the layer of the highest index), by the
phase of that product. In a layer where a mode is evanescent the product is real and has no phase to
follow, so a dipole in a low-index layer of a lossless Bragg stack, or in a spacer beside a guide, lost
every guided mode (a total of 1.04 instead of 2.06 in the first low-index layer of the stack below), and
a dipole outside a stack with two guides lost the modes of the lower-index one, all with ``converged``
true. The cases of ``INSIDE`` are checked against the deformed contour, those in the Bragg stack against
smuthi as well.

**Modes closer than the search grid.** Identical guides a gap apart carry their modes in pairs (triples for
three guides) whose splitting falls exponentially with the gap: 2e-3 in k_rho / k_source at 500 nm for the
guides of ``identical_guides``, 1e-6 at 1200 nm and 1e-9 at 2000 nm. From the
layer of one guide r_up r_down then passes 1 two or three times between two points of the search grid, and
through 1.0.0 the pair was lost or half found: a dipole 30 nm above two guides 500 nm apart was 8 % off with
``converged`` true, and further apart the rates were wrong by up to a factor of ten, mostly flagged. The
lossless modes are now counted by the nodes of the field (Sturm's theorem), which no spacing escapes, and the
residues of a group are fitted together; with a weak absorption or a leak the zeros of the stack's
characteristic function are counted around every mode found. ``PAIRED`` is checked against the deformed
contour, and the guides with weakly absorbing cores against the lossless ones.

**The branch point of a layer.** r_up r_down taken in a layer is 1 where the wave runs along that layer,
with no field behind it. A weak absorption in the layer puts that point just off the real axis, where it
looked like a damped mode at a branch point; ``GRAZING`` is checked against the deformed contour.
"""

from __future__ import annotations

import contextlib
import io
import sys
import warnings
from pathlib import Path

import numpy as np
from numpy import inf
from scipy.integrate import quad

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pystratify as ps  # noqa: E402

WAVELENGTH = 633.0
SILVER = 0.056 + 4.28j  # a silver-like index at 633 nm; any lossy metal serves

# name -> (indices from the source's half-space down, thicknesses in nm); no lossless guide
STACKS = {
    "air above glass": ([1.0, 1.52], [inf, inf]),
    "glass above air (total internal reflection)": ([1.52, 1.0], [inf, inf]),
    "air above 60 nm silver on glass": ([1.0, SILVER, 1.52], [inf, 60.0, inf]),
    "air above an absorbing 100 nm film on glass": ([1.0, 2.0 + 0.3j, 1.52], [inf, 100.0, inf]),
    "air above silver, a lossy film and glass": ([1.0, SILVER, 1.8 + 0.05j, 1.52], [inf, 30.0, 80.0, inf]),
}
HEIGHTS = (10.0, 50.0, 300.0)

# lossless guides: two TE/TM modes in 200 nm TiO2, a single-mode SiN film
GUIDES = {
    "air above 200 nm TiO2 on glass": ([1.0, 2.3, 1.52], [inf, 200.0, inf]),
    "air above 150 nm SiN on SiO2": ([1.0, 1.99, 1.444], [inf, 150.0, inf]),
}
GUIDE_HEIGHTS = (30.0, 100.0)

# a guide (200 nm, n = 2) on a silica-like buffer on a high-index substrate, by buffer thickness in nm
LEAKY_BUFFERS = (300.0, 500.0, 1000.0, 2000.0)
SOMMERFELD_BUFFERS = (300.0, 500.0)  # wider than 1e-7: narrower, the plain quadrature of the reference fails
CONTOUR_BUFFERS = (300.0, 2000.0, 4000.0)  # between them the contour code's own escape integrals exceed their budget
LEAKY_HEIGHT = 100.0  # closer, smuthi's layer matrices overflow on the thick buffers
SKINS = (1e-7, 1e-10, 1e-13)


def leaky_guide(buffer):
    return [1.0, 2.0, 1.45, 3.5], [inf, 200.0, buffer, inf]


# lossless stacks whose guided modes are evanescent in the source layer, or live in another layer than the
# one of the highest index: name -> (indices, thicknesses, source layer, depth below its upper face in nm;
# layer 0 with a negative depth is a source above the stack)
BRAGG = ([1.0] + [2.3, 1.46] * 4 + [1.52], [inf] + [70.0, 108.0] * 4 + [inf])
TWO_GUIDES = ([1.0, 2.0, 1.45, 2.3, 1.45], [inf, 200.0, 1500.0, 150.0, inf])
INSIDE = {
    "Bragg stack, in its first high-index layer": (*BRAGG, 1, 26.0),
    "Bragg stack, in its first low-index layer": (*BRAGG, 2, 40.0),
    "Bragg stack, in its last low-index layer": (*BRAGG, 8, 40.0),
    "guide with a spacer of the substrate's index, in the spacer": ([1.0, 2.0, 1.45, 1.45], [inf, 200.0, 2000.0, inf], 2, 50.0),
    "two guides 1500 nm apart, in the gap": (*TWO_GUIDES, 2, 100.0),
    "two guides 1500 nm apart, above the lower-index one": (*TWO_GUIDES, 0, -30.0),
}
SMUTHI_INSIDE = tuple(name for name in INSIDE if name.startswith("Bragg"))  # smuthi overflows across the thick gaps


def identical_guides(gap, count=2, k=0.0):
    """``count`` guides (200 nm of n = 2 + ik) in n = 1.45, ``gap`` nm from one to the next."""
    core = 2.0 + 1j * k if k else 2.0
    return [1.45] + [core, 1.45] * count, [inf] + [200.0, gap] * (count - 1) + [200.0, inf]


# modes in pairs or triples closer than the search grid: name -> (indices, thicknesses, source layer, depth)
PAIRED = {
    "two identical guides 500 nm apart, above them": (*identical_guides(500.0), 0, -30.0),
    "two identical guides 800 nm apart, in a guide": (*identical_guides(800.0), 1, 80.0),
    "two identical guides 3000 nm apart, in the gap": (*identical_guides(3000.0), 2, 1500.0),
    "three identical guides 1200 nm apart, in the middle one": (*identical_guides(1200.0, 3), 3, 80.0),
}
PAIRED_GAPS = (800.0, 2000.0)  # the modes of a pair 1e-4 and 1e-9 apart
PAIRED_LOSS = (1e-6, 1e-9, 1e-12)

# a weakly absorbing layer of an index below the source's: r_up r_down in it is 1 at its own branch point
GRAZING = {
    "weakly absorbing film (k = 1e-7) between half-spaces of a higher index": ([3.5, 2.0 + 1e-7j, 3.5], [inf, 280.0, inf], 0, -195.0),
    "the same film on an absorbing layer": ([3.5, 2.0 + 1e-7j, 1.7 + 0.04j, 3.5], [inf, 280.0, 730.0, inf], 0, -195.0),
}


def parratt(n, d, s, k0):
    """r_s, r_p of the stack below the source medium n[0], at s = k_rho / (n[0] k0)."""
    eps = np.asarray(n, complex) ** 2
    kz = k0 * np.sqrt(eps - eps[0] * s ** 2 + 0j)
    kz = np.where(kz.imag < 0, -kz, kz)
    result = []
    for p in (False, True):
        def interface(i, j):
            a, b = (eps[j] * kz[i], eps[i] * kz[j]) if p else (kz[i], kz[j])
            return (a - b) / (a + b)

        r = interface(len(n) - 2, len(n) - 1)
        for j in range(len(n) - 3, -1, -1):
            phase = np.exp(2j * kz[j + 1] * d[j + 1])
            r = (interface(j, j + 1) + r * phase) / (1 + interface(j, j + 1) * r * phase)
        result.append(r)
    return result


def reference_rates(n, d, height, dipole="electric", mirror=False, poles=()):
    """(perpendicular, parallel) rates of a dipole at ``height`` above the stack n[1:], d[1:].

    ``poles`` (effective indices) become quadrature breakpoints; they must be off the real axis. One
    given as n_eff + i w, w its half width, adds breakpoints at n_eff +- w 8^k: a resonance narrower
    than the first panels of the quadrature is otherwise stepped over.
    """
    k0 = 2 * np.pi / WAVELENGTH
    x = 2 * n[0].real * k0 * height

    def coefficients(s):
        rs, rp = (-1.0, 1.0) if mirror else parratt(n, d, s, k0)
        return (rp, rs) if dipole == "magnetic" else (rs, rp)

    def propagating(theta, which):
        s, sz = np.sin(theta), np.cos(theta)
        rs, rp = coefficients(s)
        value = s ** 3 * rp if which == 0 else s * (rs - sz ** 2 * rp)
        return (value * np.exp(1j * x * sz)).real

    def evanescent(t, which):
        s, sinh = np.cosh(t), np.sinh(t)
        rs, rp = coefficients(s)
        value = s ** 3 * rp if which == 0 else s * (rs + sinh ** 2 * rp)
        return value.imag * np.exp(-x * sinh)

    top = np.arcsinh(60 / x)  # e^{-x sinh t} < 1e-26 beyond
    breaks = []
    for pole in poles:
        centre, width = float(np.real(pole)), float(np.imag(pole))
        near = [centre] + [centre + sign * width * 8 ** k for sign in (-1, 1) for k in range(40)
                           if 0 < width * 8 ** k < 0.05]
        breaks += [np.arccosh(v / n[0].real) for v in near if v > n[0].real]
    plasmon = abs(np.sqrt(n[1] ** 2 / (n[1] ** 2 + n[0] ** 2)))  # a surface plasmon on the first interface
    if not mirror and plasmon > 1:
        breaks.append(np.arccosh(plasmon))
    edges = [0.0, *sorted(b for b in breaks if b < top), top]
    rates = []
    for which, scale in ((0, 1.5), (1, 0.75)):
        inner = quad(propagating, 0, np.pi / 2, args=(which,), epsabs=1e-13, epsrel=1e-12, limit=400)[0]
        outer = sum(quad(evanescent, a, b, args=(which,), epsabs=1e-13, epsrel=1e-12, limit=800)[0]
                    for a, b in zip(edges[:-1], edges[1:]))
        rates.append(1 + scale * (inner + outer))
    return np.array(rates)


def image_dipole(x):
    perpendicular = 1 + 3 * (np.sin(x) / x ** 3 - np.cos(x) / x ** 2)
    parallel = 1 - 1.5 * (np.sin(x) / x + np.cos(x) / x ** 2 - np.sin(x) / x ** 3)
    return np.array([perpendicular, parallel])


def stratify_rates(n, d, height, dipole="electric", below=False, tolerance=1e-10):
    """PyStratify's (perpendicular, parallel) totals; ``below`` puts the source in the last half-space.

    Next to a lossless guide's poles the integration reaches ~1e-8, so guides use ``tolerance=1e-8``.
    """
    layer, position = (len(n) - 1, height) if below else (0, -height)
    problem = ps.Problem("films", d, n, WAVELENGTH, ps.PointDipole(position, dipole, layer=layer), tolerance=tolerance)
    out = ps.solve_problem(problem)
    if not out["diagnostics"]["converged"]:
        raise ArithmeticError(f"PyStratify did not converge: {out['diagnostics']}")
    return out["total"][:2]


def smuthi_rates(n, d, height, resolution=2e-3, layer=0):
    """smuthi's (perpendicular, parallel) rates, source in n[0] at ``height`` above the stack, or in the finite
    layer ``layer`` at the depth ``height`` below its upper face."""
    stdout = sys.stdout
    with contextlib.redirect_stdout(io.StringIO()):
        import smuthi.fields as fields
        import smuthi.initial_field as initial
        import smuthi.layers as layers
    sys.stdout = stdout  # importing smuthi replaces the stream it was given
    bottom_up = list(n[::-1])
    thicknesses = [0.0] + list(d[1:-1][::-1]) + [0.0]
    system = layers.LayerSystem(thicknesses=thicknesses, refractive_indices=bottom_up)
    gap = height if layer == 0 else min(height, d[layer] - height)
    x = 2 * 2 * np.pi / WAVELENGTH * n[layer].real * gap
    neff_max = min(40.0, n[layer].real * np.sqrt(1 + (40 / x) ** 2) + max(abs(np.asarray(n))))
    kpar = fields.reasonable_Sommerfeld_kpar_contour(WAVELENGTH, layer_refractive_indices=bottom_up,
                                                     neff_resolution=resolution, neff_max=neff_max)
    rates = []
    for moment in ([0, 0, 1], [1, 0, 0]):
        # a dipole couples to azimuthal orders |m| <= 1, so 24 angles integrate exactly
        z = sum(thicknesses) + height if layer == 0 else sum(d[layer:-1]) - height  # z = 0 at the lowest interface
        source = initial.DipoleSource(WAVELENGTH, moment, [0, 0, z], k_parallel_array=kpar,
                                      azimuthal_angles_array=np.linspace(0, 2 * np.pi, 25))
        with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            power = float(np.squeeze(source.dissipated_power([], system, show_progress=False)))
            free = float(np.squeeze(source.dissipated_power_homogeneous_background(system)))
        rates.append(power / free)
    return np.array(rates)


def guide_with_loss(n, k):
    return [n[0]] + [v + 1j * k for v in n[1:-1]] + [n[-1]]


def weakly_absorbing_guide(n, d, height, k=1e-3):
    """PyStratify and the Sommerfeld reference on a guide with core loss k; its quasi-poles are breakpoints."""
    from pystratify.planar_emission import FilmSource

    core = 1 + int(np.argmax(np.real(n[1:-1])))
    poles = np.array(FilmSource(n, d, WAVELENGTH, core, d[core] / 2).guided_poles()) * n[core]
    absorbing = guide_with_loss(n, k)
    return stratify_rates(absorbing, d, height), reference_rates(absorbing, d, height, poles=poles)


def film_rates(n, d, layer, depth, dipole="electric", tolerance=1e-8):
    """``FilmSource.rates`` (every channel), refused unless it reports convergence."""
    from pystratify.planar_emission import FilmSource

    rates = FilmSource(n, d, WAVELENGTH, layer, depth, dipole).rates(tolerance)
    if not rates.converged:
        raise ArithmeticError(f"PyStratify did not converge: error {rates.error}, balance {rates.balance_error}")
    return rates


def leaky_guide_reference(buffer, height, dipole="electric"):
    """PyStratify and the Sommerfeld reference above a leaky guide; its resonances are breakpoints."""
    n, d = leaky_guide(buffer)
    rates = film_rates(n, d, 0, -height, dipole, 1e-9)
    return rates.total, reference_rates(n, d, height, dipole, poles=[pole * n[0] for pole in rates.resonances])


def leaky_guide_contour(buffer, depth=80.0):
    """Total rates of a dipole inside the leaky guide: ``FilmSource`` and the deformed contour."""
    n, d = leaky_guide(buffer)
    contour = ps.AnisotropicFilmSource(n, d, WAVELENGTH, 1, depth).rates(1e-8)
    if not contour.converged:
        raise ArithmeticError("the deformed contour did not converge")
    return film_rates(n, d, 1, depth).total, np.array([contour.rate((0, 0, 1)).real, contour.rate((1, 0, 0)).real])


def inside_contour(n, d, layer, depth):
    """Total rates of a dipole in ``layer`` at ``depth``: ``FilmSource`` and the deformed contour."""
    contour = ps.AnisotropicFilmSource(n, d, WAVELENGTH, layer, depth).rates(1e-8)
    if not contour.converged:
        raise ArithmeticError("the deformed contour did not converge")
    return (film_rates(n, d, layer, depth).total,
            np.array([contour.rate((0, 0, 1)).real, contour.rate((1, 0, 0)).real]))


def guide_with_skin(n, d, k, fraction=0.2):
    """The guide with the lowest ``fraction`` of its core absorbing (k), and the source 40% into the core."""
    core = 1 + int(np.argmax(np.real(n[1:-1])))
    layers = list(n[:core + 1]) + [n[core] + 1j * k] + list(n[core + 1:])
    thicknesses = list(d[:core]) + [(1 - fraction) * d[core], fraction * d[core]] + list(d[core + 1:])
    return layers, thicknesses, core, 0.4 * d[core]


def lossless_limit_inside(n, d, k):
    """Rates of a dipole inside a lossless guide, and inside the same guide with an absorbing skin."""
    absorbing, thicknesses, core, depth = guide_with_skin(n, d, k)
    return film_rates(n, d, core, depth), film_rates(absorbing, thicknesses, core, depth)


def paired_lossless_limit(gap, k, layer, depth):
    """Rates at two identical lossless guides, and at the same guides with the core extinction k."""
    return film_rates(*identical_guides(gap), layer, depth), film_rates(*identical_guides(gap, k=k), layer, depth)


def compare(smuthi=True):
    """Worst relative difference per (case, reference)."""
    worst = {}

    def record(name, reference, value):
        value = float(value) if np.isfinite(value) else np.inf
        worst[(name, reference)] = max(worst.get((name, reference), 0.0), value)

    for x in (0.3, 1.0, 2.5, 7.0, 20.0):
        height = x * WAVELENGTH / (4 * np.pi)
        record("perfect mirror, electric", "image dipole",
               np.max(np.abs(reference_rates([1.0, 1.0], [inf, inf], height, mirror=True) - image_dipole(x))))
        record("perfect mirror, magnetic", "image dipole",
               np.max(np.abs(reference_rates([1.0, 1.0], [inf, inf], height, "magnetic", mirror=True)
                             - (2 - image_dipole(x)))))
    for name, (n, d) in STACKS.items():
        for height in HEIGHTS:
            for dipole in ("electric", "magnetic"):
                ours, theirs = stratify_rates(n, d, height, dipole), reference_rates(n, d, height, dipole)
                record(name, "Sommerfeld", np.max(np.abs(ours / theirs - 1)))
    for name, (n, d) in GUIDES.items():
        for height in GUIDE_HEIGHTS:
            for dipole in ("electric", "magnetic"):
                for below in (False, True):
                    lossless = stratify_rates(n, d, height, dipole, below, 1e-8)
                    absorbing = stratify_rates(guide_with_loss(n, 1e-7), d, height, dipole, below, 1e-8)
                    record(name, "continuity, core k = 1e-7", np.max(np.abs(lossless / absorbing - 1)))
            ours, theirs = weakly_absorbing_guide(n, d, height)
            record(name, "Sommerfeld, core k = 1e-3", np.max(np.abs(ours / theirs - 1)))
            if smuthi:
                ours = stratify_rates(n, d, height, tolerance=1e-8)
                record(name, "smuthi", np.max(np.abs(ours / smuthi_rates(n, d, height) - 1)))
        for k in SKINS:
            lossless, absorbing = lossless_limit_inside(n, d, k)
            difference = max(np.max(np.abs(absorbing.total - lossless.total)),
                             np.max(np.abs(absorbing.absorbed - lossless.guided)))
            record(name, f"inside, skin k = {k:.0e}", difference)
    for gap in PAIRED_GAPS:
        for k in PAIRED_LOSS:
            for layer, depth in ((0, -30.0), (2, gap / 2)):
                lossless, absorbing = paired_lossless_limit(gap, k, layer, depth)
                difference = max(np.max(np.abs(absorbing.total - lossless.total)),
                                 np.max(np.abs(absorbing.absorbed - lossless.guided)))
                record(f"two identical guides {gap:g} nm apart, above and in the gap", f"lossless limit, core k = {k:.0e}", difference)
    for name, (n, d, layer, depth) in {**INSIDE, **PAIRED, **GRAZING}.items():
        ours, theirs = inside_contour(n, d, layer, depth)
        record(name, "deformed contour, inside", np.max(np.abs(ours / theirs - 1)))
        if smuthi and name in SMUTHI_INSIDE:
            theirs = smuthi_rates(n, d, abs(depth), layer=layer)
            record(name, "smuthi", np.max(np.abs(ours / theirs - 1)))
    for buffer in sorted({*LEAKY_BUFFERS, *CONTOUR_BUFFERS}):
        name = f"leaky guide, {buffer:g} nm buffer"
        if buffer in SOMMERFELD_BUFFERS:
            for height in GUIDE_HEIGHTS:
                for dipole in ("electric", "magnetic"):
                    ours, theirs = leaky_guide_reference(buffer, height, dipole)
                    record(name, "Sommerfeld", np.max(np.abs(ours / theirs - 1)))
        if buffer in CONTOUR_BUFFERS:
            ours, theirs = leaky_guide_contour(buffer)
            record(name, "deformed contour, inside", np.max(np.abs(ours / theirs - 1)))
        if smuthi and buffer in LEAKY_BUFFERS:
            n, d = leaky_guide(buffer)
            ours = film_rates(n, d, 0, -LEAKY_HEIGHT).total
            record(name, "smuthi", np.max(np.abs(ours / smuthi_rates(n, d, LEAKY_HEIGHT) - 1)))
    return worst


def report(worst):
    print("# PyStratify film emitters against independent references\n")
    print("Generated by `python benchmarks/emitter_references.py`. Worst relative difference of the")
    print("perpendicular and parallel total rates over electric and magnetic dipoles and heights "
          f"{', '.join(f'{h:g}' for h in HEIGHTS)} nm")
    print(f"(guides: {', '.join(f'{h:g}' for h in GUIDE_HEIGHTS)} nm, sources above and below; smuthi: electric,")
    print("above). The image-dipole rows check the Sommerfeld reference itself (absolute difference).\n")
    print("Leaky guide: 200 nm of n = 2 on a buffer of n = 1.45 on n = 3.5, whose modes leak through the buffer;")
    print(f"Sommerfeld at {', '.join(f'{h:g}' for h in GUIDE_HEIGHTS)} nm above, smuthi at {LEAKY_HEIGHT:g} nm above, "
          "the deformed contour")
    print("for a source inside the guide. The Bragg stack is four pairs of 70 nm of n = 2.3 and 108 nm of n = 1.46 on")
    print("glass; there and for the spacer and the two guides the column is the contour for a source in the layer named.")
    print("Inside, skin: a source inside a lossless guide against the same guide with")
    print("an absorbing skin, the larger of the absolute differences of the total and of absorbed against guided")
    print("(it scales with k). Identical guides: 200 nm of n = 2 in n = 1.45, whose modes come in pairs closer than")
    print("the search grid; lossless limit: the same difference between lossless cores and cores of extinction k.")
    print("The weakly absorbing film is 280 nm of n = 2 + 1e-7i under a source 195 nm above it in n = 3.5.\n")
    references = sorted({reference for _, reference in worst})
    names = list(dict.fromkeys(name for name, _ in worst))
    print("| case | " + " | ".join(references) + " |")
    print("|---|" + "---|" * len(references))
    for name in names:
        cells = [f"{worst[(name, r)]:.1e}" if (name, r) in worst else "-" for r in references]
        print(f"| {name} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    stdout = sys.stdout
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            import smuthi  # noqa: F401
        available = True
    except ImportError:
        available = False
    sys.stdout = stdout
    if not available:
        print("<!-- smuthi not installed: its column is omitted -->")
    report(compare(smuthi=available))
