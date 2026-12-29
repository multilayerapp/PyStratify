"""Every mark of the README's capabilities table: a tick computes, a dash has nothing to call or is refused.

One small calculation per cell, to hold the table to the code; what the numbers are checked against is in
``benchmarks/MATRIX.md``. Gain in films and cylinders is compared here with its closed forms.
"""

from functools import partial
from pathlib import Path

import numpy as np
import pytest
from scipy.special import h1vp, hankel1, jv, jvp

import pystratify as ps
from pystratify import ellipsometry, planar

INF, WL = np.inf, 600.0
METAL = ps.Hydrodynamic.from_ev(9.0, 0.07, 1.39e6)
N_METAL = METAL.transverse_index(WL, eps_b=4.5)
GRAPHENE = ps.graphene_conductivity(WL, fermi_energy=0.5, damping=0.005)
GEOMETRIES = ("films", "cylinders", "spheres")


def problem(geometry, n=1.6, source=None, **options):
    """A 60 nm film on glass, or a wire or sphere of 60 nm radius in air."""
    if geometry == "films":
        return ps.Problem(geometry, [INF, 60.0, INF], [1.0, n, 1.52], WL, source or ps.PlaneWave(0.5), tolerance=1e-3, **options)
    source = source or ps.PlaneWave(1.2 if geometry == "cylinders" else None)
    return ps.Problem(geometry, [60.0], [n, 1.0], WL, source, tolerance=1e-3, **options)


def dipole(geometry, kind="electric"):
    return ps.PointDipole(-20.0, kind, layer=0) if geometry == "films" else ps.PointDipole(80.0, kind)


def region(geometry):
    return 1 if geometry == "films" else 0


def answer(result):
    if "cross_sections" in result:
        return result["cross_sections"].q_sca
    return next(result[k] for k in ("detected", "total", "reflectance", "scattering") if k in result)


def solved(geometry, n=1.6, source=None, **options):
    return answer(ps.solve_problem(problem(geometry, n, source, **options)))


def under_both(geometry, n=1.6, **options):
    """Under a plane wave and beside a dipole."""
    return np.concatenate([np.ravel(solved(geometry, n, s, **options)) for s in (None, dipole(geometry))])


def chiral(geometry, source=None, n=1.6, kappa=0.01):
    return ps.solve_problem(problem(geometry, n, source, kappa=[0, kappa, 0] if geometry == "films" else [kappa, 0]))


def dichroism(geometry):
    result = chiral(geometry, n=1.6 + 0.01j, kappa=0.01 + 1e-3j)["helicity"]
    key = "absorptance" if geometry == "films" else "absorption"
    left, right = (float(np.ravel(result[h][key])[0]) for h in ("left", "right"))
    assert left != right
    return left - right


def emitter(geometry, n=1.6 + 0.1j):
    if geometry == "films":
        return ps.AnisotropicFilmSource([1.0, n, 1.52], [INF, 60.0, INF], WL, 0, -20.0)
    return (ps.AnisotropicCylinderSource if geometry == "cylinders" else ps.AnisotropicSphereSource)([60.0], [n, 1.0], WL, 80.0)


def emitted(geometry, channel="total", magnetic=(0, 0, 0)):
    return emitter(geometry).rates(1e-3).rate([1, 0, 0], magnetic, channel)


def layered(geometry, n=1.6 + 0.1j):
    if geometry == "films":
        return ps.solve_anisotropic_films([1.0, n, 1.52], [INF, 60.0, INF], WL, 0.5)
    return (ps.solve_anisotropic_cylinder if geometry == "cylinders" else ps.solve_anisotropic_sphere)([60.0], [n, 1.0], WL)


def absorbed(geometry):
    s = layered(geometry)
    return s.absorption([1, 0]) if geometry == "films" else s.absorption_by_region()


def stored(geometry):
    s = layered(geometry)
    return s.energy_by_region([1, 0]) if geometry == "films" else s.energy_by_region()


def near_field(geometry):
    s = layered(geometry)
    return s.field(30.0, [1, 0])[0] if geometry == "films" else s.field(np.array([[80.0, 0.0, 0.0]]))[0]


def pattern(geometry):
    return ps.solve_problem(problem(geometry, source=dipole(geometry)), ("rates", "pattern"), theta=np.array([0.3]))["pattern"]


def scattering_pattern(geometry):
    if geometry == "cylinders":
        return ps.cylinder_pattern(ps.solve_cylinder([60.0], [1.6, 1.0], WL), np.array([0.0, 1.0]))
    return ps.scattering_pattern(ps.solve([60.0], [1.6, 1.0], WL), np.array([0.3]), np.array([0.0])).directivity


def multipoles(geometry):
    if geometry == "cylinders":
        return np.sum(np.abs(ps.solve_cylinder([60.0], [1.6, 1.0], WL).t) ** 2, axis=(1, 2))
    return ps.cross_sections(ps.solve([60.0], [1.6, 1.0], WL)).ext_by_order


def quadrupole(geometry):
    return ps.emission_rates([60.0], [1.6, 1.0], WL, [0, 0, 80.0], [0, 0, 0], quadrupole=np.diag([-1.0, -1.0, 2.0])).total


def dyadic(geometry):
    return ps.green_dyadic([60.0], [1.6, 1.0], WL, [0, 0, 80.0], [0, 0, -80.0]).total


def potential(geometry):
    def polarizability(xi):
        return 1.0 / (1.0 + (np.asarray(xi) / 1e16) ** 2)
    if geometry == "films":
        return ps.casimir_polder_films([INF, INF], lambda xi: [1.0, 2.25], 0, -20.0, polarizability, nodes=12, wavenumbers=12).energy
    return ps.casimir_polder([60.0], lambda xi: [2.25, 1.0], [80.0], polarizability, nodes=12).energy


def gain(geometry, n=1.6 - 0.05j):
    if geometry == "films":
        k, r = 2 * np.pi / WL, (1 - n) / (1 + n)
        phase = np.exp(2j * n * k * 60.0)
        exact = abs(r * (1 - phase) / (1 - r**2 * phase)) ** 2
        value = planar.coh_tmm("s", [1.0, n, 1.0], [INF, 60.0, INF], 0.0, WL)
        assert value["R"] + value["T"] > 1 and np.isclose(value["R"], exact, rtol=1e-12)
        return value["R"]
    if geometry == "cylinders":                                     # Bohren and Huffman, Eq. (8.30), E along the axis
        x = 2 * np.pi * 60.0 / WL
        orders = np.arange(-15, 16)
        b = ((n * jvp(orders, n * x) * jv(orders, x) - jv(orders, n * x) * jvp(orders, x))
             / (n * jvp(orders, n * x) * hankel1(orders, x) - jv(orders, n * x) * h1vp(orders, x)))
        value = ps.cross_widths(ps.solve_cylinder([60.0], [n, 1.0], WL), "axial-electric")
        assert value["absorption"] < 0 and np.isclose(value["efficiency_scattering"], 2 / x * np.sum(np.abs(b) ** 2), rtol=1e-10)
        return value["scattering"]
    q = ps.cross_sections(ps.solve([60.0], [n, 1.0], WL)).q_abs
    assert np.all(q < 0)
    return q


def incoherent(geometry):
    return answer(ps.solve_problem(ps.Problem("films", [INF, 60.0, 1e6, INF], [1, 2, 1.5, 1], WL, coherence=["i", "c", "i", "i"])))


def psi_delta(geometry):
    return ellipsometry.simulate(ellipsometry.Sample([ellipsometry.Layer(1.46, 100.0)], substrate=3.9), [WL], [65.0]).psi


def layer_of(n):
    """Two orders are enough to show that a tilted crystal in a cylinder computes, and the converged sum takes a minute."""
    return [partial(under_both, g, n, **(dict(order=2) if g == "cylinders" else {})) for g in GEOMETRIES]


def each(check, *skip):
    return [None if g in skip else partial(check, g) for g in GEOMETRIES]


def each_source(make, *skip):
    return each(lambda g: solved(g, 1.6 + 0.01j, make(g)), *skip)


IN_PLANE = ps.Medium.gyrotropic(2.3, (0.02, 0, 0))
RADIAL = ps.Medium.uniaxial(1.5, 1.7)
TILTED = ps.Medium.biaxial(1.5, 1.6, 1.8, tilt=0.4)
CHECKS = {
    "Plane wave, any angle and polarization": each(solved),
    "Circularly polarized light": each(lambda g: solved(g, source=ps.PlaneWave(polarization="left"))),
    "Electric or magnetic point dipole": each(lambda g: np.array([solved(g, source=dipole(g, k)) for k in ("electric", "magnetic")])),
    "Chiral point dipole": each(partial(emitted, magnetic=(0, 0.1j, 0))),
    "Quadrupole emitter": each(quadrupole, "films", "cylinders"),
    "Focused beam (microscope objective, Cassegrain)": each_source(lambda g: ps.FocusedBeam(0.5, 0.2)),
    "Collimated laser beam": each_source(lambda g: ps.collimated_beam(0.01)),
    "Detector aperture (confocal pinhole)": each_source(lambda g: ps.FocusedBeam(0.5, aperture=2000.0)),
    "Absorbing layers and metals": layer_of(1.6 + 0.2j),
    "Amplifying (gain) layers": each(gain),
    "Magnetic layers (μ ≠ 1)": layer_of(ps.Medium.isotropic(1.6, mu=1.3)),
    "Chiral layers": each(lambda g: np.concatenate([np.ravel(answer(chiral(g, s))) for s in (None, dipole(g))])),
    "Uniaxial and biaxial crystals": layer_of(TILTED)[:2] + layer_of(RADIAL)[2:],
    "Magneto-optic layers": layer_of(IN_PLANE)[:2] + layer_of(ps.Medium.gyrotropic(2.3, (0, 0, 0.02)))[2:],
    "Nonlocal (hydrodynamic) metals": each(lambda g: under_both(g, N_METAL, hydrodynamic={region(g): METAL})),
    "Graphene and other 2D materials": each(lambda g: under_both(g, sheets={0: GRAPHENE})),
    "Quantum surface response (Feibelman)": each(
        lambda g: under_both(g, N_METAL, sheets={0: ps.Feibelman(-0.4 + 0.1j, metal="outer" if g == "films" else "inner")})),
    "Incoherent (thick) layers": each(incoherent, "cylinders", "spheres"),
    "Reflectance, transmittance, absorptance": each(solved, "cylinders", "spheres"),
    "Scattering, absorption and extinction cross sections": each(solved, "films"),
    "Multipole decomposition": each(multipoles, "films"),
    "Angular scattering pattern": each(scattering_pattern, "films"),
    "Absorption in each layer": each(absorbed),
    "Electric and magnetic near fields": each(near_field),
    "Stored electromagnetic energy": each(stored),
    "Circular dichroism": each(dichroism),
    "Ellipsometric Ψ and Δ, with fits to measurements": each(psi_delta, "cylinders", "spheres"),
    "Decay rates: radiated, guided, absorbed": each(emitted),
    "Emission pattern": each(pattern),
    "Frequency (Lamb) shift": each(partial(emitted, channel="shift")),
    "Casimir–Polder potential": each(potential, "cylinders"),
    "Green's function between two points (energy transfer)": each(dyadic, "films", "cylinders"),
}
REFUSED = {                                                          # dashes that a caller can ask for
    "Detector aperture (confocal pinhole)": ("cylinders", "spheres"),
}


def readme_rows():
    text = (Path(__file__).parents[1] / "README.md").read_text(encoding="utf-8")
    section = text.split("\n## What it computes\n")[1].split("\n## ")[0]
    rows = [[c.strip() for c in line.strip("|").split("|")] for line in section.splitlines() if line.startswith("|")]
    return {r[0]: r[1:] for r in rows if len(r) == 4 and r[1] and not set(r[1]) <= set(":-") and not r[0].startswith("**")}


def test_the_table_lists_exactly_these_capabilities():
    assert list(readme_rows()) == list(CHECKS)


@pytest.mark.parametrize("column", range(3), ids=GEOMETRIES)
@pytest.mark.parametrize("name", CHECKS)
def test_the_mark_of_each_cell(name, column):
    mark, check, geometry = readme_rows()[name][column], CHECKS[name][column], GEOMETRIES[column]
    refused = geometry in REFUSED.get(name, ())
    assert mark.startswith("✓") == (check is not None and not refused), mark
    if refused:
        with pytest.raises(ValueError):
            check()
    elif check is not None:
        assert np.all(np.isfinite(np.asarray(check())))


@pytest.mark.parametrize("geometry", GEOMETRIES)
def test_the_combinations_the_readme_rules_out(geometry):
    beam = ps.FocusedBeam(0.5)
    for options in (dict(n=RADIAL), dict(sheets={0: GRAPHENE}), dict(n=N_METAL, hydrodynamic={region(geometry): METAL})):
        with pytest.raises(ValueError, match="focused beams"):
            problem(geometry, source=beam, **options)
    metal, coated = {region(geometry): METAL}, [0, 0, 0] if geometry == "films" else [0, 0]
    coated[region(geometry)] = 0.01
    crystal = {region(geometry): RADIAL}
    for options in (dict(sheets={0: GRAPHENE}), dict(kappa=coated), dict(media=crystal), dict(source=ps.PlaneWave(polarization="left"))):
        with pytest.raises(ValueError, match="hydrodynamic"):
            problem(geometry, N_METAL, hydrodynamic=metal, **options)
    inside = ps.PointDipole(30.0, layer=1) if geometry == "films" else ps.PointDipole(30.0)
    for n in (1.6 + 0.2j, RADIAL):
        with pytest.raises(ValueError, match="lossless|isotropic"):
            ps.solve_problem(problem(geometry, n, inside))


def test_an_emitter_needs_a_coherent_stack():
    with pytest.raises(ValueError, match="coherent"):
        problem("films", source=dipole("films"), coherence=["i", "i", "i"])


def test_a_sphere_takes_only_media_axial_about_its_radius():
    for medium in (TILTED, IN_PLANE):
        with pytest.raises(ValueError, match="radius"):
            problem("spheres", medium)
