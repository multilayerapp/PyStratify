"""Sheets, stored energy, shifts and Casimir-Polder potentials through benchmarks/interface_checks.py, and `Problem(sheets=)`."""

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from numpy import inf

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
import interface_checks as checks  # noqa: E402
from checks import assert_rows  # noqa: E402

from pystratify import (  # noqa: E402
    AnisotropicFilmSource, Feibelman, FocusedBeam, Hydrodynamic, Medium, PlaneWave, PointDipole, Problem, Sheet,
    casimir_polder_films, cross_sections, electric_prefactor, energy_prefactors, shell_energy, solve,
    solve_anisotropic_films, solve_anisotropic_sphere, solve_problem)

RADII, INDICES, SHEETS = checks.RADII, checks.INDICES, checks.RESPONSES["two sheets"]


@pytest.mark.parametrize("check", checks.CHECKS, ids=lambda c: c.__name__)
def test_rows(check):
    assert_rows(check())


def test_problem_with_sheets():
    sphere = Problem("spheres", RADII, INDICES, 500.0, PlaneWave(), sheets=SHEETS)
    assert solve_problem(sphere)["extinction"] == pytest.approx(cross_sections(solve(RADII, INDICES, 500.0, sheets=SHEETS)).ext[0], rel=1e-12)
    assert solve_problem(replace(sphere, wavelength=510.0))["extinction"] > 0
    for geometry, dimensions, n, source in (("spheres", RADII, INDICES, PointDipole(130.0)), ("cylinders", RADII, INDICES, PointDipole(130.0)),
                                            ("films", [inf, 60.0, inf], [1.0, 2.4, 1.3], PointDipole(-30.0, layer=0))):
        problem = Problem(geometry, dimensions, n, 500.0, source, sheets={0: 0.05 + 0.1j}, tolerance=1e-4)
        with_sheet, without = solve_problem(problem), solve_problem(replace(problem, sheets=None))
        assert with_sheet["diagnostics"]["converged"] and np.all(with_sheet["absorbed"] > without["absorbed"])


def test_sheet_before_an_incoherent_window():
    """A thick window behind the sheet: the coherent powers summed over its round trips."""
    problem = Problem("films", [inf, 60.0, 1e6, inf], [1.0, 2.4, 1.5, 1.0], 500.0, PlaneWave(0.0, "s"), coherence="icii", sheets={1: 0.05 + 0.1j})
    r = solve_problem(problem)
    front = solve_anisotropic_films([1.0, 2.4, 1.5], [inf, 60.0, inf], 500.0, sheets={1: 0.05 + 0.1j})
    back = solve_anisotropic_films([1.5, 2.4, 1.0], [inf, 60.0, inf], 500.0, sheets={0: 0.05 + 0.1j})
    exit_r, T = 0.04, front.T_ps[1]
    assert r["transmittance"] == pytest.approx(T * (1 - exit_r) / (1 - exit_r * back.R_ps[1]), rel=1e-12)
    with pytest.raises(ValueError, match="incoherent layer"):
        replace(problem, sheets={2: 0.1})


def test_sheets_over_wavelengths():
    lam, sigma = np.array([450.0, 500.0, 550.0]), np.array([0.1, 0.05 + 0.1j, 0.2j])
    d = checks.Feibelman(np.array([0.3, 0.2, 0.1j]), 0.1)
    batch = solve_anisotropic_films([1.0, 2.0, 1.5], [inf, 80.0, inf], lam, [0.0, 0.5], sheets={0: Sheet(sigma, 0.4), 1: d})
    for i in range(3):
        one = solve_anisotropic_films([1.0, 2.0, 1.5], [inf, 80.0, inf], lam[i], [0.0, 0.5], sheets={0: Sheet(sigma[i], 0.4), 1: Feibelman(d.d_perp[i], 0.1)})
        np.testing.assert_allclose(batch.r[i], one.r, atol=1e-14)
        np.testing.assert_allclose(batch.sheet_absorption_kernel[i], one.sheet_absorption_kernel, atol=1e-14)


def test_energy_prefactors_of_a_metal():
    n, lam = [0.14 + 4.5j, 1.5, 1.0], 700.0
    g = energy_prefactors(n, [1, 1, 1], lam, drude=["Ag_Ord", None, None])
    reference = shell_energy(solve([40.0, 50.0], n, lam), prefactors=g).total
    ours = solve_anisotropic_sphere([40.0, 50.0], n, lam).energy_by_region({0: (g[0][0], 1.0)})
    np.testing.assert_allclose(ours[:, 0], reference, rtol=1e-10)
    film = solve_anisotropic_films([1.0, n[0], 1.5], [inf, 30.0, inf], lam)
    assert film.energy_by_region([1, 0], {1: (electric_prefactor(n[0] ** 2, lam), 1.0)}) == pytest.approx(film.energy_by_region([1, 0]), rel=1e-12)


@pytest.mark.parametrize("change, words", [
    (dict(sheets={5: 0.1}), "interfaces, 0..0"), (dict(sheets={0: 0.1}, hydrodynamic={0: Hydrodynamic(1.0, 0.1, 0.01)}), "hydrodynamic"),
    (dict(sheets={0: 0.1}, source=FocusedBeam(0.4)), "focused beams"), (dict(sheets={0: np.nan}), "finite"),
    (dict(sheets={0: Feibelman(1.0)}, n=[Medium.uniaxial(1.5, 1.6), 1.0]), "isotropic, achiral")])
def test_problem_refusals(change, words):
    with pytest.raises(ValueError, match=words):
        Problem(**(dict(geometry="spheres", dimensions=[50.0], n=[1.5, 1.0], wavelength=500.0) | change))


@pytest.mark.parametrize("sheet, words", [(-0.1, "passive sheets"), (0.1j, "undamped surface modes"), (Sheet(0.0, 1.0), "undamped surface modes")])
def test_source_refusals(sheet, words):
    with pytest.raises(ValueError, match=words):
        AnisotropicFilmSource([1.0, 1.5], [inf, inf], 500.0, 0, -20.0, sheets={0: sheet})


def test_casimir_polder_refusals():
    for layer, depth in ((0, 5.0), (1, 25.0), (3, -1.0)):
        with pytest.raises(ValueError):
            casimir_polder_films([inf, 20.0, inf], lambda xi: [1.0, 1.0, 2.0], layer, depth, lambda xi: 1.0)
