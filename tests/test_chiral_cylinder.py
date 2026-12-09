"""Cylinders with chiral layers: every row of benchmarks/chiral_cylinder_checks.py (CHIRAL_CYLINDER_CHECKS.md)."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))

import chiral_cylinder_checks as checks  # noqa: E402
from checks import assert_rows  # noqa: E402
from pystratify.chiral_cylinder import helicity_cross_widths, solve_chiral_cylinder  # noqa: E402


def test_kappa_zero_is_the_achiral_solver():
    assert_rows(checks.achiral_limit())


def test_against_treams():
    pytest.importorskip("treams")
    assert_rows(checks.against_treams())


def test_against_dense_boundary_system():
    assert_rows(checks.against_brute_force())


def test_interior_amplitudes_satisfy_the_boundary_conditions():
    assert_rows(checks.boundary_residual())


def test_incident_helicity_is_established_numerically():
    assert_rows(checks.incident_helicity())


def test_lossless_layers_absorb_nothing():
    assert_rows(checks.lossless_absorbs_nothing())


def test_symmetries():
    assert_rows(checks.symmetries())


def test_weak_chirality():
    assert_rows(checks.weak_chirality())


def test_robustness():
    assert_rows(checks.robustness())


def test_achiral_consumers_read_the_solution():
    assert_rows(checks.consumers())


def test_refusals():
    with pytest.raises(ValueError, match="host must be achiral"):
        solve_chiral_cylinder([0.3], [1.5, 1.0], [0.1, 0.01], 0.6)
    with pytest.raises(ValueError, match="chirality parameter"):
        solve_chiral_cylinder([0.3], [1.5, 1.0], [0.1], 0.6)
    with pytest.raises(ValueError, match="backward-wave"):
        solve_chiral_cylinder([0.3], [1.5, 1.0], [2.0, 0], 0.6)
    with pytest.raises(ValueError, match="lossless exterior"):
        helicity_cross_widths(solve_chiral_cylinder([0.3], [1.5, 1.0 + 0.1j], [0.1, 0], 0.6))
    sol = solve_chiral_cylinder([0.3], [1.5, 1.0], [0.1, 0], 0.6, m_max=5)
    assert sol.t.shape == sol.t_helicity.shape == (11, 2, 2)
    assert np.all(np.isfinite(sol.field(np.array([[0.1, 0.0, 0.0]]), "helicity+")[0]))
