"""Chiral planar stacks (`pystratify.chiral_planar`) through benchmarks/chiral_planar_checks.py.

The rows of ``benchmarks/chiral_planar_checks.py`` (kappa = 0 against ``planar.coh_tmm`` and ``layered_response``,
normal-incidence closed forms, energy, mirror symmetry and reciprocity, a matrix-exponential integration of Maxwell's
equations, treams, the reflection identity, opaque and evanescent layers) are asserted here, with the shapes, the
batching and the refusals.
"""

import sys
from pathlib import Path

import numpy as np
import pytest
from numpy import inf

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
import chiral_planar_checks  # noqa: E402
from checks import assert_rows  # noqa: E402

from pystratify.chiral_planar import HELICITY_FROM_PS, helicity_jones, solve_chiral_films  # noqa: E402


def test_achiral_limit_equals_coh_tmm_and_the_incoherent_window():
    assert_rows(chiral_planar_checks.achiral_limit())


def test_normal_incidence_closed_forms():
    assert_rows(chiral_planar_checks.normal_incidence())


def test_energy_mirror_symmetry_and_reciprocity():
    assert_rows(chiral_planar_checks.symmetries())


def test_against_a_direct_integration_of_maxwells_equations():
    assert_rows(chiral_planar_checks.maxwell_integration())


def test_against_treams():
    pytest.importorskip("treams")
    rows = chiral_planar_checks.treams_comparison()
    assert len(rows) == len(chiral_planar_checks.TREAMS_STACKS)
    assert_rows(rows)


def test_reflection_identity():
    assert_rows(chiral_planar_checks.reflection_identity())


def test_opaque_evanescent_critical_and_timing():
    assert_rows(chiral_planar_checks.robustness())


STACK = ([1.0, 1.55 + 0.05j, 1.8, 1.45], [0, 0.04 + 0.01j, -0.02, 0], [inf, 0.6, 0.2, inf])


def test_shapes_and_the_squeeze_rule():
    n, kappa, d = STACK
    assert solve_chiral_films(n, kappa, d, 0.6).r.shape == (2, 2)
    assert solve_chiral_films(n, kappa, d, 0.6).R.shape == (2,)
    assert solve_chiral_films(n, kappa, d, [0.5, 0.6, 0.7]).R.shape == (3, 2)
    assert solve_chiral_films(n, kappa, d, 0.6, [0.0, 0.2]).t_ps.shape == (2, 2, 2)
    sol = solve_chiral_films(n, kappa, d, [0.5, 0.6, 0.7], [0.0, 0.2])
    assert sol.r.shape == (3, 2, 2, 2) and sol.R.shape == (3, 2, 2) and sol.delta_A.shape == (3, 2)
    assert solve_chiral_films(n, kappa, d, [0.6], 0.3).R.shape == (1, 2)


def test_batched_dispersive_layers_equal_one_call_per_point():
    lam = np.array([0.45, 0.6, 0.9])
    angles = np.array([0.0, 0.5, 1.1])
    n = np.array([[1.0, 1.6 + 0.08j, 2.0, 0.3 + 3.0j], [1.0, 1.55 + 0.05j, 1.95, 0.2 + 3.6j], [1.0, 1.5 + 0.02j, 1.9, 0.25 + 5.0j]])
    kappa = np.array([[0, 0.05 + 0.02j, -0.03, 0], [0, 0.04 + 0.01j, -0.02, 0], [0, 0.02 + 0.005j, -0.01, 0]])
    d = [inf, 0.3, 0.15, inf]
    batch = solve_chiral_films(n, kappa, d, lam, angles)
    for w in range(3):
        for a in range(3):
            one = solve_chiral_films(n[w], kappa[w], d, lam[w], angles[a])
            np.testing.assert_allclose(batch.r[w, a], one.r, rtol=0, atol=1e-14)
            np.testing.assert_allclose(batch.t_ps[w, a], one.t_ps, rtol=0, atol=1e-14)
            np.testing.assert_allclose(batch.R[w, a], one.R, rtol=0, atol=1e-14)


def test_bases_and_powers_are_consistent():
    n, kappa, d = STACK
    sol = solve_chiral_films(n, kappa, d, 0.6, [0.0, 0.7])
    np.testing.assert_allclose(sol.r_ps, HELICITY_FROM_PS.conj().T @ sol.r @ HELICITY_FROM_PS, atol=1e-15)
    for i, s in enumerate((1, -1)):
        R, T = sol.powers(helicity_jones(s))
        np.testing.assert_allclose(R, sol.R[..., i], atol=1e-15)
        np.testing.assert_allclose(T, sol.T[..., i], atol=1e-15)
        np.testing.assert_allclose(R, np.sum(np.abs(sol.r @ np.eye(2)[i]) ** 2, axis=-1), atol=1e-15)
    np.testing.assert_allclose(sol.delta_A, sol.A[..., 0] - sol.A[..., 1], atol=0)
    np.testing.assert_allclose(sol.cd_transmission, -np.log10(sol.T[..., 0] / sol.T[..., 1]), atol=0)
    np.testing.assert_allclose(sol.cd_reflection, -np.log10(sol.R[..., 0] / sol.R[..., 1]), atol=0)
    # unpolarized light is the mean of any two orthogonal states
    np.testing.assert_allclose(sol.R.mean(-1), sol.R_ps.mean(-1), atol=1e-15)


def test_refusals():
    n, kappa, d = STACK
    with pytest.raises(ValueError, match="achiral"):
        solve_chiral_films(n, [0.1, 0.04, -0.02, 0], d, 0.6)
    with pytest.raises(ValueError, match="achiral"):
        solve_chiral_films(n, [0, 0.04, -0.02, 0.1], d, 0.6)
    with pytest.raises(ValueError, match="lossless"):
        solve_chiral_films([1.0 + 0.1j, 1.5, 1.4], 0, [inf, 0.1, inf], 0.6)
    with pytest.raises(ValueError, match="inf"):
        solve_chiral_films(n, kappa, [1.0, 0.6, 0.2, inf], 0.6)
    with pytest.raises(ValueError, match="angle"):
        solve_chiral_films(n, kappa, d, 0.6, np.pi / 2)
    with pytest.raises(ValueError, match=r"\(W, N\)"):
        solve_chiral_films(np.ones((2, 4)), 0, d, [0.5, 0.6, 0.7])
    with pytest.raises(ValueError, match="window"):
        solve_chiral_films([1.0, 1.5, 1.4], 0, [inf, 0.1, inf], 0.6, window=(inf, 1.0))
