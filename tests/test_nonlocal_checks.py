"""Hydrodynamic metals against published results, PyMoosh and closed forms: benchmarks/nonlocal_checks.py."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
import nonlocal_checks as checks  # noqa: E402
from checks import assert_rows  # noqa: E402


@pytest.mark.parametrize("check", checks.CHECKS, ids=lambda c: c.__name__)
def test_rows(check):
    if check is checks.pymoosh:
        pytest.importorskip("PyMoosh")
    assert_rows(check())
