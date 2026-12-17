"""A collimated Gaussian (laser) beam: every row of benchmarks/collimated_checks.py (COLLIMATED_CHECKS.md), and the
refusals."""

import sys
from pathlib import Path

import numpy as np
import pytest

import pystratify as ps

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
import collimated_checks as checks  # noqa: E402
from checks import assert_rows  # noqa: E402


@pytest.mark.parametrize("check", checks.CHECKS, ids=lambda c: c.__name__)
def test_rows(check):
    assert_rows(check())


@pytest.mark.parametrize("kw", [dict(divergence=0), dict(divergence=-1e-3), dict(divergence=np.nan),
                                dict(divergence=True), dict(divergence=0.2), dict(divergence=1e-3, cut=2),
                                dict(divergence=1e-3, illumination="kohler", field_stop=10.0)])
def test_refusals(kw):
    with pytest.raises(ValueError):
        ps.collimated_beam(**kw)
