"""Hydrodynamic films, cylinders and spheres against OpenSANS: benchmarks/opensans_nonlocal.py.

Skipped unless GNU Octave is installed and OpenSANS has been downloaded by hand (``benchmarks/opensans_octave.py``).
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
import opensans_octave  # noqa: E402

if not opensans_octave.available():
    pytest.skip("OpenSANS or GNU Octave is not installed", allow_module_level=True)

import opensans_nonlocal as checks  # noqa: E402
from checks import assert_rows  # noqa: E402


@pytest.mark.parametrize("check", checks.CHECKS, ids=lambda c: c.__name__)
def test_rows(check):
    assert_rows(check())
