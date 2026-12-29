"""docs/REFERENCE.md is what the docstrings say, and every public function and class has one."""

import inspect
from pathlib import Path

import pystratify
from pystratify.docs.reference import build_reference

ROOT = Path(__file__).resolve().parents[1]


def test_reference_is_current():
    assert (ROOT / "docs" / "REFERENCE.md").read_text() == build_reference(ROOT), \
        "run `python -m pystratify.docs reference`"


def test_every_public_name_has_a_docstring():
    undocumented = []
    for name in pystratify.__all__:
        value = getattr(pystratify, name)
        if not (inspect.isclass(value) or inspect.isfunction(value)):
            continue
        doc = value.__doc__ or ""
        if not doc.strip() or doc.startswith(f"{name}("):       # the signature a dataclass gives itself
            undocumented.append(name)
    assert undocumented == []
