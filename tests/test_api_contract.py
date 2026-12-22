"""docs/API.md places every exported name in exactly one list: frozen, provisional, legacy or internal.

A name added to ``__all__`` without a place in the contract, or listed twice, fails here, so the
1.0 surface cannot grow by accident.
"""

import re
from pathlib import Path

import pystratify

API = Path(__file__).resolve().parents[1] / "docs" / "API.md"
LISTS = ("Frozen", "Provisional", "Legacy", "Internal")


def contract():
    sections, current = {name: [] for name in LISTS}, None
    for line in API.read_text().splitlines():
        heading = re.match(r"## (\w+)", line)
        if heading:
            current = heading.group(1) if heading.group(1) in LISTS else None
            continue
        row = re.match(r"\| `([A-Za-z_][A-Za-z0-9_]*)` \|", line)
        if current and row:
            sections[current].append(row.group(1))
    return sections


def test_every_export_has_exactly_one_place():
    sections = contract()
    placed = [name for names in sections.values() for name in names]
    assert sorted(set(placed)) == sorted(placed), "a name is listed twice"
    exported = set(pystratify.__all__)
    internal = set(sections["Internal"])
    assert not internal & exported, "an internal name is exported"
    assert set(placed) - internal - exported == set(), "API.md lists a name that is not exported"
    assert exported - set(placed) == set(), "an exported name has no place in API.md"


def test_planar_exports_what_the_contract_names():
    from pystratify import planar
    line = next(line for line in API.read_text().splitlines() if line.startswith("| `pystratify.planar`"))
    assert all(f"`{name}`" in line for name in planar.__all__)
    assert all(callable(getattr(planar, name)) for name in planar.__all__)
