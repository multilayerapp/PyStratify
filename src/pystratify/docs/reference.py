"""docs/REFERENCE.md: the signature and docstring of every public name, in the order of docs/API.md."""

import ast
import importlib
import inspect
import re
import textwrap

LISTS = ("Frozen", "Provisional", "Legacy")
MODULES = ("planar", "stable", "dispersion", "ellipsometry", "instrument", "drude", "rii", "references")
HEAD = """# PyStratify API reference

Generated from the docstrings by `python -m pystratify.docs reference`; do not edit it by hand.
[GUIDE.md](GUIDE.md) shows how the functions work together, and [API.md](API.md) says what frozen, provisional and legacy
promise.

## Arguments that recur

| argument | meaning |
|---|---|
| `wavelength` | vacuum wavelength, in the same unit as every length of the call |
| `n` | complex refractive index n + ik of each region, for the time dependence exp(-iωt); spheres and cylinders list the core first and the host last |
| `radii` | outer radius of each region of a sphere or cylinder, increasing |
| `thickness`, `d_list` | film thicknesses, `inf` for the two half-spaces |
| `mu`, `mu_list` | relative permeability of each region (default 1) |
| `kappa` | Pasteur chirality of each region: D = εE + iκH, B = μH − iκE |
| `beta` | axial wavenumber of a cylinder problem, k_host cos(angle from the axis) |
| `l_max`, `m_max` | highest multipole (sphere) or azimuthal (cylinder) order; chosen from the problem by default |
| `l_cap` | the order at which an automatic search for convergence stops |
| `tol`, `tolerance` | relative tolerance of a sum or an integral over modes |
| `max_evaluations` | budget of an adaptive integration |
| `warn` | whether an unconverged result also raises a `RuntimeWarning`; it is flagged either way |
| `sheets` | 2D materials and Feibelman surfaces: `{interface: Sheet or Feibelman}`, 0 the first interface |
| `hydrodynamic`, `contact` | nonlocal metals, `{region: Hydrodynamic}`, and the condition where two of them touch |
| `coherence`, `c_list` | `"c"` or `"i"` for each film region: coherent or incoherent |
| `sol`, `solution` | the solution returned by the matching solver |
| `wavelength_index` | which wavelength of a batched solution to use |
"""


def _header(source):
    """The definition line of a function or class, without its decorators and on one line."""
    source = textwrap.dedent(source)
    node = ast.parse(source).body[0]
    lines = source.splitlines()
    first = node.body[0]
    start = min([first.lineno] + [d.lineno for d in getattr(first, "decorator_list", [])])
    text = "\n".join(lines[node.lineno - 1:start - 1]) if start > node.lineno else lines[node.lineno - 1]
    text = re.sub(r"#.*", "", text).split('"""')[0]
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r", _\w+=\w+", "", text)                 # private switches
    text = re.sub(r",? \)", ")", text).replace("( ", "(").rstrip(":")
    return text, node


def _plain(doc):
    """A docstring without its reST roles and double backticks."""
    doc = re.sub(r":\w+:`~?(?:[\w.]*\.)?([\w]+)`", r"\1", inspect.cleandoc(doc or ""))
    return doc.replace("``", "").replace("```", "'''")


def _entry(name, obj, level):
    out = [f"{'#' * level} `{name}`", ""]
    if not (inspect.isclass(obj) or inspect.isfunction(obj)):
        return out + [_CONSTANTS.get(name, f"Constant, `{obj!r}`." if isinstance(obj, (int, float, complex)) else
                                     f"Constant ({type(obj).__name__})."), ""]
    header, node = _header(inspect.getsource(obj))
    block = [header]
    if inspect.isclass(obj):
        source = textwrap.dedent(inspect.getsource(obj))
        for item in node.body:
            if not isinstance(item, ast.AnnAssign) or item.target.id.startswith("_"):
                continue
            segment = re.sub(r"\s+", " ", ast.get_source_segment(source, item))
            if "init=False" in segment:
                continue
            segment = re.sub(r" = field\(default=([^,()]+).*\)$", r" = \1", segment)
            block.append("    " + re.sub(r" = field\(.*\)$", " = ...", segment))
    doc = _plain(obj.__doc__)
    out += ["```python", *block, "```", ""]
    if doc and not doc.startswith(f"{name}("):              # a dataclass without a docstring gets its signature as one
        out += ["```text", doc, "```", ""]
    if inspect.isclass(obj):
        for key, value in vars(obj).items():
            prop = isinstance(value, property)
            function = value.fget if prop else getattr(value, "__func__", value)
            if key.startswith("_") or not inspect.isfunction(function) or function.__name__ == "<lambda>":
                continue
            method = _header(inspect.getsource(function))[0]
            text = _plain(inspect.getdoc(getattr(obj, key)))
            out += [f"**`{name}.{key}`**" + (" (attribute)" if prop else ""), ""]
            out += ["```python", method, "```", ""] if not prop else []
            out += ["```text", text, "```", ""] if text else []
    return out


_CONSTANTS = {
    "TM": "Index of the electric multipoles in the per-polarization arrays of a sphere's results.",
    "TE": "Index of the magnetic multipoles in the per-polarization arrays of a sphere's results.",
    "DRUDE": "Free-electron damping of common metals, `{name: DrudeModel}`.",
}


def contract(root):
    """{list: [names]} of docs/API.md, in its order."""
    lists, current = {name: [] for name in LISTS}, None
    for line in (root / "docs" / "API.md").read_text().splitlines():
        heading = re.match(r"## (\w+)", line)
        if heading:
            current = heading.group(1) if heading.group(1) in LISTS else None
        row = re.match(r"\| `(\w+)` \|", line)
        if current and row:
            lists[current].append(row.group(1))
    return lists


def build_reference(root):
    """The text of docs/REFERENCE.md."""
    import pystratify

    out = [HEAD]
    for title, names in contract(root).items():
        out += [f"## {title}", ""]
        for name in names:
            out += _entry(name, getattr(pystratify, name), 3)
    for module_name in MODULES:
        module = importlib.import_module(f"pystratify.{module_name}")
        out += [f"## Module `pystratify.{module_name}`", "", "```text", _plain(module.__doc__), "```", ""]
        for name in module.__all__:
            if getattr(pystratify, name, None) is not getattr(module, name):    # described above already
                out += _entry(name, getattr(module, name), 3)
    return "\n".join(out).rstrip() + "\n"
