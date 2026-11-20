# AGENTS.md: PyStratify

PyStratify computes light in stratified films, concentric cylinders and spheres. Before changing it read
`docs/API.md` (which names are stable), `docs/NUMERICS.md` (the accuracy the code promises) and `tests/README.md`;
every comparison with another code is a script in `benchmarks/` with its report.

- Checks: `python -m pytest`; a benchmark change re-runs its script and updates its report.
- A push to `main` runs CI; publishing a GitHub release uploads to PyPI and mints a Zenodo DOI: maintainers only.
- Maintainers who work in the multilayer workspace follow its shared rules as well (`../AGENTS.md` beside this
  checkout).
