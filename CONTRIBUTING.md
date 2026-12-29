# Contributing to PyStratify

Reports, reference cases and code are all welcome. The most useful thing you can bring is a number that PyStratify
should reproduce, or one that it gets wrong.

## Ask or report

- **A result looks physically wrong**: open a
  [physics discrepancy report](https://github.com/multilayerapp/PyStratify/issues/new?template=physics-discrepancy.yml). It
  asks for the structure, what you expected and where the expected value comes from. You do not need to know which code is
  right.
- **A bug, a question or an idea**: open an [issue](https://github.com/multilayerapp/PyStratify/issues). For a bug, include
  a script that shows it and the output of `python -c "import pystratify; print(pystratify.__version__)"`.

Support is best effort, by a small project. Expect a first answer within about two weeks; a reminder after that is welcome.

## Set up

```bash
git clone https://github.com/multilayerapp/PyStratify.git
cd PyStratify
pip install -e ".[test]"
pytest tests/test_physics.py      # seconds; plain `pytest` runs everything
```

The full suite takes several minutes. [tests/README.md](tests/README.md) says how to run it in parallel and which tests need
another code installed; those skip without it.

## Add a reference case

A reference case is a comparison with something PyStratify does not control: a measured or published value, a closed
form, or another code. It becomes a public script that anyone can rerun, and a test that keeps it true.

**With numbers only**, open an issue with the structure, the values, their accuracy and their source. That is enough for
a maintainer to write the script.

**As a pull request:**

1. Write `benchmarks/<name>.py`. Its docstring says what is compared, with which input and conventions, and who
   contributed it. Each check returns rows from [`checks.py`](benchmarks/checks.py), an observed value beside its limit:

   ```python
   """A sphere against the worked example of Bohren & Huffman (1983), Appendix A. Contributed by <your name>."""

   import sys
   from pathlib import Path

   import numpy as np

   sys.path.insert(0, str(Path(__file__).resolve().parent))
   from checks import report, row  # noqa: E402

   import pystratify as ps  # noqa: E402


   def sphere():
       """Radius 0.525 um, n = 1.55 in vacuum, wavelength 0.6328 um."""
       q = ps.cross_sections(ps.solve([0.525], [1.55, 1.0], 0.6328)).q_ext
       return [row("sphere, x = 5.213", "|Q_ext - 3.10543|", np.abs(q - 3.10543), 1e-5)]


   CHECKS = [sphere]

   if __name__ == "__main__":
       report("Bohren & Huffman's sphere", "Q_ext as printed in the book.", [r for check in CHECKS for r in check()])
   ```

2. Save its output as `benchmarks/<NAME>.md`, and add `tests/test_<name>.py`, which imports the script and calls
   `assert_rows(check())` for every check. If the reference is a package that may be missing, skip with
   `pytest.importorskip`, and list the skip in `.github/expected-skips.txt`.
3. Add a row to [benchmarks/MATRIX.md](benchmarks/MATRIX.md), then run `pip install -e ".[docs]"` and
   `python -m pystratify.docs build`, and commit `docs/manifest.json` with it. That table becomes the
   [Verification section](https://multilayer.app/verification.html) of multilayer.app, where the row's page shows your
   script's docstring.

Set the limit from the accuracy of the reference, and say what that accuracy is. If PyStratify misses it, open the pull
request anyway: a real disagreement is worth more than one more agreement. Do not fit parameters to make two codes agree.

## Change the code

- **Discuss a large change in an issue first**, such as a new solver or argument.
- **Keep the frozen API.** [docs/API.md](docs/API.md) lists which names cannot change during 1.x. A new public name goes on
  its provisional list.
- **Check new physics independently**: against a closed form, a limit, a conservation law or another code, not only against
  PyStratify itself. [docs/NUMERICS.md](docs/NUMERICS.md) states the accuracy the code promises.
- **Fail openly.** An unsupported input raises an error, and an unconverged result is flagged.
- **Keep the conventions**: time dependence exp(-iωt), and the units, signs and normalizations of
  [docs/GUIDE.md](docs/GUIDE.md).
- **Document it.** Every public name has a docstring; after changing one, run `python -m pystratify.docs reference` and
  commit `docs/REFERENCE.md`.
- **Add a line to `CHANGELOG.md`** under *Unreleased* if a user would notice the change.

Every pull request runs the tests on Python 3.10 and 3.12, and the comparisons with the codes that `pip` can install.

## Licence and conduct

Contributions are accepted under the project's licence, GPL-3.0-or-later. Name the source and licence of any code or data
you did not write. Everyone taking part follows the [code of conduct](CODE_OF_CONDUCT.md); [GOVERNANCE.md](GOVERNANCE.md)
says how decisions are made.
