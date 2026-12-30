"""A polymer fibre under an infrared microscope, with light polarized along it and across it."""
import numpy as np
import pystratify as ps
from pystratify.docs import material                       # n + ik of a refractiveindex.info page

nu = np.arange(1000, 4001, 40.0)                           # wavenumber, cm-1
lam = 1e4 / nu                                             # um
pmma = material("crosscheck/classics/data/PMMA_Zhang-Tomson.yml", lam)
beam = ps.FocusedBeam(0.5, 0.23)                           # a Cassegrain objective, and the same condenser


def curves(radius=5.0):
    """``radius`` in um."""
    got = ps.focused_cylinders([radius], np.stack([pmma, np.ones_like(nu)], 1), lam, beam)
    return nu, {f"A_{name}": -np.log10(np.ravel(got.by_polarization[axis]["detected"]) / np.ravel(got["reference"]))
                for name, axis in (("along", "y"), ("across", "x"))}
