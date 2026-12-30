"""A polymer microsphere under an infrared microscope: what is recorded, and what the sphere absorbs."""
import numpy as np
import pystratify as ps
from pystratify.docs import material                       # n + ik of a refractiveindex.info page

nu = np.arange(1000, 4001, 10.0)                           # wavenumber, cm-1
lam = 1e4 / nu                                             # um
pmma = material("crosscheck/classics/data/PMMA_Zhang-Tomson.yml", lam)
beam = ps.FocusedBeam(0.5, 0.23)                           # a Cassegrain objective, and the same condenser


def curves(radius=5.0):
    """``radius`` in um."""
    got = ps.focused_spheres([radius], np.stack([pmma, np.ones_like(nu)], 1), lam, beam)
    return nu, {"A_app": np.ravel(got.apparent_absorbance), "A_abs": -np.log10(1 - np.ravel(got["absorption"]))}
