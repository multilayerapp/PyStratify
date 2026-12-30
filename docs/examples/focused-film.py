"""Apparent absorbance of a free polymer film in an infrared microscope and in a collimated beam."""
import numpy as np
import pystratify as ps
from pystratify.docs import material                       # n + ik of a refractiveindex.info page

nu = np.arange(1000, 4001, 20.0)                           # wavenumber, cm-1
lam = 1e4 / nu                                             # um
pmma = material("crosscheck/classics/data/PMMA_Zhang-Tomson.yml", lam)
air = np.ones_like(nu)


def absorbance(na):
    """Of a free 5 um film, against the same beam without it."""
    got = ps.focused_films(np.stack([air, pmma, air], 1), [np.inf, 5.0, np.inf], lam, ps.FocusedBeam(na, 0.0),
                           reference=(np.stack([air, air], 1), [np.inf, np.inf]))
    return np.ravel(got.apparent_absorbance)


collimated = absorbance(0.02)


def curves(na=0.5):
    """``na``: numerical aperture of the objective and of the condenser."""
    return nu, {"A_focused": absorbance(na), "A_collimated": collimated}
