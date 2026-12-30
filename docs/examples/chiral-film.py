"""Circular dichroism of a polymer film whose carbonyl band is chiral: recorded, and by the Beer-Lambert law."""
import numpy as np
import pystratify as ps
from pystratify.docs import material                       # n + ik of a refractiveindex.info page

nu = np.arange(1650, 1801, 1.0)                            # wavenumber, cm-1
lam = 1e4 / nu                                             # um
pmma = material("crosscheck/classics/data/PMMA_Zhang-Tomson.yml", lam)
caf2 = material("crosscheck/classics/data/CaF2_Li.yml", lam)
g, centre, width = 1e-3, 1728.0, 23.0                      # dissymmetry at the centre; cm-1
k_peak = material("crosscheck/classics/data/PMMA_Zhang-Tomson.yml", np.array([1e4 / centre])).imag[0]
kappa = g * k_peak * width / 2 * nu / (centre**2 - nu**2 - 1j * width * nu)     # one Condon oscillator


def curves(thickness=2.0):
    """``thickness`` in um, on a 400 um window whose two faces reflect without interference."""
    air, zero, inf = np.ones_like(nu), 0 * kappa, np.inf
    film = ps.solve_chiral_films(np.stack([air, pmma, caf2], 1), np.stack([zero, kappa, zero], 1),
                                 [inf, thickness, inf], lam, window=(400.0, 1.0))
    left, right = film.T[..., 0], film.T[..., 1]
    return nu, {"dA": -np.log10(left / right), "dA_law": 4 * np.pi * thickness / lam * 2 * kappa.imag / np.log(10)}
