"""Circular dichroism of a chiral polymer sphere: the left-right difference of its extinction and of its absorption."""
import numpy as np
import pystratify as ps
from pystratify.docs import material                       # n + ik of a refractiveindex.info page

nu = np.arange(1650, 1801, 2.0)                            # wavenumber, cm-1
lam = 1e4 / nu                                             # um
pmma = material("crosscheck/classics/data/PMMA_Zhang-Tomson.yml", lam)
g, centre, width = 1e-3, 1728.0, 23.0                      # dissymmetry at the centre; cm-1
k_peak = material("crosscheck/classics/data/PMMA_Zhang-Tomson.yml", np.array([1e4 / centre])).imag[0]
kappa = g * k_peak * width / 2 * nu / (centre**2 - nu**2 - 1j * width * nu)     # one Condon oscillator


def curves(radius=2.5):
    """``radius`` in um."""
    sphere = ps.solve_chiral([radius], np.stack([pmma, np.ones_like(nu)], 1), np.stack([kappa, 0 * kappa], 1), lam)
    both = ps.helicity_cross_sections(sphere)
    def difference(sigma):                                 # in efficiency, left minus right
        return np.ravel(sigma[..., 0] - sigma[..., 1]) / (np.pi * radius**2)
    return nu, {"dQ_ext": difference(both.ext), "dQ_abs": difference(both.abs)}
