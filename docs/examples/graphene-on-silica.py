"""Reflectance of an oxidized silicon wafer with and without one layer of graphene."""
import numpy as np
import pystratify as ps
from pystratify.docs import material                       # n + ik of a refractiveindex.info page

lam = np.arange(400, 801, 5.0)                             # wavelength, nm
silica = material("crosscheck/classics/data/SiO2_Malitson.yml", lam / 1000)
silicon = material("crosscheck/classics/data/Si_Green-2008.yml", lam / 1000)
sigma = np.array([ps.graphene_conductivity(w, fermi_energy=0.4, damping=0.01) for w in lam])    # in 1/Z0


def curves(oxide=300.0):
    """``oxide``: the oxide's thickness in nm."""
    def reflectance(sheets):
        stack = ps.solve_anisotropic_films([1.0, silica, silicon], [np.inf, oxide, np.inf], lam, sheets=sheets)
        return np.abs(stack.r_ps[..., 0, 0]) ** 2
    return lam, {"R": reflectance({0: sigma}), "R_bare": reflectance(None)}
