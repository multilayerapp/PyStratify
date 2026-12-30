"""Normal-incidence reflectance of silicon whose surface is rough, as a Bruggeman layer."""
import numpy as np
from pystratify import planar
from pystratify.dispersion import bruggeman_epsilon
from pystratify.docs import material                       # n + ik of a refractiveindex.info page

lam = np.arange(250, 601, 5.0) / 1000                      # wavelength, um
silicon = material("crosscheck/classics/data/Si_Green-2008.yml", lam)
mixed = np.sqrt(bruggeman_epsilon(silicon**2, 1.0, 0.5))   # half silicon, half air


def curves(roughness=5.0):
    """``roughness``: thickness of the mixed layer in nm."""
    def reflectance(d):
        return np.array([planar.coh_tmm("s", [1, m, s], [np.inf, d / 1000, np.inf], 0, w)["R"]
                         for m, s, w in zip(mixed, silicon, lam)])
    return lam * 1000, {"R": reflectance(roughness), "R_flat": reflectance(0.0)}
