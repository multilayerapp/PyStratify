"""Extinction of a small silver sphere in glass, with and without the pressure of its electrons."""
import numpy as np
import pystratify as ps
from pystratify.docs import material                       # n + ik of a refractiveindex.info page

lam = np.arange(340, 461, 2.0)                             # wavelength, nm
silver = material("crosscheck/classics/data/Ag_Johnson.yml", lam / 1000)
gas = ps.Hydrodynamic.from_ev(9.01, 0.048, 1.39e6)         # plasma and damping energies, eV; Fermi velocity, m/s


def curves(radius=3.0):
    """``radius`` in nm."""
    def q_ext(hydrodynamic):
        return np.array([ps.solve_problem(ps.Problem("spheres", [radius], [n, 1.5], w, hydrodynamic=hydrodynamic))
                         ["cross_sections"].q_ext for n, w in zip(silver, lam)]).ravel()
    return lam, {"Q_nonlocal": q_ext({0: gas}), "Q_local": q_ext(None)}
