"""Decay rate of an emitter in a polymer against its distance from a silver mirror."""
import numpy as np
import pystratify as ps
from pystratify.docs import material                       # n + ik of a refractiveindex.info page

distance = np.arange(10, 601, 10.0)                        # nm
wavelength = 600.0
silver = material("crosscheck/classics/data/Ag_Johnson.yml", np.array([wavelength / 1000]))[0]


def curves():
    rates = [ps.solve_problem(ps.Problem("films", [np.inf, 150.0, np.inf], [1.5, silver, 1.5], wavelength,
                                         ps.PointDipole(-z, "electric", layer=0)))["total"] for z in distance]
    across, along, _ = np.array(rates).T                   # the third is the isotropic average
    return distance, {"rate_perp": across, "rate_par": along}
