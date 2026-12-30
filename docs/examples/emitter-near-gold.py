"""Decay rates of an emitter in water against its distance from a gold sphere, averaged over its orientation."""
import numpy as np
import pystratify as ps
from pystratify.docs import material                       # n + ik of a refractiveindex.info page

distance = np.arange(2, 61, 1.0)                           # nm
wavelength = 600.0
gold = material("crosscheck/classics/data/Au_Johnson.yml", np.array([wavelength / 1000]))[0]


def curves(radius=40.0):
    """``radius`` in nm."""
    got = [ps.solve_problem(ps.Problem("spheres", [radius], [gold, 1.33], wavelength, ps.PointDipole(radius + z)))
           for z in distance]
    return distance, {"rate_total": np.array([r["total"][2] for r in got]),
                      "rate_escape": np.array([r["escape"][2] for r in got])}
