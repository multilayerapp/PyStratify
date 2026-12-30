"""A dielectric wire wrapped in graphene: the infrared plasmon that light polarized across the wire excites."""
import numpy as np
import pystratify as ps

lam = np.arange(4, 16.01, 0.1)                             # wavelength, um


def curves(fermi=0.6, radius=50.0):
    """``fermi``: the graphene's Fermi level in eV; ``radius`` in nm."""
    def absorbed(polarization):
        return np.array([ps.solve_problem(ps.Problem(
            "cylinders", [radius / 1000], [1.45, 1.0], w, ps.PlaneWave(angle=np.pi / 2, polarization=polarization),
            sheets={0: ps.graphene_conductivity(1000 * w, fermi, 0.01)}))["efficiency_absorption"] for w in lam]).ravel()
    return lam, {"Q_across": absorbed("axial-magnetic"), "Q_along": absorbed("axial-electric")}
