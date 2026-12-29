"""PyStratify: light scattering and emission by multilayered films, cylinders and spheres.

One problem description serves the three geometries::

    import numpy as np
    import pystratify as ps

    film = ps.Problem("films", [np.inf, 200.0, np.inf], [1.0, 0.135 + 3.99j, 1.52], 633.0, ps.PlaneWave())
    ps.solve_problem(film)["reflectance"]                # 200 nm of silver on glass

A spectrum of a sphere, in one call::

    import numpy as np
    import pystratify as ps

    wavelength = np.linspace(500, 900, 401)              # nm
    radii = [50, 55]                                     # nm: SiO2 core, Au shell
    n_au = ...                                           # (401,) complex, e.g. from refractiveindex.info
    n = np.stack([np.full(401, 1.45), n_au, np.full(401, 1.33)], axis=1)   # host last
    sol = ps.solve(radii, n, wavelength)
    ps.cross_sections(sol).q_ext                         # (401,)
"""

from .casimir import CasimirPolder, casimir_polder, casimir_polder_films
from .chiral import ChiralSolution, solve_chiral
from .chiral_cylinder import ChiralCylinderSolution, helicity_cross_widths, solve_chiral_cylinder
from .chiral_planar import ChiralFilmSolution, solve_chiral_films
from .convergence import truncation_order
from .decay import DecayRates, decay_rates
from .drude import DRUDE, DrudeModel, free_path_correction, surface_damping_wavelength
from .emission import EmissionPattern, dipole_far_field, source_covariance
from .ensemble import ShellAverage, SpectralDensity, shell_average, spectral_density
from .energy import (
    EnergyDensity,
    ShellEnergy,
    electric_prefactor,
    energy_density,
    energy_prefactors,
    shell_energy,
)
from .farfield import (
    CrossSections,
    HelicityCrossSections,
    ScatteringPattern,
    amplitude_matrix,
    cross_sections,
    helicity_cross_sections,
    mueller_matrix,
    scattering_amplitudes,
    scattering_pattern,
)
from .nearfield import NearField, near_field
from .pairs import GreenDyadic, green_dyadic
from .normalized import NormalizedRates, NormalizedTerms, normalized_decay_rates, normalized_terms
from .rates import EmissionRates, emission_rates
from .sheets import Feibelman, Sheet, graphene_conductivity
from .solver import TE, TM, Solution, solve
from .problem import Problem, PlaneWave, PointDipole, FocusedBeam, collimated_beam
from .aperture import aperture_flux, best_collection_focus, plate_aberration
from .observables import solve_problem, solve_focused
from .focused import (
    FocusedField,
    FocusedResult,
    focused_cylinders,
    focused_field_cylinders,
    focused_field_films,
    focused_field_spheres,
    focused_films,
    focused_spheres,
)
from .cylindrical import solve_cylinder, CylinderSolution, cross_widths, cylinder_pattern
from .anisotropic import AnisotropicFilmSolution, Medium, solve_anisotropic_films
from .anisotropic_emission import AnisotropicFilmSource, DipoleFilmRates
from .anisotropic_radial import (
    AnisotropicCylinderSolution, AnisotropicSphereSolution, solve_anisotropic_cylinder, solve_anisotropic_sphere)
from .radial_emission import AnisotropicCylinderSource, AnisotropicSphereSource, DipoleRadialRates
from .hydrodynamic import Hydrodynamic
from .nonlocal_sphere import NonlocalSphere, NonlocalSphereRates, solve_nonlocal_sphere, nonlocal_sphere_rates
from .nonlocal_cylinder import NonlocalCylinder, solve_nonlocal_cylinder
from .nonlocal_film import film_response, solve_nonlocal_film
from .nonlocal_sources import NonlocalCylinderSource, NonlocalFilmSource

__version__ = "1.0.2.dev0"

__all__ = [
    "Problem", "PlaneWave", "PointDipole", "FocusedBeam", "collimated_beam", "solve_problem",
    "solve_focused", "aperture_flux", "best_collection_focus", "plate_aberration",
    "focused_films", "focused_spheres", "focused_cylinders", "FocusedResult",
    "focused_field_films", "focused_field_spheres", "focused_field_cylinders", "FocusedField",
    "solve_cylinder", "CylinderSolution", "cross_widths", "cylinder_pattern",
    "Medium", "solve_anisotropic_films", "AnisotropicFilmSolution", "AnisotropicFilmSource", "DipoleFilmRates",
    "solve_anisotropic_sphere", "AnisotropicSphereSolution", "solve_anisotropic_cylinder", "AnisotropicCylinderSolution",
    "AnisotropicSphereSource", "AnisotropicCylinderSource", "DipoleRadialRates",
    "Hydrodynamic", "solve_nonlocal_sphere", "NonlocalSphere", "nonlocal_sphere_rates", "NonlocalSphereRates",
    "solve_nonlocal_cylinder", "NonlocalCylinder", "solve_nonlocal_film", "film_response",
    "NonlocalFilmSource", "NonlocalCylinderSource",
    "solve",
    "Solution",
    "solve_chiral",
    "ChiralSolution",
    "solve_chiral_films",
    "ChiralFilmSolution",
    "solve_chiral_cylinder",
    "ChiralCylinderSolution",
    "helicity_cross_widths",
    "TM",
    "TE",
    "truncation_order",
    "cross_sections",
    "CrossSections",
    "helicity_cross_sections",
    "HelicityCrossSections",
    "scattering_amplitudes",
    "amplitude_matrix",
    "mueller_matrix",
    "scattering_pattern",
    "ScatteringPattern",
    "dipole_far_field",
    "EmissionPattern",
    "source_covariance",
    "near_field",
    "NearField",
    "energy_density",
    "EnergyDensity",
    "shell_energy",
    "ShellEnergy",
    "electric_prefactor",
    "energy_prefactors",
    "decay_rates",
    "DecayRates",
    "emission_rates",
    "EmissionRates",
    "Feibelman",
    "Sheet",
    "graphene_conductivity",
    "DRUDE",
    "DrudeModel",
    "free_path_correction",
    "surface_damping_wavelength",
    "normalized_decay_rates",
    "casimir_polder", "casimir_polder_films",
    "CasimirPolder",
    "green_dyadic",
    "GreenDyadic",
    "shell_average",
    "ShellAverage",
    "spectral_density",
    "SpectralDensity",
    "normalized_terms",
    "NormalizedTerms",
    "NormalizedRates",
]
