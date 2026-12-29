"""A polarization name that a geometry does not define is refused, never answered with another polarization's result."""

import numpy as np
import pytest

import pystratify as ps

METAL = ps.Hydrodynamic.from_ev(8.812, 0.0752, 1.39e6)
N_METAL = METAL.transverse_index(200.0)


@pytest.mark.parametrize("name", ["s", "p"])
@pytest.mark.parametrize("extra", [{}, dict(hydrodynamic={0: METAL}), dict(kappa=[1e-3, 0.0])])
def test_cylinders_refuse_the_names_of_films(name, extra):
    with pytest.raises(ValueError, match="axial-electric or axial-magnetic"):
        ps.Problem("cylinders", [2.0], [N_METAL, 1.0], 200.0, ps.PlaneWave(polarization=name), **extra)


@pytest.mark.parametrize("name", ["axial-electric", "axial-magnetic"])
@pytest.mark.parametrize("extra", [{}, dict(hydrodynamic={1: METAL})])
def test_films_refuse_the_names_of_cylinders(name, extra):
    with pytest.raises(ValueError, match="s or p"):
        ps.Problem("films", [np.inf, 4.0, np.inf], [1.0, N_METAL, 1.0], 200.0, ps.PlaneWave(polarization=name), **extra)


def test_the_readers_of_a_cylinder_refuse_an_unknown_name():
    solution = ps.solve_cylinder([0.2], [2.0, 1.0], 0.7)
    for read in (lambda name: ps.cross_widths(solution, name), lambda name: ps.cylinder_pattern(solution, [0.0], name),
                 lambda name: solution.field([[0.5, 0.0, 0.0]], name)):
        with pytest.raises(ValueError, match="polarization"):
            read("p")
    with pytest.raises(ValueError, match="one incident polarization"):
        solution.field([[0.5, 0.0, 0.0]], "unpolarized")
    widths = {name: ps.cross_widths(solution, name)["scattering"] for name in ("axial-electric", "axial-magnetic")}
    assert abs(widths["axial-electric"] / widths["axial-magnetic"] - 1) > 0.01
    assert np.isclose(ps.cross_widths(solution)["scattering"], np.mean(list(widths.values())), rtol=1e-14)
