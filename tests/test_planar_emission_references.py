"""Film emitters against the public references in benchmarks/emitter_references.py.

The Sommerfeld reference is written without ``pystratify`` and is itself checked against the
image-dipole closed form; smuthi is optional (``pytest.importorskip``).
"""

import sys
from pathlib import Path

import numpy as np
import pytest
from numpy import inf

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
from emitter_references import (  # noqa: E402
    CONTOUR_BUFFERS, GRAZING, GUIDES, HEIGHTS, INSIDE, LEAKY_BUFFERS, LEAKY_HEIGHT, PAIRED, PAIRED_GAPS, PAIRED_LOSS,
    SKINS, SMUTHI_INSIDE, SOMMERFELD_BUFFERS, STACKS, WAVELENGTH, film_rates, guide_with_loss, identical_guides,
    image_dipole, inside_contour, leaky_guide, leaky_guide_contour, leaky_guide_reference, lossless_limit_inside,
    paired_lossless_limit, reference_rates, smuthi_rates, stratify_rates, weakly_absorbing_guide,
)


@pytest.mark.parametrize("x", [0.3, 1.0, 2.5, 7.0, 20.0])
def test_reference_reduces_to_the_image_dipole_at_a_perfect_mirror(x):
    height = x * WAVELENGTH / (4 * np.pi)
    assert np.allclose(reference_rates([1.0, 1.0], [inf, inf], height, mirror=True), image_dipole(x),
                       rtol=1e-10, atol=1e-12)
    # a magnetic dipole sees the mirror with the opposite sign
    swapped = reference_rates([1.0, 1.0], [inf, inf], height, dipole="magnetic", mirror=True)
    assert np.allclose(swapped, 2 - image_dipole(x), rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("dipole", ["electric", "magnetic"])
@pytest.mark.parametrize("height", HEIGHTS)
@pytest.mark.parametrize("name", list(STACKS))
def test_film_emitter_rates_against_the_sommerfeld_reference(name, height, dipole):
    n, d = STACKS[name]
    assert np.allclose(stratify_rates(n, d, height, dipole), reference_rates(n, d, height, dipole), rtol=1e-10, atol=0)


@pytest.mark.parametrize("below", [False, True])
@pytest.mark.parametrize("dipole", ["electric", "magnetic"])
@pytest.mark.parametrize("name", list(GUIDES))
def test_source_outside_a_lossless_guide_is_the_lossless_limit(name, dipole, below):
    """From an exterior half-space the guided power must be counted (it was dropped before 0.10.3)."""
    n, d = GUIDES[name]
    lossless = stratify_rates(n, d, 50.0, dipole, below, 1e-8)
    absorbing = stratify_rates(guide_with_loss(n, 1e-7), d, 50.0, dipole, below, 1e-8)
    assert np.allclose(lossless, absorbing, rtol=1e-5, atol=0), (lossless, absorbing)


@pytest.mark.parametrize("name", list(GUIDES))
def test_weakly_absorbing_guide_against_the_sommerfeld_reference(name):
    """The reference integrates a weakly absorbing guide, its quasi-poles as breakpoints."""
    ours, theirs = weakly_absorbing_guide(*GUIDES[name], 50.0)
    assert np.allclose(ours, theirs, rtol=1e-8, atol=0)


@pytest.mark.parametrize("name", list(GUIDES))
def test_lossless_guide_against_smuthi(name):
    pytest.importorskip("smuthi")
    n, d = GUIDES[name]
    assert np.allclose(stratify_rates(n, d, 100.0, tolerance=1e-8), smuthi_rates(n, d, 100.0), rtol=5e-6, atol=0)


# Modes that leak through a buffer, or that a weak absorption damps, are resonances next to the real axis, far
# narrower than a quadrature can find. Through 1.0.0 their power was dropped and the result still said converged.

@pytest.mark.parametrize("dipole", ["electric", "magnetic"])
@pytest.mark.parametrize("buffer", SOMMERFELD_BUFFERS)
def test_leaky_guide_against_the_sommerfeld_reference(buffer, dipole):
    ours, theirs = leaky_guide_reference(buffer, 50.0, dipole)
    assert np.allclose(ours, theirs, rtol=1e-9, atol=0), (ours, theirs)


@pytest.mark.parametrize("buffer", CONTOUR_BUFFERS)
def test_source_inside_a_leaky_guide_against_the_deformed_contour(buffer):
    """Half widths from 1e-4 to below 1e-26: the contour does not see them, the real axis must not miss them."""
    ours, theirs = leaky_guide_contour(buffer)
    assert np.allclose(ours, theirs, rtol=1e-8, atol=0), (ours, theirs)


@pytest.mark.parametrize("buffer", [2000.0, 4000.0])  # the contour code's own escape integrals converge here
def test_power_of_a_leaky_mode_ends_in_the_substrate_it_leaks_to(buffer):
    import pystratify as ps

    n, d = leaky_guide(buffer)
    rates = film_rates(n, d, 1, 80.0)
    guide = film_rates(n[:-1], d[:2] + [inf], 1, 80.0)  # the same guide on an unbounded buffer: true guided modes
    assert len(guide.poles) > 0 and len(rates.poles) == 0 and len(rates.resonances) >= len(guide.poles)
    assert min(pole.imag for pole in rates.resonances) < 1e-9
    # 1.0.0 returned a total of 0.17-0.26 here, the unbounded guide's less its guided power
    assert np.allclose(rates.total, guide.total, rtol=2e-2, atol=0), (rates.total, guide.total)
    assert np.allclose(rates.guided, 0, atol=1e-8)
    assert np.all(rates.lower > guide.lower + 0.9 * guide.guided)
    # none of it into the air: there the mode is evanescent
    contour = ps.AnisotropicFilmSource(n, d, WAVELENGTH, 1, 80.0).rates(1e-8)
    upper = [contour.rate(moment, channel="upper").real for moment in ((0, 0, 1), (1, 0, 0))]
    assert np.allclose(rates.upper, upper, rtol=1e-6, atol=1e-9), (rates.upper, upper)


@pytest.mark.parametrize("k", SKINS)
@pytest.mark.parametrize("name", list(GUIDES))
def test_absorbing_skin_tends_to_the_lossless_guide(name, k):
    """The damped mode's half width is about k / 10: 1e-8 to 1e-15 here."""
    lossless, absorbing = lossless_limit_inside(*GUIDES[name], k)
    assert np.allclose(absorbing.total, lossless.total, rtol=0, atol=2e-9 + 2 * k)
    assert np.allclose(absorbing.absorbed, lossless.guided, rtol=0, atol=2e-9 + 2 * k)
    assert np.allclose(absorbing.guided, 0, atol=1e-8)


def test_resonances_are_reported_with_their_half_widths():
    n, d = leaky_guide(1000.0)
    rates = film_rates(n, d, 1, 80.0)
    centres = [pole.real for pole in rates.resonances]
    assert centres == sorted(centres) and all(pole.imag >= 0 for pole in rates.resonances)
    # the modes of the guide on an unbounded buffer, moved by less than their distance apart
    guide = film_rates(n[:-1], d[:2] + [inf], 1, 80.0)
    for pole in guide.poles:
        assert min(abs(pole - centre) for centre in centres) < 1e-6
    # a stack whose modes are true poles has no such resonance
    assert guide.resonances == ()


@pytest.mark.parametrize("buffer", LEAKY_BUFFERS)
def test_leaky_guide_against_smuthi(buffer):
    pytest.importorskip("smuthi")
    n, d = leaky_guide(buffer)
    assert np.allclose(film_rates(n, d, 0, -LEAKY_HEIGHT).total, smuthi_rates(n, d, LEAKY_HEIGHT), rtol=2e-5, atol=0)


# A guided mode is found only from a layer in which it oscillates. Through 1.0.0 the search ran at the source
# plane, so a source in a layer where the modes are evanescent lost them and the result still said converged.

@pytest.mark.parametrize("name", list(INSIDE))
def test_modes_that_do_not_oscillate_at_the_source_against_the_deformed_contour(name):
    ours, theirs = inside_contour(*INSIDE[name])
    assert np.allclose(ours, theirs, rtol=1e-8, atol=0), (ours, theirs)


@pytest.mark.parametrize("depth", [50.0, 300.0])
def test_a_spacer_of_the_substrate_index_is_the_substrate(depth):
    spacer = film_rates([1.0, 2.0, 1.45, 1.45], [inf, 200.0, 2000.0, inf], 2, depth)
    substrate = film_rates([1.0, 2.0, 1.45], [inf, 200.0, inf], 2, depth)
    assert len(spacer.poles) == len(substrate.poles) == 2  # 1.0.0 found none from the spacer
    for channel in ("total", "guided", "upper", "lower"):
        assert np.allclose(getattr(spacer, channel), getattr(substrate, channel), rtol=1e-9, atol=1e-12), channel


def test_every_layer_of_a_bragg_stack_sees_the_same_modes():
    from pystratify.planar_emission import FilmSource

    n, d = INSIDE["Bragg stack, in its first low-index layer"][:2]
    seen = [np.array(FilmSource(n, d, WAVELENGTH, layer, depth).guided_poles()) * n[layer]
            for layer, depth in ((0, -20.0), (1, 30.0), (2, 40.0), (5, 10.0), (8, 100.0), (9, 20.0))]
    assert len(seen[0]) > 0 and all(len(poles) == len(seen[0]) for poles in seen)
    assert all(np.allclose(poles, seen[0], rtol=0, atol=1e-10) for poles in seen)


@pytest.mark.parametrize("dipole", ["electric", "magnetic"])
def test_round_trips_are_the_products_of_the_half_stack_reflections(dipole):
    from pystratify.planar_emission import FilmSource

    rng = np.random.default_rng(7)
    for _ in range(40):
        count = int(rng.integers(1, 6))
        n = [1 + rng.random()] + [1 + 2 * rng.random() + (1j * 10 ** rng.uniform(-6, 0) if rng.random() < 0.3 else 0)
                                  for _ in range(count)] + [1 + 2 * rng.random()]
        d = [inf] + list(rng.uniform(5, 800, count)) + [inf]
        source = FilmSource(n, d, WAVELENGTH, 0, -20.0, dipole)
        u = rng.uniform(0.01, 3.0, 4)
        for pol in "sp":
            trips = source.round_trips(u, pol)
            for layer in range(1, count + 1):
                upper, lower = source.halves(layer, d[layer] * rng.random())
                for column, x in enumerate(u):
                    expected = source.half(x, upper, pol)[0] * source.half(x, lower, pol)[0]
                    assert abs(trips[layer - 1, column] - expected) <= 1e-10 * max(1, abs(expected))


@pytest.mark.parametrize("name", SMUTHI_INSIDE)
def test_sources_inside_a_stack_against_smuthi(name):
    pytest.importorskip("smuthi")
    n, d, layer, depth = INSIDE[name]
    assert np.allclose(film_rates(n, d, layer, depth).total, smuthi_rates(n, d, abs(depth), layer=layer), rtol=2e-5, atol=0)



# Identical guides far apart carry their modes in pairs closer than any search grid. Through 1.0.0 a pair was
# lost or half found, and the rates were wrong, at 500 nm of gap with converged true.

@pytest.mark.parametrize("name", list(PAIRED))
def test_identical_guides_against_the_deformed_contour(name):
    ours, theirs = inside_contour(*PAIRED[name])
    assert np.allclose(ours, theirs, rtol=1e-8, atol=0), (ours, theirs)


@pytest.mark.parametrize("gap", [200.0, 500.0, 1000.0, 3000.0, 20000.0])
def test_identical_guides_keep_every_mode(gap):
    from pystratify.planar_emission import FilmSource

    for count in (2, 3):
        source = FilmSource(*identical_guides(gap, count), WAVELENGTH, 0, -30.0)
        poles = np.array(source.guided_poles())
        assert len(poles) == 2 * count  # TE0 and TM0 of each guide
        assert np.all(np.diff(poles) >= 0) and np.all((poles > 1) & (poles < 2.0 / 1.45))
    # the search by the phase of r_up r_down, which this replaced, loses modes once they pair up
    if gap >= 1000:
        assert len(FilmSource(*identical_guides(gap), WAVELENGTH, 0, -30.0)._poles_from_round_trips()) < 4


def test_modes_counted_by_nodes_are_those_found_from_the_round_trips():
    """On stacks whose modes lie apart the two searches agree; the count finds every mode the other does."""
    from pystratify.planar_emission import FilmSource

    rng = np.random.default_rng(11)
    stacks = [GUIDES[name] for name in GUIDES] + [INSIDE[name][:2] for name in INSIDE]
    for _ in range(60):
        count = int(rng.integers(1, 7))
        stacks.append(([float(rng.choice([1.0, 1.33, 1.45]))] + list(rng.uniform(1.3, 2.6, count)) + [float(rng.choice([1.0, 1.45, 1.52]))],
                       [inf] + list(rng.uniform(40, 900, count)) + [inf]))
    seen = 0
    for n, d in stacks:
        source = FilmSource(n, d, WAVELENGTH, 0, -20.0)
        counted, searched = np.array(source.guided_poles()), np.array(source._poles_from_round_trips())
        assert len(counted) >= len(searched)
        for pole in searched:
            assert np.min(np.abs(counted - pole)) < 1e-10
        seen += len(counted)
        # between two modes the count of those above steps by one
        for pol in "sp":
            below = [source.mode_count(u, pol)[0] for u in (max(n[0], n[-1]) / n[0] + 1e-9, max(n) / n[0] - 1e-9)]
            assert below[1] == 0 and below[0] >= 0
        assert sum(source.mode_count(max(n[0], n[-1]) / n[0] * (1 + 1e-12), pol)[0] for pol in "sp") == len(counted)
    assert seen > 100


def test_characteristic_function_vanishes_at_the_modes():
    from pystratify.planar_emission import FilmSource

    def smallest(source, u, reference):
        return min(abs(source.characteristic(u, pol, reference)[0] / source.characteristic(u + 1e-3, pol, reference)[0])
                   for pol in "sp")

    for n, d in [GUIDES[name] for name in GUIDES] + [INSIDE[name][:2] for name in INSIDE] + [identical_guides(300.0)]:
        source = FilmSource(n, d, WAVELENGTH, 0, -20.0)
        poles = source.guided_poles()
        assert len(poles) > 0
        for pole in poles:
            assert smallest(source, pole, pole) < 1e-8
    # leaky and damped modes: the zeros beside the real axis
    for n, d in (leaky_guide(500.0), identical_guides(800.0, k=1e-6)):
        source = FilmSource(n, d, WAVELENGTH, 0, -20.0)
        found = [(pole, pol) for pole, pol in source.resonances() if pole.imag < 1e-3]
        assert len(found) >= 2
        for pole, pol in found:
            value = source.characteristic(pole, pol, pole.real)[0] / source.characteristic(pole + 1e-3, pol, pole.real)[0]
            assert abs(value) < 1e-8


@pytest.mark.parametrize("k", PAIRED_LOSS)
@pytest.mark.parametrize("gap", PAIRED_GAPS)
def test_weakly_absorbing_identical_guides_tend_to_the_lossless_ones(gap, k):
    """The damped modes of a pair are closer to each other than their patches; 1.0.0 was 2.5e-2 off at k = 1e-14."""
    for layer, depth in ((0, -30.0), (2, gap / 2)):
        lossless, absorbing = paired_lossless_limit(gap, k, layer, depth)
        assert len(lossless.poles) == 4 and len([pole for pole in absorbing.resonances if pole.imag < 1e-5]) == 4
        assert np.allclose(absorbing.total, lossless.total, rtol=0, atol=1e-9 + 20 * k)
        assert np.allclose(absorbing.absorbed, lossless.guided, rtol=0, atol=1e-9 + 20 * k)
        assert np.allclose(absorbing.guided, 0, atol=1e-8)
        centres = sorted(pole.real for pole in absorbing.resonances if pole.imag < 1e-5)
        assert np.allclose(centres, lossless.poles, rtol=0, atol=1e-8)


# r_up r_down taken in a layer is 1 where the wave runs along that layer. With a weak absorption in the layer
# that point looked like a damped mode at a branch point and was refused.

@pytest.mark.parametrize("name", list(GRAZING))
def test_the_branch_point_of_a_weakly_absorbing_layer_is_no_mode(name):
    from pystratify.planar_emission import FilmSource

    n, d, layer, depth = GRAZING[name]
    ours, theirs = inside_contour(n, d, layer, depth)
    assert np.allclose(ours, theirs, rtol=1e-8, atol=0), (ours, theirs)
    edge = n[1].real / n[0]
    assert all(abs(pole.real - edge) > 1e-4 for pole, _ in FilmSource(n, d, WAVELENGTH, layer, depth).resonances())
