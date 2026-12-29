# PyStratify

[![PyPI](https://img.shields.io/pypi/v/pystratify?cacheSeconds=3600)](https://pypi.org/project/pystratify/)
[![Python](https://img.shields.io/pypi/pyversions/pystratify?cacheSeconds=3600)](https://pypi.org/project/pystratify/)
[![tests](https://github.com/multilayerapp/PyStratify/actions/workflows/tests.yml/badge.svg)](https://github.com/multilayerapp/PyStratify/actions/workflows/tests.yml)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.23287561.svg)](https://doi.org/10.5281/zenodo.23287561)
[![License: GPL v3+](https://img.shields.io/badge/license-GPL--3.0--or--later-blue)](https://github.com/multilayerapp/PyStratify/blob/main/LICENSE)

**Light scattering and emission by multilayered films, cylinders and spheres, in Python.** One modal-response core
solves all three geometries under plane waves, electric and magnetic point dipoles and focused (Cassegrain) beams,
with numerics rebuilt so that every quantity stays finite and accurate: thin metal shells, multipole orders in the
thousands, emitters a fraction of a nanometre from a surface.

![Reflectance of a Bragg mirror, scattering by a silicon nanowire, and the multipoles of a gold nanoshell, computed with PyStratify](https://raw.githubusercontent.com/multilayerapp/PyStratify/main/docs/images/geometries.png)

PyStratify is the engine of **[multilayer.app](https://multilayer.app)**, a free browser calculator for the same
three geometries, with a [theory guide](https://multilayer.app/learn/index.html) and every
[comparison with other codes](https://multilayer.app/verification.html) plotted.

## Who it is for

Layered films, coated wires and fibres, and core–shell particles are the standard models behind optical coatings,
light-emitting diodes, plasmonic sensors, aerosol and biomedical optics, infrared microscopy and single-molecule
spectroscopy. PyStratify is written for researchers who model a measurement on such a structure, for theorists who need
reference values for full-wave solvers, and for developers who need a dependable engine under their own tools. It does
not treat periodic lattices, assemblies of particles or arbitrary shapes.

## What it computes

✓ computed, – not available or not applicable: a flat film reflects and transmits, a cylinder or a sphere scatters. Any number of
layers. A test runs a small calculation for every tick in these tables.

| **Light source** | Films | Cylinders | Spheres |
|---|:---:|:---:|:---:|
| Plane wave, any angle and polarization | ✓ | ✓ | ✓ |
| Circularly polarized light | ✓ | ✓ | ✓ |
| Electric or magnetic point dipole | ✓ | ✓ | ✓ |
| Chiral point dipole | ✓ | ✓ | ✓ |
| Quadrupole emitter | – | – | ✓ |
| Focused beam (microscope objective, Cassegrain) | ✓ | ✓ | ✓ |
| Collimated laser beam | ✓ | ✓ | ✓ |
| Detector aperture (confocal pinhole) | ✓ | – | – |

| **Layers and surfaces** | Films | Cylinders | Spheres |
|---|:---:|:---:|:---:|
| Absorbing layers and metals | ✓ | ✓ | ✓ |
| Amplifying (gain) layers | ✓ | ✓ | ✓ |
| Magnetic layers (μ ≠ 1) | ✓ | ✓ | ✓ |
| Chiral layers | ✓ | ✓ | ✓ |
| Uniaxial and biaxial crystals | ✓ any axes | ✓ any axes | ✓ radial axis |
| Magneto-optic layers | ✓ any direction | ✓ any direction | ✓ radial |
| Nonlocal (hydrodynamic) metals | ✓ | ✓ | ✓ |
| Graphene and other 2D materials | ✓ | ✓ | ✓ |
| Quantum surface response (Feibelman) | ✓ | ✓ | ✓ |
| Incoherent (thick) layers | ✓ | – | – |

| **Results under light** | Films | Cylinders | Spheres |
|---|:---:|:---:|:---:|
| Reflectance, transmittance, absorptance | ✓ | – | – |
| Scattering, absorption and extinction cross sections | – | ✓ per length | ✓ |
| Multipole decomposition | – | ✓ | ✓ |
| Angular scattering pattern | – | ✓ | ✓ |
| Absorption in each layer | ✓ | ✓ | ✓ |
| Electric and magnetic near fields | ✓ | ✓ | ✓ |
| Stored electromagnetic energy | ✓ | ✓ | ✓ |
| Circular dichroism | ✓ | ✓ | ✓ |
| Ellipsometric Ψ and Δ, with fits to measurements | ✓ | – | – |

| **Results for an emitter** | Films | Cylinders | Spheres |
|---|:---:|:---:|:---:|
| Decay rates: radiated, guided, absorbed | ✓ | ✓ | ✓ no guided modes |
| Emission pattern | ✓ | ✓ | ✓ |
| Frequency (Lamb) shift | ✓ | ✓ | ✓ |
| Casimir–Polder potential | ✓ | – | ✓ |
| Green's function between two points (energy transfer) | – | – | ✓ |

Most rows combine. The main combinations that do not, and are refused with a message:

- a focused beam on crystals, magneto-optic layers, 2D materials or nonlocal metals;
- a nonlocal metal together with a crystal, a chiral layer, a 2D material or circularly polarized light;
- an emitter inside an absorbing layer or a crystal, or in a film stack with incoherent layers.

Rough and textured surfaces enter as effective-medium layers (Bruggeman, Maxwell Garnett); gratings, finite cylinders and
particles that are not spheres are outside the package. [docs/API.md](https://github.com/multilayerapp/PyStratify/blob/main/docs/API.md)
says which functions are stable and which may still change.

## Why PyStratify

- **Three geometries, one method.** The transfer-matrix method for films (after Byrnes's
  [`tmm`](https://github.com/sbyrnes321/tmm), whose function names it keeps), its cylindrical analogue for coated
  wires and fibres, and for spheres the recursive transfer-matrix method of Moroz (2005) as used by
  [STRATIFY](https://gitlab.com/iliarasskazov/stratify) (Rasskazov, Carney & Moroz,
  [OSA Continuum 3, 2290 (2020)](https://doi.org/10.1364/OSAC.399979)).
- **Sources beyond the plane wave.** Electric and magnetic dipoles inside or outside the structure, with decay
  rates split into radiated, guided and absorbed power; focused beams as in FT-IR microspectroscopy,
  collimated laser beams and a film's confocal aperture; chiral (Pasteur) layers in all three geometries,
  under plane waves and focused beams of either circular polarization; what a spectrometer's artifacts and an
  oriented film's linear anisotropy do to a measured absorbance and VCD.
- **Any linear medium, in every geometry** (provisional). Uniaxial and biaxial crystals in any orientation, magneto-optic,
  magnetic, chiral and nonreciprocal layers, 2D materials and Feibelman surfaces, under plane waves and electric, magnetic
  or chiral dipoles, with the fields, the absorption and the stored energy of every region.
- **Nonlocal metals in every geometry** (provisional). Hydrodynamic Drude regions (`Hydrodynamic`: hard wall, Halevi's
  β(ω), GNOR diffusion, two metal/metal contacts) under plane waves and point dipoles, through one recursion that keeps
  the longitudinal wave of a thick shell from cancelling ([docs/GUIDE.md](https://github.com/multilayerapp/PyStratify/blob/main/docs/GUIDE.md)).
- **Spheres go further.** Gain shells, quadrupole emitters, helicity-resolved far fields and two-point Green's dyadics.
- **Accurate where others break down.** Special functions as complex logarithms and a scaled two-sided recursion
  keep 1e-12 agreement with 60-digit references, energy balance to 1e-14 at 0.05 nm from a lossless interface, and
  absorbing spheres to size parameter 20 000 ([docs/NUMERICS.md](https://github.com/multilayerapp/PyStratify/blob/main/docs/NUMERICS.md)).
- **Thin-film ellipsometry, end to end.** Dispersion models (Cauchy, Sellmeier, Lorentz, Gaussian,
  Tauc-Lorentz, Cody-Lorentz, Drude, poles, Bruggeman and Maxwell Garnett mixtures), Ψ/Δ in the instruments'
  convention with incoherent backside reflection, Woollam and SENTECH files, and least-squares fits with MSE,
  90 % limits and correlations: fits of real measurements agree with pyElli + lmfit to 4e-7.
- **Checked in public.** Every comparison with another code is a script in `benchmarks/` that anyone can rerun
  ([below](#verified-against-independent-codes)).
- **Light to install.** Pure Python on NumPy and SciPy; whole spectra are vectorised.

## Install

```bash
pip install pystratify
```

Python ≥ 3.10, NumPy ≥ 1.24, SciPy ≥ 1.10. The development version:
`pip install git+https://github.com/multilayerapp/PyStratify.git`.

## Quick start

Lengths share one unit of your choosing (here nanometres), angles are in radians, and indices are n + ik. No optical
constants are shipped: take them from a database such as [refractiveindex.info](https://refractiveindex.info).

**Films.** The planar module keeps the [`tmm`](https://github.com/sbyrnes321/tmm) interface: here a quarter-wave
Bragg mirror, 8 pairs of TiO₂ / SiO₂ on glass.

```python
import numpy as np
import pystratify as ps
from pystratify import planar

n_list = [1.0] + [2.35, 1.46] * 8 + [1.52]                    # incident medium, layers, substrate
d_list = [np.inf] + [600 / 4 / 2.35, 600 / 4 / 1.46] * 8 + [np.inf]
R = [planar.coh_tmm("s", n_list, d_list, 0.0, wl)["R"] for wl in np.linspace(400, 900, 501)]
```

**Cylinders.** A silicon nanowire of radius 80 nm at normal incidence, both polarisations.

```python
wire = ps.solve_cylinder([80.0], [3.6, 1.0], 775.0)            # radii, indices (host last), wavelength
ps.cross_widths(wire, "axial-electric")["efficiency_scattering"]
ps.cross_widths(wire, "axial-magnetic")["efficiency_scattering"]
```

**Spheres.** A silica–gold nanoshell in water over a whole spectrum, with its multipole decomposition.

```python
wavelength = np.linspace(450, 1100, 651)
n_gold = 0.2 + 3.5j                                           # use tabulated n, k for real work
n = np.stack([np.full(651, 1.45), np.full(651, n_gold), np.full(651, 1.33)], axis=1)
sol = ps.solve([60.0, 75.0], n, wavelength)                   # radii of every interface, n per shell
cs = ps.cross_sections(sol)
cs.q_ext, cs.q_sca, cs.q_abs                                  # efficiencies over wavelength
cs.ext_by_order[:, ps.TM, 0] / cs.geometric                   # the electric dipole's share
```

**Emitters.** Decay rates of a dipole beside a sphere, and above a silver mirror through the unified
`solve_problem` interface, which takes the same arguments for all three geometries.

```python
rates = ps.decay_rates([40.0], [n_gold, 1.0], 600.0, r=40.0 + np.geomspace(0.2, 100, 60))
rates.total, rates.radiative, rates.nonradiative               # (positions, [radial, tangential])

mirror = ps.Problem("films", [np.inf, 200.0, np.inf], [1.0, 0.135 + 3.99j, 1.52], 633.0,
                    ps.PointDipole(-100.0, "electric", layer=0))  # 100 nm above 200 nm of silver on glass
result = ps.solve_problem(mirror)
result["total"], result["escape"], result["absorbed"]          # perpendicular, parallel, isotropic
```

![Decay rates of a dipole beside a gold sphere and above a silver mirror](https://raw.githubusercontent.com/multilayerapp/PyStratify/main/docs/images/emitters.png)

**Ellipsometry.** Fit a measured Woollam file: the native oxide on a silicon wafer. The two file names stand for your
own; [`examples/ellipsometry_fit.py`](https://github.com/multilayerapp/PyStratify/blob/main/examples/ellipsometry_fit.py)
runs the same fit on measurements in the repository.

```python
from pystratify import dispersion as dm, ellipsometry as el

data = el.read_woollam("wafer.dat").select(wavelength=(250, 1000))       # Psi, Delta, sigmas
silicon = dm.Table.from_refractiveindex("Si_Green-2008.yml")            # a refractiveindex.info page
oxide = dm.Sellmeier(B=(0.6961663, 0.4079426, 0.8974794), C=(0.0684043**2, 0.1162414**2, 9.896161**2))
params = el.Parameters().add("d", 5.0, min=0, max=50)                  # nm
result = el.fit(lambda p: el.Sample([el.Layer(oxide, p["d"])], substrate=silicon), params, data,
                grid={"d": np.arange(0, 20, 1.0)})
print(result.report())                                                  # d = 2.245 ± 0.006 nm (90 %), MSE
```

**Focused beams.** An FT-IR objective (NA 0.5, central obscuration 0.23) on a polymer fibre.

```python
beam = ps.FocusedBeam(0.5, 0.23)                              # NA, obscuration NA
wavenumber = np.linspace(1000, 4000, 61)                      # cm⁻¹
fibre = ps.focused_cylinders([5.0], [1.49 + 0.01j, 1.0], 1e4 / wavenumber, beam)   # lengths in µm here
fibre.apparent_absorbance
```

Far more is in the **[user guide](https://github.com/multilayerapp/PyStratify/blob/main/docs/GUIDE.md)**:
conventions, every source and output, chiral media, 2D sheets and the full sphere toolbox. The runnable scripts in
[`examples/`](https://github.com/multilayerapp/PyStratify/tree/main/examples) (multipole spectra, scattering patterns,
ellipsometry fits of measured data, near-field maps, decay rates, circular dichroism, quadrupole emitters, graphene-coated spheres…) each save a figure,
and [`crosscheck/`](https://github.com/multilayerapp/PyStratify/tree/main/crosscheck) recomputes figures of classic
papers from their stated parameters.

## Verified against independent codes

![PyStratify's largest differences in sixteen comparisons (eleven other programs, and three extended-precision evaluations of its own series, which check precision rather than the formulation), and a dipole beside a fibre against 3D FDTD](https://raw.githubusercontent.com/multilayerapp/PyStratify/main/docs/images/verification.png)

Codes that solve the same equations exactly agree with PyStratify to between 1e-15 and 2e-6, the larger differences
being the reference's own precision (float32 in tmmax, a contour integral in smuthi). Solvers that discretize space
agree to their mesh or grid error, 0.7–4%; for Meep and MNPBEM the difference was shown to shrink as the grid or mesh
is refined. Each point is a script in
[`benchmarks/`](https://github.com/multilayerapp/PyStratify/tree/main/benchmarks) that writes its own report, and
`python benchmarks/verify_all.py` reruns the whole study in pinned environments
([benchmarks/README.md](https://github.com/multilayerapp/PyStratify/blob/main/benchmarks/README.md)).
[MATRIX.md](https://github.com/multilayerapp/PyStratify/blob/main/benchmarks/MATRIX.md) maps every check by geometry,
source and quantity, and the [Verification page](https://multilayer.app/verification.html) plots each one.

## Speed

Timings on one core, measured on 2026-11-08 ([benchmarks/TIMINGS.md](https://github.com/multilayerapp/PyStratify/blob/main/benchmarks/TIMINGS.md): each task's setup, the machine and the versions; `python benchmarks/timings.py` reruns them):

| task | time |
|---|---|
| 601-wavelength spectrum, gold nanoshell | 15 ms |
| sphere of size parameter 500, all orders | 5.4 ms |
| decay rates at 100 positions 0.5–25 nm from a gold nanoshell | 0.17 s |
| scattering pattern on a 181 × 361 (θ, φ) grid | 3.2 ms |
| 300 × 300 near-field map | 0.16 s |

More, and the accuracy to expect in every regime: [docs/NUMERICS.md](https://github.com/multilayerapp/PyStratify/blob/main/docs/NUMERICS.md).

## Documentation

| | |
|---|---|
| [User guide](https://github.com/multilayerapp/PyStratify/blob/main/docs/GUIDE.md) | the problem description, focused beams, ellipsometry and dispersion models, the sphere toolbox, conventions |
| [API reference](https://github.com/multilayerapp/PyStratify/blob/main/docs/REFERENCE.md) | every public function and class: signature, arguments, results |
| [API contract](https://github.com/multilayerapp/PyStratify/blob/main/docs/API.md) | which names are stable for 1.x, provisional, legacy or internal |
| [Numerics](https://github.com/multilayerapp/PyStratify/blob/main/docs/NUMERICS.md) | how accuracy is kept, accuracy to expect, known limitations, timings |
| [Benchmarks](https://github.com/multilayerapp/PyStratify/blob/main/benchmarks/README.md) | every comparison with another code, and how to rerun it |
| [Tests](https://github.com/multilayerapp/PyStratify/blob/main/tests/README.md) | what each test file checks |
| [Changelog](https://github.com/multilayerapp/PyStratify/blob/main/CHANGELOG.md) | what changed in each release |
| [Audit of STRATIFY](https://github.com/multilayerapp/PyStratify/blob/main/AUDIT.md) | the defects of the MATLAB code that PyStratify fixes |
| [Learn](https://multilayer.app/learn/index.html) | the theory, from Maxwell's equations to each geometry, with live figures |

The names listed as frozen in the API contract keep their meaning through every 1.x release; the provisional ones may still
change in a minor release, with a note in the changelog.

## Contributing

Questions and bug reports are welcome in [issues](https://github.com/multilayerapp/PyStratify/issues). If a result disagrees
with a paper, a measurement or another code, please
[report the discrepancy](https://github.com/multilayerapp/PyStratify/issues/new?template=physics-discrepancy.yml).
[CONTRIBUTING.md](https://github.com/multilayerapp/PyStratify/blob/main/CONTRIBUTING.md) explains how to add a reference case or
change the code, and what support to expect; see also the project's
[governance](https://github.com/multilayerapp/PyStratify/blob/main/GOVERNANCE.md) and [code of conduct](https://github.com/multilayerapp/PyStratify/blob/main/CODE_OF_CONDUCT.md).

## Tests

```bash
pip install -e ".[test]"
pytest
```

## Citing

PyStratify implements the method of STRATIFY; please cite the paper,

> I. L. Rasskazov, P. S. Carney and A. Moroz, "STRATIFY: a comprehensive and versatile MATLAB code
> for a multilayered sphere," *OSA Continuum* **3**, 2290 (2020),
> [doi:10.1364/OSAC.399979](https://doi.org/10.1364/OSAC.399979),

and the software itself: [doi:10.5281/zenodo.23287561](https://doi.org/10.5281/zenodo.23287561)
names every version and resolves to the latest; each release also has its own DOI on that Zenodo
page, which is the one to cite for the exact code you ran
([CITATION.cff](https://github.com/multilayerapp/PyStratify/blob/main/CITATION.cff)).

The formulation behind the rates of emitters in and beside multilayered spheres is derived and tested in

> I. L. Rasskazov, A. Utyushev and A. Moroz, "Numerically stable calculations for emitters interacting with a
> multilayered sphere," [arXiv:2612.41687](https://arxiv.org/abs/2612.41687) (2026).

## Licence

GPL-3.0-or-later, as STRATIFY (this is a derivative work). The planar routines derive from Byrnes's `tmm` and keep
its MIT notice (`src/pystratify/PLANAR-LICENSE.txt`).
