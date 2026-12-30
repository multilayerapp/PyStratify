---
id: rough-surfaces
title: "Rough surfaces and mixtures: effective media"
geometry: films
chapter: Graded and textured surfaces
topic: effective-medium
sources: [plane_wave]
description: "Surface roughness as a mixed layer: Bruggeman and Maxwell Garnett mixing rules, their bounds, rough silicon in the ultraviolet, and where they fail."
reviewed:
summary: >-
  Roughness much finer than the wavelength acts as a thin layer of a mixture: the common mixing rules and the geometry
  each assumes, the bounds no mixture can leave, what a few nanometres do to the ultraviolet reflectance of silicon, and
  the point at which a surface scatters and the picture fails.
examples: [rough-silicon]
references:
- cite: D. A. G. Bruggeman, Ann. Phys. (Leipzig) 416, 636 (1935)
  doi: 10.1002/andp.19354160705
- cite: J. C. Maxwell Garnett, Philos. Trans. R. Soc. London A 203, 385 (1904)
  doi: 10.1098/rsta.1904.0024
- cite: D. E. Aspnes, J. B. Theeten and F. Hottier, Phys. Rev. B 20, 3292 (1979)
  doi: 10.1103/PhysRevB.20.3292
- cite: D. E. Aspnes, Am. J. Phys. 50, 704 (1982)
  doi: 10.1119/1.12734
- cite: M. A. Green, Sol. Energy Mater. Sol. Cells 92, 1305 (2008) (silicon optical constants)
  doi: 10.1016/j.solmat.2008.06.009
status: draft
---

No surface is flat to an atom. If its bumps are much smaller than the wavelength, the light does not resolve them: it
sees an average, and the rough region acts as a thin layer whose permittivity lies between those of the two media it
separates. The task is to find that permittivity.

## Mixing rules

Mix materials $a$ and $b$ with volume fractions $f$ and $1-f$. The simplest answers follow from the direction of the field.
If every boundary lies **along** the field, the field is the same in both materials and the permittivities add; if every
boundary lies **across** it, the displacement is the same and the inverses add:

$$
\varepsilon_\parallel = f\varepsilon_a + (1-f)\varepsilon_b, \qquad
\frac{1}{\varepsilon_\perp} = \frac{f}{\varepsilon_a} + \frac{1-f}{\varepsilon_b} .
$$

These are Wiener's bounds. For real, positive permittivities no arrangement of the two materials gives a value outside
them. A mixture of grains lies between, and two models cover most uses.

**Maxwell Garnett** places separate spheres of $a$ in a continuous host $b$:

$$
\frac{\varepsilon - \varepsilon_b}{\varepsilon + 2\varepsilon_b} = f\,\frac{\varepsilon_a - \varepsilon_b}{\varepsilon_a + 2\varepsilon_b} .
$$

It treats the two differently, so exchanging them changes the result. It suits inclusions that do not touch.

**Bruggeman** treats both alike: each grain, of either material, sits in the average medium, and the average is chosen so
that the grains' dipoles cancel,

$$
f\,\frac{\varepsilon_a - \varepsilon}{\varepsilon_a + 2\varepsilon} + (1-f)\,\frac{\varepsilon_b - \varepsilon}{\varepsilon_b + 2\varepsilon} = 0 .
$$

This is a quadratic equation; the physical root has $\mathrm{Im}\,\varepsilon \ge 0$.

## Roughness as a layer

Aspnes, Theeten and Hottier compared these models with ellipsometry of rough amorphous silicon, and found that a Bruggeman layer
of about half material and half void describes microscopic roughness well. That recipe became the standard one: a layer
with $f = 0.5$, whose thickness is the only fitted number. The layer's thickness is of the order of the height of the bumps,
but it is an optical thickness and need not equal the roughness an atomic-force microscope reports.

::: example rough-silicon

The effect is concentrated where the index contrast is largest and the wavelength shortest:

| Rough layer | R at 250 nm | R at 400 nm | R at 600 nm |
|---|---|---|---|
| none | 0.676 | 0.488 | 0.354 |
| 2 nm | 0.660 | 0.485 | 0.354 |
| 5 nm | 0.626 | 0.473 | 0.351 |
| 10 nm | 0.551 | 0.430 | 0.341 |

This is why the ultraviolet reflectance, and the ultraviolet end of an ellipsometric spectrum, serve as the test of
a silicon surface. It also warns about measured optical constants: a table taken from a rough or oxidized surface
that was treated as clean has the error in its $n$ and $k$, largest in the ultraviolet. A graded surface, as in the
[moth-eye structure](learn/films/moth-eye-antireflection.html), is the same idea applied slice by slice, with $f$ rising
from top to bottom.

## Limits of the model

The mixing rules are quasi-static: grains and bumps must be much smaller than the wavelength inside the material, not
only in vacuum. A larger structure **scatters**, and light leaves the reflected and transmitted beams without being
absorbed. An effective layer cannot show this, since all it can do with missing light is absorb it. Surfaces with
features near the wavelength need the [grating](learn/films/gratings.html) calculation, and those much larger the
[geometric optics of facets](learn/films/textured-surfaces.html). With metals the choice of model matters far more:
isolated grains have plasmon resonances, which the two rules place at different wavelengths, and a fraction of metal at
which the grains connect (one third in Bruggeman's model of spheres) separates an insulating film from a conducting one.
