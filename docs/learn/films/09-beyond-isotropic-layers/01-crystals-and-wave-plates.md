---
id: crystals-and-wave-plates
title: "Crystal layers and wave plates"
geometry: films
chapter: Beyond isotropic layers
topic: anisotropy
sources: [plane_wave]
description: "Birefringent layers in a film stack: ordinary and extraordinary waves, retardance, wave plates, and why the calculation needs 4 × 4 matrices."
reviewed:
summary: >-
  A layer whose index depends on the direction of the field: the permittivity tensor and the two waves it carries, the
  extraordinary index at an angle, retardance and the half-wave plate, the polarization a crystal converts, and the
  4 × 4 matrix that replaces two separate calculations for s and p light.
examples: [liquid-crystal-wave-plate]
references:
- cite: D. W. Berreman, J. Opt. Soc. Am. 62, 502 (1972)
  doi: 10.1364/JOSA.62.000502
- cite: P. Yeh, J. Opt. Soc. Am. 69, 742 (1979)
  doi: 10.1364/JOSA.69.000742
- cite: N. C. Passler and A. Paarmann, J. Opt. Soc. Am. B 34, 2128 (2017)
  doi: 10.1364/JOSAB.34.002128
status: draft
---

In an isotropic layer the displacement $\mathbf{D} = \varepsilon\mathbf{E}$ points along the field, and one number
describes the material. In a crystal, a stretched polymer or an aligned liquid crystal the electrons move more easily
along some directions than along others, and $\varepsilon$ becomes a tensor. For the most common case, a **uniaxial**
layer with optic axis $\hat{\mathbf{c}}$,

$$
\boldsymbol{\varepsilon} = n_o^2\,(\mathbf{1} - \hat{\mathbf{c}}\hat{\mathbf{c}}) + n_e^2\,\hat{\mathbf{c}}\hat{\mathbf{c}} ,
$$

with the ordinary index $n_o$ for fields across the axis and the extraordinary index $n_e$ for fields along it.

## Two waves in one layer

A plane wave with a given direction has two solutions in such a layer. The **ordinary** wave has its field across the
axis and travels with $n_o$ whatever its direction. The **extraordinary** wave has a field component along the axis, and
its index depends on the angle $\vartheta$ between the wavevector and the axis:

$$
\frac{1}{n(\vartheta)^2} = \frac{\cos^2\vartheta}{n_o^2} + \frac{\sin^2\vartheta}{n_e^2} ,
$$

from $n_o$ along the axis, where the two waves are the same, to $n_e$ across it. The orientation of the axis is
therefore as much a parameter of the layer as its indices. The calculator gives it by two angles: the tilt from the
layer's normal, and the azimuth $\varphi$ from the plane of incidence.

## Retardance and the wave plate

Take the axis in the plane of the layer (tilt 90°) and light at normal incidence. The part of the field along the axis
gains the phase $2\pi n_e d/\lambda$, the part across it $2\pi n_o d/\lambda$, and they leave with the **retardance**

$$
\Gamma = \frac{2\pi}{\lambda}\,(n_e - n_o)\, d .
$$

Resolve linearly polarized light along the two directions, delay one part by $\Gamma$, and project the sum on the
polarization perpendicular to the incident one. If reflections are neglected, the converted fraction is

$$
T_{s\to p} = \sin^2(2\varphi)\,\sin^2\!\frac{\Gamma}{2} .
$$

At $\varphi = 45°$ and $\Gamma = \pi$, a **half-wave plate**, all of the light changes polarization; $\Gamma = \pi/2$ is
the quarter-wave plate, which makes it circular. At $\varphi = 0$ or 90° nothing is converted: the light is then one of
the layer's own two waves.

For $n_e - n_o = 0.22$ and $d = 1.25$ µm the half-wave condition $\lambda = 2(n_e - n_o)d$ falls at 550 nm.

::: example liquid-crystal-wave-plate

The computed conversion follows the formula to within a few thousandths. What is left is reflection: the
glass matches $n_o$ but not $n_e$, so the extraordinary wave meets two weak mirrors and the layer is a faint
[etalon](learn/films/fabry-perot-etalons.html) for one of its two waves. In a layer with a larger mismatch, or between
metal electrodes, this correction is no longer small and the formula is only a guide.

## Why the matrix is 4 × 4

In an isotropic stack s and p light never mix, and each has its own $2\times 2$
[transfer matrix](learn/films/transfer-matrix.html). An axis out of the plane of incidence couples them: s light goes
in, and s and p come out. Berreman wrote Maxwell's equations for the four tangential field components
$\Psi = (E_x, H_y, E_y, -H_x)$, which are continuous across every interface, as one first-order system,

$$
\frac{\mathrm{d}\Psi}{\mathrm{d}z} = \frac{2\pi i}{\lambda}\,\Delta\,\Psi ,
$$

whose $4\times 4$ matrix $\Delta$ holds the tensor and the angle of incidence. Its four eigenvectors are the layer's four
waves, two forward and two backward; matching them at each interface gives the stack's reflection and transmission as
$2\times 2$ **Jones matrices** instead of single coefficients. The spectra then have four parts instead of two: each
incident polarization, seen in each outgoing one. PyStratify solves the interfaces with scattering matrices, which stay
accurate where a product of transfer matrices would lose its digits to strongly evanescent waves.

## Limits of the model

The axis is uniform within a layer. A twisted or bent liquid crystal is entered as many thin slices with a slowly
turning axis, enough of them that the result no longer changes. The indices here are constants chosen for illustration;
in a real liquid crystal both depend on wavelength and temperature. In the calculator a crystal layer can be lit by a
plane wave, circular light or a dipole, but not by a focused beam.
