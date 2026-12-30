---
id: focused-beams
title: "Focused beams: what a microscope records"
geometry: films
chapter: Focused beams
topic: focused-beams
sources: [focused]
description: "Films, spheres and fibres under a microscope objective: the cone of plane waves, apparent absorbance, and why scattering distorts infrared spectra."
reviewed:
summary: >-
  A microscope illuminates with a cone of light and collects another: the focused beam as a sum of plane waves, the
  apparent absorbance, what the cone does to the bands and fringes of a film, and why the infrared spectrum of a
  micrometre-sized sphere or fibre is not the spectrum of its material.
examples: [focused-film, focused-microsphere, focused-fibre]
references:
- cite: B. Richards and E. Wolf, Proc. R. Soc. London A 253, 358 (1959)
  doi: 10.1098/rspa.1959.0200
- cite: B. J. Davis, P. S. Carney and R. Bhargava, Anal. Chem. 82, 3474 (2010)
  doi: 10.1021/ac902067p
- cite: P. Bassan et al., Analyst 134, 1586 (2009)
  doi: 10.1039/b904808a
- cite: T. van Dijk, D. Mayerich, P. S. Carney and R. Bhargava, Appl. Spectrosc. 67, 546 (2013)
  doi: 10.1366/12-06847
- cite: I. L. Rasskazov, R. Singh, P. S. Carney and R. Bhargava, Appl. Spectrosc. 73, 859 (2019)
  doi: 10.1177/0003702819844528
- cite: X. Zhang, J. Qiu, J. Zhao, X. Li and L. Liu, J. Quant. Spectrosc. Radiat. Transf. 252, 107063 (2020) (PMMA in the infrared)
  doi: 10.1016/j.jqsrt.2020.107063
status: draft
---

A plane wave is an idealization that a spectrometer with a collimated beam nearly meets and a microscope does not. An
objective of numerical aperture $\mathrm{NA} = \sin\theta_\mathrm{max}$ (in air) sends light in from every direction inside a
cone, and a condenser collects what comes out inside another. For an infrared microscope with $\mathrm{NA} = 0.5$ the cone
reaches 30° from the axis. What is recorded depends on the cone as well as on the object.

## A focused beam is a sum of plane waves

Richards and Wolf's description of an aplanatic lens assigns a plane wave to each point of its pupil. A ray at the
height $f\sin\theta$ is refracted into the direction $\theta$, its polarization turned with it, and conservation of
energy gives its amplitude the factor $\sqrt{\cos\theta}$. The focal field is the integral of these plane waves over the
cone. A Cassegrain objective, built from two mirrors, has a central obscuration, so its cone is hollow: only angles between
$\theta_\mathrm{min}$ and $\theta_\mathrm{max}$ arrive.

The problem is linear. The object's response to each plane wave is a known calculation, and the focused result is
their sum: of powers where the plane waves leave in separate directions, of amplitudes where they overlap.

## Apparent absorbance

The instrument records the collected power $P$, compares it with the power $P_\mathrm{ref}$ collected without the object, and
reports

$$
A = -\log_{10}\frac{P}{P_\mathrm{ref}} .
$$

It is called an absorbance, but it counts everything that keeps light from the detector: absorption, reflection, and
scattering out of the condenser's cone.

## A film under the cone

A flat film sends each plane wave on in its own direction, so the powers add: the recorded transmittance is the mean of
$T(\theta)$, for s and p light, over the pupil. Two things follow. The path inside the film grows as $1/\cos\theta_f$, with
$\theta_f$ the angle inside, up to 6 % longer at the edge of the cone for $\mathrm{NA} = 0.5$ and $n = 1.48$, so strong bands read
higher. And the interference fringes, whose phase $4\pi n d\cos\theta_f/\lambda$ varies across the cone, partly average out.

::: example focused-film

For 5 µm of PMMA the carbonyl band at 1740 cm⁻¹ reads 1.402 in the cone and 1.352 in the collimated beam, and between
1950 and 2700 cm⁻¹ the fringes are about a fifth weaker. The film's spectrum is changed by hundredths of an
absorbance unit, in a way that can be computed and removed.

## A sphere under the cone

A sphere with a size near the wavelength is another matter. It scatters into all directions, and the scattered light
that falls into the condenser arrives together with the direct beam and interferes with it. For the powers at the detector,

$$
P = P_\mathrm{direct} + P_\mathrm{interference} + P_\mathrm{scattered,\,collected} .
$$

By the optical theorem the middle term removes the extinguished power; the last term returns part of it. The
calculation expands the focused beam in the multipoles of [Mie theory](learn/spheres/mie-scattering.html), the same
coefficients $a_\ell$, $b_\ell$ with new weights.

::: example focused-microsphere

At 2000 cm⁻¹, where PMMA hardly absorbs, the sphere of radius 5 µm records $A = 0.20$; absorption alone would give 0.012. Its
strongest recorded features are not at the strongest bands of the material. The carbonyl band is displaced as well: it peaks near
1760 cm⁻¹ in the record and near 1740 cm⁻¹ in the absorbed power (on the example's 10 cm⁻¹ grid). Around a band the index $n$
passes through a dispersive curve, the scattering follows it, and an asymmetric line results. Bassan and co-workers
traced such distortions in the infrared spectra of biological cells to resonant Mie scattering. Read as chemistry, the shift
would be a change of bonding that is not there. With a model of the sphere the process can be inverted, as van Dijk and
co-workers did to recover the material's spectrum from intact spheres.

## A fibre: polarization from shape

An infinite [cylinder](learn/cylinders/infinite-cylinder.html) scatters differently for light polarized along its axis and
across it.

::: example focused-fibre

The polymer in this calculation is isotropic, yet the two polarizations differ: at 1040 cm⁻¹ the record is 0.93 along the
fibre and 1.11 across it. The ratio of the two bands is often read as the orientation of the molecules, so the part
made by shape has to be computed first.

## Limits of the model

The lens is perfect, the source fills the pupil evenly, and the detector counts all the light in the condenser's cone.
An aperture, a tightly filled pupil and the detector's nonlinearity are separate settings of the calculator. The
sphere and the fibre stand alone in a uniform medium: the slide beneath a real particle reflects light back onto it, and
is left out.
