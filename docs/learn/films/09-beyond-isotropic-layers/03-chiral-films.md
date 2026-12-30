---
id: chiral-films
title: "Chiral layers and circular dichroism"
geometry: films
chapter: Beyond isotropic layers
topic: chirality
sources: [plane_wave]
description: "Chiral films and particles: the chirality κ, circular dichroism and optical rotation, the dissymmetry factor, and what scattering does to them."
reviewed:
summary: >-
  How a layer of chiral molecules enters an optical calculation: the chirality κ beside the index, its two circular
  waves, circular dichroism and the dissymmetry factor g, why a film's dichroism at normal incidence obeys the
  Beer–Lambert law exactly, how κ follows from a measured spectrum, and why a microsphere of the same material shows a
  different spectrum.
examples: [chiral-film, chiral-microsphere]
references:
- cite: E. U. Condon, Rev. Mod. Phys. 9, 432 (1937)
  doi: 10.1103/RevModPhys.9.432
- cite: W. Kuhn, Trans. Faraday Soc. 26, 293 (1930)
  doi: 10.1039/TF9302600293
- cite: C. F. Bohren, Chem. Phys. Lett. 29, 458 (1974)
  doi: 10.1016/0009-2614(74)85144-4
- cite: X. Zhang, J. Qiu, J. Zhao, X. Li and L. Liu, J. Quant. Spectrosc. Radiat. Transf. 252, 107063 (2020) (PMMA in the infrared)
  doi: 10.1016/j.jqsrt.2020.107063
status: draft
---

A molecule that differs from its mirror image absorbs left and right circular light differently. The difference is
**circular dichroism** (CD), usually a thousandth of the absorption or less, and it is the standard measure of the
handedness and the folding of molecules. A film of such molecules is still isotropic, yet one index no longer
describes it.

## Chirality beside the index

In a chiral medium the electric field also drives a magnetization, and the magnetic field a polarization. In relative
units, with the time factor $e^{-i\omega t}$,

$$
\mathbf{D} = \varepsilon\,\mathbf{E} + i\kappa\,\mathbf{H}, \qquad \mathbf{B} = \mu\,\mathbf{H} - i\kappa\,\mathbf{E} .
$$

The solutions are circular waves with indices

$$
n_L = n + \kappa, \qquad n_R = n - \kappa .
$$

The real part of $\kappa$ delays one against the other and turns linear polarization, by $2\pi\,\mathrm{Re}\,\kappa\, d/\lambda$
in magnitude: **optical rotation**. The imaginary part makes them absorb differently. Spectroscopists quote the ratio of
the difference to the mean, Kuhn's **dissymmetry factor**

$$
g = \frac{A_L - A_R}{(A_L + A_R)/2} = \frac{2\,\mathrm{Im}\,\kappa}{k} ,
$$

where $k = \mathrm{Im}\, n$ and the second form holds for the material itself.

## A film obeys the Beer–Lambert law, exactly

At normal incidence the reflection at an interface depends on the impedances of the two media, and $\kappa$ does not
enter them. A reflected wave also changes its handedness: a left wave going down returns as a right wave going up.
One round trip in the film therefore gains the phase $2\pi[(n+\kappa) + (n-\kappa)]d/\lambda$, from which $\kappa$ cancels.
Interference is the same for both polarizations, and only the single crossing tells them apart:

$$
\frac{T_L}{T_R} = e^{-8\pi\,\mathrm{Im}\,\kappa\, d/\lambda}, \qquad
\Delta A = -\log_{10}\frac{T_L}{T_R} = \frac{8\pi\, d\,\mathrm{Im}\,\kappa}{\lambda \ln 10} .
$$

The absorbance $A$ itself does contain reflections and interference. The measured ratio $\Delta A/A$ is therefore not
quite the material's $g$, least of all for a thin film, where the reflections are a large part of $A$.

::: example chiral-film

At the band's centre $\mathrm{Im}\,\kappa = gk/2 = 1.8\times 10^{-4}$, and 2 µm of film gives $\Delta A = 6.8\times 10^{-4}$.
A change of thickness scales the whole curve.

## Where κ comes from

A single absorption band is described by one oscillator, as Condon derived it from the molecule's electric and magnetic
transition moments:

$$
\kappa(\nu) = \frac{C\,\nu}{\nu_0^2 - \nu^2 - i\gamma\nu} ,
$$

with the centre $\nu_0$, the width $\gamma$, and $C$ fixed by $g$ at the centre. The real part, dispersive in shape,
reaches beyond the band where nothing is absorbed. The two parts belong together: like $n$ and $k$ they satisfy
Kramers–Kronig relations, so a measured $\mathrm{Im}\,\kappa$ determines $\mathrm{Re}\,\kappa$ up to what lies outside
the measured range. A table of $\kappa$ can be checked the same way, although the relations are blind to a common factor.
Passivity sets a bound: neither circular wave may grow, so $|\mathrm{Im}\,\kappa| \le k$, or $|g| \le 2$.

## A particle is not a film

Bohren solved the sphere of a chiral material in 1974. Its extinction holds scattering as well as absorption, and
scattering depends on $\mathrm{Re}\,\kappa$ as well as $\mathrm{Im}\,\kappa$. The dispersive real part then appears in
what looks like an absorption measurement.

::: example chiral-microsphere

For a radius of 0.25 µm, much smaller than the wavelength of 5.8 µm, extinction and absorption differ between left and
right light by nearly the same amount. At 2.5 µm the extinction difference changes sign within the band: it is positive
at 1694 cm⁻¹, slightly negative at the band's centre and most negative near 1768 cm⁻¹, while the absorption
difference stays positive. A sign change in the CD of particles or cells is therefore no proof of two bands or of two
species; it can be scattering.

## Limits of the model

The film is isotropic: molecules point in every direction. Oriented molecules or a stretched film add linear dichroism
and birefringence, which leak into a CD measurement through imperfect optics. In the lab calculator the oriented film and
the errors of the instrument are separate settings. The dissymmetry here is an illustrative value: PMMA is not chiral.
