---
id: magnetized-layers
title: "Magnetized layers: Faraday rotation in thin films"
geometry: films
chapter: Beyond isotropic layers
topic: magneto-optics
sources: [plane_wave]
description: "Magneto-optic layers in a stack: gyration, circular waves, Faraday rotation, why it is not optical activity, and how a microcavity multiplies it."
reviewed:
summary: >-
  A magnetized layer turns the polarization of light: the gyrotropic permittivity, its two circular waves, the
  rotation of a single pass, the difference from the rotation of a chiral layer, and the enhancement of the rotation in
  a microcavity, with the price paid for it.
examples: [faraday-microcavity]
references:
- cite: A. K. Zvezdin and V. A. Kotov, Modern Magnetooptics and Magnetooptical Materials (Taylor & Francis, 1997)
  doi: 10.1201/9780367802608
- cite: M. Inoue, K. Arai, T. Fujii and M. Abe, J. Appl. Phys. 83, 6768 (1998)
  doi: 10.1063/1.367789
- cite: M. Inoue, K. Arai, T. Fujii and M. Abe, J. Appl. Phys. 85, 5768 (1999)
  doi: 10.1063/1.370120
status: draft
---

A magnetized material treats left and right circular light differently. An iron garnet a fraction of a micrometre thick
turns the polarization of transmitted light by a fraction of a degree; optical isolators, magnetic imaging films
and the reading of magneto-optic discs all rest on that rotation.

## The gyrotropic tensor

To first order in the magnetization the permittivity gains an antisymmetric part, described by one vector, the
**gyration** $\mathbf{g}$ along the magnetization:

$$
\mathbf{D} = n^2\,\mathbf{E} + i\,\mathbf{g}\times\mathbf{E} .
$$

For light travelling along $\mathbf{g}$ the solutions are the two circular polarizations, with the indices

$$
n_\pm = \sqrt{n^2 \pm g} \approx n \pm \frac{g}{2n} .
$$

Linearly polarized light is an equal sum of the two. After a distance $d$ they have slipped by the phase
$2\pi(n_+ - n_-)d/\lambda$, and their sum is linear again, turned by half of that phase, the **Faraday rotation**

$$
\theta_F = \frac{\pi d}{\lambda}\,(n_+ - n_-) \approx \frac{\pi g\, d}{n\lambda} .
$$

With $n = 2.3$ and $g = 0.01$ at 630 nm this is 1.24° per micrometre, and 0.170° for the 137 nm layer used below. An
imaginary part of $g$ makes the two waves absorb differently, and the light leaves slightly elliptical.

## Why a mirror doubles it

A [chiral](learn/films/chiral-films.html) layer also turns polarization, but its rotation is tied to the direction of
travel: light sent back through the layer turns back. The sense of the Faraday rotation is tied to $\mathbf{g}$, which
does not care which way the light goes, so a second pass in the opposite direction **adds**. This is the breaking of
reciprocity on which an isolator depends. It is also why the rotation can be multiplied by putting the layer between
mirrors, where the light crosses it many times.

## A garnet in a microcavity

Inoue and co-workers computed this for a magnetic layer inside one-dimensional photonic crystals. The structure is
a [Fabry–Perot cavity](learn/films/fabry-perot-etalons.html): two
[quarter-wave mirrors](learn/films/bragg-mirrors.html) around a half-wave layer, which here is the garnet. At
normal incidence the two circular waves do not mix, so each sees its own scalar stack, with index $n_+$ or $n_-$ in the
garnet and amplitudes $t_+$ and $t_-$. The light that comes out in the crossed polarization is

$$
T_{p\to s} = \frac{n_\mathrm{out}}{n_\mathrm{in}}\,\frac{|t_+ - t_-|^2}{4} ,
$$

and as long as the light stays nearly linear, $\sin^2\theta = T_{p\to s}/T$ gives the rotation. The two circular
resonances lie at slightly different wavelengths; between them the phases of $t_+$ and $t_-$ run past each other quickly,
and the rotation follows the cavity's finesse.

::: example faraday-microcavity

With the example's layers the rotation at the resonance is

| Mirror pairs on each side | T at 630 nm | Rotation | Against a single pass |
|---|---|---|---|
| 2 | 0.957 | 0.68° | 4.0 |
| 3 | 0.957 | 1.38° | 8.1 |
| 4 | 0.954 | 2.85° | 17 |
| 5 | 0.944 | 5.86° | 34 |
| 6 | 0.904 | 11.9° | 70 |

Each added pair multiplies the rotation by about $(n_H/n_L)^2 = 2.07$, as it does the finesse. The price is bandwidth:
the resonance narrows by the same factor. At six pairs the splitting of the two circular resonances is no longer small
beside their width, and the transmittance starts to fall.

## Limits of the model

The calculation takes a uniform, saturated magnetization and a constant $g$; in a real garnet $g$ and the absorption both
rise steeply towards the ultraviolet, and the absorption sets how many passes are worth having. The layers here are
lossless, which overstates the largest rotations. Terms of second order in the magnetization, a birefringence, are left
out; if they matter, they can be entered as a crystal. In the calculator a magnetized layer can be lit by a plane wave,
circular light or a dipole, but not by a focused beam.
