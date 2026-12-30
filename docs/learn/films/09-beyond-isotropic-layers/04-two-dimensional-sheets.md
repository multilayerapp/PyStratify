---
id: two-dimensional-sheets
title: "Two-dimensional sheets: graphene on a film and around a wire"
geometry: films
chapter: Beyond isotropic layers
topic: sheets
sources: [plane_wave]
description: "Atomically thin sheets as a surface conductivity: the boundary condition, graphene's 2.3 % absorption, its contrast on oxide, and plasmons on a wire."
reviewed:
summary: >-
  A one-atom-thick layer has no bulk index, but it has a sheet conductivity: the boundary condition it imposes, the
  absorption of graphene in free space, why oxidized silicon makes a single layer visible, the Drude response in the
  infrared, and the plasmon of a wire wrapped in graphene.
examples: [graphene-on-silica, graphene-coated-wire]
references:
- cite: R. R. Nair et al., Science 320, 1308 (2008)
  doi: 10.1126/science.1156965
- cite: P. Blake et al., Appl. Phys. Lett. 91, 063124 (2007)
  doi: 10.1063/1.2768624
- cite: "L. A. Falkovsky, J. Phys.: Conf. Ser. 129, 012004 (2008)"
  doi: 10.1088/1742-6596/129/1/012004
- cite: G. W. Hanson, J. Appl. Phys. 103, 064302 (2008)
  doi: 10.1063/1.2891452
- cite: M. Riso, M. Cuevas and R. A. Depine, J. Opt. 17, 075001 (2015)
  doi: 10.1088/2040-8978/17/7/075001
status: draft
---

Graphene is one atom thick. An index of refraction, a property of a bulk, can be assigned to it only together with an
assumed thickness, and only their combination matters. The quantity with a meaning of its own is the **sheet
conductivity** $\sigma$: the current per unit width that flows in the sheet for a given field along it.

## The sheet as a boundary condition

A current $\mathbf{K} = \sigma\mathbf{E}_\parallel$ in the plane makes the tangential magnetic field jump by $\mathbf{K}$
across it, while the tangential electric field stays continuous. A sheet is thus no layer of the stack: it changes the
matching at one interface. At normal incidence between media 1 and 2 the Fresnel coefficients become

$$
r = \frac{n_1 - n_2 - \sigma Z_0}{n_1 + n_2 + \sigma Z_0}, \qquad
t = \frac{2 n_1}{n_1 + n_2 + \sigma Z_0} ,
$$

with $Z_0 \approx 377$ Ω the impedance of free space. The [transfer matrix](learn/films/transfer-matrix.html) then runs as
before, with these coefficients at that interface.

## Two per cent

In visible light, at photon energies well above twice the Fermi energy $E_F$, graphene absorbs by lifting electrons between
its two bands, and the conductivity takes the universal value $\sigma = e^2/4\hbar$, or

$$
\sigma Z_0 = \pi\alpha = 0.0229 ,
$$

where $\alpha$ is the fine-structure constant. For a free sheet in air, $t = 2/(2+\sigma Z_0)$ and the absorptance is
$4\sigma Z_0/(2+\sigma Z_0)^2 \approx \pi\alpha$, or 2.3 %, which Nair and co-workers measured. The reflectance is
$(\sigma Z_0/2)^2$, about $10^{-4}$.

## Making it visible

The sheet's absorption is proportional to the intensity of the field where it lies. On oxidized silicon the oxide sets that
field: light reflected at the silicon interferes with the incident light, and at the right thickness the surface sits near
a maximum. Blake and co-workers showed that this is why a single layer can be seen in an ordinary microscope on some
oxides and not on others.

::: example graphene-on-silica

The largest contrast $(R_0 - R)/R_0$ is 12.1 % at 585 nm for 300 nm of oxide, 11.9 % at 545 nm for 280 nm, and 11.8 % at
535 nm for 90 nm. It occurs near the minima of the bare wafer's reflectance, where little light is left to compare with.
On
200 nm of oxide the contrast at 550 nm is below half a per cent: the sheet is there, and green light does not show it.

## The infrared: a tunable metal

At photon energies below $2E_F$ the interband absorption is blocked, because the final states are filled, and the electrons
respond as a two-dimensional gas:

$$
\sigma(\omega) \approx \frac{e^2 E_F}{\pi\hbar^2}\,\frac{i}{\omega + i\gamma} ,
$$

for $E_F$ large against the thermal energy. PyStratify uses this term at finite temperature together with the interband
term (Falkovsky; Hanson). A gate voltage changes $E_F$, so this is a metal whose electron density can be tuned.
Its imaginary conductivity supports surface plasmons at mid-infrared and terahertz frequencies.

## A wire wrapped in graphene

Wrap the sheet around a thin dielectric wire of radius $R$ and index $n_c$. For a field across the wire, the current runs
around the circumference and piles up charge on two sides. In the quasi-static limit the sheet adds to the core's
permittivity,

$$
\varepsilon_\mathrm{eff} = n_c^2 + \frac{i\sigma Z_0}{k_0 R} ,
$$

and the wire resonates where $\mathrm{Re}\,\varepsilon_\mathrm{eff} = -\varepsilon_h$, with $\varepsilon_h$ the permittivity
outside. With the Drude conductivity this puts the resonance at

$$
\omega_0^2 \approx \frac{e^2 E_F}{\pi\hbar^2\varepsilon_0 R\,(n_c^2 + \varepsilon_h)} ,
$$

so its wavelength grows as $\sqrt{R/E_F}$.

::: example graphene-coated-wire

At $E_F = 0.6$ eV and $R = 50$ nm the full calculation peaks at 8.4 µm, where the quasi-static estimate gives 8.38 µm. A
Fermi level of 0.4 eV moves it to 10.3 µm, and a radius of 100 nm to 11.8 µm. The radius is some 170 times smaller than the
wavelength, yet it absorbs about as much light as falls on it. For a field along the wire there is nowhere for charge to
pile up, and only the weak ohmic absorption is left.

## Limits of the model

The conductivity is local: it does not depend on how fast the field varies along the sheet, which fails for plasmons much
shorter than those here. The sheet is flat, clean and continuous, with one damping constant for all scattering. An imported
graphene film on a wafer also carries residues and water, whose nanometre thickness changes the contrast by an amount
similar to that of another layer. In the calculator a sheet can be lit by a plane
wave, circular light or a dipole, but not by a focused beam.
