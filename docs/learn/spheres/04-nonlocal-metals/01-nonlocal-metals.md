---
id: nonlocal-metals
title: "Nonlocal metals: when a particle is too small for its permittivity"
geometry: spheres
chapter: Nonlocal metals
topic: nonlocality
sources: [plane_wave]
description: "Hydrodynamic electrons in metal nanoparticles: longitudinal waves, the extra boundary condition, and the blue shift of the plasmon as 1/R."
reviewed:
summary: >-
  A few nanometres from a metal's surface the electrons' pressure matters: the hydrodynamic model, the longitudinal wave
  it adds, the extra boundary condition, the blue shift of a small sphere's plasmon and its closed form, and what the
  model leaves out.
examples: [nonlocal-silver-sphere]
references:
- cite: R. Ruppin, Phys. Rev. Lett. 31, 1434 (1973)
  doi: 10.1103/PhysRevLett.31.1434
- cite: C. David and F. J. García de Abajo, J. Phys. Chem. C 115, 19470 (2011)
  doi: 10.1021/jp204261u
- cite: N. A. Mortensen, S. Raza, M. Wubs, T. Søndergaard and S. I. Bozhevolnyi, Nat. Commun. 5, 3809 (2014)
  doi: 10.1038/ncomms4809
- cite: "S. Raza, S. I. Bozhevolnyi, M. Wubs and N. A. Mortensen, J. Phys.: Condens. Matter 27, 183204 (2015)"
  doi: 10.1088/0953-8984/27/18/183204
- cite: P. B. Johnson and R. W. Christy, Phys. Rev. B 6, 4370 (1972) (silver optical constants)
  doi: 10.1103/PhysRevB.6.4370
status: draft
---

[Mie theory](learn/spheres/mie-scattering.html) with a tabulated permittivity predicts that the plasmon of a very small
metal sphere stops moving: below a radius of a few nanometres retardation is gone, and the resonance sits where
$\mathrm{Re}\,\varepsilon = -2\varepsilon_h$, with $\varepsilon_h$ the permittivity of the host, whatever the size. The reason is an assumption hidden in
$\mathbf{D} = \varepsilon\mathbf{E}$: that the displacement at a point depends on the field at that point only. The charge
of the plasmon is then a sheet of zero thickness on the surface. Real electrons cannot be compressed that far.

## Electrons with pressure

In the **hydrodynamic** model the free electrons are a charged gas whose pressure resists compression. The equation of
motion gives the free-electron current $\mathbf{J}$ one more term than Drude's:

$$
\frac{\beta^2}{\omega(\omega + i\gamma)}\,\nabla(\nabla\cdot\mathbf{J}) + \mathbf{J}
= \frac{i\varepsilon_0\omega_p^2}{\omega + i\gamma}\,\mathbf{E}, \qquad \beta^2 = \tfrac{3}{5}\,v_F^2 ,
$$

with the plasma frequency $\omega_p$, the damping $\gamma$ and the Fermi velocity $v_F$. For silver
$v_F = 1.39\times 10^6$ m/s and $\beta = 1.08\times 10^6$ m/s. The length $\beta/\omega$ sets how far from the surface the charge
spreads: about 0.2 nm at 390 nm. It is small, and it matters when it is compared with the radius and not with the wavelength.

Transverse waves have $\nabla\cdot\mathbf{J} = 0$ and do not notice the new term, so the measured permittivity still describes
them. The gas also carries **longitudinal** waves, sound in the electron gas, with the wavenumber

$$
k_L^2 = \frac{1}{\beta^2}\left[\omega(\omega + i\gamma) - \frac{\omega_p^2}{\varepsilon_\infty}\right] ,
$$

where $\varepsilon_\infty = \varepsilon + \omega_p^2/[\omega(\omega + i\gamma)]$ is what remains of the tabulated permittivity after
the free electrons are taken out: the bound ones. Below the screened plasma frequency $\omega_p/\sqrt{\varepsilon_\infty}$, $k_L$ is nearly imaginary and the wave dies within
a fraction of a nanometre of the surface.

## One more wave, one more condition

Three waves meet at the surface where there were two, and Maxwell's conditions no longer suffice. The missing one is
physical: electrons do not leave the metal, so the normal component of the free current vanishes there,
$\hat{\mathbf{n}}\cdot\mathbf{J} = 0$. With it, Ruppin extended Mie's solution to a sphere of plasma in 1973. Only the
electric multipoles $a_\ell$ change, because only they have a radial field in the metal.

For a sphere much smaller than the wavelength the result is one correction $\delta$ in the familiar polarizability:

$$
\alpha = 4\pi R^3\,\frac{\varepsilon - \varepsilon_h(1+\delta)}{\varepsilon + 2\varepsilon_h(1+\delta)}, \qquad
\delta = \frac{\varepsilon - \varepsilon_\infty}{\varepsilon_\infty}\,\frac{j_1(k_L R)}{k_L R\, j_1'(k_L R)} ,
$$

with $j_1$ the spherical Bessel function. When $|k_L R| \gg 1$ the fraction falls as $1/(k_L R)$, so the resonance
condition moves by an amount proportional to $1/R$, towards the blue.

::: example nonlocal-silver-sphere

For silver in a host of index 1.5 the full calculation gives (peaks on a 2 nm grid):

| Radius | Local peak | Nonlocal peak | Shift |
|---|---|---|---|
| 10 nm | 406 nm | 402 nm | 0.03 eV |
| 5 nm | 402 nm | 394 nm | 0.06 eV |
| 3 nm | 402 nm | 388 nm | 0.11 eV |
| 2 nm | 402 nm | 380 nm | 0.18 eV |

From 5 nm down to 2 nm the product of shift and radius stays between 0.31 and 0.36 eV nm, close to the $1/R$ law. The local peak does not move
over the same sizes. The peak is also lower, but only slightly: the pressure moves the resonance and adds almost no damping.

## Limits of the model

The electron density is taken as constant up to a hard wall. In reality it spills out over a few tenths of a nanometre; in
simple metals such as sodium this moves the resonance the other way, to the red, and the model has the wrong sign there. For
silver and gold, with their bound electrons, the blue shift agrees in sign with experiments. Small particles also show broader
resonances, from electrons scattering at the surface; the generalized model of Mortensen and co-workers adds a diffusion
term for this, which the calculator offers beside the pressure. Below a radius of about 1 nm the levels of the particle are discrete, and no
fluid of electrons describes it. The model applies in the same way to the [emitters](learn/spheres/dipole-near-a-sphere.html)
near a metal, where it bounds the quenching that a local metal lets grow without limit.
