# PyStratify numerics

How PyStratify keeps every quantity finite and accurate, what accuracy to expect, its known limitations and typical
timings. The comparisons with other codes are in [benchmarks/README.md](https://github.com/multilayerapp/PyStratify/blob/main/benchmarks/README.md).

The transfer matrices of the method are products of Riccati–Bessel functions ψ_l, ξ_l at
different arguments. Past the size parameter they over- and underflow, and inside thin metal
shells their differences cancel long before that: in the 3-nm gold shell of OSAC Fig. 2(b) a
direct product violates the interface conditions by ~50 % at l = 14, while an emitter a few nm
from a metal needs l ≈ 500–1000. PyStratify keeps the physics and changes the representation.

* **Special functions as complex logarithms** (`riccati.py`). Orders up to |x| + 32 come from
  the exponentially scaled AMOS routines, which are exact near the zeros of ψ; higher orders from
  the stable recurrences, downward for ψ and upward for ξ, so the cost does not grow with the
  truncation order. In gain media AMOS's `hankel1e` returns spurious zeros and `yve` is
  mis-scaled; there the unscaled `hankel1` is used. Off the real axis ψ has no zeros, so a zero
  from AMOS is underflow (scaled `jve` underflows below n = |x| once Im x ≳ 1000) and the
  recurrence takes over. Accuracy is ≤ 1e-10 against extended-precision mpmath for orders
  0–2500, |x| from 1e-6 to 3000, Im x up to 700 and gain, and 1e-12 at 1500 + 1500i; spheres
  with |mx| = 3·10⁴ and Im(mx) = 8·10⁴ match BHMIE to 2e-12.
* **Scaled two-sided recursion** (`solver.py`). The regular solution is swept outwards through
  ρ = Rξ/ψ and the outgoing solution inwards through σ = Sψ/ξ, both carried as logarithms, so a
  ratio that falls to e⁻⁷⁰⁰ across a thick shell keeps full precision instead of turning
  subnormal. At high order ψ'/ψ ≈ (l+1)/x on both sides of an interface, so the mismatch that
  sets ρ is a small difference of large numbers; it is never formed by subtraction but
  assembled from the material contrast and the small ratios ψ_{l+1}/ψ_l, ξ_{l−1}/ξ_l. Each
  amplitude uses the better-conditioned of the value and derivative matching equations. The
  approach follows Yang (2003), Peña & Pal (2009), Ladutenko et al. (2017), Majic & Le Ru (2020)
  and Zhang (2025).
* **Decay rates from the Green's function.** The radiative rate, the Ohmic loss and the total
  rate (LDOS) are three independent sums, and `DecayRates.balance_error` checks
  total = radiative + nonradiative. The loss includes magnetic loss, Im(μ)|H|², as well as
  Im(ε)|E|². Sums are truncated from the geometry and accepted only when
  a remainder estimate meets `tol`; an unconverged position is flagged, never silently
  truncated.
* **Dipole far fields from reciprocity.** The far-field amplitude of a source (p, m) at r₀ in
  direction n̂ with polarisation ê is p·E(r₀) − m·H(r₀) for the plane wave ê incident from n̂,
  which `solve` and `solve_chiral` provide in every layer (Pasteur media are reciprocal, so this
  holds inside chiral shells). Rotating the emitter onto the z axis leaves only m = 0, ±1
  multipoles, so any position and complex orientation costs one set of π_l, τ_l; total and
  helicity-resolved powers are summed from orthogonal multipole amplitudes. Every emitter is
  six basis sources (unit p and m along x, y, z), so fixed sources and orientation averages are
  one bilinear form in the source covariance ⟨ss†⟩, exact rather than sampled. For an emitter
  in the host the direct dipole field is added in closed form, so the truncation depends on the
  particle and not on the emitter's distance.
* **Chiral shells** (`chiral.py`). In a Pasteur medium the field splits into Beltrami waves of
  helicity ±1 with wavenumbers k₀(n ± κ), and an interface mixes them only through its impedance
  contrast. The regular solution is swept outwards as a 2 × 2 matrix ρ with the same scaling as
  the achiral solver: the matrix Möbius step is assembled from the index, chirality and impedance
  contrasts (no cancellation of the large l/x parts), and ρ is carried as element-wise
  logarithms so it survives falling below the double range across thick absorbing shells.
  The layer amplitudes follow inwards from the host through the inverse of the same step, in
  element-wise logarithms as well.
* **Chiral films** (`chiral_planar.py`). Each layer carries four Beltrami plane waves (two helicities,
  two directions) with normal wavenumbers k_z,± = (k₀²(n ± κ)² − k_x²)^½; the tangential E and H of the
  four are matched at every interface and the layers are chained as 2 × 2-block scattering matrices
  (Redheffer star product), batched over wavelength and angle, so a thick absorbing or evanescent layer
  never overflows. The forward wave of a helicity is the branch continuous with k_± (Re k_z/k_± > 0,
  decaying on a tie), which is the decaying one in every passive medium and stays correct where
  |Im κ| > Im n amplifies one helicity. A thick lossless or absorbing window before the exit medium is
  incoherent with its polarization kept: a coherency-matrix recursion in the window's helicity basis.
  A layer exactly at its own critical angle has no plane-wave basis and the error grows as
  ε/|k_z/k_±| there (`benchmarks/CHIRAL_PLANAR_CHECKS.md` records the floor).
* **Chiral cylinders** (`chiral_cylinder.py`). In a chiral layer the two helicity channels M ± N have
  their own radial wavenumbers q_± = (k₀²(n ± κ)² − β²)^½, so each channel carries its own scaled
  Bessel pair and the per-order propagation of the achiral sweep becomes element-wise: crossing a
  layer, a reflection element (c, e) is multiplied by the ratio of the log-scales of its outgoing
  channel c and its regular channel e. For an achiral layer this is the scalar factor of
  `solve_cylinder`, whose host basis, normalisation and signs the T-matrix keeps. Interior amplitudes
  are element-wise logarithms, as there.
* **Focused beams on chiral samples and circular pupils** (`focused.py`). A circular pupil is a plane
  wave of one helicity before the objective, and the aplanatic lens keeps the helicity of every ray
  (i u × A = ±A on each ray), so a left pupil is helicity +1 throughout the cone. Films: each ray
  takes the helicity R and T of `solve_chiral_films`, and a linear or unpolarized pupil half the trace
  of the power kernel. Spheres: on the axis and under Koehler illumination the beam splits into its
  two helicities incoherently, and helicity s meets an achiral sphere with the diagonal
  (T₀₀ + s T₀₁, T₁₁ + s T₁₀); an offset beam couples the (TM, TE) block in full. Cylinders: the mirror
  y → −y that the achiral code uses to double the rows +s_y turns a chiral cylinder into its
  enantiomer, so the rows −s_y are taken from the rotation by π about the beam axis instead, which is
  proper (t(−β)_m = t(β)_{−m}); with the focus on the plane x = 0 and under Koehler illumination that
  is still a doubling, off it a second row. The Gaussian fill weights the pupil amplitude by
  exp(−sin²θ / (f0 sin θ_max)²), normalized to unit power through the annulus.
* **A film detected through a finite aperture** (`aperture.py`). The collected plane waves are summed
  in the image plane, the conjugate of the plane `collection_focus` (default the focus), through the
  stack's (p, s) Jones matrix (`solve_chiral_films`), and the z flux is integrated over the aperture.
  A pupil Jones vector splits into its two helicities, each ray carries e^{iσφ}, and the lab-frame
  components leave only the azimuthal orders m = 0, ±2, so the azimuth is the Bessel closure
  ∫ e^{imφ} e^{iχ cos(φ − φ_ρ)} dφ = 2π iᵐ J_m(χ) e^{imφ_ρ}. A disc keeps the products m = m'. A square
  keeps m − m' = 0 and ±4, whose integrals over the arcs of the circle of radius ρ inside it are
  2π − 8α and −2 sin 4α, α = arccos(a/ρ) beyond ρ = a; the substitution ρ = a / cos α removes the square
  root at the corner's onset. The u and ρ integrals are Gauss–Legendre, split at the pupil's and
  condenser's edges and the lossless critical angles, with both node counts doubled until the power
  changes by less than the tolerance. A thick incoherent window before the exit medium is crossed once,
  with its back face's Fresnel transmission and the phase of a relay corrected for the exit medium:
  the plate's spherical aberration. Reflections inside it are neglected (they return defocused by
  2 t_w / n_w).
* **Instrument artifacts** (`instrument.py`). The photometric maps are closed forms, the thickness spread's
  averages ⟨10^(−Ax)⟩ included (sinh(u)/u by its series below |u| = 1e-4; the Gaussian cut at zero thickness through
  log Φ, finite at any A w²). An oriented film's Jones matrix exp(i k0 d N) uses the closed 2 × 2 square root, from
  the principal roots of the eigenvalues (metal-like tensors included), and exponential (sinh(q)/q by its series
  below |q| = 1e-6), against scipy's `sqrtm` and `expm` to 1e-12. The PEM's intensity is sampled at 64 equally spaced times of one
  period and Fourier projected; that is exact to 1e-14 against 1024 samples, as the harmonics of
  cos(δ0 sin ωt) fall as J_n(δ0). The FT-IR recording is an FFT round trip of the interferogram: each bin loses
  about 1e-16 of the spectrum's peak, so a bin at 1 % of the peak keeps 1e-14 of its absorbance.
* **Decay rates of any source** (`rates.py`). In the emitter's layer a source (p, m, Q) drives
  each helicity channel s through q_s = p + i s m/Z plus (1/6)Q:∇; the direct field is the dyadic
  expansion of Tai, the reflected one follows from the 2 × 2 R, S of the layer evaluated scaled
  at the emitter, B = (1 − RS)⁻¹R(D_ψ + S D_ξ), A = S(B + D_ξ). The total rate is the free power
  (closed form) plus Re q*·(Aψ + Bξ); the radiated power, per helicity, comes from the outgoing
  amplitudes carried to the host by per-interface maps (`ChiralSolution.log_in`, `log_out`), so
  no ill-conditioned amplitude matrix is ever inverted; the absorption of each layer is the loss
  density ε″|E|² + μ″|H|² − 2κ″ Im(E*·H) integrated by Gauss–Legendre quadrature in the basis
  (ψ₊, ψ₋, ξ₊, ξ₋) with per-function logarithmic scales, and that of each sheet comes from the
  fields on its two sides. The three are independent, and `balance_error` checks energy
  conservation. Orientation averages are exact: the analytic ⟨ss†⟩ for dipoles, the 60
  rotations of the icosahedral group (exact to rank 4) once a quadrupole is present.
* **2D sheets** (`sheets.py`). The averaged sheet conditions are a unimodular 2 × 2 transfer on
  each pair of tangential components (E_M, H_N) and (E_N, H_M); they enter the Möbius steps of
  both solvers as additions to the interface matrices (the large l/x parts still cancel
  analytically in the bulk contrast), and the amplitude equations acquire the matching terms.
* **Quadrupoles.** With the emitter on the local z axis a quadrupole couples to the axial
  families m = 0, ±1, ±2; the gradients of M and N there are closed forms in ψ'/ψ, x and l.
  Their far field is synthesised from the outgoing host amplitudes (for dipoles this route
  agrees with the reciprocity route to 1e-14 in complex amplitude).
* **Ohmic loss from boundary terms.** The absorption in a shell, ∫|A j_l + B h_l|² r² dr, is
  a Lommel integral: it needs the fields only at the shell's boundaries, so its cost is O(l)
  rather than the O(l²) of quadrature (whose node count must grow with the order). Past the
  turning point the textbook boundary term Im(k* f_{l−1}* f_l) is a small difference of real
  numbers, losing ~log₁₀(2l²/Im x²) digits; the jj and hh parts are therefore carried by ratio
  recurrences (downward for j, upward for h) that add only positive terms there, and the jh part
  has no cancellation. Weakly lossy shells (|Im k| < 10⁻³|k|), where Im k² → 0, use quadrature,
  in chunks so memory stays bounded. An emitter 1 nm from a 1-µm silver sphere needs ~17000
  orders and takes 0.8 s (quadrature ran out of memory); the default order cap is 20000.
* **Incident field in closed form.** In the host, `near_field` and `energy_density` sum only
  the scattered series, which converges with the sphere's orders at any distance, and add the
  plane wave exactly (its own series needs l ~ kr: with Wiscombe's truncation |E|² eight radii
  from a gold sphere was off by a factor of two). `near_field(..., incident=False)` returns the
  scattered field alone. A partial-wave field, `near_field(..., orders=, polarisations=)`, is the
  exception: it sums the incident wave's own terms of those orders, which is what such a field is,
  so that disjoint selections add up to their union and all orders together to the field itself.
  `energy_density` and `shell_energy` take the same selection; averaged over a sphere the partial
  waves do not interfere, so there the selections add up in energy, not only in field.
* **Exact field at the centre.** At r = 0 only the l = 1 internal waves survive, so `near_field`
  evaluates the origin in closed form rather than at a small offset: E(0) = d₁ x̂ and H(0) = m c₁ ŷ
  for a homogeneous sphere (Bohren & Huffman), to ~1e-15
  ([benchmarks/MIE_CODES.md](https://github.com/multilayerapp/PyStratify/blob/main/benchmarks/MIE_CODES.md)).
  scattnlay, which evaluates the series there, is off by up to 5e-3.
  `scattering_amplitudes(..., orders=, polarisations=)` keeps chosen partial waves of the far
  field: their amplitudes add up, their |S|² does not.
* **Vectorised.** `solve` takes a whole spectrum at once (array operations over wavelength ×
  order; Python loops only over interfaces). Near fields and energy densities evaluate the
  special functions once per distinct kr for both polarisations.

**Accuracy you can expect.** Coefficients agree with 60-digit transfer matrices to ~1e-12, and
the interface conditions hold to 1e-9 at every order. Where a result is less accurate than that,
the problem is ill-conditioned rather than the algorithm: large lossless particles with sharp
internal resonances can amplify input rounding by 10⁶ (perturbing the inputs by 1e-15 moves the
exact answer by as much as the solver's error), and the absorption of a nearly lossless
Rayleigh particle is known only to ~eps·|a_l|. Layers index-matched to within δ determine their
coefficients to ~l·eps/δ. Chiral T-matrices agree with 80-digit 4 × 4 transfer matrices to
1e-12 up to l = 160 (the amplitudes in every layer to 6e-13), with the independent code treams
to 1e-13, and a small chiral sphere reproduces the published quasi-static polarisabilities
α_EE, α_HH, α_EH of Guzatov & Klimov (2012).

`emission_rates` equals `decay_rates` to ~1e-13 (total, radiative, nonradiative) for achiral
spheres; for lossless chiral multilayers its total rate equals the independent reciprocity-based
radiated power to 1e-11, per helicity to 1e-12; with absorbing, magnetic and chiral layers, gold
and sheets, total = radiative + absorbed holds to ~1e-12 even 0.1 nm from an interface; the
orientation-averaged rate of a chiral molecule beside a small chiral sphere converges to
Guzatov & Klimov's quasi-static Eq. 46 as (k₀a)² for both enantiomers. On the logarithmic route
(`route="log"`), within ~1 nm of a *lossless* interface the reflected part of the total rate is the
small real part of large evanescent terms, so rounding limits `total` to ~1e-9 (1 nm) … 1e-5
(0.1 nm) relative (the route flags it through the energy balance); the normalized route, the
default, keeps full precision there (see *Normalized formulation* below). Quadrupole couplings
agree with 40-digit finite differences of the vector wave functions to 1e-14, and a pair of
opposite dipoles ±p at r₀ ± δ/2, computed by the reciprocity route, converges to the quadrupole
3(pδ + δp) − 2(p·δ)I plus the current loop (ik₀/2)p × δ to 1e-12 in amplitude, near and inside
chiral particles. A sheet is the O(d²)-accurate limit of the explicit film it replaces, and
graphene-coated-sphere resonances sit on the quasi-static condition
ε₁l + ε₂(l+1) + iσl(l+1)/(k₀R) = 0 within the (k₀R)² retardation shift.

**Normalized formulation (the default route).** Every per-order term at a source is an explicit
geometric factor times quantities of order unity built from ψ'/ψ, ψξ and the normalized Bessel
function j̄ (`normalized.py`): the reflection ratios ρ, σ are swept through Möbius maps whose
mismatches come from the material contrasts, and near a lossless interface the small real parts of
the nearly reactive high-order terms are carried multiplicatively, so total rate, radiative rate and
frequency shift keep full relative precision at any distance (energy balance ≤ 1e-14 down to
0.05 nm from lossless interfaces). Interface responses - sheets (averaged transition conditions)
and Feibelman d-parameters (linearized from the metal side) - add terms to the same maps through
one matching form, value′ = τ(value + t_v deriv)/c_v, deriv′ = τ(deriv − t_d value)/c_d. Chiral
layers enter as 2 × 2 maps in the (TM, TE) basis, with the leading mismatches written through a
closed-form contrast matrix (its TE element is exactly zero between achiral nonmagnetic media,
where the helicity basis would lose ε(l/x)² of the TE terms). Absorption is computed independently
- Lommel boundary terms for layers, the jump of the radial flux for interface responses - so the
energy balance remains a test.

**Known limitations.**

* *Absorption next to metal.* The absorbed power (per layer and per interface response, i.e.
  `EmissionRates.absorption`, `.sheet_absorption` and `DecayRates.nonradiative`) is computed from
  the amplitudes of the logarithmic solver, whose logarithms grow like l ln(l/x). Within a few
  tenths of a nanometre of an absorbing layer, where 10³–10⁴ orders are summed, this limits the
  absorption to ~1e-13 relative at 1 nm and to ~1e-11 at 0.1 and 0.05 nm for electric dipoles (a
  few 1e-12 for magnetic ones; visible as the energy balance total − radiative − absorbed; measured
  on SiO₂@Au nanoshells of 50/55 and 10/12 nm in `tests/test_routes.py`). Total rate, radiative rate and frequency shift come
  from the normalized formulation and are not affected.
* *Quadrupoles deep in a subwavelength lossless core.* There the outgoing solution is nearly a
  standing wave and the radiative part 1 + Re S of the low orders is a small difference: ~1e-14 for
  dipoles and 5–8e-14 for quadrupoles in a core of index contrast 3.5, worse for smaller cores and
  higher multipoles.
* *Chiral layers.* The normalized route needs every source in an achiral layer and no sheets in a
  structure with chiral layers; otherwise `route="auto"` takes the logarithmic route, with its
  limit next to lossless interfaces. With absorbing layers in a chiral structure the absorption is
  still integrated by quadrature, O(L^2): within ~0.5 nm of an absorbing layer (10^3-10^4 orders)
  this becomes slow (minutes to hours per position), and its accuracy is ~1e-12 at 1 nm.
* *d-parameters.* The mesoscopic boundary conditions are first order in d; they are applied
  linearized from the metal side (exact for d∥ = 0, and exactly the sphere Mie coefficients of
  Gonçalves et al., Nat. Commun. 11, 366 (2020)); with both d⊥ and d∥ nonzero, other second-order
  readings differ by d⊥d∥ l(l+1)/R².

Timings on one core, measured on 2026-11-08 ([benchmarks/TIMINGS.md](https://github.com/multilayerapp/PyStratify/blob/main/benchmarks/TIMINGS.md): each task's setup, the machine and the versions; `python benchmarks/timings.py` reruns them):

| task | time |
|---|---|
| 601-wavelength spectrum, Au nanoshell | 15 ms |
| 601-wavelength spectrum, 6-interface matryoshka | 34 ms |
| x = 500 sphere, all orders | 5.4 ms |
| 300 × 300 near-field map | 0.16 s |
| decay rates at 100 emitter positions 0.5–25 nm from an Au nanoshell | 0.17 s |
| the same from 0.1 nm (6700 orders) | 0.9 s |
| 601-wavelength spectrum, Au nanoshell with a chiral shell, both helicities | 47 ms |
| scattering pattern on a 181 × 361 (θ, φ) grid | 3.2 ms |
| dipole emission pattern on a 181 × 361 grid | 49 ms |
| orientation-averaged chiral emitter inside a chiral shell, 181 × 361 grid | 75 ms |
| `emission_rates`, 100 positions, chiral source, orientation average, chiral + Au multilayer | 1.3 s |
| `emission_rates`, one position 10 nm / 1 nm from gold (p + m, quadrupole) | 2.9–3 ms / 17–53 ms |
| quadrupole emission pattern, 181 × 361 grid, emitter on / off the grid's axis | 39 ms / 53 ms |
| 601-wavelength spectrum, graphene-coated sphere | 5.2 ms |

## General media: one kernel for three geometries

* **Formulation** (`anisotropic.py`, `radial.py`). The two normal field components are eliminated, which leaves four
  tangential ones obeying d/ds ψ = i Δ(s) ψ (Berreman) in depth for a film and in radius for a cylinder or sphere, where
  Δ depends on the radius through the wave vector (m/x, β/k₀) or √(l(l+1))/x alone. They are turned into incoming and
  outgoing power waves, so that a slab is a scattering matrix whose norm is at most 1 for a passive medium.
* **No eigenmodes.** A slab's scattering matrix is a Taylor series over a thin step, doubled by Redheffer star products.
  Optic axes, critical angles and exceptional points, where eigenvectors merge, need no case of their own, and an opaque
  layer underflows to zero transmission.
* **Round layers.** An isotropic or chiral region uses Riccati–Bessel or Bessel columns in the logarithmic form of the
  isotropic solvers. A crystal has no closed form in general and is marched in steps bounded by its local wavenumber.
* **Sheets and surfaces** (`interfaces.py`). A 2D sheet or a Feibelman surface is a jump of the tangential field, a layer of
  zero thickness in the same recursion. The Feibelman jump is unimodular, not unitary: it reproduces `solve`'s.
* **Emitters.** The rates are quadratic forms, one 6 × 6 matrix per channel, integrated once for all orientations. The
  total comes from the reflected field, escape and absorption from fluxes, so their balance is a check and is reported
  (`balance_error`). Lossless guides are integrated on a contour, their guided power being total − escape.
* **Stored energy** is integrated by Gauss–Legendre panels sized by the phase across the region. For dispersive metals
  pass `prefactors`; the default is the energy of a medium without dispersion.
* **Accuracy**: the reports `ANISOTROPIC_CHECKS.md`, `ANISOTROPIC_EMISSION_CHECKS.md`, `ANISOTROPIC_RADIAL_CHECKS.md` and
  `INTERFACE_CHECKS.md` in `benchmarks/` print every observed value beside its limit.

## Films: the stable kernel

`pystratify.planar` solves one wavelength and one angle per call, sweeping reflection ratios through every
interface. `pystratify.stable` solves a coherent planar stack over a whole grid of points at once (wavelengths and
angles broadcast together) by composing **scattering matrices** with the Redheffer star product: every section is
four amplitudes (r, t, r′, t′) that stay bounded for a passive stack, and every layer is put on its decaying
(forward) branch, so no intermediate grows. It is the kernel of multilayer.app's replication corpus and of the
calculator's repeat groups (WP07, 2026-11-03), in `planar.coh_tmm`'s conventions; its module docstring states them.

* **Regime.** Any layer count and any absorption: an opaque layer underflows to t = 0 rather than overflowing (no
  clip of Im δ is needed), and inside a stop band, where an unscaled transfer-matrix product overflows past
  ~8860 periods of a weak-contrast stack, the result stays finite. A block repeated k times, written as a
  `Repeat` (groups nest) or detected in a flat stack by exact equality of n, n_z and d, is raised to the k-th power
  by binary doubling: 131072 layers × 401 wavelengths take under a millisecond, the same stack written out
  layer by layer about 5 s. One distinct layer's arrays are in memory at a time.
* **Accuracy.** Agrees with `planar.coh_tmm` to ~1e-14 (1.7e-12 on 8192 layers) and with Byrnes's `tmm` to ~1e-14;
  a detected or grouped period equals the literal stack to ~1e-14. Uniaxial layers (optic axis along the normal)
  agree with a direct integration of Maxwell's equations to 1e-15.
* **Exits.** A perfect conductor (`PEC_INDEX`) is the exact limit, r = −1 (s) / +1 (p) at the last interface;
  a Bloch-terminated exit (`BlochExit`) is the semi-infinite crystal's reflection from the period's scattering
  matrix (the Bloch multipliers from a cancellation-free quadratic), the decaying wave chosen, or in a lossless pass
  band the one carrying power into the crystal. Within 1e-9 of a band edge (in log |λ|) the two Bloch waves
  coincide and the choice is ill-conditioned, as it is for any method.
* **Refusals** (`ValueError`, never a silent substitute): a lossy incident medium at oblique incidence
  (|Im(n₀ sin θ₀)| ≥ 100 ε), and with a Bloch exit any incident loss above 1e-9 n; an angle that is not the incoming
  wave; gain in either half-space; a perfect conductor as the incident medium or at only some points of the exit;
  negative or non-finite thicknesses, repeat counts below 1, a Bloch period longer than the stack or made of groups.
* **A layer at its own critical angle.** Where cos θ → 0 inside a layer its forward and backward plane waves
  coincide, and a star product through them divides a vanishing transmission by a vanishing denominator: the error
  grows as ε/|cos θ|, and at cos θ = 0 it is 0/0 (`planar.coh_tmm`, a transfer of the same plane waves, returned
  R_s = 1 there for a stack whose R_s is 0.337; since 2026-11-03 it takes r, t, R and T from this kernel wherever an
  interior layer has |cos θ| < `planar.CRITICAL_COS` = 10⁻⁶, computes every other point as before, and refuses
  per-layer absorption and fields at such a point, where no forward/backward split exists). Where |cos θ| < 10⁻² (and |Im δ| < 30) the kernel therefore takes
  that layer from its characteristic matrix, written with sinc so it is smooth at cos θ = 0, referred to a
  zero-thickness auxiliary medium on both faces: agreement with a direct integration of Maxwell's equations is
  3e-15 at, and 1e-12 to 1e-3 rad from, the critical angle (and with the harvester's Bloch exit, which used the same
  matrices, 1e-14).
* **Limits.** Coherent and non-magnetic (μ = 1) only; uniaxial layers only with the optic axis along the normal,
  between isotropic half-spaces.

## Films: fields and ellipsometric angles

`planar.position_resolved(layer, z, coh_tmm(...))` gives the field of a coherent stack at depth z of a layer from that
layer's forward and backward amplitudes, E_f = v e^{i k_z z} and E_b, the backward one propagated from the layer's far
face so that a thick absorbing layer never multiplies an underflowed amplitude by an overflowing exponential. θ is
complex in an absorbing medium and beyond a critical angle.

* **E**, in units of the incident amplitude (1): s gives E = (0, E_f + E_b, 0); p gives
  E = ((E_f − E_b) cos θ, 0, −(E_f + E_b) sin θ).
* **H** (since 2026-11-03, assurance WP07-D2), in units of the incident wave's |H₀| = |y₀| |E₀|, with y = n/μ_r the
  admittance index (`admittance_index`): H = y k̂ × E / Z₀ for each wave, so s gives
  H = (−y cos θ (E_f − E_b), 0, y sin θ (E_f + E_b)) / |y₀| and p gives H = (0, y (E_f + E_b), 0) / |y₀|. In these
  units Re(E × H*)_z |y₀| / Re(y₀ cos θ₀) is `poyn` (cos θ₀* for p). On 400 random stacks with absorbing and magnetic
  layers that flux agrees to 4e-16, and tangential E and H, normal B = μ H_z and normal D = ε E_z are continuous to
  9e-16 (`benchmarks/planar_field_checks.py`).
* **ψ and Δ** (`psi_delta`, which `ellips` calls): ψ = atan2(|r_p|, |r_s|) and Δ = arg(−r_p r_s*), in (−π, π]. The
  minus sign is this package's p basis, which flips at normal incidence (r_p = −r_s there). An amplitude at or below
  64 ε max(|r_s|, |r_p|, 1) is rounding, not a wave: ψ needs one amplitude above that floor and Δ needs both, and an
  undefined angle is NaN, so a bare dielectric at its Brewster angle has ψ = 0 and Δ = NaN. `pystratify.ellipsometry`
  reports an instrument's Δ, which is π minus this one.

**Stacks with incoherent layers** (`inc_field(layer, z, inc_tmm(...))`, since 2026-11-03). `inc_tmm`'s intensities
are **powers**: V and W (`VW_list`) are the forward and backward normal Poynting flux at the front of an incoherent
layer, F and B (`stackFB_list`) the flux arriving at a coherent stack from in front and from behind, each over the
incident flux. A field needs each one converted to the amplitude² of the medium it travels in, through the flux a unit
amplitude carries there: Re(n cos θ) for s and Re(n cos θ*) for p, the factor of `T_from_t`.

* *In an incoherent layer* (the half-spaces included) each of V e^{−αz} and W e^{+αz}, with α = 4π Im(n cos θ)/λ, is
  one plane wave of amplitude² a = P Re(n₀ cos θ₀)/Re(n cos θ) (cos θ* for p). Averaging over the layer's phase drops
  their cross term, so |E|² = a_f + a_b for s and (|cos θ|² + |sin θ|²)(a_f + a_b) for p, and
  |H|² = |n/n₀|² (|cos θ|² + |sin θ|²)(a_f + a_b) for s and |n/n₀|² (a_f + a_b) for p. A lossless slab at normal
  incidence has |E|² = (V + W) n₀/n and |H|² = (V + W) n/n₀.
* *In a coherent layer* the field is the stack's forward solution weighted by F Re(n₀ cos θ₀)/Re(n_a cos θ_a), plus
  its reversed solution weighted by B Re(n₀ cos θ₀)/Re(n_b cos θ_b), where a and b are the incoherent media in front
  of and behind the stack (cos θ* for p). The two are mutually incoherent, so they add as intensities.
* *What it leaves out.* An incoherent layer has no standing wave. Within a coherence length of an interface, where the
  light and its reflection are still coherent, a measured field interferes and this one does not. The incident
  medium in front of a coherent stack is one such place.
* *Checked* against a band-averaged coherent field, which is what a source whose spectrum spans many free spectral
  ranges sees, computed by `coh_tmm` and `position_resolved` alone. The band is Hann-weighted in 1/λ and makes the
  slab's round trip and the standing wave at every sampled depth advance by whole cycles; an absorbing slab keeps its
  absorption coefficient across the band. Agreement is 9e-14 for lossless slabs (n = 1.5 and 3.5, s and p, 0° and
  45°), 8e-10 and 5e-8 for absorbing ones, and 6e-6 for coherent films on a 4 mm slab, where the residue is the films'
  own phase drifting across the band and falls as 1/thickness. Against the closed form of a lossless slab the
  agreement is 4e-16 (`benchmarks/planar_field_checks.py` → `PLANAR_FIELD_CHECKS.md`).
* *The defect this replaces* (assurance O-W7-12). multilayer.app's API plotted the powers themselves as |E|²/|E₀|²
  and |H|²/|H₀|². Inside an incoherent layer |E|² read Re(n cos θ)/(n₀ cos θ₀) too high (×1.5 in glass, ×3.5 for
  n = 3.5, ×1.87 for p at 45°) and |H|² too low by Re(n cos θ) n₀²/(n₀ cos θ₀ |n|²) (×0.67, ×0.29, ×0.83); the D2
  evidence measured these within its band's 1–5 % noise, and the reference above reproduces them exactly. A coherent
  film was off by 1–3 % in front of a thick slab (B taken as |E₀|² of the slab) and by 50 % behind one (F taken the
  same way).

## Film emitters: guided, leaky and damped modes

`planar_emission.FilmSource` integrates the spectral Green function of a dipole over u = k_ρ/k_source on the real
axis. The total comes from the reflected field, escape and absorption from fluxes, so their balance
(`balance_error`) checks the integration, except where both miss the same feature.

* **Guided modes of a lossless stack** are poles on the real axis between the larger exterior index and the largest
  index (`guided_poles`). They are counted, not searched on a grid: the field that decays into the last half-space is
  carried up through the stack, and the number of its nodes is the number of modes with a larger k_ρ (Sturm's
  oscillation theorem; `mode_count`). Bisection on that count finds every mode, however close two of them lie. A
  pole on its own is subtracted from the integrand and its residue, by Romberg extrapolation of symmetric
  differences, is the guided power. Poles closer than 8e-5 in u (the modes of identical guides far apart) are taken
  as a group: their residues are fitted together on points outside the group, where only their sum is well
  determined, and only the sum, the guided power of the group, is used.
* **Leaky and weakly damped modes** are zeros of 1 − r_up r_down at u_p = centre + i w beside the real axis: a mode
  below the larger exterior index, which leaks into that exterior through a barrier, or any mode of a stack with a
  weak absorption. Their half width w has no lower bound (it falls exponentially with the barrier, linearly with the
  extinction), and no quadrature finds a peak of width 1e-15. `resonances` locates them from the sign changes of
  Im(r_up r_down) on a grid of the real axis and continues to the zero from there. One with w below
  `NARROW` (5 %) of its patch (1e-5 in u, less beside a branch point or a neighbour) is taken out of the integrand as
  R/(u − u_p), its residue R from symmetric differences of the Green function about the centre, and integrated in
  closed form over the whole range; a wider one, up to `WIDE` (1e-2), is left to the quadrature with breakpoints
  spaced geometrically about its centre. Wider features are the quadrature's as before.
* **Where a resonance is searched.** A mode is a zero of 1 − r_up r_down in every layer, but a grid finds it only
  where it oscillates: there the product turns through 1 on the unit circle, and the search follows its phase. In a
  layer where the mode is evanescent the product is real and its zero sits beside a pole of r_up or r_down; from an
  exterior it vanishes. A mode oscillates in some layer of index above its own, hence in the local maximum of the
  index uphill of it: the search runs from every finite layer whose index is a local maximum (`probes`), with
  r_up r_down of all layers from one Parratt recursion over the whole grid (`round_trips`).
* **What the grid cannot tell.** Two resonances of one polarization closer than the grid turn the phase more than
  once between two of its points, and r_up r_down is also 1 where the wave runs along the layer it is taken in, with
  no mode there. Both are settled by the stack's characteristic function (`characteristic`): the amplitude of the
  wave that must come in from the first half-space when none comes in from the last. It is analytic in u between the
  branch points of the two exteriors, has no poles, and its zeros are the modes. Around every root of the grid search
  its zeros are counted on a circle of 1.5 grid cells (the winding of its phase); several are all taken, by Newton
  steps with the zeros already found divided out; every pole is moved to the zero itself; a root with no zero is
  dropped. Narrow resonances closer than 8e-5 in u are taken out of the integrand together, on one patch, with
  residues fitted jointly on points outside the group. A patch carries the tails of the resonances of the other
  patches in closed form, in the total and in the channels.
* **Where the power goes.** The escape of a half-stack is the flux of its transmitted wave alone, which is exactly
  zero where that wave is evanescent. The power of a narrow resonance is split among the upper exterior, the lower
  one and the absorption by the ratio of those channels for its polarization at its centre, where they share the
  resonant factor; if all three vanish it is a guided mode and is counted as one.
* **Limits.** Two modes that coincide to about 1e-8 in u (identical guides some 2000 nm apart or more) are told
  apart only to that: their reported positions, and the half widths of such a pair in `FilmRates.resonances`, carry
  that uncertainty. The rates do not, since only the sums over the pair enter them. If the zeros counted in a circle
  cannot all be found, an `ArithmeticError` says so. With hydrodynamic films (`NonlocalFilmSource`), whose response
  is not that of local layers, both searches run on the grid at the source plane, as through 1.0.0: there two modes
  closer than the grid are missed and a mode evanescent at the source is not found. A resonance within 1e-9 of an
  exterior index (a mode exactly at cutoff) is refused with an `ArithmeticError`. The search covers u up to the
  largest real index of the stack: the surface plasmon of a nearly lossless metal, which lies above it, is not
  searched for. A buffer of many micrometres carries tens of substrate resonances and can exhaust the default
  evaluation budget, which is reported. `AnisotropicFilmSource` integrates its total on a deformed contour, which
  these modes do not disturb, but its escape and absorption on the real axis: for a leaky stack it either exceeds
  its budget or returns the leaked power as `guided`.
* **Accuracy**: `benchmarks/EMITTER_REFERENCES.md` (the leaky-guide and identical-guide rows, the skin and
  lossless-limit columns).
