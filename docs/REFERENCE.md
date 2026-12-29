# PyStratify API reference

Generated from the docstrings by `python -m pystratify.docs reference`; do not edit it by hand.
[GUIDE.md](GUIDE.md) shows how the functions work together, and [API.md](API.md) says what frozen, provisional and legacy
promise.

## Arguments that recur

| argument | meaning |
|---|---|
| `wavelength` | vacuum wavelength, in the same unit as every length of the call |
| `n` | complex refractive index n + ik of each region, for the time dependence exp(-iωt); spheres and cylinders list the core first and the host last |
| `radii` | outer radius of each region of a sphere or cylinder, increasing |
| `thickness`, `d_list` | film thicknesses, `inf` for the two half-spaces |
| `mu`, `mu_list` | relative permeability of each region (default 1) |
| `kappa` | Pasteur chirality of each region: D = εE + iκH, B = μH − iκE |
| `beta` | axial wavenumber of a cylinder problem, k_host cos(angle from the axis) |
| `l_max`, `m_max` | highest multipole (sphere) or azimuthal (cylinder) order; chosen from the problem by default |
| `l_cap` | the order at which an automatic search for convergence stops |
| `tol`, `tolerance` | relative tolerance of a sum or an integral over modes |
| `max_evaluations` | budget of an adaptive integration |
| `warn` | whether an unconverged result also raises a `RuntimeWarning`; it is flagged either way |
| `sheets` | 2D materials and Feibelman surfaces: `{interface: Sheet or Feibelman}`, 0 the first interface |
| `hydrodynamic`, `contact` | nonlocal metals, `{region: Hydrodynamic}`, and the condition where two of them touch |
| `coherence`, `c_list` | `"c"` or `"i"` for each film region: coherent or incoherent |
| `sol`, `solution` | the solution returned by the matching solver |
| `wavelength_index` | which wavelength of a batched solution to use |

## Frozen

### `Problem`

```python
class Problem
    geometry: Literal["films", "cylinders", "spheres"]
    dimensions: object
    n: object
    wavelength: float
    source: PlaneWave | PointDipole | FocusedBeam = ...
    tolerance: float = 1e-6
    order: int | None = None
    max_evaluations: int = 20000
    coherence: object = None
    kappa: object = None
    hydrodynamic: object = None
    contact: str = "electrochemical"
    media: object = None
    sheets: object = None
```

```text
One wavelength of one geometry under one source, solved by solve_problem.

dimensions: film thicknesses (infinite half-spaces first and last) or the outer radii of a cylinder's or
sphere's regions (host last); n one index per region; wavelength in vacuum. source: a PlaneWave,
PointDipole or FocusedBeam. tolerance and max_evaluations bound the integrals and sums over
modes; order fixes the highest multipole or azimuthal order, otherwise chosen from the problem.
coherence: the film's per-region 'c'/'i' column.
kappa: the Pasteur chirality per region, the shape of n, in the package-wide convention
(D = eps E + i kappa H, B = mu H - i kappa E; helicity +1 sees n + kappa); the half-spaces of a film and the
host of a cylinder or sphere stay achiral, each helicity must see a passive index, and a point source sits in an achiral region.
An all-zero kappa is stored as None, the achiral problem. A chiral film takes an all-coherent stack or one
incoherent achiral layer directly before the exit medium.
hydrodynamic: nonlocal metals, {region: Hydrodynamic}, with contact the condition where two electron
gases meet (hydrodynamic); coherent and achiral, under linear plane waves or point dipoles in
local regions.

A region of n may be a Medium instead of an index: a crystal, a magneto-optic, magnetic,
chiral or nonreciprocal layer, on the axes (rho, phi, z) in a cylinder and (theta, phi, r) in a sphere, under plane
waves or point dipoles in isotropic lossless regions. The problem keeps those regions in media,
{region: Medium}, and NaN in their place in n.
sheets: 2D materials and Feibelman surfaces, {interface: Sheet, conductivity or Feibelman}, interface 0 the
first of a film and the core's surface; plane waves and point dipoles.
```

### `PlaneWave`

```python
class PlaneWave
    angle: float | None = None
    polarization: str = "unpolarized"
    azimuth: float = 0.0
```

```text
A plane wave: angle of incidence (radians; None = normal incidence for films, perpendicular to the axis
for cylinders) and polarization: "unpolarized", "s" or "p" (films), "axial-electric" or
"axial-magnetic" (cylinders), or circular on any geometry, "left" (helicity +1) or "right"
(helicity -1), the helicities of the chiral solvers (Problem.kappa). azimuth (radians): the direction of
the plane of incidence of a film, from x towards y, which only an anisotropic stack notices.
```

### `PointDipole`

```python
class PointDipole
    position: float
    dipole_type: Literal["electric", "magnetic"] = "electric"
    layer: int | None = None
    intrinsic_quantum_yield: float = 1.0
```

```text
A point dipole, an "electric" or "magnetic" emitter (dipole_type), in a lossless region.

position is a length in the unit of the problem. In films it is the depth inside region layer (required;
0 is the incident medium): from that region's first interface, and negative in the incident medium, so -10 with
layer=0 is 10 above the stack. In cylinders and spheres it is the distance from the axis or the centre, which
fixes the region, and layer is not needed. intrinsic_quantum_yield is the emitter's quantum yield in its own
homogeneous medium; it enters the efficiencies and the lifetime factor, not the rates. The orientations are all
returned: see solve_problem.
```

### `FocusedBeam`

```python
class FocusedBeam
    na: float
    obscuration: float = 0.0
    collection_na: float | None = None
    collection_obscuration: float | None = None
    mode: Literal["transmission", "reflection"] = "transmission"
    illumination: Literal["coherent", "kohler"] = "coherent"
    field_stop: float | None = None
    model: Literal["vector", "scalar"] = "vector"
    polarization: Literal["unpolarized", "x", "y", "left", "right"] = "unpolarized"
    offset: tuple = (0.0, 0.0, 0.0)
    fill: float | None = None
    aperture: float | None = None
    aperture_shape: Literal["disc", "square"] = "disc"
    collection_focus: float | None = None
```

```text
A beam focused by an aplanatic objective with an annular pupil, filled uniformly or by a Gaussian.

na is n sin(theta) of the objective in the ambient (films) or host (cylinders,
spheres) medium and obscuration that of its central obstruction: 0 is a refractive
objective, > 0 a Cassegrain. In transmission a condenser of collection_na and
collection_obscuration (both default to the objective's; films: n sin(theta) in the
exit medium) collects; in film "reflection" (transflection) the objective collects.
illumination is "coherent" (a focused spot) or "kohler" (every pupil
direction an independent plane wave filling a field stop of diameter field_stop).
model "scalar" is the corrected scalar theory of the coherent cylinder and
sphere spot. polarization is the pupil's: "unpolarized", "x" or "y"
(a cylinder's axis is y), or circular, "left" (helicity +1, the pupil Jones vector
(1, i)/sqrt 2) or "right" (helicity -1, (1, -i)/sqrt 2); every pupil ray of a
circular pupil is a plane wave of that helicity (vector model only). fill is the
Gaussian filling factor f0 = w0 / (f sin(theta_max)) of a coherent beam (Novotny and
Hecht, Principles of Nano-Optics, ch. 3): the aplanatic amplitude times
exp(-sin^2(theta) / (f0^2 sin^2(theta_max))), renormalised to unit power through the
annulus; None is the uniformly filled pupil. offset is the focus (x, y, z) relative
to the sphere centre, the cylinder axis or, for films, the first interface (z is depth
into the stack); coherent only. aperture (films, coherent) is the radius of the
detector's aperture (a pinhole, a field stop) in the image plane, referred to the sample,
or with aperture_shape="square" the half-side of a pixel; the powers of the sample and
the reference are then those through it, with the focus at depth offset[2] and the
condenser focused at collection_focus (default the same depth). See
focused and aperture.
```

**`FocusedBeam.collection`** (attribute)

```text
(obscuration, NA) of the collecting aperture.
```

### `solve_problem`

```python
def solve_problem(problem, outputs=("rates",), *, theta=None, phi=0, points=None, reference=None)
```

```text
Solve one wavelength of a Problem and return a dict.

Angles are in radians and all lengths share the caller's unit.

**Plane wave.** Films: reflectance, transmittance, absorptance. Cylinders: the entries of
cross_widths, and pattern at the azimuths theta if given
(cylinder_pattern). Spheres: cross_sections, a CrossSections.
solution is the geometry's own solution, from which its functions compute fields and patterns; for films, a dict
with one solution of planar per linear polarization.

**Point dipole.** total, escape (radiated), guided and absorbed are decay rates divided by the total
rate of the same dipole in its own homogeneous medium. Each is an array over the orientations named in
orientations: perpendicular, parallel and isotropic in films; radial, azimuthal, axial and isotropic in cylinders;
radial, tangential and isotropic in spheres. eta_escape and eta_photonic (escape plus guided) are quantum
efficiencies with the intrinsic quantum yield q0, extraction_fraction is escape / total, and lifetime_factor
is 1 - q0 + q0 total. diagnostics holds converged, the error estimates and the energy balance: check
converged before using a rate. With "pattern" in outputs, pattern is the radiated power per solid angle
in the directions theta (from the outward normal in films, from +z otherwise) and phi, on the scale of the
rates.

**Focused beam.** A FocusedBeam goes to solve_focused, with reference
the reference stack of a film; with "field" in outputs it returns the near field at points.

A chiral problem (problem.kappa) or a circular plane wave ("left", "right") goes
to the chiral solvers, solve_chiral_films, solve_chiral
and solve_chiral_cylinder: the geometry's powers or cross sections (widths)
are those of the requested polarization (unpolarized: the mean of the two helicities, equal to
that of any two orthogonal polarizations), and helicity holds them for "left" (helicity
+1) and "right" (helicity -1), with circular_dichroism, left minus right (films also
give the decadic -log10 of the left-to-right ratio in transmission and reflection). Every key of
the achiral result stays: an achiral film or sphere under a circular plane wave returns its
achiral result (solution the achiral solver's; equal helicities) with these added; a chiral
one, or any cylinder, has the chiral solver's solution.

A problem with Medium regions or sheets returns the same powers and the helicity pair, with
solution an AnisotropicFilmSolution, AnisotropicCylinderSolution or
AnisotropicSphereSolution. For a point source beside Medium or chiral regions, solution
is its DipoleFilmRates or DipoleRadialRates (every orientation, and
chiral sources), and a film's parallel is the mean over the directions in the plane.
```

### `solve_focused`

```python
def solve_focused(problem, outputs=("rates",), *, points=None, reference=None)
```

```text
One wavelength of a focused beam (focused): the powers as fractions of
the beam's power and, with "field" in outputs, the near field at points.
Films take their reference stack as a Problem reference (achiral: its kappa is not read).
problem.kappa passes to the focused_* functions as their kappa; the near field of a chiral
sample is refused.
```

### `Solution`

```python
class Solution
    radii: np.ndarray
    n: np.ndarray
    mu: np.ndarray
    wavelength: np.ndarray
    orders: np.ndarray
    log_t: np.ndarray
    log_a: np.ndarray
    log_b: np.ndarray
    log_r: np.ndarray
    log_b_out: np.ndarray
    log_s: np.ndarray
    sheet_sigma: np.ndarray | None = None
    sheet_zeta: np.ndarray | None = None
    responses: dict | None = None
```

```text
Scaled solution for a batch of wavelengths.

Coefficient arrays have shape (2, N + 1, W, L): polarisation (TM,
TE), shell (0 = core, N = host), wavelength, order l = 1..L.  All
are complex logarithms; -inf stands for an exact zero.

log_a, log_b: regular solution normalised to A = 1 in the host
(the plane-wave expansion coefficients); log_r = log(B/A) of the
regular solution; log_b_out: outgoing solution normalised to B = 1 in
the host; log_s = log(A/B) of the outgoing solution.
```

**`Solution.has_sheets`** (attribute)

**`Solution.n_shells`** (attribute)

```text
Number of interfaces N (the host is shell N).
```

**`Solution.k`** (attribute)

```text
Wavenumbers, shape (W, N + 1).
```

**`Solution.t`** (attribute)

```text
T-matrix elements T = B_host / A_host, shape (2, W, L).
```

**`Solution.a`** (attribute)

```text
Bohren-Huffman a_l = -T_TM, shape (W, L).
```

**`Solution.b`** (attribute)

```text
Bohren-Huffman b_l = -T_TE, shape (W, L).
```

**`Solution.t_matrix`** (attribute)

```text
T-matrix blocks, shape (W, L, 2, 2), in the (TM, TE) basis: [out, in].

Diagonal for an achiral sphere; ChiralSolution has
the same property with the TM-TE coupling of chiral shells.
```

### `TM`

Index of the electric multipoles in the per-polarization arrays of a sphere's results.

### `TE`

Index of the magnetic multipoles in the per-polarization arrays of a sphere's results.

### `CylinderSolution`

```python
class CylinderSolution
    radii: np.ndarray
    n: np.ndarray
    mu: np.ndarray
    wavelength: float
    beta: complex
    orders: np.ndarray
    q: np.ndarray
    response: object
    transfers: np.ndarray
    inner_pairs: list
    outer_pairs: list
    log_a: np.ndarray
    log_b: np.ndarray
    log_b_out: np.ndarray
    log_s: np.ndarray
    t: np.ndarray
```

```text
The response of a concentric cylinder to an oblique plane wave, from solve_cylinder.

radii, n, mu, wavelength and beta repeat the input. orders are the azimuthal orders
-m_max ... m_max, q the radial wavenumber of each region, and t the T-matrix, (order, outgoing, incident), in
the basis (N, M): column 0 is the axial-electric incident wave and column 1 the axial-magnetic one, which couple at
oblique incidence. The other attributes are the scaled amplitudes from which fields and rates are computed.
```

**`CylinderSolution.reflection_at`**

```python
def reflection_at(self, radius)
```

```text
The region at radius, its basis functions there, and the reflections of the structure inside and outside.
```

**`CylinderSolution.field`**

```python
def field(self, points, polarization="axial-electric")
```

```text
The total fields (E, H) at Cartesian points (..., 3), z along the axis, inside or outside the cylinder.

The incident wave has unit |E|, travels towards +x (and +z when beta > 0) and is "axial-electric", with E
in the plane of incidence, or "axial-magnetic", with H in it. H is in units of E / Z0.
```

### `solve_cylinder`

```python
def solve_cylinder(radii, n, wavelength, *, mu=None, beta=0, m_max=None)
```

```text
Scattering of a plane wave by an infinite, concentric, multilayered cylinder.

radii are the outer radii of the regions, increasing; n the refractive index n + ik of each region with the
host last, one more than the radii; mu the relative permeabilities (default 1). beta is the axial wavenumber,
k_host cos(angle) for a wave at angle from the axis, and 0 at normal incidence. m_max is the highest azimuthal
order (default from the size parameter). Lengths share one unit.

Returns a CylinderSolution; cross_widths,
cylinder_pattern and its field method read it.
```

### `cross_widths`

```python
def cross_widths(solution, polarization="unpolarized")
```

```text
Extinction, scattering and absorption of a cylinder per unit length, from a CylinderSolution.

polarization is "axial-electric" (E in the plane of incidence), "axial-magnetic" or "unpolarized",
their mean. Returns a dict: extinction, scattering and absorption are cross widths (power per unit length
over the incident irradiance, a length), and efficiency_extinction, efficiency_scattering and
efficiency_absorption the same over the diameter. The host must be lossless.
```

### `cylinder_pattern`

```python
def cylinder_pattern(solution, phi, polarization="unpolarized", *, incident=None)
```

```text
Scattered power per unit angle at the observation angles phi for an incident polarization, or for
the incident vector incident (unit power, in the basis of solution.t's columns: (1, 0) axial-electric,
(0, i) axial-magnetic), which then overrides it.
```

### `truncation_order`

```python
def truncation_order(radius, n_host, wavelength, regime="far") -> int
```

```text
Number of multipole orders needed for a sphere of outer radius radius.

regime='far': cross sections and far field, Wiscombe, Appl. Opt. 19,
1505 (1980).  regime='near': fields at the surface, Allardice & Le Ru,
Appl. Opt. 53, 7224 (2014).  wavelength may be an array (the shortest
is used) and n_host complex (its modulus is used).
```

### `focused_films`

```python
def focused_films(n, thickness, wavelength, beams, coherence=None, reference=None, *, kappa=None, tolerance=1e-6, max_evaluations=20000)
```

```text
A focused beam on a planar stack: cone-averaged R, T, absorptance per layer and the
detected power of the sample and of a reference stack.

n (L,) or (W, L) and thickness (L,) as Problem (infinite
half-spaces first and last); coherence the per-region 'c'/'i' column (None: all
coherent); reference = (n, thickness[, coherence]) of the reference stack (the
sample stack without its sample layers), sharing the ambient and exit media.
beams: a FocusedBeam or a sequence of them (an NA sweep, say).

kappa (L,) or (W, L): the Pasteur chirality of each region (half-spaces 0), which
sends the sample stack through solve_chiral_films.
That solver takes an all-coherent stack, or one thick incoherent achiral layer directly
before the exit medium (the coherence column ('i', 'c', ..., 'c', 'i', 'i')); other
incoherent layouts are refused. Its layer_absorptance is NaN (the solver gives the
stack's total only; absorptance = 1 - R - T holds). A circular pupil ("left",
"right") sees the helicity R and T of its rays; a linear or unpolarized pupil, over its
full azimuth, the mean of the two helicities. The reference stack stays achiral.

A beam with an aperture (coherent) is detected through it (aperture):
detected and reference are the powers through the aperture, focused at depth
offset[2] and collected at collection_focus, converged to tolerance relative to the power
(diagnostics['aperture_error']: the larger relative change of the sample's and the reference's power over
the last node doubling, ['aperture_nodes'], ['aperture_converged']; max_evaluations does not bound
it, the node count stops at 2048);
reflectance, transmittance and the absorptances stay the cone averages. The stacks
are then all coherent, or end in one incoherent layer before the exit medium (a window
crossed once, its internal reflections neglected).
```

### `focused_spheres`

```python
def focused_spheres(radii, n, wavelength, beams, *, l_max=None, kappa=None)
```

```text
A focused beam on a multilayered sphere in a lossless host, batched over wavelengths.

radii, n ((N + 1,) or (W, N + 1), host last) as solve;
beams a FocusedBeam or a sequence of them. Returns a FocusedResult
with extinction, scattering and absorption (fractions of the beam power;
Koehler: of the power through the field stop) and multipoles['extinction'|
'scattering'] per (TM, TE) order, (B, W, 2, L) (scalar: (B, W, 1, L + 1) from l = 0).

kappa ((N + 1,) or (W, N + 1), host 0): chiral shells, solved by solve_chiral; the
multipole shares are then those of the (TM, TE) channels of w = (beta, i alpha) in and T w out. The scalar
model has no polarization and is refused with kappa. Circular pupils and the Gaussian fill work with
either. A circular or a linear on-axis or Koehler beam splits into its helicities incoherently, so on the
axis and in Koehler illumination x = y = unpolarized = (left + right) / 2.
```

### `focused_cylinders`

```python
def focused_cylinders(radii, n, wavelength, beams, *, m_max=None, kappa=None, tolerance=1e-6, max_evaluations=20000)
```

```text
A focused beam on infinite concentric cylinders (axis along y) in a lossless host.

radii, n ((N + 1,) or (W, N + 1), host last); beams a FocusedBeam
or a sequence of them, integrated together so that every oblique solve is shared.
Coherent and Koehler vector beams report both pupil polarizations in
by_polarization ('x' across the axis, 'y' along it); multipoles holds the
extinction and scattering of each order |m|, (B, W, M + 1).

kappa ((N + 1,) or (W, N + 1), host 0): chiral layers, solved by
solve_chiral_cylinder (the vector model only). With kappa, a
circular pupil or a Gaussian fill in the call, every vector beam reports four pupil
polarizations in by_polarization: 'x', 'y', 'left' and 'right' (unpolarized is the
mean of x and y, which equals the mean of left and right). The rows -s_y are then
taken as the rows s_y of the beam rotated by pi about its axis, which holds for chiral
layers: see _CylinderRows.
```

### `FocusedResult`

```python
class FocusedResult
    detected: np.ndarray
    reference: np.ndarray
    values: dict
    multipoles: dict
    by_polarization: dict
    diagnostics: dict
```

```text
Powers of a focused beam as fractions of the beam's power, shape (B, W)
((W,) for a single beam): B beams, W wavelengths.

detected reaches the detector through the collecting aperture and reference
in the reference setup (films: the reference stack; spheres and cylinders: the empty
host); apparent_absorbance = -log10(detected / reference). Films carry
reflectance, transmittance, absorptance and layer_absorptance (B, W,
internal layers); spheres and cylinders extinction, scattering and
absorption, their per-order shares in multipoles (a list per beam when the beams mix the
vector and scalar models, whose orders differ) and, for cylinders, every
quantity per pupil polarization in by_polarization ('x' across the axis, 'y'
along it; with chiral layers, circular pupils or a Gaussian fill in the call also
'left' and 'right'). diagnostics holds orders, quadrature errors and convergence.
```

**`FocusedResult.apparent_absorbance`** (attribute)

### `focused_field_films`

```python
def focused_field_films(n, thickness, wavelength, beam, points)
```

```text
Near field of a focused beam in a coherent planar stack, at points (..., 3) with z the
depth below the first interface (negative in the ambient): every pupil direction's coh_tmm
field, summed over the azimuth in closed form (Bessel J0, J1, J2), one wavelength.
```

### `focused_field_spheres`

```python
def focused_field_spheres(radii, n, wavelength, beam, points, *, l_max=None)
```

```text
Near field of a focused beam on a multilayered sphere, at Cartesian points (..., 3)
about its centre, one wavelength: a FocusedField.
```

### `focused_field_cylinders`

```python
def focused_field_cylinders(radii, n, wavelength, beam, points, *, m_max=None, rows=16)
```

```text
Near field of a focused beam on concentric cylinders (axis along y), at lab points (..., 3),
one wavelength: the coherent sum over the pupil rows s_y (Gauss-Legendre in the sin^2-mapped
row variable, rows per segment; both pupil polarizations share every row's solve).
```

### `FocusedField`

```python
class FocusedField
    e: np.ndarray
    h: np.ndarray
    e_incident: np.ndarray
    h_incident: np.ndarray
    polarizations: tuple
```

```text
Fields of a focused beam at Cartesian points, per pupil polarization: e, h
(P, points..., 3) of the total field and e_incident, h_incident of the beam
alone (NaN where it is not defined: inside a particle, or within a film stack), P = 1
(x or y) or 2 (x, y; unpolarized averages their intensities). Normalized so that
the beam alone has |E|^2 = 1 at its focus (the scalar model: |U|^2 = 1, in e[..., 0]);
H is in Gaussian units, |H| = n |E| for a plane wave.
```

**`FocusedField.intensity_e`** (attribute)

**`FocusedField.intensity_h`** (attribute)

### `solve`

```python
def solve(radii, n, wavelength, mu=None, l_max=None, sheets=None, regime="far") -> Solution
```

```text
Solve the multilayered sphere for multipole orders l = 1..l_max.

Parameters
----------
radii : (N,) outer radii of the core and shells, strictly increasing.
n : (N + 1,) or (W, N + 1) complex refractive indices, host last.
wavelength : scalar or (W,) vacuum wavelength(s), same unit as radii.
mu : like n, relative permeabilities (default 1).
l_max : truncation order; default truncation_order for the
    shortest wavelength and regime.
sheets : interface responses, {j: Sheet(...)}, {j: conductivity} or
    {j: Feibelman(...)} (d-parameters) with j the interface index (0 = surface of
    the core); see sheets.
regime : 'far' (cross sections, far field, fields away from the
    surface; Wiscombe) or 'near' (fields at the surface; Allardice &
    Le Ru), used only when l_max is None.

Vectorised over wavelengths and orders; Python loops only over interfaces.
```

### `cross_sections`

```python
def cross_sections(sol: Solution) -> CrossSections
```

```text
Scattering, extinction and absorption cross sections.

The real part of the host wavenumber is used, so an absorbing host is
handled only approximately.
```

### `CrossSections`

```python
class CrossSections
    orders: np.ndarray
    sca_by_order: np.ndarray
    ext_by_order: np.ndarray
    abs_by_order: np.ndarray
    geometric: float
```

```text
Cross sections (length^2) for every wavelength of the batch.

*_by_order have shape (W, 2, L): axis 1 is the polarisation
(TM = electric multipoles, TE = magnetic).  Totals have shape
(W,); q_* are efficiencies, normalised to pi R^2 of the outer radius.
```

**`CrossSections.sca`** (attribute)

**`CrossSections.ext`** (attribute)

**`CrossSections.abs`** (attribute)

**`CrossSections.q_sca`** (attribute)

**`CrossSections.q_ext`** (attribute)

**`CrossSections.q_abs`** (attribute)

### `scattering_amplitudes`

```python
def scattering_amplitudes(sol: Solution, theta, orders=None, polarisations=(TM, TE))
```

```text
Scattering amplitudes (S_par, S_per), each of shape (W, len(theta)).

S_par = -S2 and S_per = -S1 in Bohren & Huffman's notation, the convention
of Rasskazov, Carney & Moroz (2020); intensities and Stokes parameters are
unaffected by the sign.  amplitude_matrix gives S1..S4 themselves.

orders and polarisations (TM, the electric multipoles a_l;
TE, the magnetic b_l) keep only those partial waves, as in
near_field: the far field of disjoint selections adds up amplitude
by amplitude, not in |S|^2, which carries their interference.
```

### `amplitude_matrix`

```python
def amplitude_matrix(sol, theta)
```

```text
Bohren-Huffman amplitude scattering matrix (S1, S2, S3, S4).

sol: Solution or ChiralSolution.
Each element has shape (W, len(theta)).
```

### `mueller_matrix`

```python
def mueller_matrix(sol, theta)
```

```text
Mueller matrix, shape (W, len(theta), 4, 4), in Bohren & Huffman's
convention (their Eq. 3.16 and Stokes vector, prefactor 1/(k r)^2 omitted):
for an achiral sphere M11 = (|S1|^2 + |S2|^2)/2, M12 = (|S2|^2 - |S1|^2)/2,
M33 = Re(S1 S2*), M34 = Im(S2 S1*).
```

### `scattering_pattern`

```python
def scattering_pattern(sol, theta, phi=0.0, polarization=(1.0, 0.0)) -> ScatteringPattern
```

```text
Angle-resolved scattered far field, differential cross section and directivity.

sol: Solution or ChiralSolution.
theta, phi: scattering directions (broadcast together; theta from
the propagation direction +z).  polarization: incident Jones vector
(E_x, E_y), normalised internally; e.g. (1, 1j) for helicity +1.
```

### `ScatteringPattern`

```python
class ScatteringPattern(FarFieldPolarization)
    theta: np.ndarray
    phi: np.ndarray
    e_theta: np.ndarray
    e_phi: np.ndarray
    k: np.ndarray
    sca: np.ndarray
    polarization: np.ndarray
```

```text
Scattered far field for one incident polarisation.

e_theta, e_phi: components of the vector amplitude X (E_sca =
exp(ikr)/(-ikr) X for a unit incident field), shape (W,) + S with S
the broadcast shape of theta and phi.  sca: scattering cross
section for this polarisation, (W,), from the multipole coefficients.
```

**`ScatteringPattern.differential_cross_section`** (attribute)

```text
dsigma/dOmega = |X|^2 / k^2 (length^2 per steradian).
```

**`ScatteringPattern.directivity`** (attribute)

```text
4 pi (dsigma/dOmega) / sigma_sca: 1 for isotropic scattering, integrates to 4 pi.
```

**`ScatteringPattern.phase_function`** (attribute)

```text
(dsigma/dOmega) / sigma_sca, normalised to 1 over the sphere.
```

### `near_field`

```python
def near_field(sol: Solution, x, y, z, wavelength_index: int = 0, chunk: int = 4096, incident: bool = True, orders=None, polarisations=(TM, TE)) -> NearField
```

```text
Electric and magnetic near field at Cartesian points (x, y, z).

At the origin only the l = 1 internal waves survive and the field is
exact: E = -(2/3) m_1 A_1^TM x_hat, H = -(2/3) (n_0/mu_0) m_1 A_1^TE y_hat,
m_1 = i sqrt(3/4pi) and A_1 including i sqrt(3 pi), i.e. Bohren & Huffman's
d_1 and m c_1 for a homogeneous sphere (spherical components are those at
theta = phi = 0).  In the host the incident wave is exact and the
scattered series converges with the Solution's orders at any distance;
fields right at the surface converge more slowly, see
solve(..., regime='near').  incident=False returns the scattered
field alone in the host (the internal fields are unchanged).

orders (multipole orders l) and polarisations (TM, the
electric multipoles; TE, the magnetic ones) keep only those partial
waves: the internal field and, in the host, the scattered waves and -- with
incident -- the incident wave's own terms of those orders, its series
summed instead of taken in closed form.  Fields are linear in the partial
waves, so the fields of disjoint selections add up to that of their union.
```

### `NearField`

```python
class NearField
    e: dict
    h: dict
```

```text
Complex field components on the requested points (shape of the inputs).

e and h map 'x', 'y', 'z' (Cartesian) and 'r', 'theta',
'phi' (spherical) to arrays.
```

**`NearField.intensity_e`** (attribute)

**`NearField.intensity_h`** (attribute)

### `energy_density`

```python
def energy_density(sol: Solution, r, prefactors=None, wavelength_index: int = 0, normalize=True, orders=None, polarisations=(TM, TE)) -> EnergyDensity
```

```text
Energy density and averaged intensities at radii r.

prefactors = (G_e, G_m) per shell (default: non-dispersive).  Points
on an interface belong to the outer shell; r = 0 is evaluated at 1e-9 R_0.
orders and polarisations keep only those partial waves, as in
near_field (in the host with their incident terms, summed); over a
sphere the partial waves do not interfere, so disjoint selections add up.
```

### `EnergyDensity`

```python
class EnergyDensity
    r: np.ndarray
    intensity_e: np.ndarray
    intensity_h: np.ndarray
    density_e: np.ndarray
    density_h: np.ndarray
    normalized: bool
```

```text
Orientation-averaged intensities and energy densities at radii r.

intensity_e = <|E|^2>/|E0|^2 and intensity_h = <|H|^2>/|E0|^2,
averaged over the sphere of radius r.  With normalized the densities
are relative to the incident wave's electric (magnetic) energy density in
the host.
```

**`EnergyDensity.density_em`** (attribute)

### `shell_energy`

```python
def shell_energy(sol: Solution, prefactors=None, wavelength_index: int = 0, normalize=True, method="auto", orders=None, polarisations=(TM, TE)) -> ShellEnergy
```

```text
Electric and magnetic energy stored in each shell.

method: 'auto' (closed form where well conditioned, quadrature for
weak loss), 'lommel' or 'quadrature' (for cross-checks).
orders and polarisations keep only those partial waves; as for the
density, disjoint selections add up.
```

### `ShellEnergy`

```python
class ShellEnergy
    electric: np.ndarray
    magnetic: np.ndarray
    total: np.ndarray
    normalized: bool
    method: tuple
```

```text
Electric and magnetic energy in each shell 0..N-1 (arrays of length N).

Normalised (default): relative to the incident wave's energy in the same
volume, total = (electric + magnetic)/2.  Otherwise in |E0|^2 x
length^3, total = electric + magnetic.  method records how each
shell was integrated.
```

### `electric_prefactor`

```python
def electric_prefactor(eps, wavelength, damping_wavelength=None)
```

```text
G_e = Re eps, or Re eps + 2 (omega/gamma) Im eps for a Drude metal.

damping_wavelength = 2 pi c / gamma in the unit of wavelength;
None for a non-dispersive medium.
```

### `energy_prefactors`

```python
def energy_prefactors(n, mu, wavelength_nm, drude=None)
```

```text
(G_e, G_m) for every shell and the host at one wavelength (in nm).

drude: optional sequence (length N + 1) of DrudeModel,
DRUDE keys or None; listed metals use their damping, every
other medium is treated as non-dispersive.
```

### `decay_rates`

```python
def decay_rates(radii, n, wavelength, r, mu=None, l_max=None, tol=1e-6, normalization="host", dipole="electric", quadrature_nodes=None, l_cap=20000, warn=True, sheets=None, route="auto") -> DecayRates
```

```text
Radiative, nonradiative and total decay rates and the frequency shift of a dipole emitter.

Parameters
----------
radii, n, wavelength, mu : geometry and materials at one wavelength (see solve).
r : emitter distance(s) from the centre; not in an absorbing or gain
    shell, and the host must be lossless.
l_max : truncation; None starts from a geometric estimate and doubles
    until every sum meets tol (up to l_cap).
tol : relative accuracy of every l-sum (remainder estimated from the
    geometric decay of the last terms).
normalization : 'host' or 'shell' - free-space rate in the host or
    in the emitter's own shell.
dipole : 'electric' or 'magnetic'.
quadrature_nodes : None integrates the Ohmic loss from closed-form
    (Lommel) boundary terms, falling back to Gauss-Legendre quadrature for
    weakly lossy shells; a number forces quadrature with that many nodes.
l_cap : most orders tried; the cost is linear in the order, so 20000
    (an emitter 1 nm from a 1.3-um sphere at tol = 1e-9) takes ~1 s.
sheets : 2D materials on interfaces (see sheets); their
    absorption is part of the nonradiative rate.  Computed by
    emission_rates (same route).
route : 'auto' (default) or 'normalized' - total, radiative and shift
    from the normalized formulation, the loss integrals from the logarithmic
    route - or 'log' - everything from the logarithmic route, without the
    shift.  Limitation: the loss integrals (nonradiative) use the amplitudes
    of the logarithmic solver on every route, accurate to ~1e-13 relative 1 nm
    from an absorbing layer and to ~1e-11 at 0.1 and 0.05 nm for electric dipoles
    (a few 1e-12 for magnetic ones), where 10^3 to 10^4 orders are summed; total,
    radiative and shift are not affected, and balance_error shows the difference.
```

### `DecayRates`

```python
class DecayRates
    r: np.ndarray
    radiative: np.ndarray
    nonradiative: np.ndarray
    total: np.ndarray
    shell: np.ndarray
    orders_used: np.ndarray
    converged: np.ndarray
    normalization: str
    dipole: str
    notes: tuple = ...
    shift: np.ndarray | None = None
    route: str = "log"
```

```text
Normalised decay rates, arrays of shape (len(r), 2).

Column 0: radial (perpendicular) dipole; column 1: tangential (parallel).
shift is the frequency shift (omega - omega_0) in units of the same free
rate as the rates (exp(-i omega t); the free self-energy is part of omega_0),
NaN on the logarithmic route; route names the route of total,
radiative and shift: 'normalized' or 'log'.
```

**`DecayRates.balance_error`** (attribute)

```text
|total - (radiative + nonradiative)| / total per position and orientation.
```

**`DecayRates.averaged`**

```python
def averaged(rates: np.ndarray) -> np.ndarray
```

```text
Orientation average (perpendicular + 2 parallel) / 3.
```

**`DecayRates.quantum_yield`**

```python
def quantum_yield(self, intrinsic: float = 1.0) -> np.ndarray
```

```text
Orientation-averaged quantum yield for an emitter of intrinsic yield intrinsic.
```

### `emission_rates`

```python
def emission_rates(radii, n, wavelength, position, moment, magnetic_moment=None, orientation="fixed", mu=None, kappa=None, dipole="electric", normalization="host", l_max=None, tol=1e-6, l_cap=None, quadrature_nodes=None, warn=True, sheets=None, magnetic_convention="dual", quadrupole=None, route="auto", magnetic_quadrupole=None) -> EmissionRates
```

```text
Total, radiative (helicity-resolved) and nonradiative decay rates of a dipole or quadrupole source.

Parameters
----------
radii, n, wavelength, mu : geometry and materials at one wavelength (see
    solve); the host must be lossless.
kappa : Pasteur chirality parameters per layer (host 0), see
    solve_chiral; complex for a lossy chiral response.
position : (3,) or (P, 3) Cartesian emitter position(s), in any lossless
    layer (core, shell or host); a point on an interface belongs to the outer layer.
moment : (3,) dipole moment (global axes, complex for elliptical dipoles):
    electric, unless dipole='magnetic'.
magnetic_moment : (3,) magnetic moment m emitted coherently with the electric
    moment - a chiral emitter when Im(p . m*) != 0 (dual moment, Gaussian
    units; SI: m / c; see dipole_far_field).
orientation : 'fixed', 'isotropic' (p and m rotated rigidly together)
    or an axis vector (random rotation about it).
normalization : 'host' - over the power of the same source in the unbounded
    host - or 'layer' - in the unbounded medium of its own layer.
l_max : truncation; None starts from the particle size and the distance to
    the nearest interface and doubles until every l-sum meets tol (up to l_cap).
l_cap : most orders tried; None for 20000 on the normalized route (whose cost per
    order is that of decay_rates) and 1200 on the logarithmic one.
tol : relative accuracy of every l-sum (remainder estimated from the last terms).
quadrature_nodes : Gauss-Legendre nodes per absorbing layer (default: enough
    for polynomial exactness at the highest order and 6 per radian of phase).
sheets : 2D materials on interfaces, {j: Sheet(...)} (see sheets);
    their absorption is reported in sheet_absorption.
magnetic_convention : 'dual' or 'current' (a current-loop moment m_A: the dual
    moment mu_d m_A and, in a chiral layer, the electric dipole i kappa_d m_A), as
    dipole_far_field.
quadrupole : (3, 3) electric quadrupole moment Q_ij = int (3 x_i x_j - r^2 delta_ij) rho dV
    (Jackson; global axes, symmetric, complex allowed; the trace is dropped), emitted
    coherently with the dipoles: it couples through (1/6) Q : grad E and radiates
    (k^2/120) sum |Q_ij|^2 in units of |p|^2 when free.  Orientation averages rotate
    p, m and Q rigidly (exact averages over the icosahedral group).
magnetic_quadrupole : (3, 3) magnetic quadrupole in the dual convention of m, emitted
    coherently with the other moments: it enters as Q_e + i s Q_m / Z in the helicity
    channel s, as m enters q_s = p + i s m / Z, so that a dual (eps = mu) structure gives it
    the rates of the electric quadrupole Q_e = Q_m (duality).  Rates only (no far field).
route : 'auto' (default) or 'normalized' - total, shift and radiative rates from
    the normalized formulation, in the TE/TM basis with real source weights, whenever
    every source is in an achiral layer (sheets and d-parameters allowed; chiral layers
    elsewhere, without sheets, through 2x2 maps); absorption per layer and per sheet from
    the logarithmic route - or 'log' - everything from the helicity-basis logarithmic
    route below, without the shift.  'auto' falls back to 'log' for a source in a
    chiral layer or chiral layers with sheets.  Limitation: absorption and
    sheet_absorption use the amplitudes of the logarithmic solvers on every route,
    accurate to ~1e-13 relative 1 nm from an absorbing layer or sheet and to ~1e-11 at 0.1
    and 0.05 nm for electric dipoles (a few 1e-12 for magnetic ones); total, radiative and
    shift are not affected.
```

### `EmissionRates`

```python
class EmissionRates
    position: np.ndarray
    total: np.ndarray
    radiative: np.ndarray
    radiative_helicity: np.ndarray
    absorption: np.ndarray
    sheet_absorption: np.ndarray
    free_in_layer: np.ndarray
    shell: np.ndarray
    orders_used: int
    converged: np.ndarray
    normalization: str
    orientation: str
    notes: tuple = ...
    shift: np.ndarray | None = None
    route: str = "log"
```

```text
Decay rates of a dipole (and quadrupole) source, normalised to its free power (see normalization).

Arrays over the emitter positions (P,): total (the Purcell factor with
normalization='host'), radiative, radiative_helicity (P, 2) =
(P_+, P_-) of the far field (helicity +1 is left-circular in the optics
convention, as dipole_far_field), absorption (P,
N + 1) = power absorbed per layer (host last, always 0), sheet_absorption
(P, N) = power absorbed by the 2D sheet on each interface, free_in_layer
= free power of the source in the unbounded medium of its own layer over
that in the host (depends on the source's handedness in a chiral layer).
shift (P,) is the frequency shift (omega - omega_0) in units of the same
free power (exp(-i omega t); the free self-energy is part of omega_0), NaN on
the logarithmic route; route is 'normalized' or 'log'.
```

**`EmissionRates.nonradiative`** (attribute)

```text
Total absorbed power (all layers and sheets).
```

**`EmissionRates.balance_error`** (attribute)

```text
|total - (radiative + nonradiative)| / total: energy conservation, computed independently.
```

**`EmissionRates.dissymmetry`** (attribute)

```text
Dissymmetry of the radiated power, g_lum = 2 (P_+ - P_-) / (P_+ + P_-).
```

**`EmissionRates.quantum_yield`**

```python
def quantum_yield(self, intrinsic: float = 1.0) -> np.ndarray
```

```text
Quantum yield for an emitter of quantum yield intrinsic in the unbounded medium of its layer.
```

### `dipole_far_field`

```python
def dipole_far_field(radii, n, wavelength, position, moment, theta, phi=0.0, mu=None, kappa=None, dipole="electric", l_max=None, tol=1e-10, l_cap=4000, warn=True, magnetic_moment=None, orientation="fixed", sheets=None, magnetic_convention="dual", quadrupole=None) -> EmissionPattern
```

```text
Far-field emission pattern, directivity, radiated power and helicity content of a dipole source.

Parameters
----------
radii, n, wavelength, mu : geometry and materials at one wavelength (see
    solve); the host must be lossless.
position : (3,) Cartesian position of the emitter, anywhere: core, any shell
    (lossy, magnetic or chiral) or host; a point on an interface belongs to the
    outer shell.
moment : (3,) dipole moment, complex for elliptical dipoles, e.g. (1, 1j, 0)
    for a valley exciton of a 2D material lying in the xy plane.  Electric,
    unless dipole='magnetic'.
magnetic_moment : (3,) magnetic moment m emitted coherently with the electric
    moment p - a chiral emitter when Im(p . m*) != 0 (Gaussian units, m in
    the units of p; SI: m / c).
orientation : 'fixed', 'isotropic' (random orientation, p and m rigidly
    together) or an axis vector (random rotation about it).
theta, phi : observation directions (broadcast together).
kappa : chirality parameters per shell (host 0), see solve_chiral.
l_max : truncation; None starts from the particle's size and doubles
    until the power in the last orders is below tol (up to l_cap).
sheets : 2D materials on interfaces, {j: Sheet(...)} (see sheets).
magnetic_convention : 'dual' (default) - m is the dual moment, the magnetic
    current -i omega m of the Maxwell equations - or 'current' - m is a
    current-loop (Amperian) moment m_A, which in a layer with mu_d, kappa_d acts as
    the dual moment mu_d m_A plus the electric dipole i kappa_d m_A (D = eps E +
    i kappa H).  The two differ only where mu != 1 or kappa != 0; the reference
    power is that of the same physical source in the host.
quadrupole : (3, 3) electric quadrupole moment (Jackson's Q; see
    emission_rates), emitted coherently with moment and
    magnetic_moment.  The pattern is then synthesised from the outgoing host
    amplitudes of the Green's function (same normalisation; the route agrees with the
    reciprocity route above to ~1e-15 for dipoles) and the emitter must sit in a
    lossless layer.
```

### `EmissionPattern`

```python
class EmissionPattern
    theta: np.ndarray
    phi: np.ndarray
    coherency: np.ndarray
    e_theta: np.ndarray | None
    e_phi: np.ndarray | None
    power: float
    helicity_power: tuple
    reference: float
    position: np.ndarray
    moment: np.ndarray
    magnetic_moment: np.ndarray | None
    dipole: str
    orientation: str
    shell: int
    orders_used: int
    converged: bool
    notes: tuple = ...
    quadrupole: np.ndarray | None = None
```

```text
Far field of a dipole source (see the module docstring for the normalisation).

coherency: <F_a F_b*> for a, b in (theta, phi), shape S + (2, 2) with S
the broadcast shape of theta and phi.  e_theta, e_phi:
the amplitudes themselves for a fixed (coherent) source, None for an
orientation average.  power = P_rad / P_0 and helicity_power =
(P_+, P_-) (summing to power), with P_0 the power of the same source
in the homogeneous host.
```

**`EmissionPattern.intensity`** (attribute)

```text
<|F|^2>.
```

**`EmissionPattern.power_density`** (attribute)

```text
(dP/dOmega) / P_0: integrates over the sphere to power.
```

**`EmissionPattern.directivity`** (attribute)

```text
4 pi (dP/dOmega) / P_rad: 1 for an isotropic emitter, 1.5 at the maximum of a free dipole.
```

**`EmissionPattern.helicity_intensity`** (attribute)

```text
(<|e_+|^2>, <|e_-|^2>) on (theta_hat +- i phi_hat)/sqrt(2).
```

**`EmissionPattern.helicity`** (attribute)

```text
Amplitudes (e_+, e_-) of a fixed source (helicity +1 and -1 along the outgoing direction).
```

**`EmissionPattern.circular_polarization`** (attribute)

```text
Degree of circular polarisation (I_+ - I_-) / (I_+ + I_-) per direction; g_lum = 2 x this.
```

**`EmissionPattern.dissymmetry`** (attribute)

```text
Luminescence dissymmetry of the total emission, g = 2 (P_+ - P_-) / (P_+ + P_-).
```

**`EmissionPattern.stokes`**

```python
def stokes(self) -> np.ndarray
```

```text
Stokes parameters (I, Q, U, V) on the last axis, Bohren & Huffman's convention
(par = theta_hat, perp = -phi_hat, as mueller_matrix): V = -I x
circular_polarization.
```

### `source_covariance`

```python
def source_covariance(moment, magnetic_moment=None, orientation="fixed")
```

```text
<s s^H> for s = (p, m) (6 components), for a fixed source or averaged over its orientations.

orientation: 'fixed'; 'isotropic' (p and m rotated rigidly over all
directions: <(Rv)(Rw)^H> = (v . w*) I / 3); or a 3-vector axis for rotations
about it (e.g. the normal of a 2D material: in-plane dipoles of random azimuth).
```

### `solve_chiral`

```python
def solve_chiral(radii, n, kappa, wavelength, mu=None, l_max=None, sheets=None) -> ChiralSolution
```

```text
Solve a multilayered sphere whose shells may be chiral.

Parameters
----------
radii : (N,) outer radii of the core and shells, strictly increasing.
n : (N + 1,) or (W, N + 1) refractive indices n = sqrt(eps mu), host last.
kappa : like n, Pasteur chirality parameters (dimensionless, complex
    for a lossy chiral response); the host's must be 0, and n +- kappa must
    not be zero or negative real.
wavelength : scalar or (W,) vacuum wavelength(s), same unit as radii.
mu : like n, relative permeabilities (default 1).
l_max : truncation order; default truncation_order (Wiscombe) for
    the shortest wavelength, as solve.
sheets : 2D materials at interfaces, {j: Sheet(...)} or {j: conductivity}
    (j = 0: surface of the core), as solve; see sheets.

With kappa = 0 everywhere the result equals solve's
(t_matrix then is diagonal).
```

### `ChiralSolution`

```python
class ChiralSolution
    radii: np.ndarray
    n: np.ndarray
    mu: np.ndarray
    kappa: np.ndarray
    wavelength: np.ndarray
    orders: np.ndarray
    log_t_helicity: np.ndarray
    log_alpha: np.ndarray
    log_r: np.ndarray
    log_beta_out: np.ndarray
    log_s: np.ndarray
    log_in: np.ndarray
    log_out: np.ndarray
    sheet_sigma: np.ndarray | None = None
    sheet_zeta: np.ndarray | None = None
```

```text
T-matrix of a multilayered sphere with chiral layers, for a batch of wavelengths.

log_t_helicity has shape (W, L, 2, 2): log of the host T-matrix
block in the helicity basis [out, in] (index 0 = +1, 1 = -1) for the
waves W_s = M + s N; t_matrix is the same block in the (TM, TE)
basis used by the far-field functions.

Internal fields, shape (W, N + 1, L, 2, 2) [layer, ..., channel, incident
helicity]: in layer j the regular solution excited by a unit incident wave
W_h in the host is sum_c (alpha_ch psi_l(k_jc r) + beta_ch xi_l(k_jc r)) W_c,
with log_alpha = log alpha (the identity in the host) and log_r =
log R, beta = R alpha (zero in the core, T in the host).  The outgoing
solution, a unit outgoing wave W_h in the host and nothing incoming, is
log_beta_out = log beta and log_s = log S, alpha = S beta (zero in the host).

Interface maps, shape (W, N, L, 2, 2): log_in[:, j] carries the
psi amplitudes of any regular solution from layer j + 1 to layer j
(alpha_j = M alpha_{j+1}), log_out[:, j] the xi amplitudes of any
outgoing solution from layer j to layer j + 1 (beta_{j+1} = M beta_j).
Chained, they continue a field found in one layer (e.g. of a source) to
the others without inverting log_alpha or log_beta_out.
```

**`ChiralSolution.has_sheets`** (attribute)

**`ChiralSolution.n_shells`** (attribute)

**`ChiralSolution.k`** (attribute)

```text
Mean wavenumbers k0 n, shape (W, N + 1) (the host's is exact).
```

**`ChiralSolution.k_helicity`** (attribute)

```text
Wavenumbers k0 (n + s kappa) of helicity s = +1, -1: shape (W, N + 1, 2).
```

**`ChiralSolution.t_helicity`** (attribute)

**`ChiralSolution.t_matrix`** (attribute)

```text
T-matrix blocks (W, L, 2, 2) in the (TM, TE) basis [out, in].
```

### `helicity_cross_sections`

```python
def helicity_cross_sections(sol) -> HelicityCrossSections
```

```text
Extinction, scattering and absorption for both circular polarisations.

Works for achiral (identical helicities) and chiral spheres.  A plane
wave of helicity s excites only m = s multipoles with (TM, TE) amplitudes
proportional to (1, s), so with T the (TM, TE) T-matrix block of order l

    C_ext = -(2 pi / k^2) sum (2l + 1) Re[v^T T v],
    C_sca =  (2 pi / k^2) sum (2l + 1) |T v|^2,     v = (1, s).
```

### `HelicityCrossSections`

```python
class HelicityCrossSections
    orders: np.ndarray
    sca_by_order: np.ndarray
    ext_by_order: np.ndarray
    abs_by_order: np.ndarray
    geometric: float
```

```text
Cross sections for circularly polarised illumination.

*_by_order have shape (W, 2, L) with axis 1 the helicity
(index 0: +1, left-circular in the optics convention; index 1: -1).
Totals ext, sca, abs have shape (W, 2); linear or
unpolarised light gives their mean.  cd_* = (+1) - (-1) and
g_* = 2 cd / ((+1) + (-1)) are the circular dichroism and the
dissymmetry factor of extinction, scattering and absorption.
```

**`HelicityCrossSections.sca`** (attribute)

**`HelicityCrossSections.ext`** (attribute)

**`HelicityCrossSections.abs`** (attribute)

**`HelicityCrossSections.q_sca`** (attribute)

**`HelicityCrossSections.q_ext`** (attribute)

**`HelicityCrossSections.q_abs`** (attribute)

**`HelicityCrossSections.cd_ext`** (attribute)

**`HelicityCrossSections.cd_sca`** (attribute)

**`HelicityCrossSections.cd_abs`** (attribute)

**`HelicityCrossSections.g_ext`** (attribute)

**`HelicityCrossSections.g_sca`** (attribute)

**`HelicityCrossSections.g_abs`** (attribute)

### `Sheet`

```python
class Sheet
    conductivity: complex | np.ndarray = 0.0
    normal: complex | np.ndarray = 0.0
```

```text
A 2D material at an interface (see the module docstring for the conditions).

conductivity: dimensionless sigma = sigma_s Z0 (SI) = 4 pi sigma_s / c
(Gaussian); normal: zeta, a length in the unit of the radii.  Scalars or
arrays over the wavelengths of the solve.
```

**`Sheet.from_film`**

```python
def from_film(cls, eps, thickness, wavelength, eps_background, eps_normal=None) -> Sheet
```

```text
First-order sheet of a thin film: in-plane eps, out-of-plane eps_normal
(default eps: an isotropic film), displacing eps_background - for a film on a
particle, the medium outside it.  thickness and wavelength in the unit of the radii.
```

### `Feibelman`

```python
class Feibelman
    d_perp: complex | np.ndarray = 0.0
    d_par: complex | np.ndarray = 0.0
    metal: str = "inner"
```

```text
Feibelman d-parameters of a metal surface at an interface (mesoscopic boundary conditions).

d_perp is the centroid of the induced charge and d_par that of the normal derivative of
the tangential current, complex lengths in the unit of the radii (scalars or arrays over the
wavelengths), positive towards the other medium (spill-out); metal is 'inner' or
'outer', the side of the interface they belong to.  With n from the metal into the other
medium and [f] = f(other) - f(metal), Gaussian units and exp(-i omega t) (Yang et al., Nature 576,
248 (2019); K = i omega d_par [P_par] from the definition of d_par):

    [E_t] = -d_perp grad_t [E_n],        n x [H] = i k0 d_par [D_t].

The jumps on the right are evaluated from the metal-side fields (D_n and E_t continuous at
zeroth order), which makes the matching linear in the d-parameters as seen from the metal: for a
sphere this is exactly the mesoscopic Mie theory of Goncalves et al., Nat. Commun. 11, 366 (2020),
Eqs. (4), and with d_par = 0 it is exact.  TE sees only d_par, as a sheet of conductivity
sigma = i k0 d_par (eps_other - eps_metal).
```

### `graphene_conductivity`

```python
def graphene_conductivity(wavelength, fermi_energy, damping, temperature=300.0)
```

```text
Dimensionless sheet conductivity sigma_s Z0 of graphene (local random-phase approximation).

Intraband (Drude) term at temperature T and the interband term for
k_B T << E_F (Falkovsky, J. Phys.: Conf. Ser. 129, 012004 (2008); Hanson,
J. Appl. Phys. 103, 064302 (2008)).  wavelength in nm; fermi_energy
E_F and damping hbar gamma in eV (hbar gamma = 6.6 meV for a 0.1 ps
relaxation time); temperature in K.  At high frequency the result tends
to pi alpha = e^2 Z0 / 4 hbar.
```

### `DRUDE`

Free-electron damping of common metals, `{name: DrudeModel}`.

### `DrudeModel`

```python
class DrudeModel
    plasma_wavelength: float
    damping_wavelength: float
    fermi_velocity: float
```

```text
Free-electron parameters, in wavelength form (lambda = 2 pi c / omega).

plasma_wavelength = 2 pi c / omega_p and damping_wavelength =
2 pi c / gamma, both in nm; fermi_velocity is v_F / c.
```

**`DrudeModel.damping_ratio`** (attribute)

```text
gamma / omega_p.
```

### `free_path_correction`

```python
def free_path_correction(wavelength_nm, n_bulk, radii_nm, model)
```

```text
Refractive index of a thin metal shell with surface-limited damping.

eps = eps_bulk + wp^2/(w(w + i gamma)) - wp^2/(w(w + i gamma_s)): the bulk
Drude damping is swapped for gamma_s = gamma + v_F / L_eff.  radii_nm
is (R,) for a core or (R_in, R_out) for a shell; model a
DrudeModel or a key of DRUDE.
```

### `surface_damping_wavelength`

```python
def surface_damping_wavelength(model: DrudeModel, radii_nm) -> float
```

```text
2 pi c / gamma_s with gamma_s = gamma + v_F / L_eff.
```

## Provisional

### `shell_average`

```python
def shell_average(radii, n, wavelength, shell, mu=None, dipole="electric", d_min=0.0, nodes=24, intrinsic=1.0, tol=1e-10, l_cap=20000) -> ShellAverage
```

```text
Rates of emitters spread uniformly through shell shell (0 = core) and oriented at random.

Parameters as in decay_rates; the shell must be lossless and not the host.
d_min (length units of radii) keeps emitters that far from both boundaries of the shell; it
must be positive next to an absorbing layer.  nodes Gauss-Legendre nodes per half of the shell,
graded geometrically towards an absorbing neighbour.  Rates are normalized to the free rate in the
host and averaged with the volume weight r^2; the quantum yield is averaged over positions and the
two orientations (1/3 radial, 2/3 tangential) of emitters that do not rotate during their lifetime.
```

### `ShellAverage`

```python
class ShellAverage
    total: float
    radiative: float
    nonradiative: float
    shift: float
    quantum_yield: float
    intrinsic: float
    span: tuple
    r: np.ndarray
    weights: np.ndarray
    converged: bool
```

```text
Orientation- and volume-averaged rates over the free rate in the host (total,
radiative, nonradiative, shift) and the average quantum yield of statically,
randomly oriented emitters of intrinsic yield intrinsic (quantum_yield); r and
weights are the nodes and normalized volume weights used, span the radii averaged over.
```

### `spectral_density`

```python
def spectral_density(radii, n, wavelengths, r, mu=None, dipole="electric", orientation="average", reference=None, tol=1e-10, l_cap=20000) -> SpectralDensity
```

```text
Spectral density J(omega) and frequency shift of a dipole at radius r over wavelengths.

n (and mu) are (N + 1,) or one row per wavelength, (W, N + 1).  For a dipole of fixed
moment the free rate scales as omega^3 times n_h mu_h (electric) or n_h^3/mu_h (magnetic, dual
moment), so J(omega)/Gamma_0(omega_ref) = (omega/omega_ref)^3 f_h(omega)/f_h(omega_ref) Gamma_tot/Gamma_0
(omega) / (2 pi), with the rate from decay_rates (host normalization); likewise
the shift.  orientation: 'perp', 'par' or 'average' ((perp + 2 par)/3).
reference defaults to the middle wavelength.
```

### `SpectralDensity`

```python
class SpectralDensity
    wavelength: np.ndarray
    omega: np.ndarray
    J: np.ndarray
    shift: np.ndarray
    reference: float
    orientation: str
    converged: np.ndarray
```

```text
J = Gamma_tot(omega)/(2 pi) and shift (omega_0 - omega shift of an emitter whose transition
frequency is omega), both over the free rate in the host at reference (wavelength), for a dipole of
fixed moment; arrays over wavelength, orientation orientation.  omega is omega/omega_ref.
```

### `casimir_polder`

```python
def casimir_polder(radii, eps, r, polarizability, mu=None, xi_range=(1e9, 1e19), nodes=96, tol=1e-10, l_cap=L_CAP)
```

```text
Casimir-Polder potential of an atom at radius (radii) r (nm), in any layer.

eps(xi) and mu(xi) (optional) return the (N + 1,) permittivities and permeabilities of the
layers at imaginary frequency i xi (xi in rad/s; real and >= 1 for passive media), host last.
polarizability(xi) is the atom's isotropic polarizability alpha(i xi) / (4 pi eps_0) in nm^3.
The integral over xi runs over xi_range with nodes Gauss-Legendre nodes in ln xi; every
order sum meets tol (automatic truncation, at most l_cap orders).  Lengths in nm.
```

### `CasimirPolder`

```python
class CasimirPolder
    r: np.ndarray
    energy: np.ndarray
    xi: np.ndarray
    integrand: np.ndarray
    orders: int
    converged: np.ndarray
```

```text
Casimir-Polder potential energy (J) at the radii r; xi and integrand (P, X) are the
quadrature nodes (rad/s) and xi^3 n_d alpha_V [g_perp + 2 g_par], orders the most multipoles used.
```

**`CasimirPolder.frequency`** (attribute)

```text
U / h in Hz.
```

### `casimir_polder_films`

```python
def casimir_polder_films(thickness, media, layer, depth, polarizability, sheets=None, xi_range=(1e9, 1e19), nodes=96, wavenumbers=48, azimuths=None)
```

```text
Casimir-Polder potential of an atom in region layer of a film stack, at depth (nm; scalar or (P,)) as
AnisotropicFilmSource counts it: negative in the first half-space, below the top of a layer.

media(xi): the regions at imaginary frequency i xi (xi in rad/s), indices or Medium; the
atom's region and both half-spaces isotropic. sheets(xi) (optional): as in
solve_anisotropic_films. thickness in nm, inf for the half-spaces. polarizability(xi):
alpha(i xi)/(4 pi eps_0) in nm^3, isotropic. azimuths: directions of q averaged, by default 1 where every layer is
axial about the normal and 16 otherwise. converged compares wavenumbers with 3/4 of them, to 1e-6.
```

### `green_dyadic`

```python
def green_dyadic(radii, n, wavelength, r1, r2, mu=None, l_max=None, tol=1e-12, l_cap=L_CAP) -> GreenDyadic
```

```text
Green's dyadic G(r2, r1) between two points (Cartesian, length units of radii) in lossless
shells, the same or different ones, from the normalized formulation; geometry and materials as in
decay_rates.  l_max=None sums until the remainder meets tol relative to
the largest element (doubling up to l_cap).

r2 is one point or an array (M, 3) of points, for which the result holds (M, 3, 3) dyadics.  The points of
the array that lie at one radius share one radial computation, so that the dyadic along an arc, or over a
sphere, costs little more than at one point; each agrees with the dyadic of that point alone within tol.
```

### `GreenDyadic`

```python
class GreenDyadic
    r1: np.ndarray
    r2: np.ndarray
    total: np.ndarray
    scattered: np.ndarray
    free: np.ndarray
    k: float
    orders: int | np.ndarray
    converged: bool | np.ndarray
```

```text
Green's dyadic G(r2, r1) (3, 3), global axes: total = free + scattered, in inverse length
units of the radii; the field of an electric dipole p at r1 is E(r2) = (omega^2 mu_0 mu_1) G p (SI),
mu_1 that of the shell of r1.  For points in different shells there is no free part (free = 0,
scattered = total).  k is the wavenumber of the shell of r1, orders the multipoles
summed.  For an array (M, 3) of points r2 the dyadics are (M, 3, 3), and orders and converged are
(M,), one entry per point.
```

### `solve_chiral_films`

```python
def solve_chiral_films(n, kappa, thickness, wavelength, angle=0.0, *, mu=None, window=None)
```

```text
Plane-wave response of a planar stack of chiral (Pasteur) and isotropic layers.

n, kappa, mu (default 1): refractive index n = sqrt(eps mu), chirality and permeability of each
layer, incident half-space first and exit half-space last, shape (N,) or (W, N) (or scalars, for kappa and mu);
both half-spaces must be achiral and the incident one lossless. thickness: (N,), inf for the half-spaces, in
the unit of wavelength (vacuum, scalar or (W,)). angle: angle of incidence in radians in the incident
medium, scalar or (A,).

window=(d_w, n_exit): the last entry of the stack is then not a half-space but a thick achiral layer of
thickness d_w treated incoherently (polarization kept, see the module docstring), behind which lies the exit
medium of index n_exit (scalar or (W,), mu = 1). The coherent amplitudes r, t then end in the window.

Every result has the leading axes (W, A); the W axis is dropped when wavelength is a scalar and the A axis
when angle is a scalar. Matrices then carry (2, 2) [out, in], per-polarization powers a last axis of 2.
```

### `ChiralFilmSolution`

```python
class ChiralFilmSolution
    wavelength: np.ndarray
    angle: np.ndarray
    r: np.ndarray
    t: np.ndarray
    r_ps: np.ndarray
    t_ps: np.ndarray
    reflectance_kernel: np.ndarray
    transmittance_kernel: np.ndarray
```

```text
Plane-wave response of a planar (chiral) stack, leading axes (W, A) as described in
solve_chiral_films.

r, t: helicity-basis amplitude matrices [out, in] (index 0 = helicity +1, 1 = helicity -1, each wave's
helicity relative to its own direction) of the coherent stack: t into the exit medium, or into the window
when there is one. r_ps, t_ps: the same in the (p, s) basis, field amplitudes as
coh_tmm returns them (at kappa = 0, diag(r_p, r_s) and diag(t_p, t_s)); index 0 = p,
1 = s. A Pasteur stack is reciprocal, r_ps[1, 0] = -r_ps[0, 1], so that R_+ - R_- = -2 Im[(r_pp + r_ss)* r_ps]
with r_ps = r_ps[0, 1] (out p, in s).
reflectance_kernel, transmittance_kernel: Hermitian K with R = j^H K j / j^H j for an incident (p, s)
Jones vector j (window included).
```

**`ChiralFilmSolution.powers`**

```python
def powers(self, jones)
```

```text
(R, T) for an incident (p, s) Jones vector jones (shape (2,), or broadcastable to (..., 2)).
```

**`ChiralFilmSolution.R`** (attribute)

```text
Reflectance for incident helicity (+1, -1), last axis.
```

**`ChiralFilmSolution.T`** (attribute)

```text
Transmittance (power into the exit medium) for incident helicity (+1, -1), last axis.
```

**`ChiralFilmSolution.A`** (attribute)

```text
1 - R - T for incident helicity (+1, -1): the power absorbed in the finite layers (and the window); with an
absorbing exit medium the power it absorbs is T.
```

**`ChiralFilmSolution.R_ps`** (attribute)

```text
Reflectance for incident p and s, last axis.
```

**`ChiralFilmSolution.T_ps`** (attribute)

```text
Transmittance for incident p and s, last axis.
```

**`ChiralFilmSolution.A_ps`** (attribute)

```text
1 - R - T for incident p and s, last axis.
```

**`ChiralFilmSolution.delta_A`** (attribute)

```text
Circular dichroism in absorption, A_+ - A_- (> 0 when the stack absorbs left-circular light more).
```

**`ChiralFilmSolution.cd_transmission`** (attribute)

```text
Apparent (decadic) circular dichroism in transmission, -log10(T_+ / T_-).
```

**`ChiralFilmSolution.cd_reflection`** (attribute)

```text
Apparent (decadic) circular dichroism in reflection, -log10(R_+ / R_-).
```

### `solve_chiral_cylinder`

```python
def solve_chiral_cylinder(radii, n, kappa, wavelength, *, mu=None, beta=0, m_max=None)
```

```text
Solve concentric cylinders whose layers may be chiral, at one wavelength.

radii : (N,) outer radii, strictly increasing.  n, kappa, mu : (N + 1,) refractive index
n = sqrt(eps mu), Pasteur parameter and permeability per region, host last (kappa = 0 there; mu
default 1).  beta : axial wavenumber of the incident wave (0 = normal incidence), as
solve_cylinder.  m_max : orders -m_max..m_max; default from the largest |q_s| R.
With kappa = 0 everywhere t equals solve_cylinder(...).t.
```

### `ChiralCylinderSolution`

```python
class ChiralCylinderSolution
    radii: np.ndarray
    n: np.ndarray
    mu: np.ndarray
    kappa: np.ndarray
    wavelength: float
    beta: complex
    orders: np.ndarray
    k: np.ndarray
    q: np.ndarray
    response: object
    transfers: np.ndarray
    log_a: np.ndarray
    log_b: np.ndarray
    t_helicity: np.ndarray
    t: np.ndarray
```

```text
T-matrix and layer amplitudes of concentric cylinders with chiral layers, one wavelength.

t (orders, 2, 2) is in the host basis of CylinderSolution
([out, in], index 0 = axial-electric N, 1 = axial-magnetic M); t_helicity is the same block for
the waves W_+ = M + N, W_- = M - N (index 0 = +1, 1 = -1), t = A t_helicity A^-1 with
A = HELICITY_TO_AXIAL.  log_a/log_b (layers, orders, 2, 2) [layer, m, channel, incident
helicity] are the logarithms of the regular (J) and outgoing (H) amplitudes c_s of each layer for a unit
regular wave W_h in the host (log_a = log I and log_b = log t_helicity in the host, log_b = -inf in the
core).  q, k (layers, 2) are the radial and full wavenumbers of the two helicities.
```

**`ChiralCylinderSolution.amplitudes`**

```python
def amplitudes(self, layer, incident="axial-electric")
```

```text
Regular and outgoing helicity amplitudes (orders, 2) of one layer for an incident (N, M) vector.
```

**`ChiralCylinderSolution.field`**

```python
def field(self, points, incident="axial-electric")
```

```text
Total (E, H), Cartesian components, at points (..., 3); incident a name of INCIDENT
or an (N, M) coefficient vector as in CylinderSolution.field (axial-electric [1, 0],
axial-magnetic [0, 1j]).
```

### `helicity_cross_widths`

```python
def helicity_cross_widths(solution)
```

```text
Widths per unit length for an incident plane wave of helicity +1 and -1 at the solution's beta.

Returns {"+": widths, "-": widths, "circular_dichroism": absorption_+ - absorption_-}, each
widths with the keys and normalisation of cross_widths.  The incident wave of
helicity s is W_s, the (N, M) vector INCIDENT["helicity+"] or ["helicity-"].
```

### `aperture_flux`

```python
def aperture_flux(n, thickness, wavelength, beam, radii, coherence=None, *, kappa=None, collection_focus=None, nodes=512)
```

```text
The image-plane flux density per azimuthal order at radii, azimuthally averaged, per unit beam power:
{m: (R,)} for m = -2, 0, 2 (2 pi Int rho sum_m S_m drho over [0, a] is the disc's power). One wavelength of
a coherent, vector beam; beam.aperture is not read; collection_focus overrides the beam's (default: the
beam's focus depth); nodes Gauss-Legendre nodes per interval of the cone.
```

### `best_collection_focus`

```python
def best_collection_focus(n, thickness, wavelength, beam, focuses, coherence=None, *, kappa=None, tolerance=1e-8)
```

```text
The collection focus z_c (in focuses) that maximizes the power through beam.aperture for this stack,
as an operator peaks the single-beam signal on the reference: (z_c, powers).
```

### `plate_aberration`

```python
def plate_aberration(thickness, n_plate, sine, n_ambient=1.0)
```

```text
Primary spherical aberration (length) of a plane-parallel plate for a marginal ray of sine in the ambient:
the sin^4 term of thickness (n_plate cos t_plate - n_ambient cos t) once its sin^2 (defocus) term is refocused;
the balanced peak wavefront error is about a quarter of it.
```

### `collimated_beam`

```python
def collimated_beam(divergence, polarization="unpolarized", *, index=1.0, cut=6.0, **options)
```

```text
A collimated Gaussian (laser) beam, as the FocusedBeam that has its angular spectrum.

divergence is the far-field 1/e^2 half-angle theta0 of the intensity in the medium of index
(radians, on sin(theta)): theta0 = M^2 lambda / (pi index w0) for a waist w0 (Siegman's embedded Gaussian;
M^2 = 1 for a fundamental mode). Its angular power spectrum, exp(-2 sin^2(theta) / theta0^2), is that of a
Gaussian-filled pupil of filling factor 1/cut on an objective of NA index * cut * theta0, which drops
exp(-2 cut^2) of the power (5e-32 at the default 6). A film sees its cone average; a sphere or a cylinder at
the waist, a near-plane wave of peak irradiance 2 P / (pi w0^2) (benchmarks/collimated_checks.py).
options go to FocusedBeam (mode, collection_na, offset, ...). The beam is round. A
film sees an astigmatic one (half-angles theta_x, theta_y along a ridge laser's fast and slow axes) only through
its mean sin^2(theta), (theta_x^2 + theta_y^2) / 4, to first order: for circular or unpolarized light pass
divergence = sqrt((theta_x^2 + theta_y^2) / 2).
```

### `Medium`

```python
class Medium
    eps: object
    mu: object = 1.0
    xi: object = 0.0
    zeta: object = 0.0
```

```text
A homogeneous linear medium: D = eps E + xi H, B = zeta E + mu H (Gaussian units, exp(-i omega t)).

Every parameter is a scalar, one value per wavelength (W,), a tensor (3, 3) or one per wavelength (W, 3, 3), in
the laboratory frame: z along the stack normal, from the incident to the exit medium, x in the plane of incidence
at azimuth 0. eps is the relative permittivity, not the index.
```

**`Medium.isotropic`**

```python
def isotropic(cls, n, *, mu=1.0, kappa=0.0)
```

```text
Index n = sqrt(eps mu), permeability and Pasteur chirality kappa (helicity +-1 sees n +- kappa).
```

**`Medium.uniaxial`**

```python
def uniaxial(cls, n_o, n_e, *, tilt=0.0, azimuth=0.0, mu=1.0)
```

```text
Ordinary and extraordinary index; the optic axis at tilt from the normal z, towards azimuth.
```

**`Medium.biaxial`**

```python
def biaxial(cls, n1, n2, n3, *, twist=0.0, tilt=0.0, azimuth=0.0, mu=1.0)
```

```text
Principal indices along the crystal axes 1, 2, 3, which start along x, y, z and turn by twist about z,
then tilt about y, then azimuth about z (fixed laboratory axes, radians).
```

**`Medium.gyrotropic`**

```python
def gyrotropic(cls, n, gyration, *, mu=1.0)
```

```text
Magneto-optic medium D = n^2 E + i g x E for a gyration vector gyration (3,). Along g, helicity +-1
(+1: left-circular in the optics convention) sees eps = n^2 +- |g|; against g, n^2 -+ |g|.
```

**`Medium.rotated`**

```python
def rotated(self, matrix)
```

```text
The medium turned by a proper rotation matrix (3, 3).
```

**`Medium.tensor`** (attribute)

```text
The 6 x 6 matrix of (D, B) = M (E, H).
```

**`Medium.is_isotropic`** (attribute)

```text
Scalar eps and mu, no magnetoelectric coupling: a medium with an index.
```

**`Medium.is_axial`** (attribute)

```text
Unchanged by rotations about the stack normal, so that no azimuth is special.
```

**`Medium.index`** (attribute)

```text
n = sqrt(eps mu) of an isotropic medium (the root with Im n >= 0; Re n > 0 where n is real).
```

### `solve_anisotropic_films`

```python
def solve_anisotropic_films(media, thickness, wavelength, angle=0.0, azimuth=0.0, *, sheets=None, window=None)
```

```text
Plane-wave response of a planar stack of general media.

media: one Medium, or a refractive index (scalar or (W,)), per region, incident half-space first
and exit half-space last. The incident medium is isotropic, lossless and non-magnetic; the exit medium is any passive one.
thickness: (N,), inf for the half-spaces, in the unit of wavelength (vacuum; scalar or (W,)).
angle: angle of incidence in radians, scalar or (A,). azimuth: the direction of the plane of incidence,
radians from the laboratory x axis towards y, in which the media are given; (p, s) refer to that plane.

sheets: 2D materials and Feibelman surfaces, {interface: Sheet, a conductivity or
Feibelman}, interface 0 the first one met; "inner" is the side of incidence.

window=(d_w, n_exit): as in solve_chiral_films, the last region is a thick isotropic
layer of thickness d_w crossed incoherently (polarization kept), with a medium of index n_exit behind it.

Results carry the leading axes (W, A), each dropped for a scalar. An isotropic stack gives
coh_tmm's results and a chiral one solve_chiral_films'.
```

### `AnisotropicFilmSolution`

```python
class AnisotropicFilmSolution(ChiralFilmSolution)
    azimuth: float
    absorption_kernel: np.ndarray | None
    sheet_absorption_kernel: np.ndarray | None
```

```text
Plane-wave response of a stack of general media: the matrices, powers and circular dichroism of
ChiralFilmSolution, and what the general solver adds.

Leading axes (W, A) as there. t and t_ps are NaN when the exit medium is anisotropic, which has no
(p, s) waves; the transmitted power is defined all the same. absorption_kernel (..., layers, 2, 2): the
power each finite layer absorbs, as a Hermitian form of the incident (p, s) Jones vector, like
reflectance_kernel; None with a window. sheet_absorption_kernel: the same for the sheets, in the order of
their interfaces.
```

**`AnisotropicFilmSolution.absorption`**

```python
def absorption(self, jones, sheets=False)
```

```text
Power absorbed in every finite layer (last axis), or in every sheet, for an incident (p, s) Jones vector.
```

**`AnisotropicFilmSolution.energy_by_region`**

```python
def energy_by_region(self, jones, prefactors=None)
```

```text
Energy stored in every finite layer (last axis) over that of the incident wave in the same volume of the
incident medium, for an incident (p, s) Jones vector: shell_energy's total.

The density is (E^* . D + H^* . B)/2 with the Hermitian part of the tensors, right for media without dispersion;
prefactors {region: (G_e, G_m)} replaces it by (G_e |E|^2 + G_m |H|^2)/2, scalars or one per wavelength
(electric_prefactor for a metal). Region 0 is the incident half-space.
```

**`AnisotropicFilmSolution.field`**

```python
def field(self, depth, jones)
```

```text
(E, H) at depth below the first interface (negative: in the incident medium), at x = y = 0, for an
incident wave of (p, s) Jones vector jones, |E_0| = |jones|: arrays (..., 3) with leading axes (W, A).
Laboratory axes; H in units of E (Gaussian).
```

### `AnisotropicFilmSource`

```python
class AnisotropicFilmSource
```

```text
A point dipole in a stack of general media.

media (one Medium or index per region), thickness (infinite half-spaces first and
last), wavelength, layer (the source's region) and depth as in
FilmSource: below the top of a finite layer, negative in the incident
half-space, positive in the exit one. sheets as in solve_anisotropic_films.
```

**`AnisotropicFilmSource.rates`**

```python
def rates(self, tolerance=1e-6, max_evaluations=200000, max_azimuths=512)
```

```text
DipoleFilmRates to tolerance (relative to the largest element of the total).
```

**`AnisotropicFilmSource.pattern`**

```python
def pattern(self, theta, phi=0.0, moment=(0, 0, 0), magnetic=(0, 0, 0))
```

```text
Power per solid angle in the exteriors by helicity, (..., 2) with helicity +1 (left-circular) first, in
units of the source's power in its infinite medium. theta from the upward normal (theta < pi/2: the incident
side), phi from x towards y, broadcast together.
```

### `DipoleFilmRates`

```python
class DipoleFilmRates(DipoleRates)
    total: np.ndarray
    upper: np.ndarray
    lower: np.ndarray
    guided: np.ndarray
    absorbed: np.ndarray
    shift: np.ndarray
    error: float
    balance_error: float
    evaluations: int
    azimuths: int
    converged: bool
    admittance: float
```

```text
Rates of every dipole at one point of a stack, as 6 x 6 Hermitian matrices over (p, m) (laboratory axes):
total, upper and lower (escaping on the incident and the exit side), guided, absorbed.

error: the quadrature's estimate; balance_error: total less all channels, NaN for a lossless stack, whose
guided power is that difference. converged covers both. admittance: Y of the source layer.
```

**`DipoleFilmRates.escape`** (attribute)

### `solve_anisotropic_sphere`

```python
def solve_anisotropic_sphere(radii, media, wavelength, *, l_max=None, sheets=None)
```

```text
Solve a sphere of general media at one wavelength.

radii: outer radii of the core and shells; media: a Medium or an index per region, host
last, their third axis the radius (see the module). l_max and sheets (2D materials, Feibelman surfaces): as
solve.
```

### `AnisotropicSphereSolution`

```python
class AnisotropicSphereSolution(_Radial)
    radii: np.ndarray
    media: tuple
    wavelength: np.ndarray
    orders: np.ndarray
    t_helicity: np.ndarray
```

```text
A sphere of general media at one wavelength: t_matrix (1, L, 2, 2) in the (TM, TE) basis and t_helicity
as ChiralSolution has them, so that helicity_cross_sections, scattering_pattern,
amplitude_matrix and mueller_matrix take it. n holds the host's index and NaN elsewhere.
```

**`AnisotropicSphereSolution.wavelength_scalar`** (attribute)

**`AnisotropicSphereSolution.n`** (attribute)

**`AnisotropicSphereSolution.mu`** (attribute)

**`AnisotropicSphereSolution.k`** (attribute)

**`AnisotropicSphereSolution.t_matrix`** (attribute)

**`AnisotropicSphereSolution.absorption_by_region`**

```python
def absorption_by_region(self, sheets=False)
```

```text
Absorption cross sections (regions, 2) of the core and every shell, or of every sheet, for incident
helicity +1 and -1.
```

**`AnisotropicSphereSolution.energy_by_region`**

```python
def energy_by_region(self, prefactors=None)
```

```text
Energy (regions, 2) stored in the core and every shell for incident helicity +1 and -1, over that of the
incident wave in the same volume of host: shell_energy's total for any media.

The density is (E^* . D + H^* . B)/2 with the Hermitian part of the tensors, right for media without dispersion;
prefactors {region: (G_e, G_m)} replaces it by (G_e |E|^2 + G_m |H|^2)/2
(electric_prefactor for a metal), region 0 the core.
```

**`AnisotropicSphereSolution.field`**

```python
def field(self, points, jones=(1.0, 0.0))
```

```text
Total (E, H) at points (..., 3), Cartesian, for the incident wave (jones_x, jones_y, 0) exp(ikz).
```

### `solve_anisotropic_cylinder`

```python
def solve_anisotropic_cylinder(radii, media, wavelength, *, beta=0.0, m_max=None, sheets=None)
```

```text
Solve concentric cylinders of general media at one wavelength and axial wavenumber beta.

media: a Medium or an index per region, host last, on (rho, phi, z). m_max: orders
-m_max..m_max, by default from the largest index. sheets: as solve.
```

### `AnisotropicCylinderSolution`

```python
class AnisotropicCylinderSolution(_Radial)
    radii: np.ndarray
    media: tuple
    wavelength: float
    beta: complex
    orders: np.ndarray
    t: np.ndarray
```

```text
A cylinder of general media at one wavelength and axial wavenumber: t (orders, 2, 2) in the axial
(electric, magnetic) basis and t_helicity as ChiralCylinderSolution has them, so that
cross_widths, helicity_cross_widths and cylinder_pattern take it.
```

**`AnisotropicCylinderSolution.wavelength_scalar`** (attribute)

**`AnisotropicCylinderSolution.n`** (attribute)

**`AnisotropicCylinderSolution.mu`** (attribute)

**`AnisotropicCylinderSolution.t_helicity`** (attribute)

**`AnisotropicCylinderSolution.absorption_by_region`**

```python
def absorption_by_region(self, incident="axial-electric", sheets=False)
```

```text
Absorption widths (regions,) of the core and every shell, or of every sheet, for an incident wave as
field takes it.
```

**`AnisotropicCylinderSolution.energy_by_region`**

```python
def energy_by_region(self, incident="axial-electric", prefactors=None)
```

```text
Energy (regions,) stored in the core and every shell over that of the incident wave in the same volume of
host; prefactors as in energy_by_region.
```

**`AnisotropicCylinderSolution.field`**

```python
def field(self, points, incident="axial-electric")
```

```text
Total (E, H), Cartesian, at points (..., 3); incident as in ChiralCylinderSolution.field.
```

### `AnisotropicSphereSource`

```python
class AnisotropicSphereSource(_Source)
```

```text
A point dipole at radius in or beside a sphere of general media (media on (theta, phi, r), as
solve_anisotropic_sphere). The local axes at the source, on the polar axis, are (x, y, z).
```

**`AnisotropicSphereSource.rates`**

```python
def rates(self, tolerance=1e-8)
```

```text
DipoleRadialRates; the sum over the orders is extended until its tail is below tolerance.
```

**`AnisotropicSphereSource.pattern`**

```python
def pattern(self, theta, phi=0.0, moment=(0, 0, 0), magnetic=(0, 0, 0), l_max=None)
```

```text
Power per solid angle in the host along (theta, phi) of the local axes (x, y, z) at the source, in units of
the source's power in its infinite medium.
```

### `AnisotropicCylinderSource`

```python
class AnisotropicCylinderSource(_Source)
```

```text
A point dipole at radius in or beside concentric cylinders of general media (media on (rho, phi, z), as
solve_anisotropic_cylinder, and sheets).
```

**`AnisotropicCylinderSource.rates`**

```python
def rates(self, tolerance=1e-6, max_evaluations=100000)
```

```text
DipoleRadialRates to tolerance (relative to the largest element of the total).
```

**`AnisotropicCylinderSource.pattern`**

```python
def pattern(self, theta, phi=0.0, moment=(0, 0, 0), magnetic=(0, 0, 0), m_max=None)
```

```text
Power per solid angle in the host, theta from the axis and phi from the source's azimuth, in units of
the source's power in its infinite medium.
```

### `DipoleRadialRates`

```python
class DipoleRadialRates(DipoleRates)
    total: np.ndarray
    escape: np.ndarray
    guided: np.ndarray
    absorbed: np.ndarray
    absorbed_by_region: np.ndarray
    absorbed_by_sheet: np.ndarray
    shift: np.ndarray
    error: float
    balance_error: float
    evaluations: int
    orders: int
    converged: bool
    admittance: float
```

```text
Rates of every dipole at one point of a cylinder or sphere, as 6 x 6 Hermitian matrices over (p, m) on the local
axes: total, escape, guided (cylinders), absorbed, and its parts absorbed_by_region (regions,
6, 6) and absorbed_by_sheet (sheets, 6, 6).
orders: the largest m or l; converged covers the quadrature, the orders and the balance of the powers.
```

### `Hydrodynamic`

```python
class Hydrodynamic
    plasma_wavelength: float
    damping_wavelength: float
    fermi_velocity: float
    model: str = "high-frequency"
    diffusion: float = 0.0
```

```text
Free-electron gas of a region in the hydrodynamic Drude model (see the module docstring).
```

**`Hydrodynamic.from_ev`**

```python
def from_ev(cls, plasma_energy, damping, fermi_velocity, *, length_unit=1e-9, model="high-frequency", diffusion=0.0) -> Hydrodynamic
```

```text
From hbar omega_p and hbar gamma in eV, v_F and D (diffusion constant) in SI units;
length_unit is the problem's length unit in metres (default nanometres).
```

**`Hydrodynamic.from_drude`**

```python
def from_drude(cls, drude, *, model="high-frequency", diffusion=0.0) -> Hydrodynamic
```

```text
From a DrudeModel (or a key of DRUDE), whose
wavelengths are in nanometres.
```

**`Hydrodynamic.free_susceptibility`**

```python
def free_susceptibility(self, wavelength)
```

```text
omega_p^2 / (omega (omega + i gamma)) = eps_b - eps_T.
```

**`Hydrodynamic.beta_squared`**

```python
def beta_squared(self, wavelength)
```

```text
(beta / c)^2, including the frequency dependence of the model and the GNOR diffusion.
```

**`Hydrodynamic.background`**

```python
def background(self, wavelength, eps_T)
```

```text
eps_b = eps_T + omega_p^2 / (omega (omega + i gamma)).
```

**`Hydrodynamic.transverse_index`**

```python
def transverse_index(self, wavelength, eps_b=1.0)
```

```text
sqrt(eps_T) of a Drude metal with background eps_b: the n to pass for it.
```

**`Hydrodynamic.longitudinal_wavenumber`**

```python
def longitudinal_wavenumber(self, wavelength, eps_T)
```

```text
k_L with Im k_L >= 0, from k_L^2 = k0^2 (1 + i gamma/omega) eps_T / (eps_b (beta/c)^2).
```

### `solve_nonlocal_film`

```python
def solve_nonlocal_film(n, d, wavelength, hydrodynamic, angle=0.0, contact="electrochemical")
```

```text
Plane wave from the first medium (lossless) at angle (radians): p from the hydrodynamic
recursion, s from coh_tmm.  Returns r, R, T, absorption per layer
(p and s) and the unpolarised R, T, A.
```

### `film_response`

```python
def film_response(n, d, wavelength, K, hydrodynamic, contact="electrochemical") -> FilmResponse
```

```text
n (M,) incident medium first, d (M,) thicknesses with infinite half-spaces at both
ends, K scalar or array of in-plane wavenumbers, hydrodynamic {medium: Hydrodynamic}
(the incident medium excluded; the exit half-space may be a hydrodynamic metal).
```

### `solve_nonlocal_cylinder`

```python
def solve_nonlocal_cylinder(radii, n, wavelength, hydrodynamic, *, mu=None, beta=0, m_max=None, contact="electrochemical") -> NonlocalCylinder
```

```text
Concentric cylinders with hydrodynamic regions ({region: Hydrodynamic}, region 0 the core,
the exterior excluded) for orders -m_max..m_max at axial wavenumber beta; contact as in
solve_nonlocal_sphere.
```

### `NonlocalCylinder`

```python
class NonlocalCylinder
    radii: np.ndarray
    n: np.ndarray
    mu: np.ndarray
    wavelength: float
    beta: complex
    orders: np.ndarray
    hydrodynamic: tuple
    sweep: ChannelSweep
    traces: _CylinderTraces
    t: np.ndarray
```

```text
Solution for one axial wavenumber.  t (orders, 2, 2): host T blocks [scattered (N, M),
incident (N, M)] as in CylinderSolution, so cross_widths
and cylinder_pattern accept it; sweep holds every response.
```

### `solve_nonlocal_sphere`

```python
def solve_nonlocal_sphere(radii, n, wavelength, hydrodynamic, mu=None, l_max=None, regime="far", contact="electrochemical") -> NonlocalSphere
```

```text
Solve a multilayered sphere with hydrodynamic regions for orders l = 1..l_max.

radii (N,), n (N + 1,) or (W, N + 1) host last, wavelength scalar or (W,), as for
solve; hydrodynamic: {region: Hydrodynamic},
region 0 the core, the host excluded.  n of a hydrodynamic region is its transverse
(local) index.  contact: the condition between two electron gases, 'electrochemical'
(Forstmann-Stenschke, default) or 'boardman' (see CONTACTS).
Vectorised over wavelengths and orders.
```

### `NonlocalSphere`

```python
class NonlocalSphere
    solution: Solution
    tm: ChannelSweep
    te: ChannelSweep
    hydrodynamic: tuple
    traces: tuple
```

```text
Solution of a multilayered sphere with hydrodynamic shells.

solution is a Solution whose T-matrix is exact; its amplitude
arrays hold the transverse fields (the longitudinal field lives in tm).  The outgoing-
solution arrays (log_b_out, log_s) are not unique inside a hydrodynamic shell and are
NaN there.  tm, te: the channel sweeps of each polarisation; hydrodynamic: the
model per region (None where local).
```

**`NonlocalSphere.t`** (attribute)

### `nonlocal_sphere_rates`

```python
def nonlocal_sphere_rates(radii, n, wavelength, hydrodynamic, r, dipole="electric", mu=None, l_max=None, tol=1e-10, l_cap=3000, contact="electrochemical") -> NonlocalSphereRates
```

```text
Decay rates of an electric or magnetic dipole at radius r (on the z axis) in a lossless,
local shell (or the host) of a multilayered sphere with hydrodynamic regions.

Orders grow until the last terms of the total-rate series fall below tol (relative) or
l_cap is reached; l_max fixes them.  Hydrodynamic regions modify TM (the electric-
multipole channel; for a magnetic dipole, its tangential orientation).
```

### `NonlocalSphereRates`

```python
class NonlocalSphereRates
    total: np.ndarray
    radiative: np.ndarray
    absorbed: np.ndarray
    absorbed_by_region: np.ndarray
    balance_error: np.ndarray
    orders: int
    converged: bool
```

```text
Decay rates of a point dipole on the z axis at radius r in a lossless local shell, in units of
the same dipole in the unbounded source medium; index 0 radial, 1 tangential.

total from the field reflected at the source (Green's function); radiative the power
reaching the host; absorbed (2,) and absorbed_by_region (N + 1, 2) from the jumps of the
Poynting plus hydrodynamic energy flux; balance_error = |total - radiative - absorbed| / total.
```

### `NonlocalFilmSource`

```python
class NonlocalFilmSource(FilmSource)
```

```text
FilmSource with hydrodynamic films ({region: Hydrodynamic};
neither the source region nor the exteriors).
```

**`NonlocalFilmSource.half`**

```python
def half(self, u, half, pol)
```

```text
The reflection of one half of the stack at the in-plane wavenumber u (source units), and what it came from.
```

**`NonlocalFilmSource.probes`**

```python
def probes(self)
```

```text
With hydrodynamic films the modes are searched at the source plane alone, where their response is
known: none from an exterior.
```

**`NonlocalFilmSource.local`** (attribute)

```text
bool(x) -> bool

Returns True when the argument x is true, False otherwise.
The builtins True and False are the only two instances of the class bool.
The class bool is a subclass of the class int, and cannot be subclassed.
```

**`NonlocalFilmSource.guided_poles`**

```python
def guided_poles(self)
```

```text
The guided modes of a lossless stack as u = k_rho / k_source, a degenerate one once per mode.
```

**`NonlocalFilmSource.round_trips`**

```python
def round_trips(self, u, pol)
```

```text
r_up r_down in each inner region at the wavenumbers u; with hydrodynamic films, in the source's alone.
```

**`NonlocalFilmSource.half_power`**

```python
def half_power(self, half, data, pol)
```

```text
The power that escapes through one half of the stack and the power absorbed in it, per unit incident wave.
```

### `NonlocalCylinderSource`

```python
class NonlocalCylinderSource(CylinderSource)
```

```text
CylinderSource with hydrodynamic regions
({region: Hydrodynamic}; not the source region or the exterior).  Each axial wavenumber is
one hydrodynamic sweep (TE, TM and the longitudinal wave coupled); the absorbed power of a
region is the jump of its own Poynting plus hydrodynamic flux, taken inside it (well
conditioned where it absorbs).
```

**`NonlocalCylinderSource.solution`**

```python
def solution(self, b, maximum=None)
```

```text
The response of the cylinder at the axial wavenumber b (source units), to azimuthal order maximum.
```

**`NonlocalCylinderSource.guided_poles`**

```python
def guided_poles(self)
```

**`NonlocalCylinderSource.q_at`**

```python
def q_at(self, solution)
```

```text
The radial wavenumber of the source region in solution.
```

**`NonlocalCylinderSource.spectral`**

```python
def spectral(self, b, maximum=None, powers=True)
```

```text
The integrand of the rates at the axial wavenumber b: total and, with powers, escaping and absorbed.
```

**`NonlocalCylinderSource.pattern`**

```python
def pattern(self, theta, phi=0)
```

## Legacy

### `normalized_decay_rates`

```python
def normalized_decay_rates(radii, n, wavelength, r, l_max=None, mu=None, dipole="electric", terms=False, tol=1e-13, l_cap=L_CAP, sheets=None)
```

```text
Decay rates and frequency shift of an electric or magnetic dipole at radius r.

Parameters as in decay_rates (one wavelength, lengths in one unit, sheets);
l_max is the number of multipoles summed, None for the automatic truncation of
normalized_terms (tol, l_cap).  Returns NormalizedRates in the
shell normalization.
```

### `NormalizedRates`

```python
class NormalizedRates
    r: float
    orders: int
    total: np.ndarray
    radiative: np.ndarray
    terms_total: np.ndarray | None = None
    terms_radiative: np.ndarray | None = None
    shift: np.ndarray | None = None
    terms_shift: np.ndarray | None = None
    converged: bool = True
    route: str = "normalized"
```

```text
Shell-normalized decay rates at one emitter position; arrays [perp, par].

nonradiative = total - radiative; shift is the frequency shift (omega - omega_0)/Gamma_0
in units of the same free rate (exp(-i omega t); the free self-energy is part of omega_0), so
an electric dipole near a metal has shift < 0.  With terms=True the per-order
contributions (length l_max) are kept in terms_total (scattered part, without the
free-space 1), terms_radiative and terms_shift, each of shape (l_max, 2).
```

**`NormalizedRates.nonradiative`** (attribute)

### `normalized_terms`

```python
def normalized_terms(radii, n, wavelength, r, l_max=None, mu=None, tol=1e-13, l_cap=L_CAP, sheets=None) -> NormalizedTerms
```

```text
Per-order quantities of the normalized formulation at emitter radius or radii r.

Geometry, materials and sheets as in decay_rates (one wavelength, lengths
in one unit); every emitter in a lossless shell, lossless host.  l_max is the number of
multipoles; None starts from the estimate of decay_rates and
doubles (up to l_cap) until the complex dipole series - rate and shift - meet tol.
```

### `NormalizedTerms`

```python
class NormalizedTerms
    r: np.ndarray
    shell: np.ndarray
    x: np.ndarray
    f_rad: np.ndarray
    orders: int
    converged: np.ndarray
    P: np.ndarray
    A: np.ndarray
    B: np.ndarray
    rho: np.ndarray
    sigma: np.ndarray
    S: np.ndarray
    Sm: np.ndarray
    Sd: np.ndarray
    F: np.ndarray
    Fd: np.ndarray
    r_psi: np.ndarray
    r_xi: np.ndarray
    Fr: np.ndarray
```

```text
Per-order quantities of the normalized formulation at emitter radii r (P,), orders 1..L.

Complex arrays of shape (2, P, L), indexed by polarization [TM, TE] (pystratify.TM,
pystratify.TE): P = psi xi, A = psi'/psi and B = xi'/xi at x = k_d r; the local
reflection ratios rho and sigma; the scattered Green's forms S, Sm and Sd
(value-value, value-derivative, derivative-derivative; multiply by P); the radiated
amplitudes F (value) and Fd (derivative), which include the explicit factor
(k_h r)^(l+1)/(2l+1)!! and so may underflow to 0.  x (P,) is k_d r, shell (P,) the
emitter's shell and f_rad (P,) = n_d mu_d/(n_h mu_h) the radiative factor of a dipole.
r_psi = psi_{l+1}/psi_l and r_xi = xi_{l+1}/xi_l give A = (l+1)/x - r_psi and
B = (l+1)/x - r_xi, and Fr = core (r_psi + rho r_xi) the matching radiated amplitude
(F' = (l+1) F/x - Fr): functionals whose leading small-x parts cancel, such as A - 2/x
of a quadrupole at l = 1, are then formed without cancellation.
converged (P,) tells whether the electric and magnetic dipole series, rate and shift, met
tol.  Shell normalization throughout.
```

**`NormalizedTerms.dipole_series`**

```python
def dipole_series(self, dipole="electric")
```

```text
Per-order complex scattered terms (P, L, 2) [perp, par] of a dipole: Re gives the total
rate (1 + sum), Im twice the frequency shift; and the radiative terms (P, L, 2).
```

## Module `pystratify.planar`

```text
Planar Maxwell optics and mixed-coherence compatibility functions.

MIT-derived planar utilities retain their attribution in PLANAR-LICENSE.txt.
Coherent responses use the same projective core as cylindrical/spherical modes.
```

### `make_2x2_array`

```python
def make_2x2_array(a, b, c, d, dtype=float)
```

```text
Makes a 2x2 numpy array of [[a,b],[c,d]]

Same as "numpy.array([[a,b],[c,d]], dtype=float)", but ten times faster
```

### `is_forward_angle`

```python
def is_forward_angle(n, theta, y=None)
```

```text
if a wave is traveling at angle theta from normal in a medium with index n,
calculate whether or not this is the forward-traveling wave (i.e., the one
going from front to back of the stack, like the incoming or outgoing waves,
but unlike the reflected wave). For real n & theta, the criterion is simply
-pi/2 < theta < pi/2, but for complex n & theta, it's more complicated.
See https://arxiv.org/abs/1603.02720 appendix D. If theta is the forward
angle, then (pi-theta) is the backward angle and vice-versa.

y is the admittance index n/mu_r (see admittance_index). It defaults
to n, which is the non-magnetic case and leaves every branch below exactly
as it was. The two are different quantities and each test below needs the
right one:

* the DECAY test is about the wave vector, kz proportional to n cos(theta),
  so it keeps n. A wave decaying along +z is the forward one whatever the
  permeability does.
* the POYNTING test is about power, proportional to Re(y cos(theta)) for s
  (and Re(y cos(theta*)) for p, which agrees). In a double-negative medium
  n and mu_r are negative together, so y stays positive and the forward wave
  is the one whose phase runs BACKWARD -- negative refraction. Testing
  Re(n cos(theta)) there would pick the gain-like branch and quietly return
  the positive-index twin.
```

### `admittance_index`

```python
def admittance_index(n_list, mu_list=None)
```

```text
Return the admittance index y = n/mu_r used by every interface and power
formula in this module.

Where a formula in the non-magnetic package writes n, the magnetic
generalization writes n/mu_r and leaves cos(theta) alone -- both
Fresnel coefficients reduce to that single substitution, and so do T_from_t,
power_entering_from_r and the Poynting/absorption densities. What keeps
using the true (signed) n is Snell's law and kz, because those describe
the wave vector rather than the power.

mu_list=None returns the SAME ARRAY OBJECT, not a copy or a division by
1.0, so every non-magnetic caller runs the identical code path and produces
bit-identical output.
```

### `is_evanescent_angle`

```python
def is_evanescent_angle(n, theta, rel_tol=1e-9)
```

```text
True when a wave at (complex) angle theta in a medium of index n is
evanescent, i.e. carries essentially no propagating power along the surface
normal because the medium is beyond the critical angle for the incident
tangential wavevector.

The along-normal power flux is proportional to Re(n cos(theta)). For a
lossless medium beyond the critical angle this is exactly zero (n cos(theta)
is purely imaginary); a small loss makes it tiny but nonzero, so the test is
relative to |n cos(theta)|. Genuinely absorbing-but-propagating layers keep
a non-negligible real part and are *not* flagged.

This is the physical signature of total internal reflection into an
incoherent layer. When it is present the incoherent (intensity) transfer
matrix in inc_tmm() divides by a vanishing interface transmission and breaks
down, so the dispatch routes such stacks to phase_average_tmm instead.
```

### `snell`

```python
def snell(n_1, n_2, th_1, y_2=None)
```

```text
return angle theta in layer 2 with refractive index n_2, assuming
it has angle th_1 in layer with refractive index n_1. Use Snell's law. Note
that "angles" may be complex!!

y_2 is medium 2's admittance index n/mu_r; it selects the forward branch and
defaults to n_2, the non-magnetic case.
```

### `list_snell`

```python
def list_snell(n_list, th_0, y_list=None)
```

```text
return list of angle theta in each layer based on angle th_0 in layer 0,
using Snell's law. n_list is index of refraction of each layer. Note that
"angles" may be complex!!
```

### `coh_tmm_wavelength_sweep`

```python
def coh_tmm_wavelength_sweep(pol, n_list, d_list, th_0, lam_vac_list, include_layer_absorption=True, mu_list=None)
```

```text
`coh_tmm` over a whole list of vacuum wavelengths, for indices that do not depend on wavelength.

pol, n_list, d_list, th_0 and mu_list are those of `coh_tmm`; lam_vac_list is one-dimensional.

Returns a dictionary of arrays over the wavelengths: 'R', 'T', 'power_entering' and, unless
include_layer_absorption is False, 'layer_absorption' of shape (wavelength, layer), whose first entry is the
reflected and whose last is the transmitted power. 'critical_layers' lists the layers exactly at their critical
angle; the absorption of the interior layers is then nan.
```

### `interface_r`

```python
def interface_r(polarization, n_i, n_f, th_i, th_f)
```

```text
reflection amplitude (from Fresnel equations)

polarization is either "s" or "p" for polarization

n_i, n_f are (complex) refractive index for incident and final

th_i, th_f are (complex) propegation angle for incident and final
(in radians, where 0=normal). "th" stands for "theta".
```

### `interface_t`

```python
def interface_t(polarization, n_i, n_f, th_i, th_f)
```

```text
transmission amplitude (frem Fresnel equations)

polarization is either "s" or "p" for polarization

n_i, n_f are (complex) refractive index for incident and final

th_i, th_f are (complex) propegation angle for incident and final
(in radians, where 0=normal). "th" stands for "theta".
```

### `R_from_r`

```python
def R_from_r(r)
```

```text
Calculate reflected power R, starting with reflection amplitude r.
```

### `T_from_t`

```python
def T_from_t(pol, t, n_i, n_f, th_i, th_f)
```

```text
Calculate transmitted power T, starting with transmission amplitude t.

n_i,n_f are refractive indices of incident and final medium.

th_i, th_f are (complex) propegation angles through incident & final medium
(in radians, where 0=normal). "th" stands for "theta".

In the case that n_i,n_f,th_i,th_f are real, formulas simplify to
T=|t|^2 * (n_f cos(th_f)) / (n_i cos(th_i)).

See https://arxiv.org/abs/1603.02720 for discussion of formulas
```

### `power_entering_from_r`

```python
def power_entering_from_r(pol, r, n_i, th_i)
```

```text
Calculate the power entering the first interface of the stack, starting with
reflection amplitude r. Normally this equals 1-R, but in the unusual case
that n_i is not real, it can be a bit different than 1-R. See
https://arxiv.org/abs/1603.02720

n_i is refractive index of incident medium.

th_i is (complex) propegation angle through incident medium
(in radians, where 0=normal). "th" stands for "theta".
```

### `interface_R`

```python
def interface_R(polarization, n_i, n_f, th_i, th_f)
```

```text
Fraction of light intensity reflected at an interface.
```

### `interface_T`

```python
def interface_T(polarization, n_i, n_f, th_i, th_f)
```

```text
Fraction of light intensity transmitted at an interface.
```

### `coh_tmm`

```python
def coh_tmm(pol, n_list, d_list, th_0, lam_vac, mu_list=None)
```

```text
Main "coherent transfer matrix method" calc. Given parameters of a stack,
calculates everything you could ever want to know about how light
propagates in it. (If performance is an issue, you can delete some of the
calculations without affecting the rest.)

pol is light polarization, "s" or "p".

n_list is the list of refractive indices, in the order that the light would
pass through them. The 0'th element of the list should be the semi-infinite
medium from which the light enters, the last element should be the semi-
infinite medium to which the light exits (if any exits).

th_0 is the angle of incidence: 0 for normal, pi/2 for glancing.
Remember, for a dissipative incoming medium (n_list[0] is not real), th_0
should be complex so that n0 sin(th0) is real (intensity is constant as
a function of lateral position).

d_list is the list of layer thicknesses (front to back). Should correspond
one-to-one with elements of n_list. First and last elements should be "inf".

lam_vac is vacuum wavelength of the light.

This function, like everything else in the package, implicitly requires you
to pick a unit of length.You can use any unit, but keep it consistent.
For example, if you input the wavelength in nanometers, then you must also
input the layer thicknesses in nanometers. And then any angular wavenumber
outputs will be in radians per nanometer, and any absorption outputs will
be in (fraction of incoming light power per nanometer of depth), and so on.

Then the function outputs the following as a dictionary (see
https://arxiv.org/abs/1603.02720 for details)

* r--reflection amplitude
* t--transmission amplitude
* R--reflected wave power (as fraction of incident)
* T--transmitted wave power (as fraction of incident)
* power_entering--Power entering the first layer, usually (but not always)
  equal to 1-R (see https://arxiv.org/abs/1603.02720 ).
* vw_list-- n'th element is [v_n,w_n], the forward- and backward-traveling
  amplitudes, respectively, in the n'th medium just after interface with
  (n-1)st medium.
* kz_list--normal component of complex angular wavenumber for
  forward-traveling wave in each layer.
* th_list--(complex) propagation angle (in radians) in each layer
* pol, n_list, d_list, th_0, lam_vac--same as input
```

### `coh_tmm_reverse`

```python
def coh_tmm_reverse(pol, n_list, d_list, th_0, lam_vac)
```

```text
Reverses the order of the stack then runs coh_tmm.
```

### `psi_delta`

```python
def psi_delta(r_s, r_p)
```

```text
Ellipsometric angles (psi, Delta), in radians, of the reflection amplitudes r_s and r_p; vectorised.

psi = atan2(|r_p|, |r_s|) and Delta = arg(-r_p conj(r_s)), the phase of -r_p/r_s: this package's p basis
flips sign at normal incidence (r_p = -r_s there), so the minus sign gives Delta = 0 at normal incidence and
for a bare dielectric below Brewster. Delta is in numpy.angle's range, (-pi, pi]; an instrument's Delta (the
Nebraska convention of `pystratify.ellipsometry`) is pi minus this one.

An amplitude at or below 64 eps max(|r_s|, |r_p|, 1) is rounding, not a reflected wave. psi needs one of the
two above that floor and Delta needs both; an undefined angle is NaN. At a bare dielectric's Brewster angle
psi is 0 and Delta is NaN (not the phase of a rounding-level r_p).

Returns (psi, Delta), numpy scalars for scalar input and arrays of the broadcast shape otherwise.
```

### `ellips`

```python
def ellips(n_list, d_list, th_0, lam_vac, mu_list=None)
```

```text
Ellipsometric parameters of a coherent stack, in radians: {'psi': psi, 'Delta': Delta} from
`psi_delta` of the s and p reflection amplitudes (Delta = arg(-r_p/r_s), in (-pi, pi]; NaN where an
amplitude vanishes, e.g. at a Brewster angle). mu_list is passed to `coh_tmm`.

Warning: conventions differ. An ellipsometer's Delta (the Nebraska convention) is pi minus this one;
`pystratify.ellipsometry` reports that one.
```

### `unpolarized_RT`

```python
def unpolarized_RT(n_list, d_list, th_0, lam_vac)
```

```text
Calculates reflected and transmitted power for unpolarized light.
```

### `position_resolved`

```python
def position_resolved(layer, distance, coh_tmm_data)
```

```text
Starting with output of coh_tmm(), calculate the Poynting vector,
absorbed energy density, and E- and H-fields at a specific location. The
location is defined by (layer, distance), defined the same way as in
find_in_structure_with_inf(...).

Returns a dictionary containing:

* poyn - the component of Poynting vector normal to the interfaces
* absor - the absorbed energy density at that point
* Ex and Ey and Ez - the electric field amplitudes, where
  z is normal to the interfaces and the light rays are in the x,z plane.
* Hx and Hy and Hz - the magnetic field amplitudes (complex), in units of
  the incident wave's |H0| = |y_0| |E0|, with y = n/mu_r the admittance
  index (`admittance_index`): s gives Hx = -(y/|y_0|) cos(th) (Ef - Eb) and
  Hz = (y/|y_0|) sin(th) (Ef + Eb), p gives Hy = (y/|y_0|) (Ef + Eb), from
  the same forward/backward amplitudes Ef, Eb as E. Re(E x H*)_z |y_0| /
  Re(y_0 cos th_0) is poyn (s; cos th_0* for p).

The E-field is in units where the incoming |E|=1; see
https://arxiv.org/pdf/1603.02720.pdf for formulas.
```

### `find_in_structure`

```python
def find_in_structure(d_list, distance)
```

```text
d_list is list of thicknesses of layers, all of which are finite.

distance is the distance from the front of the whole multilayer structure
(i.e., from the start of layer 0.)

Function returns [layer,z], where:

* layer is what number layer you're at.
* z is the distance into that layer.

For large distance, layer = len(d_list), even though d_list[layer] doesn't
exist in this case. For negative distance, return [-1, distance]
```

### `find_in_structure_with_inf`

```python
def find_in_structure_with_inf(d_list, distance)
```

```text
d_list is list of thicknesses of layers [inf, blah, blah, ..., blah, inf]

distance is the distance from the front of the whole multilayer structure
(i.e., from the start of layer 1.)

Function returns [layer,z], where:

* layer is what number layer you're at,
* z is the distance into that layer.

For distance < 0, returns [0, distance]. So the first interface can be described as
either [0,0] or [1,0].
```

### `layer_starts`

```python
def layer_starts(d_list)
```

```text
Gives the location of the start of any given layer, relative to the front
of the whole multilayer structure. (i.e. the start of layer 1)

d_list is list of thicknesses of layers [inf, blah, blah, ..., blah, inf]
```

### `absorp_analytic_fn`

```python
class absorp_analytic_fn
```

```text
Absorption in a given layer is a pretty simple analytical function:
The sum of four exponentials.

a(z) = A1*exp(a1*z) + A2*exp(-a1*z)
       + A3*exp(1j*a3*z) + conj(A3)*exp(-1j*a3*z)

where a(z) is absorption at depth z, with z=0 being the start of the layer,
and A1,A2,a1,a3 are real numbers, with a1>0, a3>0, and A3 is complex.
The class stores these five parameters, as well as d, the layer thickness.

This gives absorption as a fraction of intensity coming towards the first
layer of the stack.
```

**`absorp_analytic_fn.fill_in`**

```python
def fill_in(self, coh_tmm_data, layer)
```

```text
fill in the absorption analytic function starting from coh_tmm_data
(the output of coh_tmm), for absorption in the layer with index
"layer".
```

**`absorp_analytic_fn.copy`**

```python
def copy(self)
```

```text
Create copy of an absorp_analytic_fn object
```

**`absorp_analytic_fn.run`**

```python
def run(self, z)
```

```text
Calculates absorption at a given depth z, where z=0 is the start of the
layer.
```

**`absorp_analytic_fn.flip`**

```python
def flip(self)
```

```text
Flip the function front-to-back, to describe a(d-z) instead of a(z),
where d is layer thickness.
```

**`absorp_analytic_fn.scale`**

```python
def scale(self, factor)
```

```text
multiplies the absorption at each point by "factor".
```

**`absorp_analytic_fn.add`**

```python
def add(self, b)
```

```text
adds another compatible absorption analytical function
```

### `absorp_in_each_layer`

```python
def absorp_in_each_layer(coh_tmm_data)
```

```text
An array listing what proportion of light is absorbed in each layer.

Assumes the final layer eventually absorbs all transmitted light.

Assumes the initial layer eventually absorbs all reflected light.

Entries of array should sum to 1.

coh_tmm_data is output of coh_tmm()
```

### `pim_tmm`

```python
def pim_tmm(pol, n_list, d_list, c_list, th_0, lam_vac)
```

```text
Boundary-irradiance PIM for mixed coherent/incoherent stacks.

Puhan et al. (Coatings 2019, 9, 536) show that the phase-integrated
reflectance/transmittance recursion is mathematically identical to GTMM,
while the retained layer-entering irradiances give layer absorptance by
neighboring boundary differences.  The local inc_tmm() state already
contains that GTMM recursion and its coherent-stack boundary fluxes, so this
helper exposes the PIM layer-entering irradiances without reintroducing a
second, sign-convention-sensitive implementation of Equations (20)-(23).

When there is no finite incoherent layer, PIM is not applicable and the
function deliberately returns the ordinary coherent TMM result.
```

### `pim_tmm_direct`

```python
def pim_tmm_direct(pol, n_list, d_list, c_list, th_0, lam_vac)
```

```text
Explicit Phase Integration Method (Puhan et al., Coatings 2019, 9, 536).

This is the *direct* analytic PIM: an independently derived second
implementation of the mixed coherent/incoherent solver, kept as a cross-check
of the production GTMM path (inc_tmm / pim_tmm). Where pim_tmm delegates to
inc_tmm, this routine assembles the answer from the raw coherent transfer
matrices of each segment and the closed-form phase integrals of Equations
(20)-(23), so agreement between the two validates both.

Each coherent segment between neighboring incoherent layers is described by
its transfer matrix; the random phase of the following incoherent layer is
integrated analytically (_phase_integrated_boundary_power / _mean_terms). The
segments are combined with the same two-flux ladder as inc_tmm, using the
segment intensity coefficients (_segment_intensity_coeffs) and the incoherent
single-pass / round-trip attenuation from _incoherent_roundtrip_factor.

Relative to the abandoned 826ac9f implementation this fixes the three
structural defects the audit identified:

* per-segment reflectance is the exact intensity coefficient
  R_eff = R_f + T_f T_b q2 / (1 - R_b q2), evaluated with the segment's own
  bounding-media beta and local incident flux -- not the globally normalized
  1 - power_entering, which is wrong for absorbing incoherent boundaries;
* the transmitted flux carries the incoherent slab's single-pass factor
  exp(-2 Im delta) as it crosses each incoherent layer, instead of leaking
  attenuation in through the round-trip q2 alone;
* back-side reflectance R_b comes from the segment's reverse transfer data
  (mirroring coh_tmm_reverse), so the inter-segment multiple-reflection ladder
  never substitutes a front-side reflectance where a back-side one is needed.

Validity note: like inc_tmm, this is a below-critical-angle
method. Beyond the critical angle for an incoherent layer the q2 geometric
sum (denominators |a|^2 - |b|^2 q2 and 1 - R_b q2) is singular; the at-source
guard below raises rather than returning a fabricated number, and the
calculate_single_polarization dispatch routes true TIR/evanescent stacks to
phase_average_tmm before either GTMM or this routine is reached.
```

### `phase_average_tmm`

```python
def phase_average_tmm(pol, n_list, d_list, c_list, th_0, lam_vac, samples_per_layer=25)
```

```text
Deterministic phase averaging over incoherent-layer real phases.

This is a conservative fallback for mixed stacks with evanescent
incoherent layers where GTMM becomes numerically unstable. The lossy
attenuation (Im(delta)) is kept exact while the incoherent real phase is
midpoint-averaged over one pi-period, matching the regression oracle used
in the test suite.
```

### `inc_group_layers`

```python
def inc_group_layers(n_list, d_list, c_list)
```

```text
Helper function for inc_tmm. Groups and sorts layer information.

See coh_tmm for definitions of n_list, d_list.

c_list is "coherency list". Each entry should be 'i' for incoherent or 'c'
for 'coherent'.

A "stack" is a group of one or more consecutive coherent layers. A "stack
index" labels the stacks 0,1,2,.... The "within-stack index" counts the
coherent layers within the stack 1,2,3... [index 0 is the incoherent layer
before the stack starts]

An "incoherent layer index" labels the incoherent layers 0,1,2,...

An "alllayer index" labels all layers (all elements of d_list) 0,1,2,...

Returns info about how the layers relate:

* stack_d_list[i] = list of thicknesses of each coherent layer in the i'th
  stack, plus starting and ending with "inf"
* stack_n_list[i] = list of refractive index of each coherent layer in the
  i'th stack, plus the two surrounding incoherent layers
* all_from_inc[i] = j means that the layer with incoherent index i has
  alllayer index j
* inc_from_all[i] = j means that the layer with alllayer index i has
  incoherent index j. If j = nan then the layer is coherent.
* all_from_stack[i1][i2] = j means that the layer with stack index i1 and
  within-stack index i2 has alllayer index j
* stack_from_all[i] = [j1 j2] means that the layer with alllayer index i is
  part of stack j1 with withinstack-index j2. If stack_from_all[i] = nan
  then the layer is incoherent
* inc_from_stack[i] = j means that the i'th stack comes after the layer
  with incoherent index j, and before the layer with incoherent index j+1.
* stack_from_inc[i] = j means that the layer with incoherent index i comes
  immediately after the j'th stack. If j=nan, it is not immediately
  following a stack.
* num_stacks = number of stacks
* num_inc_layers = number of incoherent layers
* num_layers = number of layers total
```

### `inc_tmm`

```python
def inc_tmm(pol, n_list, d_list, c_list, th_0, lam_vac)
```

```text
Incoherent, or partly-incoherent-partly-coherent, transfer matrix method.

See coh_tmm for definitions of pol, n_list, d_list, th_0, lam_vac.

c_list is "coherency list". Each entry should be 'i' for incoherent or 'c'
for 'coherent'.

If an incoherent layer has real refractive index (no absorption), then its
thickness doesn't affect the calculation results.

See https://arxiv.org/abs/1603.02720 for physics background and some
of the definitions.

Outputs the following as a dictionary:

* R--reflected wave power (as fraction of incident)
* T--transmitted wave power (as fraction of incident)
* VW_list-- n'th element is [V_n,W_n], the forward- and backward-traveling
  intensities, respectively, at the beginning of the n'th incoherent medium.
* coh_tmm_data_list--n'th element is coh_tmm_data[n], the output of
  the coh_tmm program for the n'th "stack" (group of one or more
  consecutive coherent layers).
* coh_tmm_bdata_list--n'th element is coh_tmm_bdata[n], the output of the
  coh_tmm program for the n'th stack, but with the layers of the stack
  in reverse order.
* stackFB_list--n'th element is [F,B], where F is light traveling forward
  towards the n'th stack and B is light traveling backwards towards the n'th
  stack.
* num_layers-- total number both coherent and incoherent.
* power_entering_list--n'th element is the normalized Poynting vector
  crossing the interface into the n'th incoherent layer from the previous
  (coherent or incoherent) layer.
* th_list--(complex) propagation angle in each layer, as list_snell gives it
* pol, n_list, d_list, c_list, th_0, lam_vac--same as input (n_list and
  d_list as arrays); `inc_field` reads them
* Plus, all the outputs of inc_group_layers
```

### `inc_absorp_in_each_layer`

```python
def inc_absorp_in_each_layer(inc_data)
```

```text
A list saying what proportion of light is absorbed in each layer.

Assumes all reflected light is eventually absorbed in the 0'th medium, and
all transmitted light is eventually absorbed in the final medium.

Returns a list [layer0absorp, layer1absorp, ...]. Entries should sum to 1.

inc_data is output of inc_tmm()
```

### `pim_absorp_in_each_layer`

```python
def pim_absorp_in_each_layer(tmm_data)
```

```text
Layer absorptance from phase-integrated layer-entering irradiances.

This is the adapted hook used by multilayer.app for the Puhan-Burmen-Tuma-
Fajfar Phase Integration Method (PIM), Coatings 2019, 9, 536. In PIM, layer
absorptance is the difference between neighboring normalized irradiances
entering the layer and entering the following layer. The coherent TMM and
incoherent GTMM state already contains those boundary fluxes:

* coherent stacks use the exact Poynting vector at layer boundaries;
* mixed coherent/incoherent stacks use phase-averaged intensity transfer
  matrices for incoherent layers and coherent boundary fluxes inside stacks.

This deliberately does not estimate layer-specific absorption with a
Beer-Lambert per-layer shortcut.
```

### `inc_find_absorp_analytic_fn`

```python
def inc_find_absorp_analytic_fn(layer, inc_data)
```

```text
Outputs an absorp_analytic_fn object for a coherent layer within a
partly-incoherent stack.

inc_data is output of inc_tmm()
```

### `inc_field`

```python
def inc_field(layer, distance, inc_data)
```

```text
Phase-averaged |E|^2 and |H|^2 in a stack with incoherent layers, at distance into layer.

inc_data is the output of `inc_tmm` (or of `pim_tmm` for a stack with an incoherent interior layer).
layer indexes the full stack, half-spaces included, and (layer, distance) is defined as in
`position_resolved`: distance <= 0 in the incident medium, 0 <= distance <= d in a finite layer, >= 0 in the
exit medium. distance may be an array.

Returns {'E2': |E|^2/|E0|^2, 'H2': |H|^2/|H0|^2, 'coherent': bool} (floats for a scalar distance,
arrays otherwise) in `position_resolved`'s units: the incident wave has unit amplitude and |H0| = |n_0| |E0|.
coherent says whether layer belongs to a coherent stack.

`inc_tmm`'s intensities (VW_list, stackFB_list) are powers, normal Poynting flux over the incident
flux, not |E|^2. Each is converted to the field amplitude^2 of the medium it travels in, through the flux one
unit amplitude carries there, Re(n cos th) for s and Re(n cos th*) for p (the factor of `T_from_t`):

* In an incoherent layer (the two half-spaces included) the forward and backward powers V e^{-alpha z} and
  W e^{+alpha z}, alpha = 4 pi Im(n cos th)/lam_vac, are each one plane wave, of amplitude^2
  a = (power) Re(n_0 cos th_0)/Re(n cos th) (s; cos th* for p). The phase average has no cross terms, so
  |E|^2 = a_f + a_b for s and (|cos th|^2 + |sin th|^2)(a_f + a_b) for p, and
  |H|^2 = |n/n_0|^2 (|cos th|^2 + |sin th|^2)(a_f + a_b) for s and |n/n_0|^2 (a_f + a_b) for p. Lossy media
  and complex angles included; for a lossless slab at normal incidence |E|^2 = (V + W) n_0/n and
  |H|^2 = (V + W) n/n_0.
* A coherent layer is the stack's forward solution (coh_tmm_data_list) weighted by the power F arriving
  from the incoherent medium a in front of it, plus its reversed solution (coh_tmm_bdata_list) weighted
  by the power B arriving from the medium b behind it. Each solution's field is per unit amplitude of its own
  incident medium, so the weights are F Re(n_0 cos th_0)/Re(n_a cos th_a) and B Re(n_0 cos th_0)/Re(n_b cos
  th_b) (cos th* for p). The two are mutually incoherent and add as intensities.

An incoherent layer carries no standing wave: within a coherence length of an interface the true field still
interferes with its reflection (the incident wave with the reflected light included), and this model drops
that by construction. Refuses (ValueError) an evanescent incoherent layer, where powers fix no field, and a
layer of a coherent stack at its own critical angle (as `position_resolved` does).

Before this function multilayer.app plotted the powers themselves as |E|^2 and |H|^2 (assurance WP07,
O-W7-12): |E|^2 Re(n cos th)/(n_0 cos th_0) too high inside an incoherent layer (x1.50 in glass) and |H|^2 too
low, and a coherent film's backward share B taken as |E0|^2 of the slab behind it.
```

### `layered_response`

```python
def layered_response(pol, n_list, d_list, c_list, th_0, lam_vac)
```

```text
R, T and every region's absorptance (incident medium first, the exit medium's
entry is T) of one plane wave, with the solver its coherence column calls for:
coh_tmm when every internal layer is coherent ('c'; c_list None means all),
else pim_tmm, or phase_average_tmm once an incoherent layer is evanescent or
off its forward branch (beyond a critical angle the incoherent recursion
divides by a vanishing interface transmission). This is the dispatch the
multilayer.app planar calculator applies to a plane wave.
```

## Module `pystratify.stable`

```text
The stable coherent planar kernel: scattering matrices for stacks of any length.

`planar.coh_tmm` solves one wavelength and one angle per call, in a Python pass over every layer. This module
solves the same coherent stack over a whole grid of points (wavelengths, angles, or both, broadcast together) by
composing SCATTERING matrices with the Redheffer star product. A section is four amplitudes (r, t, r', t') --
reflection and transmission from the left, then from the right -- each bounded for a passive stack, and every layer
is put on its decaying (forward) branch, so no intermediate quantity grows: the result is finite for any layer
count and any absorption. A block repeated k times is built once and raised to the k-th power by binary
doubling (ceil(log2 k) squarings), so the 131072 layers of (n1 n2)^65536 cost 16 squarings.

It is the one kernel behind both of multilayer.app's former copies (WP07-D1, Ilia 2026-11-03): the replication
corpus's harvester/tmm_stable.py with the Bloch-terminated exit of harvester/verify.py, and the calculator's
multilayer/backend/tmm_stable.py. It covers everything either did:

* isotropic coherent stacks, s and p and the unpolarised mean, complex r, t and R, T;
* repeated stacks both ways: explicit, nestable Repeat groups (the API's segments), and automatic detection of
  a flat stack that is k exact repetitions of a block (the harvester's way; exact equality of n, n_z and d);
* uniaxial layers with the optic axis along the stack normal (Layer.nz);
* a perfect-electric-conductor exit (PEC_INDEX);
* a Bloch-terminated exit: a semi-infinite periodic crystal behind the stack (BlochExit).

Conventions (planar.coh_tmm's, which are Byrnes's tmm's)
------------------------------------------------------------------
* exp(-i w t), n = n' + i k with k >= 0 for loss; angles by complex Snell's law n_j sin(th_j) =
  n_0 sin(th_0) with numpy.lib.scimath.arcsin; every medium takes the FORWARD branch of
  planar.is_forward_angle (the decaying wave, or positive Poynting flux). coh_tmm fixes only the two
  half-spaces because interior branches cancel in its product; here every layer is put on the forward branch,
  which leaves r and t unchanged and keeps a star product from propagating a growing exponential.
* s and p Fresnel amplitudes are planar._interface_coefficients's: r_s = (n_i c_i - n_f c_f)/(n_i c_i + n_f
  c_f), r_p = (n_f c_i - n_i c_f)/(n_f c_i + n_i c_f), t = 2 n_i c_i / denominator; the reverse
  amplitudes are r' = -r and t' = 2 n_f c_f / denominator (= (1 - r^2)/t, coh_tmm's interface matrix).
  So r_p = -r_s at normal incidence, and ellipsometry's -r_p/r_s is planar.ellips's.
* r is referred to the first interface and t to the last, as coh_tmm's are; R = |r|^2 and T is
  planar.T_from_t's power-flux normalisation (Re(n_f c_f)/Re(n_i c_i) for s, the conjugated-cosine form for
  p), so an absorbing exit medium gives coh_tmm's T. planar.coh_tmm and this kernel agree to ~1e-14
  (benchmarks/STABLE_CHECKS.md); both agree with Byrnes's tmm to ~1e-14 (benchmarks/BYRNES_TMM.md; over
  the replication corpus coh_tmm and tmm agree to <= 3.5e-12).

The physics the two former kernels added
----------------------------------------
**Uniaxial layers** (optic axis along the normal; eps = diag(eps_x, eps_x, eps_z), Layer.n = sqrt(eps_x),
Layer.nz = sqrt(eps_z)). s sees only eps_x: the layer is the isotropic medium n for s, exactly. For p (H
along y) Maxwell's equations give k_z = k0 q with q^2 = eps_x (1 - beta^2/eps_z) (beta = n_0 sin th_0)
and the TM admittance H_y/E_x = eps_x/q. The interface and phase formulas read a medium only through the
pair (n, cos) -- admittance n/cos and phase k0 n cos d -- and the pair (n_x, cos(arcsin(beta/n_z)))
reproduces both (n cos = q, n/cos = eps_x/q); the amplitude normalisation it implies inside the layer
cancels between the layer's two faces. nz = n is the isotropic expression itself (identical numbers), and at
normal incidence cos = 1 for any nz. The half-spaces are isotropic. (The harvester's derivation,
harvester/tmm_stable.py; checked here against a direct integration of Maxwell's equations.)

**Perfect electric conductor exit** (n_out = PEC_INDEX = i*inf, eps -> -inf). The tangential E vanishes at the
last interface: r = -1 (s) and r = +1 (p) there, the limit of the Fresnel amplitudes as n_f -> i*inf,
set exactly rather than through a large finite index; t = 0, T = 0.

**Bloch-terminated exit** (n_out = BlochExit(p)): the last p layers of the stack are one period of a
crystal that continues semi-infinitely; the layers before them are the finite stack in front of it. The period's
cell S-matrix C (inside its first layer, front face to the next period's front face) has Bloch multipliers
lambda from t' lambda^2 - (1 + t t' - r r') lambda + t = 0 (the eigenvalues of its transfer matrix), and
the wave with multiplier lambda has reflection rho = r/(1 - t' lambda) seen from inside the first layer at
the crystal's face. The physical wave is the harvester's choice: the one that decays, |lambda| < 1, when the
two moduli differ by more than 1e-9 in their logarithms; otherwise (a lossless pass band) the one whose admittance
Y = H/E has the larger real part (power flowing into the crystal). The crystal is then a terminal section of
reflection rho; T is the power flux entering it, max(F, 0) with F the Poynting flux of the forward and
reflected waves at the face, so a lossless crystal has R + T = 1 and R = 1 in a stop band. t is the
forward amplitude in the crystal's first layer at its face (planar's amplitude normalisation there). This is
verify.bloch_exit_rt's physics (eigenvectors of the period's (E, H) transfer matrix, the front stack carried
back by solving) in scattering form: the same selection, vectorised, and stable for any front stack.

**A layer at its own critical angle.** Where cos(theta) -> 0 inside a layer its two plane waves coincide and
the star product through them loses ~eps/|cos| (0/0 at cos = 0; planar.coh_tmm's recursion has the same
singularity, and since 2026-11-03 takes r and t from this kernel where an interior |cos| < planar.CRITICAL_COS). There
(|cos| < NEAR_CRITICAL_COS, |Im delta| < NEAR_CRITICAL_IM_DELTA) the layer is taken from its characteristic
matrix, smooth at cos = 0, referred to a zero-thickness auxiliary medium on both faces (_near_critical_body) --
what the harvester's Bloch exit did with its (E, H) matrices.

Inputs
------
stable_tmm(pol, stack, n_in, n_out, th_0, lam_vac, detect_repeats=True):

* pol: "s", "p" or "unpolarized" (the mean of s and p, the per-polarization results beside it).
* stack: the finite layers front to back. Each entry is Layer(n, d, nz=None), Repeat(members, count)
  (members are entries again, so groups nest), or the tuple forms (n, d), (n, d, nz) and the API's
  ("group", members, count). n and nz broadcast to the points axis (a scalar, or an array over
  wavelengths); d is a scalar in the unit of lam_vac.
* n_in: the incident half-space (isotropic). n_out: the exit half-space, PEC_INDEX (or an array that is
  i*inf everywhere), or BlochExit(period_layers) -- any object with an integer period_layers attribute
  is read as one, so the harvester's verify.BlochExit marker passes through.
* th_0 (radians, in the incident medium) and lam_vac broadcast with the indices: e.g. th_0 of shape
  (A, 1) against wavelengths (W,) gives (A, W) results.
* detect_repeats: a flat stack (no Repeat) that is k > 1 exact repetitions of a block is raised to the
  k-th power (block_period); a stack with explicit groups is taken as written. Either way the result is the
  literal stack's to rounding (1e-12).

It returns {"r", "t", "R", "T"}, arrays over the broadcast points shape (for "unpolarized":
{"R", "T", "s", "p"}).

Refusals (ValueError)
-------------------------
* a lossy incident medium at oblique incidence, |Im(n_0 sin th_0)| >= 100 eps (coh_tmm's and both former
  kernels' rule; the corpus's own k/n <= 1e-5 zeroing stays the harvester's ruling, incident_medium_for_tmm);
* an angle that is not the incoming (forward) wave in n_in (coh_tmm asserts it), and gain (n' k < 0) in
  either half-space, where incoming and outgoing waves are ambiguous (planar.is_forward_angle);
* with a Bloch exit, any loss in the incident medium beyond 1e-9 max(|n'|, 1) at any angle (a smaller k is
  dropped), as verify.bloch_exit_rt; a period longer than the stack, or one that is not plain layers;
* a perfect conductor as the incident medium, or an exit that is i*inf at only some points;
* a polarization other than s, p or unpolarized; a negative or non-finite thickness, a non-positive wavelength, a
  repeat count below 1, an empty group, an entry that is none of the forms above.

The kernel is coherent and non-magnetic (mu = 1): an incoherent layer cannot be expressed, so callers keep their
own refusals for it (the API refuses incoherent and magnetic layers inside repeat groups; verify.py refuses a
uniaxial, PEC or Bloch stack with incoherent layers).

How the former calls map onto it (WP07 steps b and c)
-----------------------------------------------------
harvester/verify.py (the corpus verifier), with from pystratify import stable:

* tmm_stable.coh_rt(p, layers_nk, d_list[1:-1], n_in, n_out, th0, wls, layers_nz=nz) returns (R, T):
  res = stable.stable_tmm(p, stable.from_lists(layers_nk, d_list[1:-1], nz), n_in, n_out, th0, wls) and
  res["R"], res["T"]. use_blocks=False is detect_repeats=False; tmm_stable.PEC_INDEX is
  stable.PEC_INDEX (the same value, complex(0, inf)); tmm_stable.block_period(layers_n, d) is
  stable.block_period(stable.from_lists(layers_n, d)).
* the Bloch exit, bloch_exit_rt(p, values, d_list[1:-1], n_sub.period_layers, n_super[i], th0, wl) per point:
  one vectorised call, stable.stable_tmm(p, stable.from_lists(layers_nk, d_list[1:-1]), n_super,
  stable.BlochExit(n_sub.period_layers), th0, wls) (or n_out=n_sub itself: its period_layers is read).
  compute_RTA_angles's per-angle loop is the same call with th0 an array of angles.
* compute_RTA's unpolarised mean is pol="unpolarized" (or the mean of the s and p calls, as it does now for
  each polarization_modes split). _require_coherent_bloch, _stable_only_inputs's incoherent refusal
  and incident_medium_for_tmm stay in the verifier: they are corpus rulings about inputs, not kernel physics.

multilayer/backend/app.py (the calculator API):

* tmm_stable.stack_amplitudes(pol, segments, n_in, n_out, th0, lam) -> stable.stable_tmm(pol, segments,
  n_in, n_out, th0, lam): the segments (n, d) and ("group", [(n, d), ...], repeats) are accepted as
  they are, the result has the same keys r, t, R, T, and a refusal is a ValueError (the API's 422).
* tmm_stable.expanded_layer_count(segments) -> stable.expanded_layer_count(segments).

Where the two former kernels differed, this one follows: planar's conventions (the API's; the harvester's are
Byrnes's, the same formulas); the forward branch for EVERY layer (the API's; the harvester took the principal
branch inside the stack, equal in r and t); a group's last period closed directly onto what follows (the API's; the
harvester closed every period onto the block's first layer and added that layer's interface to the exit, equal to
rounding); the refusal of a backward or gain incident wave (planar's; the harvester flipped a backward angle
silently); uniaxial layers, PEC and Bloch exits (the harvester's; the API had none). The harvester's Bloch path
ignored layers_nz; here a uniaxial layer is uniaxial in front of and inside the crystal too. Both former
scattering-matrix kernels lost ~eps/|cos| next to a layer's own critical angle (at it, R = 1.0 for s and 0.107 for
p on a stack whose R is 0.337 and 0.094); this one takes such a layer from its characteristic matrix there.
```

### `Layer`

```python
class Layer(NamedTuple)
    n: Any
    d: float
    nz: Any = None
```

```text
One finite layer: index n (the in-plane n_x of a uniaxial layer), thickness d, and nz,
the out-of-plane index sqrt(eps_z) of a uniaxial layer whose optic axis is the stack normal (None: isotropic).
```

### `Repeat`

```python
class Repeat(NamedTuple)
    members: Sequence
    count: int
```

```text
members (layers or groups, front to back), count times over.
```

### `BlochExit`

```python
class BlochExit(NamedTuple)
    period_layers: int
```

```text
Exit marker: the stack's last period_layers layers repeat semi-infinitely (a Bloch-terminated exit).
```

### `PEC_INDEX`

Constant, `infj`.

### `is_pec`

```python
def is_pec(n) -> bool
```

```text
True when every point of n is the perfect-conductor index PEC_INDEX (i*inf).
```

### `stable_tmm`

```python
def stable_tmm(pol, stack, n_in, n_out, th_0, lam_vac, *, detect_repeats=True)
```

```text
Coherent r, t, R, T of a planar stack over a grid of points (see the module docstring).

pol is "s", "p" or "unpolarized"; stack the finite layers front to back (Layer,
Repeat, (n, d), (n, d, nz) or ("group", members, count)); n_in the incident half-space;
n_out the exit half-space, PEC_INDEX or BlochExit(period_layers); th_0 the angle in the incident
medium (radians) and lam_vac the vacuum wavelength, in the unit of the thicknesses. Indices, th_0 and
lam_vac broadcast together. Returns {"r", "t", "R", "T"} (for "unpolarized": {"R", "T", "s",
"p"}, R and T the means). Raises ValueError on the inputs the module docstring lists.
```

### `from_lists`

```python
def from_lists(layers_n, d, layers_nz=None) -> list
```

```text
The harvester's per-layer lists as a stack: one Layer(n, d, nz) per finite layer.

layers_n holds one index per finite layer (a scalar or an array over the points axis), d the thicknesses,
layers_nz (optional) one out-of-plane index per layer, None where the layer is isotropic.
```

### `block_period`

```python
def block_period(stack) -> int
```

```text
The length of the shortest block whose exact repetitions make up a flat stack (its length when none).

Only divisors of the layer count are tried and each trial stops at its first mismatch, so a periodic stack costs
O(N). Equality is exact, the harvester's: identity first, then np.array_equal on n and n_z, == on d.
```

### `expanded_layer_count`

```python
def expanded_layer_count(stack) -> int
```

```text
How many physical layers stack holds once every repeat group is written out.
```

## Module `pystratify.dispersion`

```text
Parametric dispersion models: the dielectric functions thin-film ellipsometry fits.

Every model is a small frozen dataclass with two methods, epsilon(wavelength) and
index(wavelength), taking vacuum wavelengths in **nanometres** (scalar or array) and
returning complex arrays in the package's n + ik, e^{-i omega t} convention (absorption is
Im eps >= 0, k >= 0). Oscillator parameters are in **eV**, as in ellipsometry software.
Models add: EpsilonInf(1.9) + TaucLorentz(...) + Lorentz(...) is one material, and the
result feeds any solver here through index::

    from pystratify import dispersion as dm, planar

    film = dm.EpsilonInf(1.2) + dm.TaucLorentz(A=120, E0=3.6, C=2.4, Eg=1.6)
    n_film = film.index(633.0)
    planar.coh_tmm("s", [1, n_film, 3.88 + 0.02j], [np.inf, 50, np.inf], 0.0, 633.0)

The oscillator forms (pole, Lorentz, Gaussian, Tauc-Lorentz, resistivity Drude, Bruggeman)
are the ones multilayer.app's oscillator dialog offers, with the same parameter meanings.
Cauchy, Sellmeier, Cody-Lorentz, energy-form Drude, Maxwell Garnett and tabulated data are
added for the rest of the usual ellipsometry set; Tauc-Lorentz-Urbach (Foldyna's tail joined to
Tauc-Lorentz), the single-term Forouhi-Bloomer n,k model and the carrier-density Drude form
(plasma frequency from N and m*) serve printed models whose parameters a paper gives. No fitting is done here: these are the
forward models a fit would vary.

Conventions (each also in its class docstring):

* photon energy E = hc / lambda, hc = 1239.841984 eV nm (CODATA, exact);
* every oscillator contributes eps(E) -> 0 as E -> infinity, so the high-frequency constant
  is always an explicit EpsilonInf (none is hidden inside Tauc-Lorentz or Cody-Lorentz);
* Cauchy and Sellmeier take lambda in micrometres inside their formulas, as their
  published coefficients do;
* Table never extrapolates.
```

### `Dispersion`

```python
class Dispersion
```

```text
Base class: subclasses define _epsilon(energy_eV, wavelength_nm).
```

**`Dispersion.epsilon`**

```python
def epsilon(self, wavelength_nm)
```

```text
Complex relative permittivity at vacuum wavelengths in nm (shape of the input).
```

**`Dispersion.index`**

```python
def index(self, wavelength_nm)
```

```text
Complex refractive index n + ik, k >= 0.
```

### `Sum`

```python
class Sum(Dispersion)
    terms: tuple
```

```text
eps = sum of the terms' eps. Built by +; a Constant term adds its eps = (n + ik)^2.

Terms must be models: EpsilonInf(2.0) + Lorentz(...), never 2.0 + Lorentz(...).
```

### `Constant`

```python
class Constant(Dispersion)
    n: float
    k: float = 0.0
```

```text
Non-dispersive n + ik; eps = (n + ik)^2.
```

### `EpsilonInf`

```python
class EpsilonInf(Dispersion)
    value: float
```

```text
A constant permittivity offset (eps_inf, or the "e1 offset" of ellipsometry software).
```

### `Table`

```python
class Table(Dispersion)
    wavelength_nm: tuple
    n: tuple
    k: tuple
```

```text
Tabulated n and k, interpolated linearly in wavelength; outside the table raises ValueError.
```

**`Table.from_refractiveindex`**

```python
def from_refractiveindex(cls, path) -> "Table"
```

```text
A refractiveindex.info database page (YAML, tabulated nk / tabulated n / tabulated k,
wavelengths in um). Formula pages are refused: write them as a Sellmeier or Cauchy.
```

### `Cauchy`

```python
class Cauchy(Dispersion)
    A: float
    B: float = 0.0
    C: float = 0.0
    k_amplitude: float = 0.0
    k_exponent: float = 0.0
    band_edge_nm: float = 400.0
```

```text
Cauchy index with an Urbach absorption tail (the form in Woollam's software).

n = A + B / lambda^2 + C / lambda^4 with lambda in micrometres (B in um^2, C in um^4);
k = k_amplitude * exp(k_exponent * (E - E_band)), E_band the photon energy of
band_edge_nm. Not Kramers-Kronig consistent: use it only where the film is
transparent or nearly so.
```

### `Sellmeier`

```python
class Sellmeier(Dispersion)
    B: tuple
    C: tuple
    A: float = 1.0
```

```text
eps = A + sum_i B_i lambda^2 / (lambda^2 - C_i), lambda in um and C_i in um^2.

With A = 1 (the default) this is the glass-catalogue form n^2 - 1 = sum B_i lambda^2 /
(lambda^2 - C_i), so Schott or refractiveindex.info coefficients go in unchanged. Lossless.
```

### `Pole`

```python
class Pole(Dispersion)
    A: float
    E0: float = 0.0
```

```text
Lossless pole eps = A / (E0^2 - E^2), A in eV^2, E0 in eV.

E0 > 0 is the "UV pole" for absorption above the measured band; E0 = 0 is the "IR pole"
eps = -A / E^2 for free carriers or phonons below it.
```

### `Lorentz`

```python
class Lorentz(Dispersion)
    A: float
    E0: float
    B: float
```

```text
eps = A B E0 / (E0^2 - E^2 - i E B): amplitude A (dimensionless), centre E0 and
broadening B in eV (the Lorentz form of Woollam's software and multilayer.app).
```

### `Gaussian`

```python
class Gaussian(Dispersion)
    A: float
    E0: float
    B: float
```

```text
Gaussian absorption band, Kramers-Kronig consistent (De Sousa Meneses et al., J. Non-Cryst.
Solids 351, 124 (2005)).

eps2 = A [exp(-((E - E0)/s)^2) - exp(-((E + E0)/s)^2)], s = B / (2 sqrt(ln 2)), so B is the
full width at half maximum in eV; eps1 = (2A/sqrt(pi)) [D((E + E0)/s) - D((E - E0)/s)] with
D Dawson's integral.
```

### `TaucLorentz`

```python
class TaucLorentz(Dispersion)
    A: float
    E0: float
    C: float
    Eg: float
```

```text
Tauc-Lorentz (Jellison & Modine, Appl. Phys. Lett. 69, 371 and 2137 (1996)).

eps2 = A E0 C (E - Eg)^2 / (E [(E^2 - E0^2)^2 + C^2 E^2]) above Eg and 0 below; eps1 is its
closed-form Kramers-Kronig transform, which tends to 0 at high energy, so add the
EpsilonInf yourself (Jellison's eps1(inf)). A in eV, E0, C, Eg in eV; needs C < sqrt(2) E0.
```

### `CodyLorentz`

```python
class CodyLorentz(Dispersion)
    A: float
    E0: float
    Gamma: float
    Eg: float
    Ep: float
    Et: float = 0.0
    Eu: float = 0.05
```

```text
Cody-Lorentz with an Urbach tail (Ferlauto et al., J. Appl. Phys. 92, 2424 (2002)).

Above Et: eps2 = G(E) L(E), G = (E - Eg)^2 / ((E - Eg)^2 + Ep^2),
L = A E0 Gamma E / ((E^2 - E0^2)^2 + Gamma^2 E^2). Below Et: eps2 = (E1/E) exp((E - Et)/Eu),
E1 = Et G(Et) L(Et), continuous at Et. eps1 is the numerical Kramers-Kronig transform of
eps2 (kramers_kronig_real, relative error ~1e-10), tending to 0 at high energy: add an
EpsilonInf. Et = 0 removes the tail (Eu is then unused). Energies in eV, A in eV.
```

**`CodyLorentz.eps2`**

```python
def eps2(self, energy)
```

```text
Imaginary part at photon energies in eV.
```

### `TaucLorentzUrbach`

```python
class TaucLorentzUrbach(Dispersion)
    A: float
    E0: float
    C: float
    Eg: float
    Ec: float
```

```text
Tauc-Lorentz above Ec with an Urbach tail below it (Foldyna's TLU, Coatings 10, 1063 (2020),
Eqs. 36-42): eps2 = A E0 C (E - Eg)^2 / (E [(E^2 - E0^2)^2 + C^2 E^2]) for E >= Ec and
(Au / E) exp(E / Eu) below, with Eu and Au making eps2 *and its first derivative* continuous at Ec.
All energies in eV (A too); needs A, E0, C > 0, 0 < Eg < Ec and C < sqrt(2) E0.

* Eu follows the derivative-continuity condition the paper states for Eq. (37),
  1/Eu = 2/(Ec - Eg) - 2 Ec [C^2 + 2 (Ec^2 - E0^2)] / [C^2 Ec^2 + (Ec^2 - E0^2)^2];
  the page's printed Eq. (37) carries an extra factor 2 on (Ec^2 - E0^2)^2 that leaves the
  derivative discontinuous, and the continuity form is closer to every Eu in the paper's Table 2
  (78.5/68.9/79.1/79.1 meV for S1-S4 against 79.1/69.3/79.5/79.5 from the printed factor).
  Au = exp(-Ec/Eu) A E0 C (Ec - Eg)^2 / [(Ec^2 - E0^2)^2 + C^2 Ec^2], as printed.
* eps1 is the closed-form Kramers-Kronig transform of eps2 (Eqs. 39-42): the Tauc-Lorentz part
  with the integral cut at Ec (Eq. 41 as printed) plus the Urbach part,
  (Au / pi E) {exp(-E/Eu) [Ei(E/Eu) - Ei((Ec+E)/Eu)] + exp(E/Eu) [Ei((Ec-E)/Eu) - Ei(-E/Eu)]}.
  The printed second line of Eq. (42) carries exp(-E/Eu) and -Re expint(E/Eu) where the integral
  gives exp(+E/Eu) and +expint(E/Eu) (it misses the numerical Kramers-Kronig integral by ~4e-3 at
  1 eV; this form by < 1e-6).  Both logarithmic singularities at E = Ec cancel; an energy within
  1e-7 eV of Ec is read 1e-7 eV above it.
* eps1 tends to 0 at high energy: the paper's eps1(inf) is **not** part of this class, add
  EpsilonInf as with TaucLorentz.

Ported from the replication-corpus harvester (nk_model_table.py); tests/oracles keeps that code frozen.
```

**`TaucLorentzUrbach.urbach`**

```python
def urbach(self) -> tuple
```

```text
(Eu, Au) in eV: the Urbach energy and amplitude that make eps2 and its derivative continuous at Ec.
```

**`TaucLorentzUrbach.eps2`**

```python
def eps2(self, energy)
```

```text
Eq. (36): Tauc-Lorentz above Ec, the Urbach tail below; photon energy in eV, eps2 >= 0.
```

**`TaucLorentzUrbach.eps1`**

```python
def eps1(self, energy)
```

```text
Eqs. (39)-(42) without eps1(inf): the closed-form Kramers-Kronig transform of eps2, energy in eV.
```

### `ForouhiBloomer`

```python
class ForouhiBloomer(Dispersion)
    A: float
    B: float
    C: float
    n_inf: float
    Eg: float
```

```text
Single-term Forouhi-Bloomer n,k model for amorphous semiconductors and dielectrics
(Phys. Rev. B 34, 7018 (1986)); eps = (n + ik)^2.

k(E) = A (E - Eg)^2 / (E^2 - B E + C) above Eg and 0 below; n(E) = n_inf + (B0 E + C0) / (E^2 - B E + C),
the Kramers-Kronig partner they derive, with Q = sqrt(4C - B^2) / 2, B0 = (A/Q)(-B^2/2 + Eg B - Eg^2 + C),
C0 = (A/Q)((Eg^2 + C) B/2 - 2 Eg C).  A is dimensionless, B and Eg in eV, C in eV^2, n_inf the
index at high energy.  Needs A > 0, 4C - B^2 > 0 (Q real, so the denominator never vanishes and
k >= 0 at every E) and Eg >= 0.  Unlike the oscillator models it is an index model: it adds to
others only through the permittivity it returns, so use it alone.

Ported from the replication-corpus harvester (nk_model_table.py); tests/oracles keeps that code frozen.
```

**`ForouhiBloomer.nk`**

```python
def nk(self, energy)
```

```text
Complex n + ik at photon energies in eV.
```

### `DrudeEnergy`

```python
class DrudeEnergy(Dispersion)
    Ep: float
    Gamma: float
```

```text
Free carriers, eps = -Ep^2 / (E^2 + i Gamma E): plasma energy Ep and damping Gamma in eV.
```

### `DrudeCarrier`

```python
class DrudeCarrier(Dispersion)
    N: float
    mstar: float
    Gamma: float
```

```text
Free carriers from a density: eps = -Ep^2 / (E^2 + i Gamma E) with hbar^2 omega_p^2 = Ep^2 and
omega_p^2 = N e^2 / (m* m_e eps0).  N is the carrier density in m^-3 (1 cm^-3 = 1e6 m^-3),
mstar the effective mass in units of m_e, Gamma the damping hbar gamma in eV.  A bound-electron
background is added as EpsilonInf.  The same as DrudeEnergy with Ep = plasma_energy.
(The replication-corpus harvester's drude-n family.)
```

**`DrudeCarrier.plasma_energy`** (attribute)

```text
hbar omega_p in eV.
```

### `DrudeResistivity`

```python
class DrudeResistivity(Dispersion)
    rho: float
    tau: float
```

```text
Free carriers from optical resistivity and scattering time (multilayer.app's Drude form):
eps = -1 / (eps0 rho (i omega + tau omega^2)), rho in ohm m and tau in s.

The same as DrudeEnergy with Gamma = hbar / tau and Ep^2 = hbar^2 / (eps0 rho tau).
```

### `Bruggeman`

```python
class Bruggeman(Dispersion)
    a: Union[Dispersion, complex]
    b: Union[Dispersion, complex]
    fraction_a: float
```

```text
Two-phase Bruggeman effective medium: fraction_a of a (by volume) in b.

Solves f_a (eps_a - eps)/(eps_a + 2 eps) + f_b (eps_b - eps)/(eps_b + 2 eps) = 0 (spherical
inclusions) and keeps the passive root nearest the volume-weighted mean. The usual surface
roughness layer is Bruggeman(film, Constant(1.0), 0.5). a and b are models or
scalar indices.
```

### `MaxwellGarnett`

```python
class MaxwellGarnett(Dispersion)
    host: Union[Dispersion, complex]
    inclusion: Union[Dispersion, complex]
    fraction: float
```

```text
Maxwell Garnett: spherical inclusion at volume fraction in a continuous host.

(eps - eps_h)/(eps + 2 eps_h) = f (eps_i - eps_h)/(eps_i + 2 eps_h). Unlike Bruggeman it is
not symmetric in the two phases; use it for dilute, isolated inclusions.
```

### `bruggeman_epsilon`

```python
def bruggeman_epsilon(eps_a, eps_b, fraction_a)
```

```text
Two-phase Bruggeman permittivity from the phases' permittivities (arrays broadcast).

Of the quadratic's two roots it keeps the passive one (Im eps >= 0) nearest the volume-weighted
mean f_a eps_a + f_b eps_b, which is the physical branch for every passive pair, metals included.
```

### `photon_energy`

```python
def photon_energy(wavelength_nm)
```

```text
Photon energy in eV for a vacuum wavelength in nm.
```

### `index_from_epsilon`

```python
def index_from_epsilon(epsilon)
```

```text
n + ik = sqrt(eps) on the passive branch, k >= 0.
```

### `kramers_kronig_real`

```python
def kramers_kronig_real(eps2, energy, breakpoints=(), rtol=1e-10)
```

```text
eps1(E) - eps1(inf) = (2/pi) P int_0^inf E' eps2(E') / (E'^2 - E^2) dE'.

eps2 is a callable of photon energy (eV, array in, array out), odd-symmetric in the
physical sense and integrable as E' eps2(E') / E'^2 at infinity. The principal value is taken
by subtracting E eps2(E), which is legitimate because P int_0^inf dE' / (E'^2 - E^2) = 0, so the
integrand is regular at E' = E; the integral is adaptive (scipy.integrate.quad_vec) over
all energies at once, with breakpoints (kinks or narrow features of eps2) as interval
ends.
```

## Module `pystratify.ellipsometry`

```text
Spectroscopic ellipsometry: the forward model, measurement files, and least-squares fits.

A measurement is fitted by writing the sample as a function of the parameters to vary::

    import numpy as np
    from pystratify import dispersion as dm, ellipsometry as el

    data = el.read_woollam("wafer.dat").select(wavelength=(300, 1000))
    silicon = dm.Table(...)                                   # tabulated substrate n, k

    def sample(p):
        oxide = dm.Cauchy(A=p["A"], B=p["B"])
        return el.Sample([el.Layer(oxide, p["d"])], substrate=silicon)

    params = el.Parameters()
    params.add("d", 100, min=0, max=2000)                    # nm
    params.add("A", 1.46, min=1.2, max=2.0)
    params.add("B", 0.004, min=0, max=0.05)                   # um^2
    result = el.fit(sample, params, data, grid={"d": np.arange(10, 2000, 20)})
    print(result.report())                                    # values, 90% limits, correlations, MSE

**Conventions.** Psi and Delta follow the instrument (Nebraska) convention that Woollam,
Sentech and pyElli report: tan(Psi) e^{i Delta} = conj(r_p / r_s) in this package's n + ik
fields, so a bare dielectric below its Brewster angle has Delta = 180 deg. That is
180 deg - Delta of ellips, which keeps the transfer-matrix phase
(multilayer.app's Ellipsometry card reports this module's convention). Delta is reported in [0, 360). N = cos 2Psi,
C = sin 2Psi cos Delta, S = sin 2Psi sin Delta. Wavelengths and thicknesses in nm, angles of
incidence in degrees, the ambient lossless.

**Backside reflection.** A Sample with substrate_thickness set adds the light returned
from the substrate's back surface, summed incoherently (a substrate many coherence lengths
thick): the reflected light is then partly depolarised, and (N, C, S) shrink to a length
1 - depolarisation. Psi = arccos(N/p)/2 and Delta = atan2(S, C) with p that length; a fit
of such a sample should use quantity="ncs".

**Fits.** fit minimises the instrument makers' mean-squared error with SciPy's
trust-region least squares inside the parameter bounds: on Psi/Delta,
MSE = sqrt(sum[((Psi_m - Psi_e)/s_Psi)^2 + ((Delta_m - Delta_e)/s_Delta)^2] / (2P - M)) with
the file's standard deviations s (1 deg when it has none), and on N, C, S
MSE = 1000 sqrt(sum[(N_m - N_e)^2 + (C_m - C_e)^2 + (S_m - S_e)^2] / (3P - M)), for P points
and M free parameters. Uncertainties come from the Jacobian at the minimum, scaled by the MSE;
the 90 % limits are 1.645 standard errors, as ellipsometry software prints them. A thickness
fit has many local minima, so pass grid to start from the best point of a coarse search.
fit_nk inverts one layer's n and k wavelength by wavelength (point-by-point).
```

### `Layer`

```python
class Layer
    material: object
    thickness: float
```

```text
A film: a dispersion model (or a scalar n + ik) and a thickness in nm.
```

### `Sample`

```python
class Sample
    layers: Sequence[Layer]
    substrate: object
    ambient: object = 1.0
    substrate_thickness: Optional[float] = None
    exit: object = 1.0
```

```text
Films on a substrate, layers listed from the ambient side down.

substrate_thickness (nm) makes the substrate finite and adds its back-surface reflection
incoherently, with exit the medium behind it; None (the default) is a semi-infinite
substrate, or a back surface roughened so that nothing returns from it.
```

### `Spectra`

```python
class Spectra
    wavelength: np.ndarray
    angle: np.ndarray
    psi: np.ndarray
    delta: np.ndarray
    N: np.ndarray
    C: np.ndarray
    S: np.ndarray
    depolarization: np.ndarray
    r_s: Optional[np.ndarray] = None
    r_p: Optional[np.ndarray] = None
```

```text
Ellipsometric quantities in degrees (Psi, Delta) and as N, C, S; one value per point.
```

### `Data`

```python
class Data
    wavelength: np.ndarray
    angle: np.ndarray
    psi: np.ndarray
    delta: np.ndarray
    psi_sigma: Optional[np.ndarray] = None
    delta_sigma: Optional[np.ndarray] = None
    depolarization: Optional[np.ndarray] = None
    source: str = ""
```

```text
Measured points: wavelength (nm), angle (deg), Psi, Delta (deg), optional standard deviations
(deg) and depolarisation (a fraction, 0-1). All one-dimensional, one entry per point.
```

**`Data.angles`** (attribute)

**`Data.ncs`** (attribute)

```text
(N, C, S) of the measurement, shortened by its depolarisation when the file has one.
```

**`Data.select`**

```python
def select(self, wavelength=None, angles=None) -> "Data"
```

```text
A subset: wavelength=(min, max) in nm and/or angles (each matched to 1e-6 deg).
```

### `Parameter`

```python
class Parameter
    value: float
    min: float = -np.inf
    max: float = np.inf
    vary: bool = True
```

```text
A fit parameter: its value, bounds, and whether it varies.
```

### `Parameters`

```python
class Parameters(dict)
```

```text
Named Parameter objects, in insertion order.
```

**`Parameters.add`**

```python
def add(self, name: str, value: float, min: float = -np.inf, max: float = np.inf, vary: bool = True)
```

```text
Add a parameter with its start value and bounds, fixed if vary is False; returns self, to chain.
```

**`Parameters.valuesdict`**

```python
def valuesdict(self) -> dict
```

```text
{name: value} for every parameter, the argument a model function receives.
```

**`Parameters.free`** (attribute)

### `FitResult`

```python
class FitResult
    values: dict
    free: list
    stderr: dict
    ci90: dict
    correlation: np.ndarray
    mse: float
    quantity: str
    points: int
    success: bool
    message: str
    evaluations: int
    sample: Sample
    data: Data = ...
    start: dict = ...
```

```text
A converged (or not) fit. values holds every parameter, stderr/ci90 the free ones.
```

**`FitResult.model_spectra`**

```python
def model_spectra(self) -> Spectra
```

```text
The fitted model at the measured points.
```

**`FitResult.report`**

```python
def report(self) -> str
```

```text
The fit as text: the MSE, each parameter with its 90 % limit, and the pairs correlated above 0.9.
```

### `NKResult`

```python
class NKResult
    wavelength: np.ndarray
    n: np.ndarray
    k: np.ndarray
    mse: np.ndarray
```

```text
Point-by-point optical constants: one n, k (and MSE) per measured wavelength.
```

**`NKResult.table`**

```python
def table(self) -> dm.Table
```

```text
The result as a Table.
```

### `simulate`

```python
def simulate(sample: Sample, wavelength_nm, angle_deg) -> Spectra
```

```text
Psi, Delta, N, C, S and depolarisation on the grid angle x wavelength: arrays (angles, wavelengths).

Scalars give scalars' shapes; r_s and r_p (the coherent amplitudes) are filled when the
substrate is semi-infinite.
```

### `fit`

```python
def fit(model: Callable[[dict], Sample], params: Parameters, data: Data, *, quantity: str = "psi_delta", grid: Optional[Mapping[str, Sequence[float]]] = None, **least_squares) -> FitResult
```

```text
Fit model(values) -> Sample to data by varying the free params.

quantity is "psi_delta" (weighted by the file's standard deviations) or "ncs"
(depolarising samples, or data whose Delta is noisy near 0/180 deg). grid maps free
parameter names to trial values: their Cartesian product is scored first and the best point
starts the local fit. Extra keywords go to scipy.optimize.least_squares.
```

### `fit_nk`

```python
def fit_nk(model: Callable[[complex], Sample], data: Data, start: complex, *, quantity: str = "psi_delta", k_min: float = 0.0, reverse: bool = False) -> NKResult
```

```text
Invert one material's n + ik at each wavelength, all angles there fitted together.

model(index) builds the sample with that material as a scalar index (everything else fixed,
thicknesses included, usually from a previous fit). Each wavelength starts from the last
one's answer, beginning at start at the first (the shortest, or the longest with
reverse=True: begin where the film is transparent and the answer unique).
```

### `read_woollam`

```python
def read_woollam(path) -> Data
```

```text
Psi/Delta from a J.A. Woollam text file: CompleteEASE (rows tagged E, depolarisation rows
dPolE in percent) or WVASE (untagged rows). Columns: wavelength, angle, Psi, Delta and, when
present, their standard deviations. The spectral unit line (nm, Angstroms, eV, um) is honoured.
Rows of other kinds (uR, Mueller-matrix elements) are skipped.
```

### `read_spectraray`

```python
def read_spectraray(path) -> Data
```

```text
Psi/Delta from a SENTECH SpectraRay export: a header ; WAVELENGTH a1 a1 a2 a2 ... naming the
angle of each Psi, Delta column pair, then rows of wavelength (nm) and those pairs.
```

## Module `pystratify.instrument`

```text
Photometric and sample artifacts of an absorbance measurement, in closed form (provisional).

A spectrometer records the absorbance A_app = -log10(V / V_ref) of a sample whose true absorbance is A. Each
artifact below turns A into A_app through a map f that does not depend on the polarization, so that for circular
dichroism (A_left, A_right) each helicity goes through the same map: the recorded VCD is
f(A_left) - f(A_right), to first order f'(A) Delta A, and the dissymmetry g = Delta A / A is scaled by
A f'(A) / f(A) = d ln f / d ln A.

Artifacts (each a parameter of photometric_absorbance; zero is absent):

* spread, distribution: the thickness varies over the illuminated area as d = d_mean x, x uniform on
  [1 - w, 1 + w] ("uniform", a wedge) or Gaussian of relative rms w cut at zero thickness ("gaussian",
  roughness): the area-averaged transmission <10^(-A x)> (Duysens' absorption flattening), in closed form,
  e^(-a) sinh(a w)/(a w) and exp(-a + a^2 w^2 / 2) Phi((1 - a w^2) / w) / Phi(1 / w), a = A ln 10, Phi the normal
  distribution function (the cut matters once a w^2 nears 1);
* stray: a fraction s of the reference power reaches the detector without crossing the sample, in the sample
  and the reference measurement alike: (T + s) / (1 + s);
* compression: a detector whose response to the (monochromatic) power is quadratic, V = I (1 - beta I), with
  b = beta I_ref its compression at the reference level (a QCL or dispersive instrument): V / V_ref =
  T (1 - b T) / (1 - b). In an FT-IR the detector acts on the interferogram instead: see
  interferogram_absorbance.

They compose in that order: the sample's area average, the bypass, the detector. Other helpers: the path factor
of a tilted film, and a lognormal size average of particle cross sections.

Oriented films through a polarization-modulation (PEM) VCD instrument, at normal incidence, interfaces left out
(Jones calculus). A film's in-plane response is Jones's N-matrix, N = sqrt(eps) + kappa K, K = [[0, -i], [i, 0]]
(J. Opt. Soc. Am. 38, 671 (1948)), so that its linear dichroism (LD) and birefringence (LB) and its chirality act
together: J = exp(i k0 d N) (oriented_film_jones; a cone of rays, oriented_film_cone; the film
seen from its back face, back_face; on a mirror, transflection). The instrument is a polarizer at
+45 degrees, the PEM at 0 degrees, a static retarder (residual strain), the sample, a strained window and a
polarization-sensitive detector, demodulated at dc, 1f and 2f (pem_signals, pem_apparent). To first
order, for a film with one in-plane axis at phi, of linear dichroism LD = A_par - A_perp (decadic) and birefringence
LB = 2 pi d (n_par - n_perp) / lambda (radians), both the film's own (in an absorbing film a real birefringence is
dichroic too),

    Delta A_app = Delta A + beta LD sin 2(phi - alpha_beta) + (2 / ln 10) p LB sin 2(phi - alpha_d) + ...
    A_app       = mean A + (1/2) LD J0(delta0) sin 2 phi - (ln 10 / 8) LD^2 + ...

for a static retardance beta at alpha_beta and a detector of polarization sensitivity p at alpha_d; a film with two
axes, (LD_1, LB_1) at phi_1 and (LD_2, LB_2) at phi_2, adds (1/2)(LD_1 LB_2 - LD_2 LB_1) sin 2(phi_1 - phi_2) to the
VCD of an ideal instrument, which changes sign when the film is turned over (benchmarks/instrument_checks.py
checks them against the full calculation).
```

### `photometric_absorbance`

```python
def photometric_absorbance(A, *, spread=0.0, distribution="uniform", stray=0.0, compression=0.0, slope=False)
```

```text
The recorded absorbance of a sample of true (decadic) absorbance A under the artifacts of the module,
elementwise; with slope=True, (A_app, dA_app/dA).
```

### `interferogram_absorbance`

```python
def interferogram_absorbance(spectrum, absorbance, compression)
```

```text
The absorbance recorded by an FT-IR whose detector is quadratic in the interferogram, V = I - beta I^2.

spectrum: the single-beam reference spectrum B on a uniform wavenumber grid starting at 0 (bins 0 ... N);
absorbance: the sample's true absorbance on the same grid; compression: b = beta I_ref(0), the
compression at the reference's centre burst. The double-sided interferogram I(x) = sum B + sum B cos(2 pi nu x)
of each single beam goes through the detector and back to a spectrum; returns -log10(sample / reference) on the
grid: NaN where the reference is zero, and where the detector's distortion drives a weak bin's recorded spectrum
negative.
```

### `tilt_factor`

```python
def tilt_factor(angle, n_film, n_ambient=1.0)
```

```text
The path factor 1 / cos(theta_f) of a film tilted by angle (radians, in the ambient): its absorbance and
its VCD both scale by it (Snell: n_ambient sin(angle) = n_film sin(theta_f), real parts).
```

### `lognormal_average`

```python
def lognormal_average(radii, values, median, sigma)
```

```text
The ensemble average of a per-particle quantity values (a cross section; radius on its first axis) over a
lognormal number distribution of radii (median, width sigma in ln R), by the trapezoid rule on the
given radii: (average, area, tail), with area the mean geometric cross section pi <R^2> over the same
grid (average / area is the ensemble efficiency) and tail the fraction of the area weight beyond the
grid.
```

### `axis_tensor`

```python
def axis_tensor(angle)
```

```text
cos 2a sigma_z + sin 2a sigma_x: the traceless symmetric 2 x 2 tensor of an in-plane axis at angle
(radians from x), R(a) diag(1, -1) R(-a); add d_eps * axis_tensor(a) to an isotropic eps * I for a uniaxial
in-plane anisotropy along a.
```

### `oriented_film_jones`

```python
def oriented_film_jones(eps, thickness, wavelength, kappa=None)
```

```text
Jones matrix of a homogeneous film at normal incidence, interfaces left out (Jones's N-matrix,
J. Opt. Soc. Am. 38, 671 (1948)): J = exp(i k0 d N), N = sqrt(eps) + kappa K.

eps (W, 2, 2) or (2, 2): the in-plane dielectric tensor in the beam's (x, y) frame (symmetric: build it as
eps_iso I + d_eps axis_tensor(a) + ...); kappa (W,) or scalar, the isotropic Pasteur chirality in the
package's convention (K (1, i) = (1, i): helicity +1 sees n + kappa); the beam runs along +z, e^(-i omega t).
A purely chiral film (eps isotropic) gives Delta A = 8 pi d Im(kappa) / (lambda ln 10) exactly. Returns (W, 2, 2).
```

### `oriented_film_cone`

```python
def oriented_film_cone(eps, thickness, wavelength, na, obscuration=0.0, kappa=None, *, index=None, n_u=8, n_psi=16)
```

```text
Pupil-to-pupil Jones matrices of the rays of an aplanatic cone through an oriented film, interfaces left out:
(J (W, R, 2, 2), weights (R,)), rays uniform in u = sin^2(theta) (air) between obscuration and na,
to be added in power (a laterally invariant film; pem_signals takes weights); 0 <= obscuration
< na < 1.

A ray at polar angle theta and azimuth psi carries the pupil field into its local (p, s) basis, R(-psi), and back,
and inside the film travels at sin(theta_f) = sin(theta) / index (default Re sqrt of the mean of eps's
diagonal) over d / cos(theta_f); to first order in the anisotropy it sees the transverse projection
eps_iso I + C R(-psi) d_eps R(psi) C, C = diag(cos theta_f, 1), d_eps the traceless in-plane part of eps (the
out-of-plane response equal to the in-plane mean); the isotropic chirality is the same in every transverse
basis.
```

### `back_face`

```python
def back_face(jones)
```

```text
The Jones matrix of the same film seen from its back face (flipped about y, every in-plane axis a -> -a,
kappa unchanged): Q J^T Q, Q = diag(1, -1) (reciprocity).
```

### `transflection`

```python
def transflection(jones, back=None)
```

```text
Film, ideal mirror at normal incidence, film again: J_back M J, in the frame (x, -y) of the reversed beam,
where the mirror is M = diag(-1, 1) (the helicity flips) and the return pass is back_face of jones
unless back is given.
```

### `retarder`

```python
def retarder(retardance, axis=0.0)
```

```text
Jones matrix of a linear retarder of retardance (radians), slow axis at axis: phase +retardance/2
along it.
```

### `pem_signals`

```python
def pem_signals(jones, wavelength, set_wavelength, *, static=(0.0, 0.0), window=(0.0, 0.0), detector=(0.0, 0.0), mirror=False, weights=None, steps=64)
```

```text
The demodulated detector signal of a polarization-modulation (PEM) VCD instrument.

The chain: a linear polarizer at +45 degrees, the PEM with its axis at 0 and retardation delta0 sin(omega t),
delta0 = (pi/2) set_wavelength / wavelength (a quarter wave at the set wavelength), a static retarder
static = (retardance, axis) (the PEM's residual strain or a strained window in front), the sample
jones (W, 2, 2), or (W, R, 2, 2) rays added in power with weights, or None (the empty instrument, or
the bare mirror with mirror), a retarder window after it, and a detector whose power responsivity is
1 +- p along and across its axis, detector = (p, axis) (the axis is mirrored in the reversed beam with
mirror). The intensity over one period is sampled at steps times and returned as its Fourier
coefficients dc, f1 (sin omega t) and f2 (cos 2 omega t), with delta0 and the calibrated VCD
vcd = (2 / ln 10) artanh(f1 / (2 dc J1(delta0))), exact for a purely circular dichroic sample.
```

### `pem_apparent`

```python
def pem_apparent(jones, wavelength, set_wavelength, **instrument)
```

```text
pem_signals of the sample with the apparent absorbance -log10(dc / dc_empty) against the empty
instrument (the bare mirror in transflection) and the VCD less the empty instrument's (its baseline).
```

## Module `pystratify.drude`

```text
Drude fits of Au, Ag and Al and the electron free-path correction for thin metal shells.

Tabulated optical constants are deliberately not shipped: take n + ik from a
database (e.g. refractiveindex.info) and pass it to solve.
The Drude fits are needed only for what tables cannot supply - the damping
of the free electrons, which enters the free-path correction and the energy
prefactor of a dispersive shell.  Wavelengths in this module are in
nanometres.

The energy form (DrudeEnergyModel, fit_drude, free_path_permittivity) works
from photon energies in eV and fits the free electrons of a metal to its own tabulated permittivity
instead of taking them from the named fits above.  Lengths there are in nm, like everywhere in
this module (the multilayer.app API, which first wrote this code, used micrometres).
```

### `DrudeEnergyModel`

```python
class DrudeEnergyModel
    eps_inf: float
    plasma_energy: float
    damping_energy: float
    fermi_velocity: float
    scattering_constant: float = 1.0
    window: Optional[tuple] = None
    points: int = 0
    rms: Optional[float] = None
```

```text
eps_inf - omega_p^2 / (omega (omega + i gamma)), and what the free path needs.

plasma_energy = hbar omega_p and damping_energy = hbar gamma in eV, fermi_velocity
in m/s, scattering_constant the dimensionless A of gamma_s = gamma + A v_F / L_eff.
window (start, end in nm), points and rms (relative rms misfit |eps_D - eps| / |eps|)
record the fit when the model came from fit_drude.
```

**`DrudeEnergyModel.surface_damping`**

```python
def surface_damping(self, path_nm: float) -> float
```

```text
hbar gamma_s = hbar (gamma + A v_F / L_eff) in eV, for an effective path in nm.
```

**`DrudeEnergyModel.permittivity`**

```python
def permittivity(self, energy, damping: Optional[float] = None)
```

```text
eps at photon energies in eV; damping (eV) replaces hbar gamma, e.g. by gamma_s.
```

**`DrudeEnergyModel.summary`**

```python
def summary(self, path_nm: Optional[float] = None) -> dict
```

```text
The parameters (and, with path_nm, the effective path in nm and gamma_s in eV) as a dict.
```

### `layer_effective_path`

```python
def layer_effective_path(radii, i: int) -> float
```

```text
L_eff = 4V/S of layer i of a radii list (core first): 4R/3 for the core and
4/3 (R2^3 - R1^3) / (R1^2 + R2^2) for a shell (Moroz, J. Phys. Chem. C 112, 10641 (2008)),
in the unit of radii (effective_path is the same for one sphere or one shell).
```

### `free_electron_fermi_velocity`

```python
def free_electron_fermi_velocity(plasma_energy: float) -> float
```

```text
v_F in m/s of a free-electron gas with this plasma energy (eV): n = eps_0 m omega_p^2 / e^2 and
v_F = hbar (3 pi^2 n)^(1/3) / m, with the bare electron mass.  1.39e6 m/s at 9 eV (gold).
```

### `fit_drude`

```python
def fit_drude(energy, eps) -> tuple
```

```text
(eps_inf, hbar omega_p, hbar gamma, rms) of eps_inf - omega_p^2 / (E (E + i gamma)) fitted
to eps(E), each point weighted by 1/|eps| so the misfit is relative across the window.

energy in eV.  For a fixed gamma the model is linear in eps_inf and omega_p^2: Re eps = eps_inf -
omega_p^2 / (E^2 + gamma^2) and Im eps = omega_p^2 gamma / (E (E^2 + gamma^2)).  So gamma
alone is searched -- a scan in log gamma, then golden sections -- and the rest solved,
with eps_inf >= 1: bound electrons only add to the vacuum's polarisability, and a window
that catches an interband band would otherwise pay for it with eps_inf < 0.  Raises ValueError
when the fit has no free-electron response (omega_p^2 <= 0).
```

### `free_path_permittivity`

```python
def free_path_permittivity(eps, energy, model: DrudeEnergyModel, path_nm: float)
```

```text
The layer's own permittivity with its free electrons' damping raised to gamma_s:
eps + omega_p^2 / (omega (omega + i gamma)) - omega_p^2 / (omega (omega + i gamma_s)).
The data keep everything else -- the interband transitions, and any misfit of the model.
energy in eV, path_nm the effective path in nm.
```

## Module `pystratify.rii`

```text
refractiveindex.info database pages as dispersion models, with the database's identity checked.

A page of the `refractiveindex.info database <https://github.com/polyanskiy/refractiveindex.info-database>`_
(CC0) is a YAML record whose DATA list holds formula entries (formula 1 ... formula 9,
wavelengths in micrometres) and tabulated ones (tabulated n, tabulated k, tabulated nk).
RIIPage evaluates one as a Dispersion::

    from pystratify import rii, dispersion as dm, planar

    db = rii.RIIDatabase("~/.refractiveindex.info-database", expected_sha256="f546d53a...")
    glass = db.page("main/SiO2/Malitson")           # shelf/book/page of the catalogue
    n = glass.index(633.0)                          # nm in, n + ik out, like every dispersion model
    gold = rii.RIIPage.from_file(".../data/main/Au/nk/Johnson.yml")

Semantics (the multilayer.app API's evaluator, which this module replaces, ported unchanged):

* each wavelength is served by the **first** DATA entry, in file order, that is an n source
  (a formula, tabulated n or tabulated nk) and covers it, and k by the first tabulated k or
  tabulated nk entry that covers it; a formula entry without wavelength_range covers every
  wavelength; coverage includes 1e-12 um at each end;
* a wavelength no entry covers raises ValueError: **there is no extrapolation**.  A page with no k
  entry at all is lossless (k = 0), but a page that has k entries and none covering the wavelength is
  refused rather than read as lossless;
* a table is sorted by wavelength before interpolation (numpy.argsort default order, so rows repeated at
  one wavelength are interpolated through in whatever order that sort leaves them: ambiguous data, kept
  as the API does) and interpolated linearly in wavelength;
* a formula that yields a non-finite or non-positive index, or a table whose k is negative, is refused; a k
  no more than K_ROUNDING (1e-12) below zero is rounding and read as 0 (main/CdS/Treharne has -1e-17).

Where the pip refractiveindex package differs from this (main/CuO/Brimhall: unsorted repeated rows;
organic/polyvinylpyrrolidone/Konig: a formula 5 beside a tabulated nk, whose n the package takes from
the table and this module from the formula that comes first; main/AgGaSe2/Boyd-o: formula 2, which the
package's fallback does not read), this module follows the API; benchmarks/REFRACTIVEINDEX_PAGES.md
measures both over every page.

**Database identity.**  database_identity returns the SHA-256 of the database (the scheme of the API's
tools/ri_snapshot.py: one "<file sha256>  <relative path>" line per file of catalog-nk.yml and
data/, paths sorted, then hashed) and, if the root is the top of a git checkout, its commit.
RIIDatabase and verify_database refuse a database whose identity differs from the one
expected, so a calculation that depends on a pinned database cannot silently read another.

Reading a page needs PyYAML (pip install pystratify[rii]).
```

### `RIIPage`

```python
class RIIPage(Dispersion)
    entries: tuple
    source: str = ""
```

```text
One refractiveindex.info page: n and k from its formulas and tables, eps = (n + ik)^2.

Build it with from_file, from_record or RIIDatabase.page.  nk takes
wavelengths in um (the page's own unit), epsilon/index nm like every model; both refuse a
wavelength the page does not cover.  source names where it came from (a path or page id).
```

**`RIIPage.from_record`**

```python
def from_record(cls, record: dict, source: str = "") -> "RIIPage"
```

```text
From a parsed page ({"DATA": [...]}, as yaml.safe_load returns it).
```

**`RIIPage.from_file`**

```python
def from_file(cls, path) -> "RIIPage"
```

```text
From a page YAML file.
```

**`RIIPage.ranges_um`**

```python
def ranges_um(self) -> dict
```

```text
Wavelength ranges in um where the page gives n and k: {"n": [(lo, hi), ...], "k": [...]}
(formula entries without a wavelength_range have none and are left out).
```

**`RIIPage.nk`**

```python
def nk(self, wavelength_um)
```

```text
Complex n + ik at wavelengths in **um** (scalar or array).
```

### `RIIDatabase`

```python
class RIIDatabase
```

```text
A refractiveindex.info database on disk, with its identity checked on opening.

root is the directory holding catalog-nk.yml and data/ (or the data directory itself).
Give expected_sha256 and/or expected_git_commit to refuse any other database
(DatabaseIdentityError); without either, identity still says which database was read, and a
caller that cares must record it.  Pages are named shelf/book/page as in the catalogue
(main/SiO2/Malitson), or by their file under data/ (main/SiO2/nk/Malitson.yml).
```

**`RIIDatabase.catalog`**

```python
def catalog(self) -> dict
```

```text
{"shelf/book/page": "relative/data/path.yml"} from catalog-nk.yml (misroutes corrected).
```

**`RIIDatabase.page`**

```python
def page(self, page_id: str) -> RIIPage
```

```text
The page named shelf/book/page (catalogue id) or by its data file path.
```

### `DatabaseIdentity`

```python
class DatabaseIdentity
    sha256: str
    files: int
    bytes: int
    git_commit: Optional[str] = None
```

```text
What a database is: sha256 over catalog-nk.yml and data/ (see database_identity),
the number of files and bytes it covers, and git_commit when the root is a git checkout's top.
```

### `DatabaseIdentityError`

```python
class DatabaseIdentityError(ValueError)
```

```text
The database is not the one expected.
```

### `database_identity`

```python
def database_identity(root) -> DatabaseIdentity
```

```text
Identity of the database at root (its top directory, or its data directory).

sha256 is the SHA-256 of one line "<sha256 of file>  <path relative to root>\n" per file of
catalog-nk.yml and everything under data/, in sorted path order: the digest the multilayer.app
API pins (RI_DATABASE_SNAPSHOT_SHA256, from tools/ri_snapshot.py), reproducible with
find catalog-nk.yml data -type f -print0 | LC_ALL=C sort -z | xargs -0 shasum -a 256 | shasum -a 256.
Files outside those two (the upstream doc/, tools/, catalog-n2.yml) do not count, nor do
hidden files (a name starting with ., such as the .DS_Store Finder leaves: the harvester's copy
has one, and it must not make a page-identical database look different).
```

### `verify_database`

```python
def verify_database(root, expected_sha256: Optional[str] = None, expected_git_commit: Optional[str] = None)
```

```text
The identity of the database at root, or DatabaseIdentityError if it differs from what was
expected.  At least one expectation is required: a check that expects nothing is not a check.
expected_git_commit may be a prefix (7 or more characters) and needs root to be a git checkout.
```

### `evaluate_formula`

```python
def evaluate_formula(entry: dict, wavelength_um) -> np.ndarray
```

```text
Refractive index n from a formula 1..9 entry ({"type": "formula 2", "coefficients": "0 1.1 0.01"})
at wavelengths in um (scalar or array).  The coefficient list is read from entry["_coefficients"] when
prepared, else from the page's coefficients text.  Raises ValueError for an unsupported formula or
an index that is not finite and positive.
```

### `interpolate_table`

```python
def interpolate_table(entry: dict, wavelength_um, column_index: int) -> np.ndarray
```

```text
Linear interpolation of column column_index (1 = n or k, 2 = k of a tabulated nk) of a
tabulated entry at wavelengths in um.  Raises ValueError outside the table's range (1e-12 um slack).
```

### `CATALOG_MISROUTES`

Constant (dict).

### `K_ROUNDING`

Constant, `1e-12`.

## Module `pystratify.references`

```text
Independent references: extended-precision and classical solutions for validation.

Used by the tests, the benchmarks and the figures of the accompanying paper.
Nothing here shares code with the solver (solver.py, decay.py) or the
normalized formulation (normalized.py):

* sphere_decay_rates - Mie decay rates of a dipole outside a
  homogeneous sphere (Majic & Le Ru, Appl. Opt. 59, 1293 (2020), Eqs. 34-37)
  in mpmath, with Riccati-Bessel functions from exact top values and the
  stable recurrences (downward for psi, upward for xi), so any order is exact
  to the working precision;
* layered_decay_rates - the same for an emitter inside or outside a
  layered sphere, from high-precision 2x2 transfer matrices;
* layered_green_forms and layered_green_sums - the complex
  scattered Green's forms per order and their sums for a dipole, whose
  imaginary part gives the frequency shift;
* bhmie - Bohren & Huffman's BHMIE in NumPy (logarithmic derivative
  D_n(mx) by downward recurrence), the classic algorithm for large spheres.
  It is accurate to ~1e-13 for absorbing spheres; for weakly absorbing ones
  with x >~ 100 it loses digits (1e-4 at x = 1000, m = 1.33 + 1e-8 i, against
  mpmath), so use sphere_extinction there;
* classical_decay_rates - the unnormalized transfer-matrix expressions
  (Moroz, Ann. Phys. 315, 352 (2005)) in double precision with SciPy's
  spherical Bessel functions, summed up to the first overflow: the baseline
  that the stable formulations improve on.

The extended-precision functions need mpmath (pip install pystratify[references]).
```

### `sphere_decay_rates`

```python
def sphere_decay_rates(radius, m, wavelength, r, n_host=1.0, orders=3000, dps=40)
```

```text
(total_perp, total_par, rad_perp, rad_par) for a dipole at r > radius; mu = 1.
```

### `layered_decay_rates`

```python
def layered_decay_rates(radii, n, wavelength, r, orders, dps=150, mu=None, dipole="electric")
```

```text
Shell-normalised (total, radiative) rates, each [perp, par], of an electric or magnetic
dipole at radius r in a lossless shell of a layered sphere, from the 2x2 transfer matrices of
Moroz (2005) in mpmath.  Direct products cancel like (R_out/R_in)^(2l) across a shell, so
dps must exceed ~ 2 l log10 of the largest radius ratio plus the digits wanted.

With (A_r, B_r) the regular and (A_o, B_o) the outgoing (B = 1 in the host) coefficients of
the electric field in the emitter's shell and W = A_r B_o - B_r A_o, the per-order Green's
function is u_reg u_out / W and the radiated amplitude u_reg / W.  The radial electric
dipole couples to TM, the radial magnetic dipole to TE; the radiative factor is
n_d mu_d / (n_h mu_h) for both (energy conservation fixes it: total = radiative for a
lossless sphere).
```

### `layered_green_forms`

```python
def layered_green_forms(radii, n, wavelength, r, orders, dps=150, mu=None, sheets=None)
```

```text
Per-order scattered Green's forms at an emitter at radius r in a lossless shell of a layered
sphere, from the 2x2 transfer matrices of Moroz (2005) in mpmath.

With u = u_reg and v = u_out (see layered_decay_rates) and the free parts of the
emitter's shell removed, returns complex arrays (2, orders), indexed [TM, TE], of

    G   = u v / W - psi xi,
    G^m = (u v' + u' v) / (2 W) - (psi xi' + psi' xi) / 2,
    G^d = u' v' / W - psi' xi',

the value-value, value-derivative and derivative-derivative forms (orders 1..orders).
dps as in layered_decay_rates.
```

### `layered_green_sums`

```python
def layered_green_sums(radii, n, wavelength, r, orders, dps=150, mu=None, dipole="electric", sheets=None)
```

```text
Complex scattered Green's sums [perp, par] of an electric or magnetic dipole at radius r in a
lossless shell of a layered sphere (mpmath; see layered_green_forms).

The forms G and G^d of every order, weighted as the decay rates and summed over orders
multipoles in extended precision, shell normalization: the total rate is 1 + Re(sum) and the
frequency shift (omega - omega_0)/Gamma_0 is Im(sum)/2.  dps as in layered_decay_rates.
At imaginary frequency i xi pass n = i n(i xi) and wavelength = 2 pi c/xi: k = i xi n(i xi)/c.
```

### `sphere_extinction`

```python
def sphere_extinction(x, m, orders, dps=40)
```

```text
Q_ext of a homogeneous sphere in mpmath (Bohren & Huffman Eq. 4.53).
```

### `bhmie`

```python
def bhmie(x, m, nmax=None)
```

```text
(Q_ext, Q_sca) of a homogeneous sphere, Bohren & Huffman (1983) Appendix A.
```

### `classical_decay_rates`

```python
def classical_decay_rates(radii, n, wavelength, r, orders, mu=None, dipole="electric", with_shift=False)
```

```text
Unnormalized transfer-matrix decay rates in double precision (shell normalization).

Returns (total, radiative, last), each rate [perp, par], summed over
the orders before the first non-finite term; last is that number of
orders.  With with_shift=True also the frequency shift [perp, par], half the
imaginary part of the scattered sums (u v / W minus the free psi xi), as a fourth item.  h = j + i y is formed from SciPy's spherical_jn and
spherical_yn, and the composite matrices are plain products, as in the
published formulation.
```
