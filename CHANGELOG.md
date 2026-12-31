# Changelog

Notable changes to PyStratify. Every release is on [PyPI](https://pypi.org/project/pystratify/) and
[Zenodo](https://doi.org/10.5281/zenodo.23287561) (one DOI per version); `git log` has the full history.

## Unreleased

- **A dipole beside or inside a cylinder is several times faster.** `CylinderSource` evaluates its axial spectrum in
  batches, on the adaptive rule the crystal sources use, instead of one wavenumber at a time, and solves the orders m
  and −m once. Rates, orders and convergence verdicts agree with the previous ones within the requested tolerance; the
  number of evaluations reported is a different one. Nonlocal metals keep their own path.

## 1.0.2 — polarization names are checked; an API reference; what the package computes, as tables

- **Fixed: a cylinder took the film's polarization names and answered both with the axial-magnetic result.**
  `PlaneWave(polarization="p")` on `"cylinders"` returned what `"s"` did, without a word, though E lies in the plane of
  incidence of a p wave and it is the axial-electric one; a film with hydrodynamic layers answered `"axial-electric"` and
  `"axial-magnetic"` with the unpolarized powers. `Problem` now refuses the names of another geometry, and `cross_widths`,
  `cylinder_pattern` and `CylinderSolution.field` any name they do not know. Results asked for by the documented names are
  unchanged.
- **What the package computes, as tables** in the README: light sources, layers and results against films, cylinders and
  spheres, with a test that runs a calculation for every mark.
- **An API reference**, [docs/REFERENCE.md](docs/REFERENCE.md): the signature and docstring of every public name, generated
  from the code by `python -m pystratify.docs reference`; a test keeps it current. `PointDipole`, `solve_cylinder`,
  `CylinderSolution`, `cross_widths` and `planar.coh_tmm_wavelength_sweep`, which had no docstring, now have one, and
  `solve_problem`'s says what it returns for each source.

## 1.0.1 — a dipole in films finds every guided, leaky and weakly damped mode

- **Fixed: `FilmSource` missed guided modes that are evanescent in the source layer, or that live in another layer
  than the one it searched from, and still reported convergence.** The modes were searched as zeros of 1 − r_up r_down
  at the source plane (from an exterior: in the layer of the highest index). Where the mode is evanescent that product
  is real and the search, which follows its phase, found nothing: a dipole in a low-index layer of a lossless Bragg
  stack, or in a low-index spacer beside a guide, lost the whole guided power (a total of 1.04 instead of 2.06 in the
  first low-index layer of four TiO₂/SiO₂ pairs on glass). A dipole outside a stack with two guiding layers lost the
  modes of the lower-index one. The modes are now searched from every finite layer whose index is a local maximum
  (`FilmSource.probes`), by one recursion for all of them (`FilmSource.round_trips`), which is also faster. A dipole
  in the layer of the highest index of a stack with one guiding layer, and every absorbing stack, are unchanged
  (`benchmarks/emitter_references.py`: the deformed contour of `AnisotropicFilmSource` and smuthi).
- **Fixed: `FilmSource` dropped the power of leaky and weakly damped modes and still reported convergence.** A guide
  on a low-index buffer over a higher-index substrate has no guided mode: each mode leaks through the buffer and is
  a resonance beside the real axis, the narrower the thicker the buffer. A mode damped by a weak absorption is the
  same object. Narrower than about 1e-9 in k_ρ/k_source the integration ran out of its budget, and narrower still
  (one to two micrometres of silica under a nitride or titania guide, or a core extinction of 1e-10) the quadrature
  stepped over the resonance: the total, the escape and the absorption lost the mode's power together, so
  `balance_error` stayed small and `converged` stayed `True`. Such resonances are now located from the round trip
  r_up r_down, taken out of the integrand as poles and integrated in closed form, and their power is counted in the
  channel it ends in (the exterior the mode leaks to, or the absorption). `FilmRates.resonances` lists them as
  u_p = centre + i·half width; `FilmSource.resonances()` returns them with their polarization. Results that were
  correct do not change. `solve_problem` with a point dipole in films uses this class
  (`benchmarks/emitter_references.py`: Sommerfeld integrals, smuthi, a deformed contour and the lossless limit).
  `AnisotropicFilmSource` keeps its total right on such stacks, on its deformed contour, but still reports a leaky
  mode's power as `guided` or exceeds its budget.
- **Fixed: `FilmSource` lost modes that lie closer to each other than its search grid, at times with `converged`
  true.** Identical guides a gap apart carry their modes in pairs whose splitting falls exponentially with the gap
  (2e-3 in k_ρ/k_source at 500 nm between two 200 nm guides of index 2 in 1.45, 1e-9 at 2000 nm). The search on a grid
  found one mode of a pair or neither: 30 nm above two such guides 500 nm apart the in-plane rate was 8 % off and
  reported as converged, and further apart the rates were wrong by up to a factor of ten, mostly flagged. The guided
  modes of a lossless stack are now counted by the nodes of the field (`FilmSource.mode_count`, Sturm's theorem) and
  found by bisection on that count, which no spacing escapes, and the residues of modes closer than a patch are
  fitted together. With a weak absorption or a leak the same pairs are resonances beside the real axis: the zeros of
  the stack's characteristic function (`FilmSource.characteristic`) are counted around each one found, all are
  taken, and close ones are integrated together. Stacks whose modes lie apart are unchanged
  (`benchmarks/emitter_references.py`: the deformed contour and the lossless limit). `NonlocalFilmSource` with
  hydrodynamic films keeps the search on a grid.
- **Fixed: `FilmSource` refused stacks with a weakly absorbing layer of an index below the source's** ("a resonance
  at a branch point cannot be refined"; the unreleased repair above introduced it). The round trip r_up r_down taken
  in a layer is 1 where the wave runs along that layer, with no mode there; such a root is now dropped unless the
  characteristic function has a zero at it, and a spurious entry no longer appears in `FilmRates.resonances`.

## 1.0.0 — any linear medium and nonlocal metals in every geometry, and a frozen API

**The API contract of `docs/API.md` binds from this release**: a frozen name keeps its arguments, results, units and
conventions through every 1.x, and a legacy one keeps working. The solvers new here are provisional: they may still
change in a minor release, with a note in this file. No result of 0.13.1 changes.

- **Films of any linear medium** (provisional): `solve_anisotropic_films` takes a `Medium` per layer, with 3 × 3
  tensors in D = εE + ξH, B = ζE + μH: uniaxial and biaxial crystals in any orientation, magneto-optic, chiral and
  nonreciprocal (Tellegen) layers, on isotropic or crystalline substrates, at any angle and azimuth. It returns the
  (p, s) and helicity matrices, the absorption of each layer and the field at any depth. No layer is expanded in
  eigenmodes, so critical angles, optic axes and exceptional points need no special case (`benchmarks/anisotropic_checks.py`:
  a 40-digit transfer matrix, closed forms, conservation laws, pyElli and PyMoosh).
- **Point sources in those films** (provisional): `AnisotropicFilmSource` gives the total, escaping, guided and
  absorbed power of an electric, magnetic or chiral dipole of any orientation from one integration, and its emission
  pattern by helicity (`benchmarks/anisotropic_emission_checks.py`: `FilmSource`, energy, reciprocity, the static limit
  at elliptic and hyperbolic crystals, the spheres' far field).
- **Cylinders and spheres of general media** (provisional): `solve_anisotropic_cylinder` takes any constant tensor on
  (ρ, φ, z) per layer, `solve_anisotropic_sphere` any medium axial about the radius: wire crystals, rolled films,
  membranes, layers magnetized along the axis or the radius, chiral layers. Both give the fields anywhere, the
  absorption of each region, and T-matrices that `cross_widths`, `helicity_cross_sections` and the pattern functions
  take. `AnisotropicCylinderSource` and `AnisotropicSphereSource` are their point sources, electric, magnetic or
  chiral (`benchmarks/anisotropic_radial_checks.py`: closed forms, fine laminates, Maxwell's equations by finite
  differences, reciprocity, the flat limit).
- **What only spheres had, in every geometry** (provisional): the solvers and sources of general media take `sheets`
  (`Sheet`, `Feibelman`), report the energy stored in each region (`energy_by_region`, chiral and crystalline ones
  included) and the level shift of a source (`shift`); `casimir_polder_films` gives the Casimir–Polder potential in a
  film stack (`benchmarks/interface_checks.py`: `solve`, `decay_rates`, `shell_energy`, closed forms, Poynting's
  variation theorem, the static and retarded limits). `Problem(sheets=…)` carries sheets in all three geometries.
- **Hydrodynamic metals against the literature** (`benchmarks/nonlocal_checks.py`): wires (Raza, Toscano, Yan), a Drude
  sphere (Christensen), a film's standing waves (Melnyk & Harrison), nanoshells and a 40-shell onion with GNOR (Dong),
  PyMoosh's nonlocal films, and emitters against closed forms at a plane, a sphere and a wire.
- **Hydrodynamic metals against OpenSANS** (`benchmarks/opensans_nonlocal.py`): complex amplitudes of films, cylinders
  (oblique incidence included) and spheres of up to four layers, metal on metal included, agree with that independent
  S-matrix code to 2e-12.
- `Problem` takes a `Medium` for any region, `PlaneWave` an `azimuth`, and a `PointDipole` may now sit beside chiral
  regions (`kappa`) in every geometry; it was refused before.
- The internal helpers `angular_functions`, `log_riccati`, `locate_shell` and `focal_field` left the package's namespace,
  as `docs/API.md` announced; they stay importable from their modules. `pystratify.planar` has an `__all__`.
- `chiral_planar`'s docstring said r_p = r_s at normal incidence; its (and `coh_tmm`'s) convention is r_p = −r_s.
- The `test` and `benchmarks` extras ask for treams 0.4.7 or later: 0.4.5 cannot load with SciPy 1.17.
- **Nonlocal (hydrodynamic) metals in films, cylinders and spheres** (provisional), under plane waves and electric or
  magnetic point dipoles: `Hydrodynamic` regions through `Problem(hydrodynamic=…, contact=…)` and the
  `solve_nonlocal_*` functions. Checked against an independent extended-precision global matrix in every geometry, and
  against closed forms (`tests/test_nonlocal_*.py`).

## 0.13.1 — the instrument without pinholes

- **Removed: `pinholes` from `instrument.photometric_absorbance`** (provisional API). An uncovered area fraction p
  records exactly what stray light s = p / (1 − p) records, so it added no artifact of its own; pass `stray` instead.
  A call with `pinholes=` now raises `TypeError`. No other result changes.

## 0.13.0 — chirality in every geometry, and what a measurement records

- **Chiral (Pasteur) layers in films and cylinders**, in the convention of the chiral spheres
  (D = εE + iκH, B = μH − iκE; helicity ±1 sees n ± κ; `docs/API.md` ruling 2). `solve_chiral_films` solves a
  planar stack with any combination of chiral and isotropic layers at any angle, batched over wavelength and angle,
  with an optional thick incoherent window, and returns the reflection and transmission matrices in the helicity
  and the (p, s) bases, the powers for any incident polarization and the circular dichroism
  (`benchmarks/chiral_planar_checks.py`). `solve_chiral_cylinder` solves concentric cylinders with chiral layers at
  normal and oblique incidence; its T-matrix is in `solve_cylinder`'s basis, so `cross_widths` and
  `cylinder_pattern` read it, and `helicity_cross_widths` gives the widths per helicity and their circular
  dichroism (`benchmarks/chiral_cylinder_checks.py`). Both are provisional API. No existing result changes.
- **Focused beams on chiral samples, circular pupils and the Gaussian-filled pupil.** `focused_films`,
  `focused_spheres` and `focused_cylinders` take `kappa` (the Pasteur chirality per region, as the plane-wave
  solvers do), and `FocusedBeam` takes `polarization="left"` (helicity +1) or `"right"` and `fill`, the Gaussian
  filling factor f0 of a laser on the objective's pupil (coherent illumination only). A chiral film goes through
  `solve_chiral_films`, all-coherent or with one incoherent achiral window before the exit medium; spheres and
  cylinders through `solve_chiral` and `solve_chiral_cylinder`, with the beam on or off the axis and under Koehler
  illumination. The near-field functions `focused_field_*` refuse circular and filled pupils, which they would
  have read as unpolarized. Results for plain beams on achiral samples are unchanged to the last bit
  (`benchmarks/focused_chiral_checks.py`).
- **`Problem` carries chirality** (`kappa`, one Pasteur parameter per region, the shape of `n`; provisional), and
  `PlaneWave` takes `polarization="left"` (helicity +1) or `"right"` on every geometry. `solve_problem` sends a
  chiral problem, or a circular plane wave, to `solve_chiral_films`, `solve_chiral` and `solve_chiral_cylinder`
  (focused beams to the `focused_*` functions with their `kappa`): it returns the powers or cross sections (widths)
  of the requested polarization, `helicity` with those of each circular polarization, and `circular_dichroism`;
  cylinders give the pattern of a circular wave too (`cylinder_pattern` takes an `incident` vector for it). An
  achiral film or sphere under a circular wave keeps every key of its achiral result. A film's half-spaces and a
  particle's host stay achiral, each helicity must see a passive index, point sources and the near field of a
  focused beam on a chiral sample are refused, and an all-zero `kappa` is the achiral problem, whose results are
  unchanged to the last bit (`tests/test_problem_kappa.py`). `PlaneWave` now refuses a polarization it does not
  know (a sphere used to ignore it), and a chiral film's or a detector aperture's coherence layout is checked
  when the `Problem` is built.
- **`collimated_beam(divergence)`** (provisional): a collimated Gaussian (laser) beam of far-field 1/e² half-angle
  θ₀, as the coherent `FocusedBeam` whose angular spectrum is exp(−2 sin²θ/θ₀²): NA 6θ₀ with the Gaussian fill
  1/6. Films see its cone average (against an independent quadrature to 1e-15); a sphere or a cylinder at the
  waist, the plane wave times the beam's peak irradiance (`benchmarks/collimated_checks.py`). Round beams only.
- **A film detected through a finite aperture** (provisional): `FocusedBeam(aperture=…, aperture_shape="disc" |
  "square", collection_focus=…)` makes `focused_films` (and `solve_problem`) report the powers of the sample and
  the reference through a pinhole, field stop or pixel in the image plane. The coherent beam's collected plane
  waves interfere there through the stack's Jones matrix, so the focus depth (`offset[2]`) and the condenser's
  focus matter; a thick incoherent window is crossed once with its spherical aberration. New
  `aperture_flux` (the image-plane flux per azimuthal order, at any condenser focus), `best_collection_focus` and
  `plate_aberration`; they take coherent, vector beams whose apertures fit the media.
  `benchmarks/aperture_checks.py` checks it against a brute-force image plane (5e-14), the cone average of a
  wide aperture, a mirror that re-images the beam, and the plate's exact path.
- **`pystratify.instrument`** (provisional submodule, its `__all__`): what an absorbance or VCD measurement does to
  the sample's true values. `photometric_absorbance` gives the recorded absorbance and its slope under a thickness
  spread (uniform, or Gaussian cut at zero thickness: absorption flattening), pinholes, stray light and a detector compressed at the
  reference power, in closed form; `interferogram_absorbance` the same quadratic detector acting on an FT-IR
  interferogram; `tilt_factor` a tilted film's path; `lognormal_average` a size distribution's ensemble cross
  sections. Oriented films at normal incidence: `oriented_film_jones` (Jones's N-matrix, LD and LB with the
  package's κ; metal-like tensors too), `oriented_film_cone` (a cone of rays), `back_face`, `transflection` (a film on a mirror), and a
  polarization-modulation instrument with a residual retardance, a strained window and a polarization-sensitive
  detector, demodulated at dc, 1f and 2f (`pem_signals`, `pem_apparent`). `benchmarks/instrument_checks.py`
  checks the closed forms against quadratures, the FT-IR pipeline against explicit cosine sums, the chiral film
  against `solve_chiral_films`, and the first-order LD/LB artifact formulas against the full calculation.

## 0.12.2 — the two-point dyadic for an array of points

- **The accuracy of the absorbed power next to a metal is stated as measured** (assurance O13): the docstrings of
  `decay_rates` and `emission_rates` and `docs/NUMERICS.md` gave ~1e-12 at 0.1 nm and ~1e-11 at 0.05 nm from an
  absorbing layer, which holds for a 10/12 nm gold nanoshell but not for a 50/55 nm one, where an electric dipole
  0.1 nm from the gold has 1e-11. They now give ~1e-11 at 0.1 and 0.05 nm for electric dipoles and a few 1e-12
  for magnetic ones, and `tests/test_routes.py` measures it on both shells. No result changes.
- **`green_dyadic` takes an array of points for `r2`** (provisional API, `docs/API.md` ruling 1): for `r2` of shape
  (M, 3) the result holds (M, 3, 3) dyadics, and `orders` and `converged` are (M,). Summed over m, the dyadic is five
  series in l whose radial factors depend on the radii of the two points only and whose angular functions (P_l,
  P_l^1, π_l, τ_l) depend on the angle between them only. The points of the array that lie at one radius (to 2e-15)
  therefore share one radial computation and one recurrence of the angular functions, with as many orders as the most
  demanding of them needs, so that the dyadic along an arc or over a sphere costs little more than at one point. Each
  dyadic agrees with that of its point alone within `tol`. One point for `r2` returns what it returned, bit for bit
  (the private `_pair_terms` and `_free_dyadic` keep their results too); an `r2` of shape (1, 3), which was read as
  one point, is now an array of one point.
- **Verification's bare-substrate figures read as an ellipsometer and the calculator do**: "Bare substrates: Δ"
  (`benchmarks/pages/films_plane_wave_consistency.py`) drew `planar.ellips`'s transfer-matrix phase, 0° on glass below
  Brewster, while the calculator it opens reports the instrument Δ, 180° there. Both figures now draw
  tan Ψ e^{iΔ} = conj(r_p / r_s), the reference being Fresnel's conj(r_p / r_s), and Δ is 180° minus the transfer-matrix
  phase, as the calculator converts it (`planar_checks.instrument_delta`); Ψ is the same in both. `benchmarks/planar_checks.py`
  asserts the instrument ratio beside the transfer-matrix one, and holds the published figures, at every angle
  drawn, to that conversion and to `ellipsometry.simulate` (`PLANAR_CHECKS.md`).
- **The timing tables have a run behind them**: `benchmarks/timings.py` writes each task of the README's and
  `docs/NUMERICS.md`'s tables out from the setup of `docs/GUIDE.md`, `examples/` or `benchmarks/convergence.py`, times
  it on one thread and writes `benchmarks/TIMINGS.md` (date, machine, versions, commit, medians); both tables now
  quote that run, and `tests/test_timings_tables.py` keeps them quoting it. The old values, which had no run or setup
  recorded, are in the report beside the new ones: most tasks as now defined take less than the old values said (the
  near-field map 9x and the off-axis quadrupole pattern 21x less), and the 100-position chiral `emission_rates`, at
  its example's tol = 1e-8, 2.2x more.

## 0.12.1 — the classic papers as full content

- **Classic papers as full content** (`pystratify.docs`): each classic script also writes its figure data (the
  computed curves at plotting resolution and marks that each name one check), which the build copies to the tracked
  `docs/classics/figures/<id>.json` and places every mark at its check's paper value; a record's agreement sentence is
  generated from its checks, and the hand-written prose becomes a `note` whose numbers are filled from them.
  `build --check` covers the figure files; 8 new tests. The site draws the figure, a checks table and the sentence on
  every classic card.

## 0.12.0 — one stable film kernel, and one owner of the material physics

One new module (`stable`), and (assurance WP07-D2, 2026-11-03) the physics that multilayer.app's API and the
replication-corpus harvester each kept their own copy of: the films' H field, ellipsometric angles and
incoherent-layer field profile, and the material code. Every displaced implementation is kept as a frozen test
oracle (`tests/oracles/`) or a pinned benchmark reference. Three fixes: one changes results only at a layer's exact
critical angle, one returns Δ = NaN where a reflected amplitude vanishes, and one corrects the field profile of
stacks with incoherent layers (O-W7-12).

- **`pystratify.rii`**: a refractiveindex.info page as a `Dispersion` (`RIIPage`, `RIIDatabase`). Formulas 1–9
  (wavelength in µm), `tabulated n`, `k` and `nk`, a formula with a tabulated k; the first covering entry wins, a
  wavelength no entry covers raises `ValueError` (no extrapolation). It is the multilayer.app API's evaluator
  ported unchanged; where the pip `refractiveindex` package differs (unsorted repeated rows, a formula beside a
  table, an even-length formula 2) it follows the API. **Database identity**: `database_identity` returns the
  SHA-256 of a database (the digest the API pins for its a66ef88 snapshot, reproduced) and the git commit of a
  checkout; `RIIDatabase(root, expected_sha256=…)` and `verify_database` refuse any other database (closes
  O-W7-2: the harvester read its copy with no identity check). Needs PyYAML (`pystratify[rii]`).
  `benchmarks/REFRACTIVEINDEX_PAGES.md`: the pip package and the frozen API evaluator against it on every page of the
  database. `tests/test_rii.py` on small CC0 fixture pages.
- **`rii`: a k a rounding step below zero is zero** (`K_ROUNDING` = 1e-12). `main/CdS/Treharne` carries k = −1e-17
  in its transparent band and was refused as if it were gain (the multilayer.app API refused it too); a real
  negative k, such as `main/GaP/Jellison`'s −0.0027, is still refused. The all-pages benchmark lists Treharne as
  the one page where `rii` now reads what the frozen API evaluator refused. Found by the harvester's switch to
  `rii` (WP07-D2 step c).
- **`rii`: a zero rational term has no pole.** Twelve catalogue pages (Y3Al5O12 and Lu3Al5O12 Hrabovsky, Lu2O3
  Kaminskii, LiIO3 Umegaki, BeAl2O4 Walling, CaGdAlO4 and CaYAlO4 Loiko) write an unused formula-4 term as
  0 λ⁰/(λ² − 0⁰), which is 0/0 at exactly 1 µm, so they refused a wavelength they cover (the multilayer.app API
  answered 500 there before WP07, 422 after). A rational term (formulas 1, 2, 4) with a zero coefficient is now
  skipped; every other value is unchanged. Found by the API's switch to `rii` (WP07-D2 step b).
- **`dispersion.TaucLorentzUrbach`, `ForouhiBloomer`, `DrudeCarrier`**: from the harvester. Tauc-Lorentz with an
  Urbach tail below `Ec` (Foldyna's TLU; the Urbach energy from derivative continuity, not the printed Eq. 37
  factor, and the corrected second line of the Urbach Kramers-Kronig term; ε₁(∞) is yours to add with
  `EpsilonInf`); the single-term Forouhi-Bloomer n,k model; free carriers from a density N (m⁻³), m* and ħγ.
  `tests/test_dispersion_families.py`.
- **`drude.DrudeEnergyModel`, `fit_drude`, `free_path_permittivity`, `layer_effective_path`,
  `free_electron_fermi_velocity`**: from the API: eps_inf − ωp²/(ω(ω+iγ)) fitted to a metal's own permittivity (the
  1/|ε|-weighted fit with ε∞ ≥ 1), and the surface-damping correction γ_s = γ + A v_F / L_eff. Lengths in nm
  (the API used µm); constants from `scipy.constants` (the API's truncated ħ differs by 7.7e-11). The module's
  `DrudeModel`, `DRUDE`, `effective_path` and `free_path_correction` are unchanged. `tests/test_drude_energy.py`.

- **Constants of its own** (WP07): ε₀ and mₑ, the two measured constants PyStratify uses (Drude models, the
  free-electron Fermi velocity), were SciPy's, whose CODATA edition changed in SciPy 1.15 (2018 → 2022) while
  PyStratify allows SciPy back to 1.10, so a Drude ε moved by ~7e-10 with the installed SciPy. `_constants` now
  fixes CODATA 2022 (and spells out the SI-exact h, c, e); with SciPy ≥ 1.15 nothing changes, bit for bit.
  `tests/test_constants.py`.
- **`planar.coh_tmm` at a layer's own critical angle** (WP07, O-W7-10): where cos θ = 0 inside an interior layer
  the reflection recursion lost the 0·∞ limit between a perfectly reflecting interface and a vanishing phase, and
  returned R_s = 1 for an air gap between glass prisms whose R_s is 0.3304 (Byrnes's `tmm` does the same). Wherever
  an interior layer has |cos θ| < `CRITICAL_COS` = 10⁻⁶ (the recursion's ε/|cos θ| error passes 2e-10 there),
  `coh_tmm` and `coh_tmm_wavelength_sweep` now take r, t, R and T from `stable.stable_tmm`, and the per-layer
  outputs (`absorp_in_each_layer`, `position_resolved`, `absorp_analytic_fn`, the sweep's layer absorption) refuse
  or return NaN there, since no forward/backward split exists. Every other point is computed exactly as before.
  `tests/test_planar_critical.py`.

- **`pystratify.stable`**: the coherent planar kernel of multilayer.app's replication corpus and calculator (WP07,
  2026-11-03), which each kept their own copy until now. `stable_tmm` solves a stack over a whole grid of wavelengths
  and angles by Redheffer star products of bounded scattering matrices, so any layer count and any absorption stay
  finite; repeated blocks, written as nestable `Repeat` groups or detected in a flat stack, are raised by binary
  doubling (131072 layers × 401 wavelengths in under a millisecond). It adds uniaxial layers with the optic axis
  along the normal, a perfect-conductor exit and a Bloch-terminated exit (a semi-infinite periodic crystal), in
  `planar.coh_tmm`'s conventions, and refuses with `ValueError` what it cannot compute unambiguously. A layer at its
  own critical angle, where the plane-wave basis degenerates (`planar.coh_tmm` returns R_s = 1 at that exact angle
  for a stack whose R_s is 0.337), is taken from its characteristic matrix.
- Checked (`benchmarks/STABLE_CHECKS.md`): against `planar.coh_tmm` to ≤ 1.8e-14 (1.7e-12 on 8192 layers), uniaxial
  and critical-angle layers against a direct integration of Maxwell's equations to ≤ 3.3e-15, the PEC and Bloch
  exits against their closed forms and limits, and the harvester's own kernels to ≤ 3.4e-14 through a committed
  fixture (`benchmarks/stable_fixtures.py`). `benchmarks/byrnes_tmm.py` compares `planar.coh_tmm`, `inc_tmm` and
  `stable_tmm` with Byrnes's `tmm` 0.2.0 (≤ 1e-14; lineage), now in the `benchmarks` extra.

- **`planar.psi_delta(r_s, r_p)`** (WP07-D2): ψ = atan2(|r_p|, |r_s|) and Δ = arg(−r_p r_s*) in (−π, π], in
  radians, vectorised. An amplitude at or below 64 ε max(|r_s|, |r_p|, 1) is rounding, so ψ needs one amplitude above
  that floor and Δ needs both; an undefined angle is NaN. This is multilayer.app's rule: the API's
  `serialize_ellipsometry_amplitudes`, which `psi_delta` replaces, is frozen in `tests/oracles/`, and on 3000 random
  stacks the two serialize identically after the API's degree and [0°, 360°) formatting (1.4e-14° unrounded).
  `ellips` now calls it and takes `mu_list`, passed to `coh_tmm`. **Fix:** at a Brewster angle `ellips` returned
  Δ = −π, the phase of a rounding-level r_p; it now returns NaN. Where BOTH amplitudes are rounding (a half-wave
  layer between equal media, say) ψ is NaN too: the ratio of the residues only approximates the true limit
  atan|r12p/r12s| (44.27° against 44.33° at 5°), and `benchmarks/planar_codes.py` skips and lists such a point
  against pyElli. Everywhere else ψ and Δ move by at most 4e-16 rad
  (atan2 in place of the arctan of a ratio). `tests/test_planar_api_oracles.py`.
- **H in `planar.position_resolved`** (WP07-D2): `Hx`, `Hy`, `Hz` (complex), in units of the incident wave's
  |H₀| = |y₀| |E₀|, with y = n/μ_r. They come from the same forward and backward amplitudes as E (s: Hx = −(y/|y₀|)
  cos θ (E_f − E_b), Hz = (y/|y₀|) sin θ (E_f + E_b); p: Hy = (y/|y₀|)(E_f + E_b)). On 400 random stacks with absorbing
  and magnetic layers, Re(E × H*)_z equals `poyn` to 4.4e-16, and tangential E and H, normal B and normal D are
  continuous to 9e-16. On 2000 random stacks H is bit for bit the API's `magnetic_field_components` (frozen in
  `tests/oracles/`) at all 70 618 points. E, `poyn` and `absor` are unchanged (bit for bit
  against the previous code on 8820 points).
- **`planar.inc_field(layer, distance, inc_data)`** (WP07-D2): phase-averaged |E|²/|E₀|² and |H|²/|H₀|² at any depth
  of a stack with incoherent layers, from `inc_tmm`'s output, with `distance` a scalar or an array. `inc_tmm`'s
  intensities are powers (normal Poynting flux over the incident flux), so each is converted to the amplitude² of the
  medium it travels in through Re(n cos θ) (s) or Re(n cos θ*) (p), lossy media and complex angles included; a coherent
  layer weights the stack's forward and reversed solutions by F and B converted to the amplitude² of their own incident
  media (`docs/NUMERICS.md`). **Fixes O-W7-12**: multilayer.app's API plotted the powers themselves. Inside an
  incoherent layer that read |E|² too high by Re(n cos θ)/(n₀ cos θ₀) (×1.5 in glass, ×3.5 for n = 3.5, ×1.87 for p at
  45°) and |H|² too low (×0.67, ×0.29, ×0.83). A coherent film read 1–3 % off in front of a thick slab and 50 % off
  behind one. The check is a band-averaged coherent field (`coh_tmm` + `position_resolved` alone, Hann-weighted over
  whole cycles of every standing wave), and it agrees to 9e-14 for lossless slabs, 8e-10 and 5e-8 for absorbing ones,
  and 6e-6 for coherent films on a 4 mm slab. The closed form of a lossless slab agrees to 4e-16, and a coherent stack
  routed through `inc_tmm` gives `position_resolved`'s field to 3e-15 (`benchmarks/planar_field_checks.py` →
  `PLANAR_FIELD_CHECKS.md`, `tests/test_planar_fields.py`).
- `planar.inc_tmm` also returns `th_list`, `pol`, `n_list`, `d_list`, `c_list`, `th_0` and `lam_vac`, which
  `inc_field` reads. Nothing it already returned changes.

- **The new names are provisional until 1.0** (`docs/API.md`): `planar.psi_delta`, `planar.inc_field`,
  `position_resolved`'s H keys and the other WP07-D2 additions, and the modules `pystratify.drude` and
  `pystratify.rii` (listed now; they had been missing from the table, so implicitly internal).
- **`python -m pystratify.docs build` builds in a clean checkout.** It now hands the committed manifest to the
  build, so a classic whose git-ignored `results/` file is absent keeps its committed checks (the tests already
  did this; the command did not, and stopped on the first classic).
- **Tests:** `test_psi_delta_is_vectorised` compares the scalar and array ψ/Δ to 16 ε rad, Δ modulo 2π, not
  bitwise: GitHub's runners round numpy's two paths differently (Δ near 0 was 201 ulp apart).

## 0.11.0 — thin-film ellipsometry: dispersion models and fits

Two new modules; nothing already computed changes.

- **`pystratify.dispersion`**: parametric dielectric functions, wavelengths in nm and oscillator parameters in eV,
  composed with `+`: Cauchy (with an Urbach tail), Sellmeier, poles, Lorentz, Gaussian, Tauc-Lorentz, Cody-Lorentz
  (with an Urbach tail; ε₁ by a numerical Kramers–Kronig transform), Drude in energy and resistivity form,
  Bruggeman (also `bruggeman_epsilon` on bare permittivities) and Maxwell Garnett mixtures, tables (and `Table.from_refractiveindex` for a refractiveindex.info
  page), and `kramers_kronig_real`. The oscillator forms are multilayer.app's: pole, Lorentz and Tauc-Lorentz
  agree with its backend to 1e-15.
- **`pystratify.ellipsometry`**: Ψ, Δ and N, C, S of a film stack in the instrument (Nebraska) convention that
  Woollam, SENTECH and pyElli report (Δ = 180° − Δ of `planar.ellips`), vectorised over wavelength and angle on
  the planar solver's own kernel; incoherent backside reflection from a finite substrate, with the depolarisation
  it causes; readers for J.A. Woollam (CompleteEASE, WVASE) and SENTECH SpectraRay files; `fit`, a bounded
  least-squares fit reporting the instruments' MSE, 90 % confidence limits and parameter correlations, with a grid
  search for the starting point; and `fit_nk`, point-by-point optical constants.
- Checked against pyElli (`benchmarks/DISPERSION_CODES.md`, `benchmarks/ELLIPSOMETRY_CODES.md`): every
  dispersion model to 5e-15 (pyElli's two Drude models return ε₁ with the wrong sign, so they are compared
  reversed; its Cody-Lorentz ε₁ is a coarse 1000-point sum, 1.5e-3); Ψ, Δ of four dispersive stacks to 4e-12°
  with both of its solvers; both readers exactly; and a fit of pyElli's measured TiO₂ film, where parameters
  agree with pyElli + lmfit to 4e-7 and standard errors and MSE to all printed digits.
- `examples/ellipsometry_fit.py` fits two real measurements published with pyElli (a Woollam RC2 wafer and a
  SENTECH TiO₂ film, in `examples/data/ellipsometry/`).

## 0.10.6 — documentation and packaging

No change to any computed number. The README is a front page (figures, a quick start for every geometry and source,
the comparison with sixteen independent references); its former detail moved to this changelog, `docs/GUIDE.md`,
`docs/NUMERICS.md`, `benchmarks/README.md` and `tests/README.md`. PyPI now lists authors, keywords, classifiers and
links to the site, the guide, the issues and the DOI. The test that the committed docs manifest is current compares
check values to a tolerance (it failed on Linux on a 2e-16 rounding residual).

## 0.10.5 — cylinder emitters at a mode's cutoff

Next to a light line the reflected spectral density of a cylinder source loses digits: its m = ±1
TE/TM-coupled terms carry 1/q factors that cancel, ~1e-4 ε/(1 − b)² (1e-5 at 1e-7 from the line, noise
at 1e-10). A guided mode just above cutoff (HE₁ₙ modes approach it exponentially) puts a sharp feature
there, and the quadrature chased the noise until its budget ran out; with scipy 1.18 even a plain fibre
did so at tolerance 1e-7. Within 1e-3 of the host's and the source medium's light lines the real part now
comes from the power balance at that axial wavenumber, escape + absorbed − direct (direct = ¾(1 + b²)
transverse, 3/2(1 − b²) axial), which equals the reflected density to ~1e-14 wherever that is accurate;
elsewhere the balance stays an independent check. Converged results are unchanged.

## 0.10.4 — every guided mode of a cylinder

A point source beside or inside a lossless cylinder could lose the power it couples into some of the
cylinder's guided modes. The mode search minimised the dispersion determinant on a grid and kept a
minimum only if the minimiser's last value was below a fixed bar; at a root |det| is V-shaped, Brent's
parabolic steps stalled just above it, and real modes were dropped while the solve reported convergence.
Over 60 random lossless cylinders (electric and magnetic sources) the totals moved by more than 1e-3
in 28 of 97 comparable cases (up to 9.5%), and 11 that raised an error now solve. Roots are now
bracketed and judged at the root, against the determinant's own scale; the light line, where modes cut
off, is sampled geometrically and never evaluated within 1e-12 of; the residue's error estimate
measures the value used. For a step-index fibre the modes found are exactly
those of its closed-form dispersion relation, and the rates are smooth through a mode's cutoff. Found by
a 3D FDTD comparison with Meep
([benchmarks/FDTD_MEEP.md](https://github.com/multilayerapp/PyStratify/blob/main/benchmarks/FDTD_MEEP.md)).
Near fields are now exact at a sphere's centre ([docs/NUMERICS.md](https://github.com/multilayerapp/PyStratify/blob/main/docs/NUMERICS.md), *Exact field at the centre*).

## 0.10.3 — guided power from a source outside the stack

A point source in an exterior half-space of a film stack (above or below it) lost the power it couples
into the stack's guided modes: the transverse-resonance search ran at the source plane, where the
source side has no interface, and found no poles. Total rates near lossless guides were low (by 20%,
30 nm above 200 nm of TiO2 on glass) while the solve reported convergence; lossy stacks, and sources
inside a finite layer, were unaffected. The modes are now found inside the stack. smuthi and the
lossless limit of an absorbing guide confirm it
([benchmarks/EMITTER_REFERENCES.md](https://github.com/multilayerapp/PyStratify/blob/main/benchmarks/EMITTER_REFERENCES.md)).

## 0.10.0 — focused illumination

A fourth source for all three geometries: a beam focused by an aplanatic objective, through an annulus (a
Cassegrain) or a disc, as in FT-IR microspectroscopy. What it computes, and how it is checked:
[docs/GUIDE.md, *Focused illumination*](https://github.com/multilayerapp/PyStratify/blob/main/docs/GUIDE.md#focused-illumination).

## 0.9.0 — films, cylinders and spheres unified

`solve_problem(Problem(...))` chooses the geometry's modal basis and uses one response core for films, cylinders and
spheres, under plane waves and electric and magnetic point dipoles:
[docs/GUIDE.md, *Films, cylinders and spheres*](https://github.com/multilayerapp/PyStratify/blob/main/docs/GUIDE.md#films-cylinders-and-spheres-one-problem-description).
