# Tests

```bash
pip install -e ".[test]"
pytest
```

In parallel, as CI runs it: `pip install pytest-xdist`, then `pytest -n 4 --dist loadfile` (whole files per worker, so
a file's shared fixtures are built once) with `OPENBLAS_NUM_THREADS=1`.

* `test_stable.py`: the stable film kernel (`pystratify.stable`) through `benchmarks/stable_checks.py`: against
  `planar.coh_tmm` (random, lossy, beyond-critical, gridded, 400- and 8192-layer stacks), repeat groups and detected
  periods against the literal stack, 131072 layers finite and fast, uniaxial layers and layers at their own
  critical angle against a matrix-exponential integration of Maxwell's equations, the PEC and Bloch exits against
  closed forms and limits, the harvester's numbers (`stable_fixtures.json`, written by
  `benchmarks/stable_fixtures.py`), the refusals; and `benchmarks/byrnes_tmm.py` (lineage: `planar` and `stable`
  against Byrnes's `tmm` 0.2.0; skipped unless `tmm` is installed).
* `test_planar_fields.py`: `position_resolved`'s H and `inc_field` through `benchmarks/planar_field_checks.py`: H against
  Maxwell's equations (Poynting flux, tangential E and H, normal B and D) on random stacks, magnetic ones included;
  the incoherent slab in closed form; `inc_field` against a band-averaged coherent field (lossless and absorbing
  slabs, s and p, 0 and 45 deg, coherent films on a thick slab); a coherent stack routed through `inc_tmm`; and
  `inc_field`'s array depths and refusals (evanescent incoherent layer, critical-angle coherent layer).
* `test_planar_api_oracles.py`: `psi_delta` and H against the multilayer.app API code they replace, frozen verbatim
  in `tests/oracles/multilayer_api_ef9c946.py` (3000 and 2000 random stacks; the null rule at its floor; `ellips`
  at Brewster and with `mu_list`).
* `test_planar_emission_references.py`: film emitter rates (electric and magnetic, perpendicular and
  parallel) against the Sommerfeld reference of `benchmarks/emitter_references.py`, itself checked
  against the image dipole at a perfect mirror; sources outside lossless guides against the lossless
  limit and smuthi (the latter skipped unless smuthi is installed); leaky and weakly damped modes (a
  guide on a buffer over a high-index substrate, a guide with an absorbing skin) against the reference,
  the deformed contour of `AnisotropicFilmSource`, the lossless guide and smuthi; sources in layers where the
  guided modes are evanescent (the low-index layers of a Bragg stack, a spacer beside a guide, two guides far
  apart) against the same contour and smuthi; `round_trips` against `half`; identical guides, whose modes pair
  up closer than any grid, against the contour and, with weakly absorbing cores, against the lossless ones; the
  mode count against the search on a grid; the characteristic function at the modes; a weakly absorbing layer's
  own branch point against the contour.
* `test_gdm_spheres.py`: pyGDM2's volume dipoles within a few percent of PyStratify for dielectric
  spheres (skipped unless the `benchmarks` extra is installed).
* `test_mie_codes.py`: spheres against scattnlay and treams (skipped unless the `benchmarks` extra is
  installed; the CI job `benchmarks` installs it).
* `test_mnpbem_spheres.py`: MNPBEM's boundary elements approach PyStratify's sphere cross sections and
  decay rates as the mesh is refined (skipped unless GNU Octave is installed).
* `test_planar_codes.py`: the planar solver, its fields and its guided modes against PyMoosh, pyElli
  and the slab dispersion relation (skipped unless the
  `benchmarks` extra is installed; the CI job `benchmarks` installs it).
* `test_dispersion.py`: every dispersion model: closed-form real parts (Tauc-Lorentz, Gaussian, Lorentz)
  against a numerical Kramers–Kronig transform, Cody-Lorentz against QUADPACK's Cauchy-weight principal
  value, glass-catalogue Sellmeier and Cauchy values, the two Drude forms against each other, Bruggeman on
  its passive root (residual 1e-13) and both mixtures' limits; pyElli's dispersions when the `benchmarks`
  extra is installed.
* `test_ellipsometry.py`: Ψ/Δ against `planar.coh_tmm` in the instrument convention; backside reflection
  against `planar.inc_tmm` (intensities) and an explicit phase average of coherent solves (the s–p cross
  term); the Woollam and SENTECH readers; fits of synthetic data (noisy, MSE ≈ 1 with honest errors; a
  Tauc-Lorentz film with roughness; a depolarising film on glass; point-by-point n, k) and of a real RC2
  scan; pyElli + lmfit when the `benchmarks` extra is installed.
* `test_api_contract.py`: every name in `__all__` has exactly one place in `docs/API.md`
  (frozen, provisional, legacy or internal).
* `test_capabilities.py`: every mark of the README's capabilities tables, one small calculation or refusal per cell
* `test_polarization_names.py`: a polarization name of another geometry is refused, never answered with another result
* `test_reference_docs.py`: `docs/REFERENCE.md` is what the docstrings say, and every public name has one
* `test_timings_tables.py`: every row of the timing tables in the README and `docs/NUMERICS.md` quotes the median that
  `benchmarks/timings.py` recorded in `benchmarks/TIMINGS.md`, under an intro naming that run's date (nothing is timed).
* `test_focused.py`: focused illumination ([docs/GUIDE.md](https://github.com/multilayerapp/PyStratify/blob/main/docs/GUIDE.md#focused-illumination)): every semi-analytic form against plane-wave
  superpositions through the existing engines, energy balance, limits, Köhler and Parseval.
* `test_normalized.py`: the normalized formulation (`normalized.py`: ψ'/ψ, ψξ and normalized j̄ only,
  reflection ratios swept outwards and inwards) against the solver, extended precision and the
  unnormalized formulas, including emitters and interfaces at real zeros of ψ_l, the small real
  part Re ψξ = ψ² and strongly amplifying shells.
* `test_routes.py`: the normalized route of `decay_rates` and `emission_rates` against the
  logarithmic one for every source (dipoles, chiral p ∥ m, general p + m, all electric- and
  magnetic-quadrupole components, orientation averages), energy conservation 1 to 0.05 nm from
  lossless interfaces, the absorbed power 1 to 0.05 nm from a gold shell (the accuracy
  `docs/NUMERICS.md` states), the energy-balance flag of the logarithmic route, the shift of a chiral
  emitter as the weighted sum of its electric and magnetic shifts, and the magnetic quadrupole by
  duality (a dual multilayer gives it the rates of the electric one).
* `test_shift.py`: the per-order Green's forms of `normalized_terms` and the frequency shift
  against mpmath transfer matrices (`references.layered_green_forms`, `layered_green_sums`),
  the quasi-static limit −Re r/(2 Im r) of the shift near gold, the automatic truncation
  (which includes the reactive tail the shift needs) and the vectorized emitter side.
* `test_riccati.py`: special functions against mpmath in every regime of [docs/NUMERICS.md](https://github.com/multilayerapp/PyStratify/blob/main/docs/NUMERICS.md), and the
  Wronskian for |x| up to 8·10⁴.
* `test_solver.py`: coefficients against 60-digit transfer matrices (including a 1-nm film,
  index-matched layers and a gain shell), the interface conditions at every order up to 400,
  batching, 50 shells, x = 1000, Im x ≈ 700, and BHMIE at x = 20000.
* `test_physics.py`: textbook Mie (SciPy's spherical Bessel functions), the Bohren–Huffman
  reference case, the optical theorem, energy conservation of lossless multilayers, passivity,
  the Rayleigh limit, plane-wave limits, field continuity and convergence far from the
  particle, quadrature, decay rates against the mpmath Mie sums of Majic & Le Ru and, for
  emitters inside and outside metal shells, against high-precision transfer matrices, closed-form
  against quadrature Ohmic loss, magnetic-dipole rates against transfer matrices (including
  μ ≠ 1 and magnetically lossy shells), and energy conservation of decay rates for electric and
  magnetic dipoles, up to 17000 orders. Partial-wave selections of the near field, the far field
  and the energy add up to the whole, and an electric dipole alone has the dipole's pattern.
* `test_farfield.py`: the amplitude matrix against textbook Mie with independently computed
  angular functions, the pattern as the far-zone limit of the near field (residual falling as
  1/kr), Bohren & Huffman's backscattering value, Mueller-matrix identities, directivity and
  dσ/dΩ integrating to 4π and σ_sca. Dipoles: closed forms in a homogeneous medium for any
  position and complex orientation, reciprocity against the plane-wave near field for emitters
  in the core, in an absorbing shell, in a magnetic shell and in the host (every phase), radiated
  power equal to `decay_rates` to 1e-12, a distant dipole reproducing the plane-wave amplitude of
  a chiral sphere, and helicity conservation of a (p, −ip) source beside a dual chiral particle.
* `test_chiral.py`: 80-digit 4 × 4 transfer matrices (thin Au shell, gain, a 1e-6 chirality
  contrast, l up to 160), treams, κ = 0 against the achiral solver, energy conservation of
  lossless chiral multilayers, reciprocity (symmetric TM–TE block), mirror symmetry (κ → −κ
  exchanges the helicities), helicity conservation of dual particles, and a chiral core behind
  2 µm of metal, the published small-sphere polarisabilities, a chiral metal with Re(n − κ) < 0.
* `test_emitters.py`: emitters inside chiral particles against the achiral solver (κ → 0), the
  Pasteur interface conditions (tangential E and H, D_r = εE_r + iκH_r, B_r = μH_r − iκE_r)
  seen by emitters on either side of every interface, a (q, −iZq) source inside a dual chiral
  particle emitting one helicity only, the free chiral emitter's g_lum in a medium, orientation
  averages against the exact averages over the 24 rotations of the cube and 8 about an axis,
  quadrature of total and helicity-resolved power, and the mirror symmetry of valley excitons
  beside spheres (g_lum = 0 alone, ±g on either side or valley).
* `test_rates.py`: `decay_rates` (κ → 0), the reciprocity far field for lossless chiral
  multilayers (total = radiated, per helicity), energy balance with absorbing chiral, magnetic
  and gold layers down to 0.1 nm from interfaces, mirror symmetry (κ, m) → (−κ, −m), exact
  orientation averages, batches of positions, the free power in a chiral medium, normalisations
  and quantum yield, and Guzatov & Klimov's Eq. 46 for dielectric, lossy, metallic and
  double-negative chiral spheres.
* `test_sheets.py`: explicit films (O(d²) with the out-of-plane term, O(d) without it),
  sheets between chiral layers, the chiral and achiral solvers against each other to l = 400,
  graphene-coated-sphere plasmons against the quasi-static condition, graphene conductivity
  limits, plane-wave absorption = Poynting-flux jump = sheet-loss formula = extinction −
  scattering, emitter energy balance and far fields with sheets.
* `test_quadrupoles.py`: the coupling against 40-digit finite differences, Jackson's free power,
  total = radiated and energy balance with quadrupoles, the dipole-pair limit in amplitude, the
  two far-field routes against each other, pattern quadrature, the icosahedral design, and
  current-loop moments.
* `test_pairs.py`: the two-point Green's dyadic (`green_dyadic`): the multipole series of the free
  field against the closed-form free dyadic, reciprocity, the coinciding limit (decay rates and
  shift), the radial two-point forms in one shell and across a gold shell (transmission chain)
  against mpmath order by order, and the interface conditions approached from either side; `r2` as an
  array of points: each dyadic against that of its point alone (in the source's shell, through an
  interface, by reciprocity, with magnetic shells), one radial computation for the points at one
  radius, the shapes and the refusals.
* `test_feibelman.py`: Feibelman d-parameters against the mesoscopic Mie theory of Gonçalves et
  al. (2020), Eqs. (4a) and (13a); the per-order forms of a nanoshell with d-parameters on both
  surfaces against mpmath matrices built from the boundary conditions; energy balance including
  the surface absorption; the TE response as the sheet σ = ik₀d∥(ε_other − ε_metal).
* `test_chiral_normalized.py`: chiral layers in the normalized formulation: the achiral limit is
  the scalar sweep, the 2 × 2 reflection matrices against 80-digit 4 × 4 transfer matrices, energy
  balance, agreement with the logarithmic route and mirror symmetry for chiral emitters, and
  emitters inside a chiral layer routed to the logarithmic formulation.
* `test_ensemble.py`: shell averages (free space, graded nodes, the d_min⁻² cutoff next to gold,
  the thin-shell limit) and the spectral density J(ω).
* `test_casimir.py`: the Casimir–Polder sums at imaginary frequency against mpmath transfer
  matrices, the non-retarded limit −C₃/d³ next to a large Drude sphere, and the convergence of the
  frequency quadrature.

`pystratify.references` holds the independent references (mpmath Mie decay rates and extinction,
layered-sphere decay rates from transfer matrices, BHMIE); nothing in it shares code with the package.

What runs where: the `tests` workflow (`.github/workflows/tests.yml`) runs `pytest` on Python 3.10 and 3.12 on every
push and pull request, and its `benchmarks` job installs the `benchmarks` extra and runs the comparisons with PyMoosh,
pyElli (with lmfit), scattnlay, treams and pyGDM2 (`test_planar_codes.py`, `test_mie_codes.py`, `test_gdm_spheres.py`,
`test_dispersion.py`, `test_ellipsometry.py`).
Comparisons whose reference needs its own environment (smuthi, Meep, NGSolve, MNPBEM and OpenSANS under Octave, tmmax) skip
there and are rerun with `python benchmarks/verify_all.py` ([benchmarks/README.md](https://github.com/multilayerapp/PyStratify/blob/main/benchmarks/README.md)).
* `test_chiral_planar.py`: `solve_chiral_films` through `benchmarks/chiral_planar_checks.py`: κ = 0 against
  `planar.coh_tmm` (amplitudes and powers, beyond the critical angle, μ ≠ 1) and the incoherent window against
  `layered_response`; the exact normal-incidence circular dichroism of a slab; R₊ = R₋ on a mirror; energy
  conservation, κ → −κ, reciprocity; an independent Berreman-type integration of Maxwell's equations
  (`scipy.linalg.expm`); treams' planar S-matrices (skipped unless the `benchmarks` extra is installed).
* `test_chiral_cylinder.py`: `solve_chiral_cylinder` and `helicity_cross_widths` through
  `benchmarks/chiral_cylinder_checks.py`: κ = 0 against `solve_cylinder`; treams' cylinder T-matrices (skipped
  unless the `benchmarks` extra is installed); a dense boundary-condition system with plain Bessel functions;
  the jump of tangential E and H at every interface; energy conservation; reciprocity, the β → −β and
  κ → −κ relations; the weak-chirality limit; a 50 µm fibre and an opaque shell.
* `test_aperture.py`: a film's detector aperture (`aperture.py`) through `benchmarks/aperture_checks.py`: a brute-force
  image plane (pupil ray sum and 2-D quadrature of the disc or square), the large-aperture limit and a window
  crossed once against the cone average and a single-pass integral, a mirror that re-images the beam,
  `aperture_flux` and `plate_aberration`; `focused_films` and `solve_problem` with an aperture,
  `best_collection_focus`, and the refusals.
* `test_instrument.py`: `pystratify.instrument` through `benchmarks/instrument_checks.py`: the photometric
  artifacts against quadratures and their formulas, the slopes, the FT-IR detector against explicit cosine sums
  and a single line, the tilt factor against `coh_tmm`, the lognormal average against its moments; the oriented
  film's Jones matrix against scipy, an isotropic chiral film against `solve_chiral_films`, the PEM's first-order
  artifact formulas, the turned-over film, a film on a mirror, a cone of rays; the g scaling, and the refusals.
* `test_collimated_beam.py`: `collimated_beam` through `benchmarks/collimated_checks.py`: the beam is the Gaussian-filled
  pupil of NA 6θ₀ and fill 1/6; films against an independent quadrature of plane-wave powers over
  exp(−2u/θ₀²) (transmission, off a metal, a chiral film); a sphere and a cylinder at the waist against
  the plane wave times the peak irradiance; the refusals.
* `test_anisotropic.py`, `test_anisotropic_emission.py`, `test_anisotropic_radial.py`: `Medium` regions in films, cylinders
  and spheres and their point sources, through the benchmark scripts of the same names (`*_checks.py`), with batches,
  refusals and the routes through `solve_problem`.
* `test_interfaces.py`: sheets, Feibelman surfaces, stored energy, level shifts and film Casimir–Polder potentials through
  `benchmarks/interface_checks.py`, and `Problem(sheets=…)`.
* `test_nonlocal_*.py`: hydrodynamic metals against an extended-precision global matrix (`nonlocal_reference.py`), closed
  forms and energy balance; `test_nonlocal_checks.py` against published results, through `benchmarks/nonlocal_checks.py`;
  `test_opensans_nonlocal.py` against OpenSANS (skipped without GNU Octave and a hand download of that code).
  The global-matrix tests of the cylinder are the slowest of the suite.
* `test_problem_kappa.py`: `Problem.kappa` and circular plane waves through `solve_problem`: every route against a
  direct call of the solver it dispatches to (films, with and without an incoherent window; spheres; cylinders,
  widths and pattern; focused beams), an all-zero κ bit for bit against the achiral problem, the exact
  normal-incidence circular dichroism of a film, an achiral sample under left and right waves, the cylinder
  pattern integrated over the azimuth against its scattering width, κ → −κ, and the refusals.
* `test_focused_chiral.py`: `focused_films`, `focused_spheres` and `focused_cylinders` with `kappa`, circular
  pupils and the Gaussian fill, through `benchmarks/focused_chiral_checks.py`: κ = 0 on the new path against the
  plain one; an achiral sample under left and right pupils; brute-force sums over the pupil (films), an S₁..S₄
  superposition and projected beam coefficients (spheres), both signs of s_y solved explicitly (cylinders); the
  narrow-cone limits against the plane-wave helicity cross sections and widths; lossless samples, κ → −κ, the
  Koehler closed forms; treams with an offset focus (skipped unless the `benchmarks` extra is installed); and
  the refusals.
