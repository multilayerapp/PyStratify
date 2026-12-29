"""Shared source normalization, efficiencies and observable assembly."""

from dataclasses import replace

import numpy as np

from .problem import FocusedBeam, PlaneWave, PointDipole


def orientation_average(values, geometry):
    values = np.asarray(values)
    isotropic = values.mean(axis=-1) if geometry == "cylinders" else (values[..., 0] + 2 * values[..., 1]) / 3
    return np.concatenate((values, isotropic[..., None]), axis=-1)


def rate_result(total, escape, guided, absorbed, geometry, q0, **diagnostics):
    total, escape, guided, absorbed = (orientation_average(a, geometry) for a in (total, escape, guided, absorbed))
    denominator = 1 - q0 + q0 * total
    with np.errstate(all="ignore"):
        escape_efficiency = np.divide(q0 * escape, denominator, out=np.zeros_like(total), where=denominator != 0)
        photonic_efficiency = np.divide(q0 * (escape + guided), denominator, out=np.zeros_like(total), where=denominator != 0)
        extraction = np.divide(escape, total, out=np.zeros_like(total), where=total != 0)
    names = {"films": ["perpendicular", "parallel", "isotropic"], "spheres": ["radial", "tangential", "isotropic"], "cylinders": ["radial", "azimuthal", "axial", "isotropic"]}[geometry]
    return dict(total=total, escape=escape, guided=guided, absorbed=absorbed,
                eta_escape=escape_efficiency, eta_photonic=photonic_efficiency,
                extraction_fraction=extraction, lifetime_factor=denominator,
                orientations=names, normalization="local homogeneous source medium", diagnostics=diagnostics)


def sphere_center(radii, n, wavelength, dipole):
    from .solver import solve, TM, TE, _side
    from .riccati import log_riccati
    sol = solve(radii, n, wavelength, l_max=1)
    p = TM if dipole == "electric" else TE
    total = 1 + np.exp(sol.log_s[p, 0, 0, 0]).real
    reference = (sol.n[0, 0] * sol.mu[0, 0] / (sol.n[0, -1] * sol.mu[0, -1])).real
    radiative = reference * abs(np.exp(-sol.log_b_out[p, 0, 0, 0])) ** 2
    absorbed = 0.0
    free_flux = (sol.n[0, 0] / sol.mu[0, 0]).real / abs(sol.k[0, 0]) ** 2
    for j in range(sol.n_shells):
        if sol.n[0, j].imag == 0:
            continue
        fluxes = []
        for radius in (0 if j == 0 else radii[j - 1], radii[j]):
            if radius == 0:
                fluxes.append(0.0)
                continue
            x = np.array([sol.k[0, j] * radius])
            lp, lx, _, _, d1, d3 = _side(x, *log_riccati(x, 2), np.array([1]))
            lb = sol.log_b_out[p, j, 0, 0] - sol.log_b_out[p, 0, 0, 0]
            la = lb + sol.log_s[p, j, 0, 0]
            regular, outgoing = np.exp(la + lp[0, 0]), np.exp(lb + lx[0, 0])
            value, derivative = regular + outgoing, regular * d1[0, 0] + outgoing * d3[0, 0]
            y = sol.n[0, j] / sol.mu[0, j]
            flux = np.real(-1j * np.conj(y) * derivative * np.conj(value)) if p == TM else np.real(1j * np.conj(y) * value * np.conj(derivative))
            fluxes.append(flux / abs(sol.k[0, j]) ** 2 / free_flux)
        absorbed += fluxes[0] - fluxes[1]
    return np.full(2, total), np.full(2, radiative), np.full(2, absorbed)


def solve_focused(problem, outputs=("rates",), *, points=None, reference=None):
    """One wavelength of a focused beam (:mod:`pystratify.focused`): the powers as fractions of
    the beam's power and, with ``"field"`` in ``outputs``, the near field at ``points``.
    Films take their reference stack as a :class:`Problem` ``reference`` (achiral: its ``kappa`` is not read).
    ``problem.kappa`` passes to the ``focused_*`` functions as their ``kappa``; the near field of a chiral
    sample is refused."""
    from . import focused

    geometry, beam, n, d, wavelength = problem.geometry, problem.source, problem.n, problem.dimensions, problem.wavelength
    if "field" in outputs:
        if points is None:
            raise ValueError("a near field needs points")
        if problem.kappa is not None:
            raise ValueError("near fields of chiral samples under a focused beam are not built")
    if geometry == "films":
        stack = None
        if reference is not None:
            if reference.geometry != "films":
                raise ValueError("a film's reference is a film problem")
            stack = (reference.n, reference.dimensions, reference.coherence)
        result = focused.focused_films(n, d, wavelength, beam, problem.coherence, stack, kappa=problem.kappa,
                                       tolerance=problem.tolerance, max_evaluations=problem.max_evaluations)
    elif geometry == "spheres":
        result = focused.focused_spheres(d, n, wavelength, beam, l_max=problem.order, kappa=problem.kappa)
    else:
        result = focused.focused_cylinders(d, n, wavelength, beam, m_max=problem.order, kappa=problem.kappa,
                                           tolerance=problem.tolerance, max_evaluations=problem.max_evaluations)
    def scalar(v):
        return v[0] if np.ndim(v) else v

    out = dict(detected=scalar(result.detected), reference=scalar(result.reference),
               apparent_absorbance=scalar(result.apparent_absorbance),
               **{k: v[0] for k, v in result.values.items()},
               multipoles={k: (v if k == "orders" else v[0]) for k, v in result.multipoles.items()},
               by_polarization={p: {k: v[0] for k, v in values.items()} for p, values in result.by_polarization.items()},
               diagnostics={k: v[0] for k, v in result.diagnostics.items()})
    if "field" in outputs:
        function = dict(films=focused.focused_field_films, spheres=focused.focused_field_spheres,
                        cylinders=focused.focused_field_cylinders)[geometry]
        out["field"] = function(*((n, d) if geometry == "films" else (d, n)), wavelength, beam, points)
    return out


def solve_problem(problem, outputs=("rates",), *, theta=None, phi=0, points=None, reference=None):
    """Solve one wavelength of a :class:`~pystratify.Problem` and return a dict.

    Angles are in radians and all lengths share the caller's unit.

    **Plane wave.** Films: ``reflectance``, ``transmittance``, ``absorptance``. Cylinders: the entries of
    :func:`~pystratify.cross_widths`, and ``pattern`` at the azimuths ``theta`` if given
    (:func:`~pystratify.cylinder_pattern`). Spheres: ``cross_sections``, a :class:`~pystratify.CrossSections`.
    ``solution`` is the geometry's own solution, from which its functions compute fields and patterns; for films, a dict
    with one solution of :mod:`pystratify.planar` per linear polarization.

    **Point dipole.** ``total``, ``escape`` (radiated), ``guided`` and ``absorbed`` are decay rates divided by the total
    rate of the same dipole in its own homogeneous medium. Each is an array over the orientations named in
    ``orientations``: perpendicular, parallel and isotropic in films; radial, azimuthal, axial and isotropic in cylinders;
    radial, tangential and isotropic in spheres. ``eta_escape`` and ``eta_photonic`` (escape plus guided) are quantum
    efficiencies with the intrinsic quantum yield q0, ``extraction_fraction`` is escape / total, and ``lifetime_factor``
    is 1 - q0 + q0 total. ``diagnostics`` holds ``converged``, the error estimates and the energy balance: check
    ``converged`` before using a rate. With ``"pattern"`` in ``outputs``, ``pattern`` is the radiated power per solid angle
    in the directions ``theta`` (from the outward normal in films, from +z otherwise) and ``phi``, on the scale of the
    rates.

    **Focused beam.** A :class:`~pystratify.FocusedBeam` goes to :func:`~pystratify.solve_focused`, with ``reference``
    the reference stack of a film; with ``"field"`` in ``outputs`` it returns the near field at ``points``.

    A chiral problem (``problem.kappa``) or a circular plane wave (``"left"``, ``"right"``) goes
    to the chiral solvers, :func:`~pystratify.solve_chiral_films`, :func:`~pystratify.solve_chiral`
    and :func:`~pystratify.solve_chiral_cylinder`: the geometry's powers or cross sections (widths)
    are those of the requested polarization (unpolarized: the mean of the two helicities, equal to
    that of any two orthogonal polarizations), and ``helicity`` holds them for ``"left"`` (helicity
    +1) and ``"right"`` (helicity -1), with ``circular_dichroism``, left minus right (films also
    give the decadic -log10 of the left-to-right ratio in transmission and reflection). Every key of
    the achiral result stays: an achiral film or sphere under a circular plane wave returns its
    achiral result (``solution`` the achiral solver's; equal helicities) with these added; a chiral
    one, or any cylinder, has the chiral solver's ``solution``.

    A problem with :class:`~pystratify.Medium` regions or ``sheets`` returns the same powers and the helicity pair, with
    ``solution`` an :class:`~pystratify.AnisotropicFilmSolution`, :class:`~pystratify.AnisotropicCylinderSolution` or
    :class:`~pystratify.AnisotropicSphereSolution`. For a point source beside Medium or chiral regions, ``solution``
    is its :class:`~pystratify.DipoleFilmRates` or :class:`~pystratify.DipoleRadialRates` (every orientation, and
    chiral sources), and a film's ``parallel`` is the mean over the directions in the plane.
    """
    geometry, source, n, d, wavelength = problem.geometry, problem.source, problem.n, problem.dimensions, problem.wavelength
    if getattr(problem, "hydrodynamic", None):
        return _solve_nonlocal(problem, outputs, theta=theta, phi=phi)
    if isinstance(source, FocusedBeam):
        return solve_focused(problem, outputs, points=points, reference=reference)
    if isinstance(source, PlaneWave) and (problem.media or problem.sheets):
        return _anisotropic_plane_wave(problem, theta)
    if isinstance(source, PlaneWave) and (problem.kappa is not None or source.polarization in _CIRCULAR):
        return _chiral_plane_wave(problem, theta)
    if isinstance(source, PlaneWave):
        if geometry == "films":
            from .planar import coh_tmm, layered_response
            angle = 0 if source.angle is None else source.angle
            pols = ("s", "p") if source.polarization == "unpolarized" else (source.polarization,)
            if problem.coherence is not None and "i" in problem.coherence[1:-1]:
                solutions = {p: layered_response(p, n, d, problem.coherence, angle, wavelength) for p in pols}
            else:
                solutions = {p:coh_tmm(p, n, d, angle, wavelength) for p in pols}
            R, T = np.mean([s["R"] for s in solutions.values()]), np.mean([s["T"] for s in solutions.values()])
            return dict(solution=solutions, reflectance=R, transmittance=T, absorptance=1-R-T)
        if geometry == "spheres":
            from .solver import solve
            from .farfield import cross_sections
            solution = solve(d, n, wavelength, l_max=problem.order)
            return dict(solution=solution, cross_sections=cross_sections(solution))
        from .cylindrical import solve_cylinder, cross_widths, cylinder_pattern
        angle = np.pi / 2 if source.angle is None else source.angle
        solution = solve_cylinder(d, n, wavelength, beta=2*np.pi*n[-1].real/wavelength*np.cos(angle), m_max=problem.order)
        result = dict(solution=solution, **cross_widths(solution, source.polarization))
        if theta is not None:
            result["pattern"] = cylinder_pattern(solution, theta, source.polarization)
        return result
    if not isinstance(source, PointDipole):
        raise ValueError("source must be PlaneWave or PointDipole")
    if geometry == "films" and source.layer is None:
        raise ValueError("planar source needs its region index")
    if problem.media or problem.sheets or problem.kappa is not None:
        return _anisotropic_source(problem, outputs, theta, phi)
    model, upper, lower = None, None, None
    if geometry == "films":
        from .planar_emission import FilmSource
        model = FilmSource(n, d, wavelength, source.layer, source.position, source.dipole_type)
        r = model.rates(problem.tolerance, problem.max_evaluations)
        total, escape, guided, absorbed = r.total, r.escape, r.guided, r.absorbed
        upper, lower = r.upper, r.lower
        diagnostics = dict(converged=r.converged, integration_error=r.error, evaluations=r.evaluations, balance_error=r.balance_error, poles=r.poles)
    elif geometry == "cylinders":
        from .cylinder_emission import CylinderSource
        model = CylinderSource(d, n, wavelength, source.position, source.dipole_type, problem.order, problem.tolerance)
        r = model.rates(problem.tolerance, problem.max_evaluations)
        total, escape, guided, absorbed = r.total, r.escape, r.guided, r.absorbed
        diagnostics = dict(converged=r.converged, integration_error=r.error, evaluations=r.evaluations, orders=r.orders, balance_error=r.balance_error, poles=r.poles, grazing_error=r.grazing_error)
    else:
        from .decay import decay_rates
        layer = int(np.searchsorted(d, source.position))
        if source.position < 0 or any(n[j].imag != 0 or n[j].real <= 0 for j in (layer, len(n)-1)):
            raise ValueError("source radius is nonnegative and source/exterior must be lossless")
        if source.position == 0:
            total, escape, absorbed = sphere_center(d, n, wavelength, source.dipole_type)
            diagnostics = dict(converged=True, orders=1, balance_error=abs(total-escape-absorbed)/np.maximum(1,abs(total)))
        else:
            r = decay_rates(d, n, wavelength, source.position, dipole=source.dipole_type, normalization="shell", tol=problem.tolerance, l_max=problem.order, l_cap=1500, warn=False)
            total, escape, absorbed = r.total[0], r.radiative[0], r.nonradiative[0]
            diagnostics = dict(converged=bool(r.converged[0]), orders=int(r.orders_used[0]), balance_error=r.balance_error[0])
        guided = np.zeros(2)
        diagnostics["converged"] = diagnostics["converged"] and np.max(diagnostics["balance_error"]) <= problem.tolerance
    result = rate_result(total, escape, guided, absorbed, geometry, source.intrinsic_quantum_yield, **diagnostics)
    if upper is not None:
        result.update(upper=orientation_average(upper, geometry), lower=orientation_average(lower, geometry))
    if "pattern" in outputs and theta is not None:
        if model is not None:
            raw = model.pattern(theta, phi)
            result["pattern"] = orientation_average(raw, geometry)
            if geometry == "films":
                perpendicular_y = model.pattern(theta, np.asarray(phi) + np.pi / 2)[..., 1]
                result["pattern"][..., -1] = (raw[..., 0] + raw[..., 1] + perpendicular_y) / 3
        elif source.position == 0:
            theta, phi = np.broadcast_arrays(theta, phi)
            raw = np.stack((np.sin(theta)**2, 1-np.sin(theta)**2*np.cos(phi)**2), axis=-1) * (3/(8*np.pi)) * escape
            result["pattern"] = orientation_average(raw, geometry)
            result["pattern"][..., -1] = result["escape"][-1] / (4 * np.pi)
        else:
            from .emission import dipole_far_field
            raw = []
            for moment in ([0,0,1], [1,0,0]):
                p = dipole_far_field(d, n, wavelength, [0,0,source.position], moment, theta, phi, dipole=source.dipole_type, l_max=problem.order, tol=problem.tolerance)
                if source.dipole_type == "electric":
                    reference_ratio = n[-1].real/n[layer].real
                else:
                    reference_ratio = (n[-1].real/n[layer].real)**3
                raw.append(p.power_density * reference_ratio)
            # The isotropic pattern needs both tangential axes before averaging.
            p_y = dipole_far_field(d, n, wavelength, [0,0,source.position], [0,1,0], theta, phi, dipole=source.dipole_type, l_max=problem.order, tol=problem.tolerance)
            isotropic = (raw[0] + raw[1] + p_y.power_density * reference_ratio) / 3
            result["pattern"] = np.stack((raw[0], raw[1], isotropic), axis=-1)
    return result


_CIRCULAR = {"left": 0, "right": 1}


def _pick(values, polarization):
    """The value of a (left, right) pair for the requested polarization: one helicity, or their mean."""
    index = _CIRCULAR.get(polarization)
    return values[index] if index is not None else 0.5 * (values[0] + values[1])


def _film_powers(sol, polarization):
    """The result of :func:`solve_problem` from a film solution with (p, s) and helicity matrices."""
    R_h, T_h = sol.R, sol.T
    if polarization in ("s", "p"):
        index = 0 if polarization == "p" else 1
        R, T = sol.R_ps[index], sol.T_ps[index]
    else:
        R, T = _pick(R_h, polarization), _pick(T_h, polarization)
    helicity = {name: dict(reflectance=float(R_h[c]), transmittance=float(T_h[c]),
                           absorptance=float(1 - R_h[c] - T_h[c])) for name, c in _CIRCULAR.items()}
    return dict(solution=sol, reflectance=float(R), transmittance=float(T), absorptance=float(1 - R - T),
                helicity=helicity,
                circular_dichroism=dict(absorptance=float(sol.delta_A), transmission=float(sol.cd_transmission),
                                        reflection=float(sol.cd_reflection)))


def _sphere_powers(sol, polarization):
    """As :func:`_film_powers` for a sphere's solution: cross sections."""
    from .farfield import helicity_cross_sections
    h = helicity_cross_sections(sol)
    values = dict(extinction=h.ext[0], scattering=h.sca[0], absorption=h.abs[0])
    helicity = {name: {k: float(v[c]) for k, v in values.items()} for name, c in _CIRCULAR.items()}
    return dict(solution=sol, helicity_cross_sections=h,
                **{k: float(_pick(v, polarization)) for k, v in values.items()}, helicity=helicity,
                circular_dichroism=dict(extinction=float(h.cd_ext[0]), scattering=float(h.cd_sca[0]),
                                        absorption=float(h.cd_abs[0])))


def _cylinder_powers(sol, polarization, theta):
    """As :func:`_film_powers` for a cylinder's solution: cross widths, and the pattern at ``theta``."""
    from .chiral_cylinder import INCIDENT, helicity_cross_widths
    from .cylindrical import cross_widths, cylinder_pattern
    h = helicity_cross_widths(sol)
    helicity = dict(left=h["+"], right=h["-"])
    widths = helicity[polarization] if polarization in _CIRCULAR else cross_widths(sol, polarization)
    result = dict(solution=sol, **widths, helicity=helicity, circular_dichroism=h["circular_dichroism"])
    if theta is not None:
        incident = INCIDENT.get({"left": "helicity+", "right": "helicity-"}.get(polarization))
        result["pattern"] = cylinder_pattern(sol, theta, polarization, incident=incident)
    return result


def _axial_wavenumber(problem, host):
    angle = np.pi / 2 if problem.source.angle is None else problem.source.angle
    return 2 * np.pi * host.real / problem.wavelength * np.cos(angle)


def _regions(problem):
    from .anisotropic import Medium
    regions = [(problem.media or {}).get(j, v) for j, v in enumerate(problem.n)]
    if problem.kappa is not None:
        regions = [Medium.isotropic(n, kappa=k) if k != 0 else n for n, k in zip(regions, problem.kappa)]
    return regions


def _anisotropic_plane_wave(problem, theta=None):
    from .anisotropic import _as_medium, solve_anisotropic_films
    from .anisotropic_radial import solve_anisotropic_cylinder, solve_anisotropic_sphere
    source, media, d, window = problem.source, _regions(problem), problem.dimensions, None
    sheets = problem.sheets
    if problem.geometry == "spheres":
        return _sphere_powers(solve_anisotropic_sphere(d, media, problem.wavelength, l_max=problem.order, sheets=sheets),
                              source.polarization)
    if problem.geometry == "cylinders":
        beta = _axial_wavenumber(problem, _as_medium(media[-1]).index)
        sol = solve_anisotropic_cylinder(d, media, problem.wavelength, beta=beta, m_max=problem.order, sheets=sheets)
        return _cylinder_powers(sol, source.polarization, theta)
    if problem.coherence is not None and "i" in problem.coherence[1:-1]:
        window = float(d[-2]), complex(_as_medium(media[-1]).index)
        media, d = media[:-1], np.concatenate((d[:-2], [np.inf]))
    sol = solve_anisotropic_films(media, d, problem.wavelength, 0.0 if source.angle is None else source.angle,
                                  source.azimuth, sheets=sheets, window=window)
    return _film_powers(sol, source.polarization)


def _anisotropic_source(problem, outputs, theta, phi):
    source, geometry, d, wavelength = problem.source, problem.geometry, problem.dimensions, problem.wavelength
    if geometry == "films":
        from .anisotropic_emission import AnisotropicFilmSource
        model = AnisotropicFilmSource(_regions(problem), d, wavelength, source.layer, source.position, problem.sheets)
    else:
        from . import radial_emission as r
        kind = r.AnisotropicCylinderSource if geometry == "cylinders" else r.AnisotropicSphereSource
        model = kind(d, _regions(problem), wavelength, source.position, problem.order, problem.sheets)
    r = model.rates(problem.tolerance) if geometry == "spheres" else model.rates(problem.tolerance, problem.max_evaluations)
    moments = [(e, np.zeros(3)) if source.dipole_type == "electric" else (np.zeros(3), e) for e in np.eye(3)]

    def oriented(x, y, z):
        """The orientations of :func:`rate_result`; the pattern of a tangential dipole on a sphere is that of x."""
        if geometry == "cylinders":
            return np.stack((x, y, z), -1)
        return np.stack((z, (x + y) / 2 if geometry == "films" else x), -1)

    def channel(name):
        return oriented(*(np.asarray(r.rate(*s, name)) for s in moments))
    diagnostics = dict(converged=r.converged, integration_error=r.error, evaluations=r.evaluations, balance_error=r.balance_error)
    diagnostics.update(dict(azimuths=r.azimuths) if geometry == "films" else dict(orders=r.orders))
    result = rate_result(*(channel(c) for c in ("total", "escape", "guided", "absorbed")), geometry,
                         source.intrinsic_quantum_yield, **diagnostics)
    result["solution"] = r
    if geometry == "films":
        result.update({c: orientation_average(channel(c), geometry) for c in ("upper", "lower")})
    if "pattern" in outputs and theta is not None:
        parts = [model.pattern(theta, phi, *s) for s in moments]
        if geometry == "films":
            parts = [p.sum(-1) for p in parts]
        result["pattern"] = np.concatenate((oriented(*parts), (sum(parts) / 3)[..., None]), -1)
    return result


def _chiral_plane_wave(problem, theta=None):
    """A plane wave on a chiral problem, or a circular plane wave on any problem: see :func:`solve_problem`."""
    geometry, source, n, d, wavelength = problem.geometry, problem.source, problem.n, problem.dimensions, problem.wavelength
    kappa = np.zeros_like(n) if problem.kappa is None else problem.kappa
    polarization = source.polarization
    if geometry == "films":
        if problem.kappa is None:
            # an achiral stack does not mix p and s: either helicity sees the unpolarized mean of the two, through
            # the coherence column as given
            result = solve_problem(replace(problem, source=replace(source, polarization="unpolarized")))
            pair = {k: float(result[k]) for k in ("reflectance", "transmittance", "absorptance")}
            return dict(result, **pair, helicity=dict(left=dict(pair), right=dict(pair)),
                        circular_dichroism=dict(absorptance=0.0, transmission=0.0, reflection=0.0))
        from .chiral_planar import _window_args, _window_index, solve_chiral_films
        *stack, window = _window_args(n, kappa, d, _window_index(kappa, problem.coherence))
        angle = 0.0 if source.angle is None else source.angle
        return _film_powers(solve_chiral_films(*stack, wavelength, angle, window=window), polarization)
    if geometry == "spheres":
        from .chiral import solve_chiral
        from .farfield import cross_sections
        from .solver import solve
        sol = (solve(d, n, wavelength, l_max=problem.order) if problem.kappa is None
               else solve_chiral(d, n, kappa, wavelength, l_max=problem.order))
        achiral = {} if problem.kappa is not None else dict(cross_sections=cross_sections(sol))
        return dict(_sphere_powers(sol, polarization), **achiral)
    from .chiral_cylinder import solve_chiral_cylinder
    sol = solve_chiral_cylinder(d, n, kappa, wavelength, beta=_axial_wavenumber(problem, n[-1]), m_max=problem.order)
    return _cylinder_powers(sol, polarization, theta)


def _solve_nonlocal(problem, outputs=("rates",), *, theta=None, phi=0):
    """:func:`solve_problem` with hydrodynamic regions (``problem.hydrodynamic``): the same outputs
    from the nonlocal solvers (:mod:`pystratify.nonlocal_sweep`)."""
    geometry, source, n, d, wavelength = problem.geometry, problem.source, problem.n, problem.dimensions, problem.wavelength
    hydro = problem.hydrodynamic
    contact = problem.contact
    if isinstance(source, PlaneWave):
        if geometry == "films":
            from .nonlocal_film import solve_nonlocal_film
            angle = 0 if source.angle is None else source.angle
            result = solve_nonlocal_film(n, d, wavelength, hydro, angle, contact)
            if source.polarization == "p":
                R, T = result["R_p"], result["T_p"]
            elif source.polarization == "s":
                R, T = result["R_s"], result["T_s"]
            else:
                R, T = result["reflectance"], result["transmittance"]
            return dict(solution=result, reflectance=R, transmittance=T, absorptance=1 - R - T)
        if geometry == "spheres":
            from .farfield import cross_sections
            from .nonlocal_sphere import solve_nonlocal_sphere
            solution = solve_nonlocal_sphere(d, n, wavelength, hydro, l_max=problem.order, contact=contact).solution
            return dict(solution=solution, cross_sections=cross_sections(solution))
        from .cylindrical import cross_widths, cylinder_pattern
        from .nonlocal_cylinder import solve_nonlocal_cylinder
        angle = np.pi / 2 if source.angle is None else source.angle
        solution = solve_nonlocal_cylinder(d, n, wavelength, hydro, beta=2 * np.pi * n[-1].real / wavelength * np.cos(angle),
                                           m_max=problem.order, contact=contact)
        result = dict(solution=solution, **cross_widths(solution, source.polarization))
        if theta is not None:
            result["pattern"] = cylinder_pattern(solution, theta, source.polarization)
        return result
    if not isinstance(source, PointDipole):
        raise ValueError("source must be PlaneWave or PointDipole")
    model, upper, lower = None, None, None
    if geometry == "films":
        from .nonlocal_sources import NonlocalFilmSource
        if source.layer is None:
            raise ValueError("planar source needs its region index")
        model = NonlocalFilmSource(n, d, wavelength, source.layer, source.position, source.dipole_type, hydro, contact)
        r = model.rates(problem.tolerance, problem.max_evaluations)
        total, escape, guided, absorbed = r.total, r.escape, r.guided, r.absorbed
        upper, lower = r.upper, r.lower
        diagnostics = dict(converged=r.converged, integration_error=r.error, evaluations=r.evaluations,
                           balance_error=r.balance_error, poles=r.poles)
    elif geometry == "cylinders":
        from .nonlocal_sources import NonlocalCylinderSource
        model = NonlocalCylinderSource(d, n, wavelength, source.position, source.dipole_type, problem.order,
                                       problem.tolerance, hydro, contact)
        r = model.rates(problem.tolerance, problem.max_evaluations)
        total, escape, guided, absorbed = r.total, r.escape, r.guided, r.absorbed
        diagnostics = dict(converged=r.converged, integration_error=r.error, evaluations=r.evaluations, orders=r.orders,
                           balance_error=r.balance_error, poles=r.poles, grazing_error=r.grazing_error)
    else:
        from .nonlocal_sphere import nonlocal_sphere_rates
        layer = int(np.searchsorted(d, source.position))
        if source.position < 0 or any(n[j].imag != 0 or n[j].real <= 0 for j in (layer, len(n) - 1)):
            raise ValueError("source radius is nonnegative and source/exterior must be lossless")
        r = nonlocal_sphere_rates(d, n, wavelength, hydro, source.position, dipole=source.dipole_type,
                                  l_max=problem.order, tol=problem.tolerance, contact=contact)
        total, escape, absorbed = r.total, r.radiative, r.absorbed
        guided = np.zeros(2)
        diagnostics = dict(converged=bool(r.converged and np.max(r.balance_error) <= problem.tolerance), orders=r.orders,
                           balance_error=r.balance_error, absorbed_by_region=r.absorbed_by_region)
    result = rate_result(total, escape, guided, absorbed, geometry, source.intrinsic_quantum_yield, **diagnostics)
    if upper is not None:
        result.update(upper=orientation_average(upper, geometry), lower=orientation_average(lower, geometry))
    if "pattern" in outputs and theta is not None:
        if model is None:
            raise NotImplementedError("emission patterns of spheres with hydrodynamic shells are not available yet")
        raw = model.pattern(theta, phi)
        result["pattern"] = orientation_average(raw, geometry)
        if geometry == "films":
            perpendicular_y = model.pattern(theta, np.asarray(phi) + np.pi / 2)[..., 1]
            result["pattern"][..., -1] = (raw[..., 0] + raw[..., 1] + perpendicular_y) / 3
    return result
