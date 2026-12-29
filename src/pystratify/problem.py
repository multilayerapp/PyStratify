"""One public problem model for planar, cylindrical and spherical optics."""

from dataclasses import dataclass, field
from typing import Literal

import numpy as np


@dataclass(frozen=True)
class PlaneWave:
    """A plane wave: ``angle`` of incidence (radians; None = normal incidence for films, perpendicular to the axis
    for cylinders) and ``polarization``: ``"unpolarized"``, ``"s"`` or ``"p"`` (films), ``"axial-electric"`` or
    ``"axial-magnetic"`` (cylinders), or circular on any geometry, ``"left"`` (helicity +1) or ``"right"``
    (helicity -1), the helicities of the chiral solvers (``Problem.kappa``). ``azimuth`` (radians): the direction of
    the plane of incidence of a film, from x towards y, which only an anisotropic stack notices."""

    angle: float | None = None
    polarization: str = "unpolarized"
    azimuth: float = 0.0
    kind: str = field(default="plane_wave", init=False)

    def __post_init__(self):
        if self.polarization not in ("unpolarized", "s", "p", "axial-electric", "axial-magnetic", "left", "right"):
            raise ValueError("polarization is unpolarized, s, p, axial-electric, axial-magnetic, left or right")
        if self.angle is not None and (isinstance(self.angle, bool) or not np.isfinite(self.angle)):
            raise ValueError("the angle of incidence is finite (radians), or None")
        if isinstance(self.azimuth, bool) or not np.isfinite(self.azimuth):
            raise ValueError("the azimuth is finite (radians)")


@dataclass(frozen=True)
class PointDipole:
    """A point dipole, an ``"electric"`` or ``"magnetic"`` emitter (``dipole_type``), in a lossless region.

    ``position`` is a length in the unit of the problem. In films it is the depth inside region ``layer`` (required;
    0 is the incident medium): from that region's first interface, and negative in the incident medium, so ``-10`` with
    ``layer=0`` is 10 above the stack. In cylinders and spheres it is the distance from the axis or the centre, which
    fixes the region, and ``layer`` is not needed. ``intrinsic_quantum_yield`` is the emitter's quantum yield in its own
    homogeneous medium; it enters the efficiencies and the lifetime factor, not the rates. The orientations are all
    returned: see :func:`~pystratify.solve_problem`.
    """

    position: float
    dipole_type: Literal["electric", "magnetic"] = "electric"
    layer: int | None = None
    intrinsic_quantum_yield: float = 1.0
    kind: str = field(default="dipole", init=False)

    def __post_init__(self):
        if self.dipole_type not in ("electric", "magnetic") or not np.isfinite(self.position):
            raise ValueError("a finite electric/magnetic point source is required")
        if not 0 <= self.intrinsic_quantum_yield <= 1:
            raise ValueError("intrinsic quantum yield must lie in [0,1]")


@dataclass(frozen=True)
class FocusedBeam:
    """A beam focused by an aplanatic objective with an annular pupil, filled uniformly or by a Gaussian.

    ``na`` is n sin(theta) of the objective in the ambient (films) or host (cylinders,
    spheres) medium and ``obscuration`` that of its central obstruction: 0 is a refractive
    objective, > 0 a Cassegrain. In transmission a condenser of ``collection_na`` and
    ``collection_obscuration`` (both default to the objective's; films: n sin(theta) in the
    exit medium) collects; in film ``"reflection"`` (transflection) the objective collects.
    ``illumination`` is ``"coherent"`` (a focused spot) or ``"kohler"`` (every pupil
    direction an independent plane wave filling a field stop of diameter ``field_stop``).
    ``model`` ``"scalar"`` is the corrected scalar theory of the coherent cylinder and
    sphere spot. ``polarization`` is the pupil's: ``"unpolarized"``, ``"x"`` or ``"y"``
    (a cylinder's axis is y), or circular, ``"left"`` (helicity +1, the pupil Jones vector
    (1, i)/sqrt 2) or ``"right"`` (helicity -1, (1, -i)/sqrt 2); every pupil ray of a
    circular pupil is a plane wave of that helicity (vector model only). ``fill`` is the
    Gaussian filling factor f0 = w0 / (f sin(theta_max)) of a coherent beam (Novotny and
    Hecht, Principles of Nano-Optics, ch. 3): the aplanatic amplitude times
    exp(-sin^2(theta) / (f0^2 sin^2(theta_max))), renormalised to unit power through the
    annulus; None is the uniformly filled pupil. ``offset`` is the focus (x, y, z) relative
    to the sphere centre, the cylinder axis or, for films, the first interface (z is depth
    into the stack); coherent only. ``aperture`` (films, coherent) is the radius of the
    detector's aperture (a pinhole, a field stop) in the image plane, referred to the sample,
    or with ``aperture_shape="square"`` the half-side of a pixel; the powers of the sample and
    the reference are then those through it, with the focus at depth ``offset[2]`` and the
    condenser focused at ``collection_focus`` (default the same depth). See
    :mod:`pystratify.focused` and :mod:`pystratify.aperture`.
    """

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
    kind: str = field(default="focused", init=False)

    def __post_init__(self):
        values = [self.na, self.obscuration] + [v for v in (self.collection_na, self.collection_obscuration) if v is not None]
        if not all(np.isfinite(v) for v in values) or not 0 <= self.obscuration < self.na:
            raise ValueError("the objective needs 0 <= obscuration < NA")
        if self.mode not in ("transmission", "reflection"):
            raise ValueError("mode is transmission or reflection")
        if self.mode == "reflection" and (self.collection_na is not None or self.collection_obscuration is not None):
            raise ValueError("in reflection the objective collects; leave the collection aperture unset")
        low, high = self.collection
        if not 0 <= low < high:
            raise ValueError("the collection aperture needs 0 <= obscuration < NA")
        if self.illumination not in ("coherent", "kohler"):
            raise ValueError("illumination is coherent or kohler")
        if self.model not in ("vector", "scalar"):
            raise ValueError("model is vector or scalar")
        if self.polarization not in ("unpolarized", "x", "y", "left", "right"):
            raise ValueError("pupil polarization is unpolarized, x, y, left or right")
        if self.model == "scalar" and self.polarization in ("left", "right"):
            raise ValueError("the scalar model has no polarization: a circular pupil needs the vector model")
        if self.fill is not None:
            if isinstance(self.fill, bool) or not np.isfinite(self.fill) or self.fill <= 0:
                raise ValueError("the Gaussian filling factor must be positive and finite")
            if self.illumination != "coherent":
                raise ValueError("a Gaussian pupil filling applies to coherent illumination only")
            object.__setattr__(self, "fill", float(self.fill))
        offset = np.asarray(self.offset, float)
        if offset.shape != (3,) or not np.all(np.isfinite(offset)):
            raise ValueError("offset is a finite (x, y, z) focus position")
        object.__setattr__(self, "offset", tuple(float(v) for v in offset))
        if self.illumination == "kohler":
            if self.field_stop is None or not np.isfinite(self.field_stop) or self.field_stop <= 0:
                raise ValueError("Koehler illumination needs a positive field-stop diameter")
            if self.model != "vector" or np.any(offset):
                raise ValueError("Koehler illumination is vector and shift-invariant (no scalar model, no offset)")
        elif self.field_stop is not None:
            raise ValueError("a field stop applies to Koehler illumination only")
        if self.aperture_shape not in ("disc", "square"):
            raise ValueError("the aperture is a disc or a square")
        if self.aperture is None and self.aperture_shape != "disc":
            raise ValueError("an aperture shape needs an aperture")
        if self.aperture is not None:
            if isinstance(self.aperture, bool) or not np.isfinite(self.aperture) or self.aperture <= 0:
                raise ValueError("the detector aperture needs a positive, finite size")
            if self.illumination != "coherent" or self.model != "vector":
                raise ValueError("a detector aperture takes coherent, vector illumination (Koehler fills the field "
                                 "uniformly, so its cone average holds for any aperture)")
            object.__setattr__(self, "aperture", float(self.aperture))
        if self.collection_focus is not None:
            if self.aperture is None or self.mode != "transmission":
                raise ValueError("a collection focus applies to a detector aperture in transmission")
            if isinstance(self.collection_focus, bool) or not np.isfinite(self.collection_focus):
                raise ValueError("the collection focus is a finite depth")
            object.__setattr__(self, "collection_focus", float(self.collection_focus))

    @property
    def collection(self):
        """(obscuration, NA) of the collecting aperture."""
        if self.mode == "reflection":
            return self.obscuration, self.na
        high = self.na if self.collection_na is None else self.collection_na
        low = self.obscuration if self.collection_obscuration is None else self.collection_obscuration
        return low, high


def collimated_beam(divergence, polarization="unpolarized", *, index=1.0, cut=6.0, **options):
    """A collimated Gaussian (laser) beam, as the :class:`FocusedBeam` that has its angular spectrum.

    ``divergence`` is the far-field 1/e^2 half-angle theta0 of the intensity in the medium of ``index``
    (radians, on sin(theta)): theta0 = M^2 lambda / (pi index w0) for a waist w0 (Siegman's embedded Gaussian;
    M^2 = 1 for a fundamental mode). Its angular power spectrum, exp(-2 sin^2(theta) / theta0^2), is that of a
    Gaussian-filled pupil of filling factor 1/cut on an objective of NA index * cut * theta0, which drops
    exp(-2 cut^2) of the power (5e-32 at the default 6). A film sees its cone average; a sphere or a cylinder at
    the waist, a near-plane wave of peak irradiance 2 P / (pi w0^2) (benchmarks/collimated_checks.py).
    ``options`` go to :class:`FocusedBeam` (``mode``, ``collection_na``, ``offset``, ...). The beam is round. A
    film sees an astigmatic one (half-angles theta_x, theta_y along a ridge laser's fast and slow axes) only through
    its mean sin^2(theta), (theta_x^2 + theta_y^2) / 4, to first order: for circular or unpolarized light pass
    ``divergence = sqrt((theta_x^2 + theta_y^2) / 2)``.
    """
    if isinstance(divergence, bool) or not np.isfinite(divergence) or divergence <= 0:
        raise ValueError("the divergence must be positive and finite")
    if isinstance(cut, bool) or not np.isfinite(cut) or cut < 3:
        raise ValueError("cut the Gaussian at 3 or more of its 1/e^2 half-angles")
    if cut * divergence >= 1:
        raise ValueError("a collimated beam needs cut * divergence < 1: a wider cone is a FocusedBeam")
    return FocusedBeam(index * cut * divergence, polarization=polarization, fill=1.0 / cut, **options)


@dataclass(frozen=True)
class Problem:
    """One wavelength of one geometry under one source, solved by :func:`~pystratify.solve_problem`.

    ``dimensions``: film thicknesses (infinite half-spaces first and last) or the outer radii of a cylinder's or
    sphere's regions (host last); ``n`` one index per region; ``wavelength`` in vacuum. ``source``: a :class:`PlaneWave`,
    :class:`PointDipole` or :class:`FocusedBeam`. ``tolerance`` and ``max_evaluations`` bound the integrals and sums over
    modes; ``order`` fixes the highest multipole or azimuthal order, otherwise chosen from the problem.
    ``coherence``: the film's per-region 'c'/'i' column.
    ``kappa``: the Pasteur chirality per region, the shape of ``n``, in the package-wide convention
    (D = eps E + i kappa H, B = mu H - i kappa E; helicity +1 sees n + kappa); the half-spaces of a film and the
    host of a cylinder or sphere stay achiral, each helicity must see a passive index, and a point source sits in an achiral region.
    An all-zero ``kappa`` is stored as None, the achiral problem. A chiral film takes an all-coherent stack or one
    incoherent achiral layer directly before the exit medium.
    ``hydrodynamic``: nonlocal metals, ``{region: Hydrodynamic}``, with ``contact`` the condition where two electron
    gases meet (:mod:`pystratify.hydrodynamic`); coherent and achiral, under linear plane waves or point dipoles in
    local regions.

    A region of ``n`` may be a :class:`~pystratify.Medium` instead of an index: a crystal, a magneto-optic, magnetic,
    chiral or nonreciprocal layer, on the axes (rho, phi, z) in a cylinder and (theta, phi, r) in a sphere, under plane
    waves or point dipoles in isotropic lossless regions. The problem keeps those regions in ``media``,
    ``{region: Medium}``, and NaN in their place in ``n``.
    ``sheets``: 2D materials and Feibelman surfaces, ``{interface: Sheet, conductivity or Feibelman}``, interface 0 the
    first of a film and the core's surface; plane waves and point dipoles.
    """

    geometry: Literal["films", "cylinders", "spheres"]
    dimensions: object
    n: object
    wavelength: float
    source: PlaneWave | PointDipole | FocusedBeam = field(default_factory=PlaneWave)
    tolerance: float = 1e-6
    order: int | None = None
    max_evaluations: int = 20000
    coherence: object = None
    kappa: object = None
    hydrodynamic: object = None
    contact: str = "electrochemical"
    media: object = None
    sheets: object = None

    def __post_init__(self):
        if self.geometry not in ("films", "cylinders", "spheres"):
            raise ValueError("geometry must be films, cylinders or spheres")
        other = {"films": ("axial-electric", "axial-magnetic"), "cylinders": ("s", "p")}.get(self.geometry, ())
        if isinstance(self.source, PlaneWave) and self.source.polarization in other:
            names = "s or p" if self.geometry == "films" else "axial-electric or axial-magnetic"
            raise ValueError(f"the linear polarizations of {self.geometry} are {names}, not {self.source.polarization}")
        if not np.isfinite(self.wavelength) or self.wavelength <= 0 or not 1e-10 <= self.tolerance <= 1e-3:
            raise ValueError("positive wavelength and tolerance in 1e-10..1e-3 are required")
        if self.order is not None and (int(self.order) != self.order or not 1 <= self.order <= 1500):
            raise ValueError("order must be an integer in 1..1500")
        if int(self.max_evaluations) != self.max_evaluations or not 100 <= self.max_evaluations <= 20000:
            raise ValueError("max_evaluations must be an integer in 100..20000")
        n, media = self._regions()
        dimensions = np.asarray(self.dimensions, float)
        indexed = n[[j not in media for j in range(len(n))]] if n.ndim == 1 else n
        if n.ndim != 1 or np.any(~np.isfinite(indexed)) or np.any(indexed == 0) or np.any(indexed.imag < 0):
            raise ValueError("indices must be finite, passive and nonzero")
        if self.geometry == "films":
            if dimensions.shape != n.shape or len(n) < 2 or not np.isinf(dimensions[0]) or not np.isinf(dimensions[-1]) or np.any(~np.isfinite(dimensions[1:-1])) or np.any(dimensions[1:-1] < 0):
                raise ValueError("films require matching media/thickness arrays and infinite exterior thicknesses")
        elif dimensions.ndim != 1 or len(n) != len(dimensions) + 1 or not len(dimensions) or np.any(~np.isfinite(dimensions)) or dimensions[0] <= 0 or np.any(np.diff(dimensions) <= 0):
            raise ValueError("radial geometries require increasing positive radii and host-last media")
        if self.coherence is not None:
            coherence = tuple(self.coherence)
            if self.geometry != "films" or len(coherence) != len(n) or any(c not in ("c", "i") for c in coherence) or coherence[0] != "i" or coherence[-1] != "i":
                raise ValueError("a coherence column is per film region, 'c' or 'i', with incoherent half-spaces")
            if isinstance(self.source, PointDipole) and "i" in coherence[1:-1]:
                raise ValueError("point sources need a coherent stack")
            object.__setattr__(self, "coherence", coherence)
        sheets = dict(self.sheets or {})
        if media or sheets:
            self._check_media(media, len(n), sheets)
        object.__setattr__(self, "sheets", sheets or None)
        object.__setattr__(self, "media", media or None)
        if isinstance(self.source, FocusedBeam):
            check_focused(self.geometry, n, self.source)
        aperture = isinstance(self.source, FocusedBeam) and self.source.aperture is not None
        if self.kappa is not None:
            kappa = np.asarray(self.kappa, complex)
            if kappa.shape != n.shape or np.any(~np.isfinite(kappa)):
                raise ValueError("kappa takes one finite chirality parameter per region, the shape of n")
            if not np.any(kappa != 0):
                kappa = None
            else:
                exterior = (kappa[0], kappa[-1]) if self.geometry == "films" else (kappa[-1],)
                if any(v != 0 for v in exterior):
                    raise ValueError("the half-spaces of a film and the host of a cylinder or sphere must be achiral "
                                     "(kappa = 0)")
                if isinstance(self.source, PointDipole):
                    layer = self.source.layer if self.geometry == "films" else int(np.searchsorted(dimensions, self.source.position))
                    if layer is not None and 0 <= layer < len(n) and kappa[layer] != 0:
                        raise ValueError("point sources need an achiral region of their own (kappa = 0 there)")
                helicity = np.stack((n + kappa, n - kappa))
                if np.any(helicity == 0) or np.any(helicity.imag < 0):
                    raise ValueError("each helicity must see a passive, nonzero index: Im(n +- kappa) >= 0")
                kappa = kappa.copy()
            object.__setattr__(self, "kappa", kappa)
        if self.geometry == "films" and (self.kappa is not None or aperture):
            from .chiral_planar import _window_index

            _window_index(np.zeros(n.size) if self.kappa is None else self.kappa, self.coherence,
                          "chiral films" if self.kappa is not None else "a detector aperture")
        if self.hydrodynamic is not None:
            from .nonlocal_sphere import hydrodynamic_regions
            regions = hydrodynamic_regions(self.hydrodynamic, len(n), host_allowed=self.geometry == "films")
            if self.geometry == "films" and regions[0] is not None:
                raise ValueError("the incident medium of a film cannot be hydrodynamic")
            if isinstance(self.source, PointDipole):
                layer = self.source.layer if self.geometry == "films" else int(np.searchsorted(dimensions, self.source.position))
                if layer is not None and regions[layer] is not None or (self.geometry == "films" and regions[-1] is not None):
                    raise ValueError("a point source and the exteriors of its problem must be local")
            if isinstance(self.source, FocusedBeam):
                raise ValueError("focused beams on hydrodynamic stacks are not supported yet")
            if self.kappa is not None:
                raise ValueError("a problem takes chiral or hydrodynamic regions, not both")
            if isinstance(self.source, PlaneWave) and self.source.polarization in ("left", "right"):
                raise ValueError("hydrodynamic problems take linear or unpolarized plane waves")
            if self.coherence is not None and "i" in self.coherence[1:-1]:
                raise ValueError("hydrodynamic films need a fully coherent stack")
            from .hydrodynamic import CONTACTS
            if self.contact not in CONTACTS:
                raise ValueError(f"contact must be one of {CONTACTS}")
            object.__setattr__(self, "hydrodynamic", {j: m for j, m in enumerate(regions) if m is not None})
        object.__setattr__(self, "n", n.copy())
        object.__setattr__(self, "dimensions", dimensions.copy())

    def _regions(self):
        """(n, {region: Medium}): a Medium that is a plain index becomes that index."""
        from .anisotropic import Medium
        given = list(self.n) if np.ndim(self.n) == 1 or isinstance(self.n, (list, tuple)) else None
        if given is None:
            return np.asarray(self.n, complex), {}
        media = dict(self.media or {})
        media.update({j: v for j, v in enumerate(given) if isinstance(v, Medium)})
        for j, m in list(media.items()):
            if not isinstance(m, Medium) or j not in range(len(given)):
                raise ValueError("media maps a region to its Medium")
            if any(t.ndim != 2 for t in (m.eps, m.mu, m.xi, m.zeta)):
                raise ValueError("a problem has one wavelength: a Medium with a wavelength axis is refused")
            plain = m.is_isotropic and m.mu[0, 0] == 1
            given[j] = m.index if plain else np.nan
            if plain:
                del media[j]
        return np.asarray(given, complex), media

    def _check_media(self, media, count, sheets):
        if self.geometry == "spheres" and not all(m.is_axial for m in media.values()):
            raise ValueError("a sphere's Medium must be unchanged by rotations about the radius (its third axis)")
        from .anisotropic import _as_medium
        from .interfaces import insert_sheets
        if sheets and self.hydrodynamic is not None:
            raise ValueError("sheets beside hydrodynamic regions are not supported")
        regions = [media.get(j, v) for j, v in enumerate(np.asarray(self.n, object))]
        insert_sheets([_as_medium(m) for m in regions], np.zeros(count), sheets, 1.0)                    # its refusals
        if media and (self.kappa is not None and np.any(np.asarray(self.kappa) != 0) or self.hydrodynamic is not None):
            raise ValueError("a problem takes Medium regions, kappa or hydrodynamic regions, not two of them: "
                             "Medium.isotropic(n, kappa=...) is a chiral Medium")
        if isinstance(self.source, FocusedBeam):
            raise ValueError("focused beams on Medium regions or sheets are not supported yet")
        window = self.coherence is not None and "i" in self.coherence[1:-1]
        if window and (count - 2 in media or count - 2 in sheets or self.coherence[-2] != "i" or "i" in self.coherence[1:-2]):
            raise ValueError("films with Medium regions or sheets take an all-coherent stack or one incoherent layer given by its "
                             "index directly before the exit medium")


def check_focused(geometry, n, beam):
    """A focused beam's apertures fit its media: NA < n where it is measured, lossless there."""
    n = np.asarray(n, complex)
    illumination = n[0] if geometry == "films" else n[-1]
    collection = n[-1] if geometry == "films" and beam.mode == "transmission" else illumination
    if illumination.imag != 0 or illumination.real <= 0 or collection.imag != 0 or collection.real <= 0:
        raise ValueError("a focused beam needs a lossless medium where it is focused and collected")
    if beam.na >= illumination.real or beam.collection[1] >= collection.real:
        raise ValueError("NA must be smaller than the index of the medium it is measured in")
    if geometry != "films" and beam.mode != "transmission":
        raise ValueError("cylinders and spheres are measured in transmission")
    if geometry != "films" and beam.aperture is not None:
        raise ValueError("a detector aperture applies to films")
