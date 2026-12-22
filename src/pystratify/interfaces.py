"""Sheets and Feibelman surfaces between any two media: one jump of the tangential fields for every geometry.

:mod:`pystratify.sheets` states the conditions. Their right-hand sides are tangential fields and the normal D, and
Maxwell's equations give D_n = K_2 H_1 - K_1 H_2 from the tangential H in any medium, with (K_1, K_2) the in-plane
wavevector in units of k0. The conditions are therefore a 4 x 4 matrix J, Psi_+ = J Psi_-, on Psi = (E_1, E_2, H_1, H_2),
the + side being the one the normal points to: down in films, outwards in cylinders and spheres, whose partial waves have
K = (m/x, beta/k0) and (sqrt(l (l + 1))/x, 0) (:mod:`pystratify.radial`). In a stack J is a layer of zero thickness.

    sheet, fields averaged:    Psi_+ - Psi_- = B (Psi_+ + Psi_-)/2,    J = (1 - B/2)^-1 (1 + B/2)
    Feibelman, metal below:    J = 1 + A;    metal above: J = (1 - A)^-1

A and B hold one form, (d Psi)_E = i k0 u K D_n and (d Psi)_H = s (E_2, -E_1): u = -zeta and s = sigma for a sheet, and
u = -d_perp (1/eps_+ - 1/eps_-), s = i k0 d_par (eps_+ - eps_-) for a metal surface, with the d-parameters counted
along the normal of the stack."""

from __future__ import annotations

import numpy as np

from .sheets import Feibelman, Sheet

__all__ = ["Interface", "insert_sheets"]


class Interface:
    """The response of one interface, in a list of media in the place of a region of zero thickness; ``k0``: scalar or
    (W,)."""

    is_axial, is_isotropic = True, False                            # its in-plane response is isotropic; it has no index

    def __init__(self, response, minus, plus, k0):
        if not isinstance(response, (Sheet, Feibelman)):
            response = Sheet(conductivity=response)
        self.response, self.minus, self.plus, self.k0 = response, minus, plus, k0
        values = (response.conductivity, response.normal) if self.is_sheet else (response.d_perp, response.d_par)
        if any(np.ndim(v) > 1 or not np.all(np.isfinite(v)) for v in values):
            raise ValueError("the parameters of a sheet are finite: scalars, or one value per wavelength")
        self.values = [np.asarray(v, complex) for v in values]
        if not self.is_sheet and not all(m.is_isotropic and not np.any(m.xi) for m in (minus, plus)):
            raise ValueError("Feibelman parameters describe a surface between isotropic, achiral media")

    @property
    def is_sheet(self):
        return isinstance(self.response, Sheet)

    def rotated(self, matrix):
        """The same interface in turned axes: only the direction of the normal matters."""
        if matrix[2, 2] > 0:
            return self
        response = self.response
        if not self.is_sheet:
            response = Feibelman(response.d_perp, response.d_par, "outer" if response.metal == "inner" else "inner")
        return Interface(response, self.plus, self.minus, self.k0)

    def check_source(self):
        """Whether the interface absorbs; refuses what has undamped modes or gain beside a point source."""
        if not self.is_sheet:
            return True
        sigma, zeta = self.values
        if np.any(sigma.real < 0) or np.any(zeta.imag < 0):
            raise ValueError("a point source needs passive sheets: Re sigma >= 0 and Im zeta >= 0")
        if np.any((sigma.imag > 0) & (sigma.real == 0)) or np.any((zeta != 0) & (zeta.imag == 0) & (sigma.real == 0)):
            raise ValueError("a lossless sheet that is metallic or polarizable along its normal has undamped surface modes: "
                             "give it a small loss")
        return bool(np.any(sigma.real > 0) or np.any(zeta.imag > 0))

    def plasmon(self):
        """The in-plane wavevector (units of k0) near which a conducting sheet guides its plasmon, or None."""
        if not self.is_sheet or not np.all(self.values[0].imag > 0):
            return None
        eps = sum(np.trace(m.eps, axis1=-2, axis2=-1) / 3 for m in (self.minus, self.plus))
        return float(np.max(np.real(1j * eps / self.values[0])))

    def jump(self, K1, K2):
        """J (..., 4, 4) for in-plane wavevectors, with k0 and the parameters along their first axis or scalar."""
        K1, K2 = np.broadcast_arrays(np.asarray(K1, complex), np.asarray(K2, complex))
        column = lambda v: np.asarray(v).reshape(np.shape(v) + (1,) * (K1.ndim - np.ndim(v)))   # noqa: E731
        a, b, k0 = (column(v) for v in (*self.values, self.k0))
        inner = True
        if self.is_sheet:
            u, s = -b, a
        else:
            inner = self.response.metal == "inner"
            minus, plus = (column(m.eps[..., 0, 0]) for m in (self.minus, self.plus))
            sign = 1 if inner else -1                                   # d counted along the stack's normal
            u, s = -sign * a * (1 / plus - 1 / minus), sign * 1j * k0 * b * (plus - minus)
        u = 1j * k0 * u
        out = np.zeros(K1.shape + (4, 4), complex)
        out[..., 0, 2], out[..., 0, 3] = u * K1 * K2, -u * K1 * K1
        out[..., 1, 2], out[..., 1, 3] = u * K2 * K2, -u * K2 * K1
        out[..., 2, 1], out[..., 3, 0] = s, -s
        eye = np.eye(4)
        if self.is_sheet:
            return np.linalg.solve(eye - out / 2, eye + out / 2)
        return eye + out if inner else np.linalg.inv(eye - out)


def insert_sheets(media, sizes, sheets, k0, radial=False):
    """(media, sizes, regions): the ``sheets`` {interface: response} put between the regions with thickness 0, or at the
    radius of their interface; ``regions`` holds the place of every region in the longer list."""
    sheets = dict(sheets or {})
    for j in sheets:
        if not isinstance(j, (int, np.integer)) or isinstance(j, bool) or not 0 <= j < len(media) - 1:
            raise ValueError(f"sheets map interfaces, 0..{len(media) - 2}, to a Sheet, a conductivity or a Feibelman")
    out, extents, regions = [], [], []
    for j, m in enumerate(media):
        regions.append(len(out))
        out.append(m)
        if j < len(sizes):
            extents.append(sizes[j])
        if j in sheets:
            out.append(Interface(sheets[j], m, media[j + 1], k0))
            extents.append(sizes[j] if radial else 0.0)
    return out, np.array(extents, float), regions
