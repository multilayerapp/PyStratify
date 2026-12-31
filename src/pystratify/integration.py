"""Bounded adaptive integration with explicit error and evaluation counts."""

from dataclasses import dataclass

import numpy as np
from scipy.integrate import quad_vec


@dataclass(frozen=True)
class Integral:
    value: np.ndarray
    error: float
    evaluations: int
    converged: bool


def integrate(function, breaks, tolerance=1e-6, max_evaluations=20000):
    evaluations = 0

    def bounded(x):
        nonlocal evaluations
        evaluations += 1
        if evaluations > max_evaluations:
            raise ArithmeticError("adaptive integration evaluation budget exceeded")
        value = np.asarray(function(x))
        if not np.all(np.isfinite(value)):
            raise ArithmeticError("non-finite spectral integrand")
        return value

    breaks = np.unique(np.asarray(breaks, float))
    value, error, success = None, 0.0, True
    for a, b in zip(breaks[:-1], breaks[1:]):
        def mapped(t):
            x = a + (b - a) * np.sin(t) ** 2
            x = min(np.nextafter(b, a), max(np.nextafter(a, b), x))
            return bounded(x) * (b - a) * np.sin(2 * t)
        part, err, info = quad_vec(mapped, 0, np.pi / 2, epsabs=tolerance / (4 * len(breaks)),
                                  epsrel=tolerance / 4, limit=max_evaluations // 21, full_output=True)
        value = part if value is None else value + part
        error += err
        success = success and info.success
    converged = bool(success and error <= tolerance * max(1.0, float(np.max(np.abs(value)))))
    return Integral(value, float(error), evaluations, converged)


#: Gauss-Kronrod 7-15 rule on [-1, 1] (QUADPACK): nodes, Kronrod weights, Gauss weights (0 at the Kronrod nodes)
_NODES = np.array([0.991455371120812639206854697526329, 0.949107912342758524526189684047851, 0.864864423359769072789712788640926,
                   0.741531185599394439863864773280788, 0.586087235467691130294144691258730, 0.405845151377397166906606412076961,
                   0.207784955007898467600689403773245])
_KRONROD = np.array([0.022935322010529224963732008058970, 0.063092092629978553290700663189204, 0.104790010322250183839876322541518,
                     0.140653259715525918745189590510238, 0.169004726639267902826583426598550, 0.190350578064785409913256402421014,
                     0.204432940075298892414161999234649])
_GAUSS = np.array([0, 0.129484966168869693270611432679082, 0, 0.279705391489276667901467771423780, 0, 0.381830050505118944950369775488975, 0])
_NODES = np.r_[-_NODES, 0, _NODES[::-1]]
_KRONROD = np.r_[_KRONROD, 0.209482141084727828012999174891714, _KRONROD[::-1]]
_GAUSS = np.r_[_GAUSS, 0.417959183673469387755102040816327, _GAUSS[::-1]]


def integrate_batched(function, breaks, tolerance=1e-6, max_evaluations=200000, batch=1024, summed=False):
    """:func:`integrate` for a function of an array of points, (N,) -> (N, ...): every panel of a refinement level is
    evaluated together. The substitution x = a + (b - a) sin^2 t removes square-root endpoint singularities. A panel is
    refined until its error is below its share of the tolerance; ``summed`` also stops once all the errors together are
    within it, for densities whose rounding noise, or a step between two of their forms, never meets a small panel's share."""
    breaks = np.unique(np.asarray(breaks, float))
    a, b = breaks[:-1], breaks[1:]
    low, high = np.zeros(a.size), np.full(a.size, np.pi / 2)
    done, error, evaluations = 0.0, 0.0, 0
    span = np.pi / 2 * a.size
    while True:
        t = (low + high)[:, None] / 2 + (high - low)[:, None] / 2 * _NODES
        x = np.clip(a[:, None] + (b - a)[:, None] * np.sin(t) ** 2, np.nextafter(a, b)[:, None], np.nextafter(b, a)[:, None])
        evaluations += x.size
        if evaluations > max_evaluations:
            raise ArithmeticError("adaptive integration evaluation budget exceeded")
        points = x.ravel()
        values = np.concatenate([np.asarray(function(points[k:k + batch])) for k in range(0, points.size, batch)])
        if not np.all(np.isfinite(values)):
            raise ArithmeticError("non-finite spectral integrand")
        weight = ((b - a)[:, None] * np.sin(2 * t) * (high - low)[:, None] / 2).ravel()
        values = (values * weight.reshape((-1,) + (1,) * (values.ndim - 1))).reshape((len(a), _NODES.size) + values.shape[1:])
        part = np.tensordot(_KRONROD, values, (0, 1))
        errors = np.abs(part - np.tensordot(_GAUSS, values, (0, 1))).reshape(len(a), -1).max(-1)
        scale = max(1.0, float(np.max(np.abs(done + part.sum(0)))))
        good = errors <= tolerance * scale * (high - low) / span
        good |= errors <= 1e-15 * scale                                   # rounding: a finer panel gains nothing
        if summed and error + float(errors.sum()) <= tolerance * scale:
            good[:] = True
        done, error = done + part[good].sum(0), error + float(errors[good].sum())
        if np.all(good):
            return Integral(done, error, evaluations, True)
        a, b, low, high = a[~good], b[~good], low[~good], high[~good]
        middle = (low + high) / 2
        a, b, low, high = np.r_[a, a], np.r_[b, b], np.r_[low, middle], np.r_[middle, high]
