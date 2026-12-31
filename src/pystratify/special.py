"""Scaled cylindrical functions; no unscaled high-order Hankel evaluation."""

import numpy as np
from scipy.special import gammaln, hankel1e, jve

from .response import log_add


def cylinder_logs(z, maximum):
    """log J_m, log H_m and their logarithmic derivatives for m = 0 ... ``maximum``, on the last axis after ``z``'s own."""
    z = np.asarray(z, complex)[..., None]
    if np.any(z == 0):
        raise ValueError("cylindrical argument is zero at a light line")
    orders = np.arange(maximum + 2)
    values = jve(orders, z)
    with np.errstate(all="ignore"):
        regular = np.log(values.astype(complex)) + np.abs(z.imag)
    missing = ~np.isfinite(regular)
    if np.any(missing):
        m, x = np.broadcast_to(orders, regular.shape)[missing], np.broadcast_to(z, regular.shape)[missing]
        term, series, active = np.ones(m.shape, complex), np.ones(m.shape, complex), np.ones(m.shape, bool)
        for j in range(1, 10000):
            term[active] *= -x[active] * x[active] / (4 * j * (m[active] + j))
            series[active] += term[active]
            active &= ~(np.abs(term) < 2e-16 * np.abs(series))
            if not np.any(active):
                break
        else:
            raise ArithmeticError("cylindrical regular-function series did not converge")
        regular[missing] = m * np.log(x / 2) - gammaln(m + 1) + np.log(series)
    with np.errstate(all="ignore"):
        outgoing = np.log(hankel1e(orders, z)) + 1j * z
    # Scaled direct evaluation avoids a Python recurrence at ordinary orders;
    # logarithmic recurrence retains orders whose scaled Hankel overflows.
    missing = ~np.isfinite(outgoing)
    for m in np.flatnonzero(missing.reshape(-1, orders.size).any(axis=0)):
        if m < 2:
            raise ArithmeticError("cylindrical outgoing-function seeds exceeded numerical precision")
        step = log_add(np.log(2 * (m - 1) / z[..., 0]) + outgoing[..., m - 1], outgoing[..., m - 2] + 1j * np.pi)
        outgoing[..., m] = np.where(missing[..., m], step, outgoing[..., m])
    with np.errstate(all="ignore"):
        dj = orders[:-1] / z - np.exp(regular[..., 1:] - regular[..., :-1])
        dh = orders[:-1] / z - np.exp(outgoing[..., 1:] - outgoing[..., :-1])
    return regular[..., :-1], outgoing[..., :-1], dj, dh


def cylinder_pair(q, radius, orders):
    """The scaled (value, derivative, log scale) of J and H at ``q * radius``: the orders are the last axis, after ``q``'s."""
    orders = np.asarray(orders, int)
    lj, lh, dj, dh = cylinder_logs(q * radius, int(np.max(np.abs(orders))))
    indices = np.abs(orders)
    sign = np.where((orders < 0) & (indices % 2 == 1), 1j * np.pi, 0j)
    result = []
    for log_f, deriv in ((lj[..., indices] + sign, dj[..., indices]), (lh[..., indices] + sign, dh[..., indices])):
        scale = np.maximum(1, np.abs(deriv))
        result.append((1 / scale, deriv / scale, log_f + np.log(scale)))
    return result
