"""Angular-spectrum electric/magnetic point sources in isotropic planar stacks.

Sources and exteriors are lossless. Guided channels are real-axis pole residues;
power in attenuated modes is counted through actual dissipative layer flux.

A mode that leaks into an exterior through a barrier, or that a weakly absorbing
layer damps, is not a pole on the real axis but a resonance next to it, as narrow as
the leak or the damping is weak: far narrower than any quadrature can find. Such
resonances are located from the round trip r_up r_down, taken out of the integrand
as poles and integrated in closed form (``FilmSource.resonances``); their power is
counted in the channel it ends in: the exterior it leaks to, or the absorption.
"""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq

from .cylindrical import outgoing_root
from .integration import integrate
from .response import emitted_amplitudes
from .planar import _coh_tmm_amplitudes_numpy


@dataclass(frozen=True)
class FilmRates:
    total: np.ndarray
    upper: np.ndarray
    lower: np.ndarray
    guided: np.ndarray
    absorbed: np.ndarray
    error: float
    evaluations: int
    converged: bool
    balance_error: np.ndarray
    poles: tuple
    resonances: tuple = ()

    @property
    def escape(self):
        return self.upper + self.lower


#: a resonance narrower than this fraction of its patch is integrated in closed form; a wider one by quadrature
NARROW = 0.05
#: resonances wider than this, in u = k_rho / k_source, are left to the quadrature without breakpoints
WIDE = 1e-2


class FilmSource:
    def __init__(self, n, thickness, wavelength, layer, depth, dipole="electric"):
        self.n, self.d = np.asarray(n, complex), np.asarray(thickness, float)
        self.wavelength, self.layer, self.depth = float(wavelength), int(layer), float(depth)
        if self.n.ndim != 1 or self.d.shape != self.n.shape or len(n) < 2:
            raise ValueError("planar media/thickness arrays must have matching length")
        if not np.all(np.isfinite(self.n)) or np.any(self.n == 0) or np.any(self.n.imag < 0):
            raise ValueError("finite passive nonzero indices are required")
        if not np.isinf(self.d[0]) or not np.isinf(self.d[-1]) or np.any(self.d[1:-1] < 0):
            raise ValueError("planar thicknesses start/end with infinite half-spaces")
        if dipole not in ("electric", "magnetic"):
            raise ValueError("dipole must be electric or magnetic")
        if not 0 <= layer < len(n) or wavelength <= 0 or not np.isfinite(depth):
            raise ValueError("invalid source region, position or wavelength")
        if (0 < layer < len(n) - 1 and not 0 < depth < self.d[layer]) or (layer == 0 and depth >= 0) or (layer == len(n) - 1 and depth <= 0):
            raise ValueError("source position must lie strictly inside its region")
        if any(self.n[j].imag != 0 or self.n[j].real <= 0 for j in (0, layer, len(n) - 1)):
            raise ValueError("source medium and both exteriors must be lossless with positive index")
        self.mu = np.ones_like(self.n) if dipole == "electric" else self.n ** 2
        self.ns = self.n[layer].real
        self.k0, self.ks = 2 * np.pi / wavelength, 2 * np.pi * self.ns / wavelength
        if layer == 0:
            self.upper = (self.n[:1].repeat(2), np.array([np.inf, np.inf]), self.mu[:1].repeat(2))
            self.lower = (np.r_[self.n[0], self.n], np.r_[np.inf, -depth, self.d[1:]], np.r_[self.mu[0], self.mu])
            gap = -depth
        elif layer == len(n) - 1:
            self.upper = (np.r_[self.n[layer], self.n[::-1]], np.r_[np.inf, depth, self.d[-2::-1]], np.r_[self.mu[layer], self.mu[::-1]])
            self.lower = (self.n[-1:].repeat(2), np.array([np.inf, np.inf]), self.mu[-1:].repeat(2))
            gap = depth
        else:
            self.upper, self.lower = self.halves(layer, depth)
            gap = min(depth, self.d[layer] - depth)
        self.maximum = max(2.0, np.max(np.abs(self.n)) / self.ns + 16 / (self.ks * gap))

    def halves(self, layer, depth):
        """The two half-stacks seen from ``depth`` inside the finite layer ``layer``."""
        upper = (np.r_[self.n[layer], self.n[layer::-1]], np.r_[np.inf, depth, self.d[layer - 1::-1]], np.r_[self.mu[layer], self.mu[layer::-1]])
        lower = (np.r_[self.n[layer], self.n[layer:]], np.r_[np.inf, self.d[layer] - depth, self.d[layer + 1:]], np.r_[self.mu[layer], self.mu[layer:]])
        return upper, lower

    def half(self, u, half, pol):
        n, d, mu = half
        kz = outgoing_root((self.k0 * n) ** 2 - (self.ks * u) ** 2)
        cosine = kz / (self.k0 * n)
        angles = np.arccos(cosine)
        delta = np.zeros(len(n), complex)
        delta[1:-1] = kz[1:-1] * d[1:-1]
        r, t, vw = _coh_tmm_amplitudes_numpy(pol, n / mu, angles, delta)
        vw[0] = 1, r
        return r, t, vw, kz, cosine

    @staticmethod
    def flux(pol, y, cosine, forward, backward):
        if pol == "s":
            return np.real(y * cosine * np.conj(forward + backward) * (forward - backward))
        return np.real(y * np.conj(cosine) * (forward + backward) * np.conj(forward - backward))

    def half_power(self, half, data, pol):
        n, d, mu = half
        r, t, vw, kz, cosine = data
        ys = self.ns / self.mu[self.layer].real
        # The flux of the transmitted wave alone, written so that it is exactly zero where that wave is
        # evanescent: beside a resonance |t|^2 is huge, and rounding in flux() would leave a false escape.
        admittance = n[-1] / mu[-1] * cosine[-1] if pol == "s" else n[-1] / mu[-1] * np.conj(cosine[-1])
        escape = admittance.real * abs(t) ** 2 / ys
        absorbed = 0.0
        for j in range(1, len(n) - 1):
            if n[j].imag == 0 and mu[j].imag == 0:
                continue
            f, b = vw[j]
            top = self.flux(pol, n[j] / mu[j], cosine[j], f, b)
            # Recover the bottom from the following layer, avoiding exp(+Im kz d).
            fn, bn = vw[j + 1]
            bottom = self.flux(pol, n[j + 1] / mu[j + 1], cosine[j + 1], fn, bn)
            absorbed += (top - bottom) / ys
        return escape, absorbed

    def spectral(self, u, powers=True, polarizations=("s", "p")):
        v = complex(outgoing_root(1 - u * u))
        work = np.zeros(2, complex)
        channels = np.zeros((2, 3))
        for pol in polarizations:
            upper, lower = self.half(u, self.upper, pol), self.half(u, self.lower, pol)
            ru, rd = upper[0], lower[0]
            denominator = 1 - ru * rd
            projections = ((0, 0), (1, 1)) if pol == "s" else ((-u, -u), (v, -v))
            for orientation, (plus, minus) in enumerate(projections):
                if plus == minus == 0:
                    continue
                up, down = emitted_amplitudes(ru, rd, minus, plus)
                weight = 1 if orientation == 0 else .5
                work[orientation] += weight * (plus * ru * up + minus * rd * down)
                if powers:
                    eu, au = self.half_power(self.upper, upper, pol)
                    ed, ad = self.half_power(self.lower, lower, pol)
                    channels[orientation] += weight * np.array([eu * abs(up) ** 2, ed * abs(down) ** 2, au * abs(up) ** 2 + ad * abs(down) ** 2])
        green = 1.5 * u * work / v
        channels *= .75 * u / abs(v) ** 2
        return green, channels

    def probes(self):
        """The finite layers from which the modes of the stack are searched: the local maxima of the index.

        A mode is a zero of 1 - r_up r_down in every layer, but a grid finds it only where it oscillates:
        there r_up r_down turns through 1 on the unit circle (or just inside it, for a mode that leaks or is
        damped). From an exterior one half has no interface and the product vanishes; in a layer where the
        mode is evanescent the product is real and its zero sits beside a pole of r_up or r_down. A mode
        oscillates in some layer of index above its own, hence in the local maximum uphill of that layer.
        """
        index, last = self.n.real, len(self.n) - 2
        return [j for j in range(1, last + 1)
                if (j == 1 or index[j] > index[j - 1]) and (j == last or index[j] >= index[j + 1])]

    def round_trips(self, u, pol):
        """r_up r_down in every finite layer (row j - 1 is layer j) at each u, by Parratt's recursion from both
        exteriors: what ``half`` gives for a source anywhere in that layer."""
        u = np.atleast_1d(np.asarray(u, float))
        size = len(self.n)
        with np.errstate(all="ignore"):
            kz = outgoing_root((self.k0 * self.n[:, None]) ** 2 - (self.ks * u[None, :]) ** 2)
            q = kz / self.mu[:, None] if pol == "s" else kz * self.mu[:, None] / self.n[:, None] ** 2
            phase = np.exp(2j * kz[1:-1] * self.d[1:-1, None])
            up, down = np.zeros((size, len(u)), complex), np.zeros((size, len(u)), complex)
            for j in range(size - 2, 0, -1):
                step = (q[j] - q[j + 1]) / (q[j] + q[j + 1])
                below = down[j + 1] * phase[j] if j < size - 2 else 0
                down[j] = (step + below) / (1 + step * below)
            for j in range(1, size - 1):
                step = (q[j] - q[j - 1]) / (q[j] + q[j - 1])
                above = up[j - 1] * phase[j - 2] if j > 1 else 0
                up[j] = (step + above) / (1 + step * above)
            return up[1:-1] * down[1:-1] * phase

    def _crossings(self, pol, a, b, points, known, positive=False):
        """Brackets (row, lower, upper) in which Im(r_up r_down) changes sign in a probe layer on (a, b),
        less those that hold a mode of ``known`` (u, pol, round trips there, slack) which that layer sees too."""
        gap = 1e-9 * max(1, b)
        grid = np.linspace(a + gap, b - gap, points)
        values = self.round_trips(grid, pol)
        for layer in self.probes():
            if self.n[layer].imag == 0 and self.n[layer].real / self.ns <= a:
                continue  # evanescent here throughout: a real product, whose sign changes are rounding
            row = values[layer - 1]
            sign = row[:-1].imag * row[1:].imag < 0
            for j in np.flatnonzero(sign & (row[:-1].real > 0) if positive else sign):
                if not any(mode == pol and grid[j] - slack <= root <= grid[j + 1] + slack
                           and abs(1 - trips[layer - 1]) <= 1e-6 + margin for root, mode, trips, slack, margin in known):
                    yield layer - 1, grid[j], grid[j + 1]

    def mode_count(self, u, pol):
        """How many guided modes of a lossless stack lie above each u, and a function of u that changes sign
        at every one of them.

        The field that decays into the last half-space is carried up through the stack (psi and psi'/w
        continuous, with w = mu for s and epsilon for p). By Sturm's oscillation theorem its nodes count
        the modes of larger k_rho: exactly, whatever the spacing of the modes, so that two modes of
        distant identical guides, which differ in the tenth digit, are counted as two. The amplitude of
        the wave growing into the first half-space vanishes at a mode.
        """
        u = np.atleast_1d(np.asarray(u, float))
        index = self.n.real
        weight = self.mu.real if pol == "s" else index ** 2 / self.mu.real
        with np.errstate(all="ignore"):
            square = (self.k0 * index[:, None]) ** 2 - (self.ks * u[None, :]) ** 2
            k = np.sqrt(np.maximum(np.abs(square), 1e-300))
            psi, chi = np.ones(len(u)), k[-1] / weight[-1]
            count = np.zeros(len(u), int)
            for j in range(len(index) - 2, 0, -1):
                arg, slope, back = k[j] * self.d[j], chi * weight[j] / k[j], psi * k[j] / weight[j]
                turn = np.arctan2(slope, psi) + np.pi / 2
                damp = np.exp(-2 * arg)  # the growing factor exp(k d) of an evanescent layer is left out
                wave = square[j] > 0
                above = np.where(wave, psi * np.cos(arg) + slope * np.sin(arg), (psi * (1 + damp) + slope * (1 - damp)) / 2)
                chi = np.where(wave, chi * np.cos(arg) - back * np.sin(arg), (chi * (1 + damp) + back * (1 - damp)) / 2)
                count += np.where(wave, np.floor((arg - turn) / np.pi) - np.floor(-turn / np.pi),
                                  (psi * above < 0) | ((above == 0) & (psi != 0))).astype(int)
                scale = np.maximum(np.abs(above), np.abs(chi) / self.k0)
                psi, chi = above / scale, chi / scale
            growing = psi + chi * weight[0] / k[0]
            return count + (growing * psi < 0), growing

    def characteristic(self, u, pol, reference):
        """A function of complex u, analytic near the real point ``reference``, that vanishes at the modes of
        the stack: the amplitude of the wave coming in from the first half-space when nothing comes in from
        the last. Unlike r_up r_down it has no poles, so that a zero is found by Newton's method however
        close the next one is, and the zeros inside a contour are counted by its winding."""
        u = np.atleast_1d(np.asarray(u, complex))
        weight = self.mu if pol == "s" else self.n ** 2 / self.mu
        square = (self.ks * u[None, :]) ** 2 - (self.k0 * self.n[:, None]) ** 2
        fixed = np.sqrt((self.ks * reference) ** 2 - (self.k0 * self.n) ** 2 + 0j)

        def outward(j):  # decaying, or carrying power away, in an exterior: the branch that holds at ``reference``
            return np.sqrt(square[j]) if reference > self.n[j].real / self.ns else -1j * np.sqrt(-square[j])

        with np.errstate(all="ignore"):
            psi, chi = np.ones(len(u), complex), outward(-1) / weight[-1]
            for j in range(len(self.n) - 2, 0, -1):
                g = np.sqrt(square[j])
                g = np.where(g == 0, 1e-300, g)
                shift = abs(fixed[j].real) * self.d[j]  # a fixed scale, so that thick evanescent layers do not overflow
                grow, decay = np.exp(g * self.d[j] - shift), np.exp(-g * self.d[j] - shift)
                psi, chi = (psi * (grow + decay) / 2 + chi * weight[j] / g * (grow - decay) / 2,
                            chi * (grow + decay) / 2 + psi * g / weight[j] * (grow - decay) / 2)
            return psi + chi * weight[0] / outward(0)

    local = True  #: every layer is a local medium, so that ``characteristic`` describes the stack

    def _zero(self, start, reference, pol, known=(), slack=0.0):
        """Newton's method on ``characteristic`` divided by its zeros already ``known``, from ``start``. Two
        zeros that nearly coincide are found to the square root of the rounding only: ``slack`` is the step
        below which the iteration counts as converged once it no longer shrinks."""
        def reduced(x):
            value = self.characteristic(x, pol, reference)[0]
            for zero in known:
                value /= x - zero
            return value
        u, h, moves = complex(start), 1e-7 * max(1.0, abs(start)), []
        for _ in range(120):
            slope = (reduced(u + h) - reduced(u - h)) / (2 * h)
            if not np.isfinite(slope) or slope == 0:
                return None
            move = -reduced(u) / slope
            u += move
            if not np.isfinite(u):
                return None
            moves.append(abs(move))
            if moves[-1] <= 4e-16 * max(1.0, abs(u)):
                return u
            if len(moves) > 12 and moves[-1] < slack and moves[-1] >= min(moves[-8:-1]):
                return u
            h = min(h, max(moves[-1] / 16, 1e-13 * max(1.0, abs(u))))
        return None

    def _zeros_near(self, centre, radius, pol, known=()):
        """(how many zeros ``characteristic`` has within ``radius`` of the real point ``centre``, those zeros:
        the ``known`` ones first)."""
        angle = np.linspace(0, 2 * np.pi, 65)
        value = self.characteristic(centre + radius * np.exp(1j * angle), pol, centre)
        for _ in range(40):  # the winding of the function around the circle, refined where it turns fast
            turn = np.angle(value[1:] / value[:-1])
            fast = np.flatnonzero(np.abs(turn) > 0.8)
            if not len(fast) or len(angle) > 4000:
                break
            middle = (angle[fast] + angle[fast + 1]) / 2
            angle = np.insert(angle, fast + 1, middle)
            value = np.insert(value, fast + 1, self.characteristic(centre + radius * np.exp(1j * middle), pol, centre))
        count = int(round(np.sum(np.angle(value[1:] / value[:-1])) / (2 * np.pi)))
        zeros = list(known)
        for start in (0, 1e-3j, 0.3, -0.3, 0.3j, 0.5 + 0.3j, -0.5 + 0.3j, 0.7j, 0.6, -0.6, 0.1 + 0.1j, -0.1 + 0.1j):
            if len(zeros) >= count:
                break
            zero = self._zero(centre + radius * start, centre, pol, zeros, 1e-6 * radius)
            if zero is not None and abs(zero - centre) < radius:
                zeros.append(zero)
        return count, zeros

    def guided_poles(self):
        """The guided modes of a lossless stack as u = k_rho / k_source, a degenerate one once per mode."""
        if np.any(self.n.imag):
            return []
        low, high = max(self.n[0].real, self.n[-1].real) / self.ns, max(self.n.real) / self.ns
        if high <= low:
            return []
        poles = []
        for pol in ("s", "p"):
            modes = int(self.mode_count(low + 1e-9 * max(1, low), pol)[0][0])
            if not modes:
                continue
            order = np.arange(1, modes + 1)  # mode m is the largest u above which at least m modes lie
            below, above = np.full(modes, low + 1e-9 * max(1, low)), np.full(modes, high)
            for _ in range(60):
                middle = (below + above) / 2
                inside = self.mode_count(middle, pol)[0] >= order
                below, above = np.where(inside, middle, below), np.where(inside, above, middle)
            poles += list((below + above) / 2)
        return sorted(poles)

    def _poles_from_round_trips(self):
        """The guided modes found from r_up r_down in the layers of ``probes``, for stacks whose response is
        not that of local layers alone; two modes closer than the grid are missed."""
        if np.any(self.n.imag):
            return []
        low, high = max(self.n[0].real, self.n[-1].real) / self.ns, max(self.n.real) / self.ns
        if high <= low:
            return []
        count = min(10000, max(400, int(40 * self.k0 * np.sum(self.n[1:-1].real * self.d[1:-1]))))
        split = np.unique(np.r_[low, self.n.real / self.ns, high])
        split = split[(split >= low) & (split <= high)]
        poles, known = [], []
        for pol in ("s", "p"):
            for a, b in zip(split[:-1], split[1:]):
                for row, left, right in self._crossings(pol, a, b, max(16, int(count * (b - a) / (high - low))), known):
                    def phase(u):
                        return self.round_trips(u, pol)[row, 0].imag
                    if not phase(left) * phase(right) < 0:
                        continue
                    root = brentq(phase, left, right, xtol=2e-13)
                    trips = self.round_trips(root, pol)[:, 0]
                    if abs(1 - trips[row]) < 1e-6:
                        known.append((root, pol, trips, 0.0, 0.0))
                        if not any(abs(root - p) < 1e-8 for p in poles):
                            poles.append(root)
        return sorted(poles)

    def resonances(self):
        """Narrow resonances of the stack that are not poles on the real axis, as (u_p, polarization).

        u_p is the zero of 1 - r_up r_down nearest the real axis, continued from it, in units of the
        source wavenumber; Im u_p >= 0 is the half width of the resonance. A lossless stack has them
        below the larger exterior index (modes that leak into that exterior); a stack with absorption
        has them wherever a mode is weakly damped. They are searched from every layer of ``probes``,
        and each is then a zero of ``characteristic``: several within a cell of the search grid are
        all returned, and a root of the search with no such zero is not a mode. Of two that coincide
        to about 1e-8 the positions are known to that only.
        """
        if len(self.n) < 3:
            return []
        lossless = not np.any(self.n.imag)
        low, high = max(self.n[0].real, self.n[-1].real) / self.ns, max(self.n.real) / self.ns
        top = min(low, high) if lossless else high
        count = min(10000, max(400, int(40 * self.k0 * np.sum(self.n[1:-1].real * self.d[1:-1]))))
        split = np.unique(np.r_[0, 1, self.n.real / self.ns, top])
        split = split[(split >= 0) & (split <= top)]
        found, known, exact = [], [], []
        exterior = [self.n[0].real / self.ns, self.n[-1].real / self.ns]
        for pol in ("s", "p"):
            for a, b in zip(split[:-1], split[1:]):
                for row, left, right in self._crossings(pol, a, b, max(16, int(count * (b - a) / top)), known, True):
                    def product(u):
                        return self.round_trips(u, pol)[row, 0]
                    if not product(left).imag * product(right).imag < 0:
                        continue
                    root = brentq(lambda u: product(u).imag, left, right, xtol=2e-13)
                    # Modes of identical guides far apart lie closer than the grid, and r_up r_down then
                    # passes 1 more than once between two of its points: the zeros of the stack's
                    # characteristic function around this one are counted, and all are taken if there are several.
                    reach = min(1.5 * (right - left), *[0.9 * abs(root - edge) for edge in (*exterior, 0)]) if self.local else 0
                    h = 1e-6 * max(1, root)
                    at_end = not a < root - h < root + h < b
                    if reach > 1e-9:
                        inside = [zero for zero, mode in exact if mode == pol and abs(zero - root) < reach]
                        number, zeros = self._zeros_near(root, reach, pol, inside)
                        if at_end and number == 0:
                            # r_up r_down is 1 where the wave runs along the layer it is taken in, with no
                            # field behind it: the stack has no mode there
                            continue
                        if number > 1 or at_end:
                            if len(zeros) != number:
                                raise ArithmeticError("modes of the stack too close to each other to be separated")
                            for zero in zeros[len(inside):]:
                                exact.append((zero, pol))
                                if zero.imag < WIDE:
                                    found.append((zero, pol))
                            continue
                    if not product(root).real >= 0.5:
                        continue  # a round trip that returns under half the amplitude makes no narrow resonance
                    pole = complex(root)
                    if at_end:
                        raise ArithmeticError("a resonance at a branch point cannot be refined")
                    slope = 0.0
                    for _ in range(3):  # from the real axis, where 1 - r_up r_down is smooth, to its zero
                        centre = pole.real
                        if not a < centre - h < centre + h < b:
                            pole = complex(np.inf)  # it runs into a branch point: no pole to continue to
                            break
                        below, value, above = 1 - product(centre - h), 1 - product(centre), 1 - product(centre + h)
                        slope, curvature = (above - below) / (2 * h), (above - 2 * value + below) / h ** 2
                        if slope == 0:
                            break
                        # second order: the closed form needs u_p to a small fraction of its width
                        newton = -value / slope
                        pole = centre + newton - curvature * newton ** 2 / (2 * slope)
                        if not abs(pole - root) < WIDE:
                            break  # the zero is far from the real axis: a broad feature, the quadrature's
                    if not abs(pole - root) < WIDE:
                        continue
                    if self.local:
                        zero = self._zero(complex(pole.real, abs(pole.imag)), root, pol)
                        if zero is None or not abs(zero - complex(pole.real, abs(pole.imag))) < 1e-9 + abs(pole.imag) / 2:
                            # 1 - r_up r_down also vanishes where the wave runs along the layer it is taken
                            # in; the characteristic function of the stack has no zero there
                            continue
                        pole = zero  # the same zero, to full accuracy
                        if not any(mode == pol and abs(zero - q) < 1e-11 * max(1, root) for q, mode in exact):
                            exact.append((zero, pol))
                    width = abs(pole.imag)
                    known.append((pole.real, pol, self.round_trips(pole.real, pol)[:, 0], 2 * width + 1e-9, 8 * abs(slope) * width))
                    if not any(mode == pol and abs(pole.real - q.real) < 1e-9 + max(width, abs(q.imag)) / 2 for q, mode in found):
                        found.append((pole, pol))
        # Of two zeros that nearly coincide the mean is known to rounding and the difference to its square
        # root, which can put one of them below the real axis: it is lifted onto the axis and its partner
        # lowered by as much, which keeps the mean.
        for group in self._groups(found, True):
            heights = np.array([found[i][0].imag for i in group])
            for _ in group:
                lowest, highest = np.argmin(heights), np.argmax(heights)
                if heights[lowest] >= 0 or lowest == highest:
                    break
                heights[highest] += heights[lowest]
                heights[lowest] = 0
            for i, height in zip(group, heights):
                found[i] = (complex(found[i][0].real, abs(height)), found[i][1])
        return sorted(found, key=lambda item: item[0].real)

    @staticmethod
    def _groups(found, apart=False):
        """Indices of the resonances that follow each other within 8e-5 in Re u (``apart``: of one polarization)."""
        groups = []
        for pol in (("s",), ("p",)) if apart else (("s", "p"),):
            last = None
            for i in sorted((i for i, (_, mode) in enumerate(found) if mode in pol), key=lambda i: found[i][0].real):
                centre = found[i][0].real
                if last is not None and centre - last < 8e-5 * max(1, centre):
                    groups[-1].append(i)
                else:
                    groups.append([i])
                last = centre
        return groups

    def rates(self, tolerance=1e-6, max_evaluations=20000):
        poles = self.guided_poles()
        guided = np.zeros(2)
        residues = []
        regular_parts = []
        pole_error = 0.0
        pole_evaluations = 0
        pole_budget = tolerance / (4 * max(1, len(poles)))
        # Modes closer than the patch of one pole (those of identical guides far apart) are taken together:
        # their residues cannot be told apart in double precision, but the sum, which is the guided power,
        # can. It is fitted on points well outside the group, with the poles where they were found.
        groups = []
        for root in poles:
            if groups and root - groups[-1][-1] < 8e-5 * max(1, root):
                groups[-1].append(root)
            else:
                groups.append([root])
        for group in (g for g in groups if len(g) > 1):
            centre = (group[0] + group[-1]) / 2
            offsets = np.array(group) - centre
            outside = min((abs(centre - p) for p in poles if p not in group), default=np.inf)
            step = offsets[-1] + min(1e-5 * max(1, centre), abs(centre - 1) / 100, outside / 8)
            # the fit is sampled ten patches out where there is room: the positions of two modes that
            # nearly coincide are known to some 1e-12 only, which matters as (that / distance)^2
            reach = max(step, min(1e-4 * max(1, centre), abs(centre - 1) / 100, outside / 8)) * (1 + np.arange(len(group) + 2) / 2)
            pole_evaluations += 2 * len(reach) + 2
            if pole_evaluations > max_evaluations:
                raise ArithmeticError("pole refinement evaluation budget exceeded")
            odd = np.array([(self.spectral(centre + h, False)[0] - self.spectral(centre - h, False)[0]) / 2 for h in reach])
            terms = np.c_[reach[:, None] / (reach[:, None] ** 2 - offsets[None, :] ** 2), reach, reach ** 3]
            scale = np.abs(terms).max(0)
            sums = [np.linalg.lstsq(terms[:rows, :columns] / scale[:columns], odd[:rows], rcond=None)[0][:len(group)].T
                    @ (1 / scale[:len(group)]) for rows, columns in ((len(reach) - 1, len(group) + 1), (len(reach), len(group) + 2))]
            r2 = sums[1]
            pole_error += float(np.max(np.abs(sums[1] - sums[0]))) * np.pi
            residues.append((centre, r2))
            left = self.spectral(centre - step, False)[0].real + r2.real / step
            right = self.spectral(centre + step, False)[0].real - r2.real / step
            regular_parts.append((centre, step, left, right))
            guided -= np.pi * r2.imag
        for root in (g[0] for g in groups if len(g) == 1):
            separation = min((abs(root - p) for p in poles if p != root), default=np.inf)
            step = min(1e-5 * max(1, root), abs(root - 1) / 100, separation / 8)
            # Keep the regular-part patch wide enough to avoid pole-subtraction roundoff.
            regular_step = step
            def residue(h):
                nonlocal pole_evaluations
                pole_evaluations += 2
                if pole_evaluations > max_evaluations:
                    raise ArithmeticError("pole refinement evaluation budget exceeded")
                return h * (self.spectral(root + h, False)[0] - self.spectral(root - h, False)[0]) / 2
            # Romberg in h^2: a neighbouring pole at the distance s adds a series in (h / s)^2 to the
            # difference, which plain halving would chase down into rounding
            table, uncertainty = [residue(step)], np.inf
            for level in range(1, 10):
                step /= 2
                row = [residue(step)]
                for order in range(1, level + 1):
                    row.append(row[-1] + (row[-1] - table[order - 1]) / (4 ** order - 1))
                change = float(np.max(np.abs(row[-1] - table[-1]))) * np.pi
                table = row
                if change > 4 * uncertainty:
                    break  # rounding has taken over from truncation: keep the best estimate
                if change < uncertainty:
                    r2, uncertainty = row[-1], change
                if uncertainty <= pole_budget:
                    break
            pole_error += uncertainty
            residues.append((root, r2))
            pole_evaluations += 2
            if pole_evaluations > max_evaluations:
                raise ArithmeticError("pole refinement evaluation budget exceeded")
            left = self.spectral(root - regular_step, False)[0].real + r2.real / regular_step
            right = self.spectral(root + regular_step, False)[0].real - r2.real / regular_step
            regular_parts.append((root, regular_step, left, right))
            guided -= np.pi * r2.imag
        # Resonances next to the real axis: a mode leaking through a barrier, or weakly absorbed. One of
        # half width w is R / (u - u_p) with u_p = centre + i w; on a patch much wider than w it is taken
        # out of the integrand and integrated in closed form, since no quadrature finds a peak of width
        # 1e-15. A wider one is left to the quadrature, with breakpoints at its centre.
        found = self.resonances()
        branch = [1, *[v / self.ns for v in self.n.real if v > 0]]
        extra_breaks, patches, removed = [], [], []
        analytic, peaks, trapped = np.zeros(2), np.zeros((2, 3)), np.zeros(2)

        def shares(centre, pol):
            # where the power of a resonance goes: the channels of its polarization at its centre,
            # which share the resonant factor, so that their ratio holds however narrow the peak is
            nonlocal pole_evaluations
            for nudge in (0, 1, -1, 2, -2):
                values = self.spectral(centre * (1 + nudge * 4e-16), True, (pol,))[1]
                pole_evaluations += 1
                if np.all(np.isfinite(values)):
                    values = np.maximum(values, 0)
                    sums = values.sum(1, keepdims=True)
                    return np.divide(values, sums, out=np.zeros((2, 3)), where=sums > 0)
            return np.zeros((2, 3))

        # Resonances closer than a patch (those of identical guides far apart, weakly absorbing or leaky)
        # are taken out together: all of the group as poles and one patch over the group. The residues
        # are fitted on points well outside it, together with those of the poles next to the group; of
        # poles that nearly coincide only the sum of the residues is well determined, and only it matters.
        grouped = set()
        slim = [i for i, (q, _) in enumerate(found) if q.imag <= NARROW * 1e-5 * max(1, q.real)]
        for group in ([[slim[i] for i in g] for g in self._groups([found[i] for i in slim])] if self.local else []):
            where = np.array([complex(found[i][0].real, max(found[i][0].imag, 1e-300)) for i in group])
            modes = [found[i][1] for i in group]
            centre, spread = (where[0].real + where[-1].real) / 2, (where[-1].real - where[0].real) / 2
            others = [complex(p) for p in poles] + [q for i, (q, _) in enumerate(found) if i not in group]
            outside = min((abs(centre - q.real) for q in others), default=np.inf)
            room = min(abs(centre - b) for b in branch) / 100
            step = spread + min(1e-5 * max(1, centre), room, outside / 8)
            far = max(step, min(1e-4 * max(1, centre), room, outside / 8))
            beside = [complex(q.real, max(q.imag, 1e-300)) for q in others if abs(centre - q.real) < 40 * far]
            if len(group) == 1 and (not beside or where[0].imag > NARROW * step):
                continue  # one resonance on its own, or a broad one: below
            grouped.update(group)
            reach = far * (1 + np.arange(len(group) + len(beside) + 3) / 2)
            points = np.r_[centre - reach, centre + reach]
            pole_evaluations += len(points) + 4 + 5 * len(group)
            if pole_evaluations > max_evaluations:
                raise ArithmeticError("pole refinement evaluation budget exceeded")
            values = np.array([self.spectral(x, False)[0] for x in points])
            offset = (points - centre) / far
            terms = np.c_[far / (points[:, None] - np.r_[where, beside][None, :]), np.ones(len(points)), offset, offset ** 2, offset ** 3]
            keep = np.abs(points - centre) < reach[-1]
            fits = [np.linalg.lstsq(terms[rows][:, :columns], values[rows], rcond=None)[0][:len(group)] * far
                    for rows, columns in ((keep, terms.shape[1] - 1), (slice(None), terms.shape[1]))]
            residue = fits[1]
            pole_error += float(np.max(np.abs((fits[1] - fits[0]).sum(0)))) * np.pi
            share = [shares(q.real, pol) for q, pol in zip(where, modes)]
            edges = []
            for edge in (centre - step, centre + step):
                green, channels = self.spectral(edge)
                taken = np.zeros((2, 3))
                for pol in set(modes):
                    resonant = np.maximum(self.spectral(edge, True, (pol,))[1], 0)
                    sums = resonant.sum(1, keepdims=True)
                    split = np.divide(resonant, sums, out=share[modes.index(pol)].copy(), where=sums > 0)
                    taken += split * sum((r / (edge - q)).real for r, q, mode in zip(residue, where, modes) if mode == pol)[:, None]
                lorentzian = sum((r / (edge - q)).real for r, q in zip(residue, where))
                edges.append(np.r_[green.real - lorentzian, (channels - taken).ravel()])
            for r, q, part in zip(residue, where, share):
                inside = (r * (np.log(centre + step - q) - np.log(centre - step - q))).real
                analytic += (r * (np.log(self.maximum - q) - np.log(0 - q))).real
                peaks += part * inside[:, None]
                trapped += inside * (part.sum(1) == 0)
                removed.append((q, r, len(patches), part))
                if q.imag > NARROW * step:  # its tails outside the patch are the quadrature's
                    extra_breaks += [q.real + sign * q.imag * 8 ** k for sign in (-1, 1) for k in range(60) if q.imag * 8 ** k < 1e-2]
            patches.append([centre, step, edges[0], edges[1]])
            extra_breaks += [centre - 30 * step, centre - step, centre + step, centre + 30 * step]
        for number, (pole, pol) in enumerate(found):
            if number in grouped:
                continue
            centre, width = pole.real, pole.imag
            others = [p for p in poles] + [q.real for q, _ in found if q != pole]
            separation = min((abs(centre - p) for p in others), default=np.inf)
            step = min(1e-5 * max(1, centre), min(abs(centre - b) for b in branch) / 100, separation / 8)
            if not width <= NARROW * step:
                scale = max(width, 1e-12)
                reach = min(1e-2, separation / 2)
                extra_breaks += [centre, *[centre + sign * scale * 8 ** k for sign in (-1, 1)
                                           for k in range(60) if scale * 8 ** k < reach]]
                continue
            pole = complex(centre, max(width, 1e-300))  # the limit of a real pole is approached from above
            def residue(h, pole=pole, centre=centre):
                nonlocal pole_evaluations
                pole_evaluations += 2
                if pole_evaluations > max_evaluations:
                    raise ArithmeticError("pole refinement evaluation budget exceeded")
                # exact for a single pole at any offset from the centre of the difference
                return (h * (self.spectral(centre + h, False)[0] - self.spectral(centre - h, False)[0]) / 2
                        * (1 - ((pole - centre) / h) ** 2))
            h = step
            r1 = residue(h)
            uncertainty = np.inf
            for _ in range(12):
                raw = residue(h / 2)
                estimate = (4 * raw - r1) / 3
                change = float(np.max(np.abs(estimate - r1))) * np.pi
                if change > 4 * uncertainty:
                    break  # rounding has taken over from truncation: keep the best estimate
                if change < uncertainty:
                    r2, uncertainty = estimate, change
                if uncertainty <= tolerance / (4 * len(found)):
                    break
                r1, h = raw, h / 2
            pole_error += uncertainty
            share = shares(centre, pol)
            edges = []
            for edge in (centre - step, centre + step):
                green, channels = self.spectral(edge)
                resonant = np.maximum(self.spectral(edge, True, (pol,))[1], 0)
                pole_evaluations += 2
                sums = resonant.sum(1, keepdims=True)
                split = np.divide(resonant, sums, out=share.copy(), where=sums > 0)
                lorentzian = (r2 / (edge - pole)).real
                edges.append(np.r_[green.real - lorentzian, (channels - split * lorentzian[:, None]).ravel()])
            removed.append((pole, r2, len(patches), share))
            patches.append([centre, step, edges[0], edges[1]])
            inside = (r2 * (np.log(centre + step - pole) - np.log(centre - step - pole))).real
            analytic += (r2 * (np.log(self.maximum - pole) - np.log(0 - pole))).real
            peaks += share * inside[:, None]
            trapped += inside * (share.sum(1) == 0)  # nothing escapes and nothing is absorbed: a guided mode
            extra_breaks += [centre - 30 * step, centre - step, centre + step, centre + 30 * step]
        # A patch carries the tails of the resonances of the other patches too: they are taken off its
        # ends, in the total and in the channels, and their part inside it is added in closed form. Left
        # in, the tail of a resonance a few patches away would be read off a straight line.
        for index, (centre, step, left, right) in enumerate(patches):
            for pole, residue, owner, share in removed:
                if owner == index:
                    continue
                for end, edge in ((left, centre - step), (right, centre + step)):
                    tail = (residue / (edge - pole)).real
                    end[:2] -= tail
                    end[2:] -= (share * tail[:, None]).ravel()
                inside = (residue * (np.log(centre + step - pole) - np.log(centre - step - pole))).real
                peaks += share * inside[:, None]
                trapped += inside * (share.sum(1) == 0)

        def integrand(u):
            for root, step, left, right in regular_parts:
                if abs(u - root) < step:
                    fraction = (u - root + step) / (2 * step)
                    return np.r_[left * (1 - fraction) + right * fraction, np.zeros(6)]
            for centre, step, left, right in patches:
                if abs(u - centre) < step:
                    fraction = (u - centre + step) / (2 * step)
                    return left * (1 - fraction) + right * fraction
            green, channels = self.spectral(u)
            # Lossless pole principal parts are imaginary on the real axis.
            # Removing the numerical real remainder prevents false quadrature spikes.
            for root, residue in residues:
                green -= residue.real / (u - root)
            for pole, residue, _, _ in removed:
                green -= residue / (u - pole)
            return np.r_[green.real, channels.ravel()]
        breaks = [0, 1, *[v / self.ns for v in self.n.real if v > 0], self.maximum]
        breaks += [p - 1e-7 * max(1, p) for p in poles] + [p + 1e-7 * max(1, p) for p in poles]
        breaks += extra_breaks
        integral = integrate(integrand, [b for b in breaks if 0 <= b <= self.maximum], tolerance, max_evaluations - pole_evaluations)
        total = 1 + integral.value[:2] + guided + analytic
        guided = guided + trapped
        channels = integral.value[2:].reshape(2, 3) + peaks
        upper, lower, absorbed = channels.T
        balance = np.abs(total - upper - lower - absorbed - guided) / np.maximum(1, np.abs(total))
        error = integral.error + pole_error
        valid = integral.converged and error <= tolerance * max(1, np.max(np.abs(total))) and np.max(balance) <= tolerance and np.min(np.r_[total, upper, lower, absorbed, guided]) >= -tolerance
        return FilmRates(total, upper, lower, guided, absorbed, error, integral.evaluations + pole_evaluations, bool(valid), balance, tuple(poles),
                         tuple(pole for pole, _ in found))

    def pattern(self, theta, phi=0):
        theta, phi = np.broadcast_arrays(theta, phi)
        out = np.zeros(theta.shape + (2,))
        for idx in np.ndindex(theta.shape):
            upper = theta[idx] <= np.pi / 2
            half = self.upper if upper else self.lower
            angle = theta[idx] if upper else np.pi - theta[idx]
            nh = half[0][-1].real
            u = nh / self.ns * np.sin(angle)
            if abs(np.cos(angle)) < 1e-7 or abs(u - 1) < 1e-12:
                angle = max(0, min(angle - 1e-5, np.pi / 2 - 1e-5))
                u = nh / self.ns * np.sin(angle)
            v = complex(outgoing_root(1 - u * u))
            for pol in ("s", "p"):
                hu, hd = self.half(u, self.upper, pol), self.half(u, self.lower, pol)
                ru, rd = hu[0], hd[0]
                projections = ((0, 0), (np.sin(phi[idx]), np.sin(phi[idx]))) if pol == "s" else ((-u, -u), (v * np.cos(phi[idx]), -v * np.cos(phi[idx])))
                for orientation, (plus, minus) in enumerate(projections):
                    up, down = emitted_amplitudes(ru, rd, minus, plus)
                    amplitude = up if upper else down
                    data = hu if upper else hd
                    escape, _ = self.half_power(half, data, pol)
                    out[idx + (orientation,)] += 3 / (8 * np.pi) * (nh / self.ns) ** 2 * np.cos(angle) * escape * abs(amplitude) ** 2 / abs(v) ** 2
        return out
