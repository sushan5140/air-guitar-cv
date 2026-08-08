"""
One Euro Filter — smooths a noisy signal while staying responsive to fast
motion, unlike a plain moving average (which lags behind quick movements).
That's exactly the tradeoff we need here: reject small jitter on the wrist
landmark at rest, but track a real strum swipe with minimal added latency.

Reference: Casiez, Roussel, Vogel. "1 Euro Filter: A Simple Speed-based
Low-pass Filter for Noisy Input in Interactive Systems" (CHI 2012).
"""

import math


class OneEuroFilter:
    def __init__(self, min_cutoff: float = 1.0, beta: float = 0.0, d_cutoff: float = 1.0):
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self._x_prev = None
        self._dx_prev = 0.0
        self._t_prev = None

    @staticmethod
    def _alpha(cutoff: float, dt: float) -> float:
        tau = 1.0 / (2 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def reset(self):
        self._x_prev = None
        self._dx_prev = 0.0
        self._t_prev = None

    def filter(self, x: float, t: float) -> float:
        if self._t_prev is None:
            self._x_prev = x
            self._t_prev = t
            return x

        dt = max(t - self._t_prev, 1e-6)

        dx = (x - self._x_prev) / dt
        a_d = self._alpha(self.d_cutoff, dt)
        dx_hat = a_d * dx + (1 - a_d) * self._dx_prev

        cutoff = self.min_cutoff + self.beta * abs(dx_hat)
        a = self._alpha(cutoff, dt)
        x_hat = a * x + (1 - a) * self._x_prev

        self._x_prev = x_hat
        self._dx_prev = dx_hat
        self._t_prev = t
        return x_hat

    @property
    def velocity(self) -> float:
        """Signed rate of change of the filtered signal, in units/second.

        Use this instead of re-differencing consecutive filter() outputs:
        the filter already computes this internally (dx_hat) to decide how
        much to smooth, and manually re-diffing the smoothed output double-
        dampens it, understating real fast motion."""
        return self._dx_prev
