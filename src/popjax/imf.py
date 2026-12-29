"""Piecewise power-law initial mass functions, integrated analytically in JAX.

dN/dm = c_k m^(-alpha_k) on [m_k, m_{k+1}], continuous at the breaks, and
normalized to unit *mass* formed between ``mnorm = (mlo, mhi)``.  So the
weight of an EEP (number of stars per Msun formed) is the integral of dN/dm
over that EEP's initial-mass interval.

The integrals are written so that they stay accurate for the tiny intervals
on the RGB (dM/M ~ 1e-5 in float32) and for alpha -> 1 or 2, and they are
differentiable with respect to the slopes.
"""

from __future__ import annotations

import jax.numpy as jnp

KROUPA_BREAKS = (0.08, 0.5)          # Kroupa (2001) above the brown-dwarf regime
KROUPA_SLOPES = (1.3, 2.3)
SALPETER_SLOPES = (2.35,)


def _exprel(x):
    """(e^x - 1) / x, safe (and with a safe gradient) at x = 0."""
    small = jnp.abs(x) < 1e-4
    xs = jnp.where(small, 1.0, x)
    return jnp.where(small, 1.0 + x / 2 + x * x / 6, jnp.expm1(xs) / xs)


def _powint(lo, width, p):
    """int_lo^{lo+width} m^(p-1) dm for width >= 0, accurate for width << lo and any p."""
    L = jnp.log1p(width / lo)
    return lo ** p * L * _exprel(p * L)


class PowerLawIMF:
    """Continuous piecewise power law.

    Parameters
    ----------
    breaks : sequence of (K+1) floats (or a JAX array) — segment boundaries,
        e.g. (0.08, 0.5, 300).  The first and last are the IMF's mass range.
    slopes : (K,) — alpha_k with dN/dm ∝ m^-alpha_k (Salpeter = 2.35).
    mnorm : (mlo, mhi) — mass range over which the IMF integrates to 1 Msun.
    """

    def __init__(self, slopes=KROUPA_SLOPES, breaks=(0.08, 0.5, 300.0), mnorm=(0.08, 100.0)):
        self.slopes = jnp.atleast_1d(jnp.asarray(slopes, jnp.float32))
        self.breaks = jnp.asarray(breaks, jnp.float32)
        self.mnorm = mnorm
        if self.breaks.shape[0] != self.slopes.shape[0] + 1:
            raise ValueError("need len(breaks) == len(slopes) + 1")

    # unnormalised segment amplitudes (continuity at the breaks)
    def _amps(self):
        a, b = self.slopes, self.breaks
        # c_{k+1} = c_k * m_{k+1}^(alpha_{k+1} - alpha_k)
        logc = jnp.concatenate([jnp.zeros(1), jnp.cumsum((a[1:] - a[:-1]) * jnp.log(b[1:-1]))])
        return jnp.exp(logc)

    def _integral(self, lo, width, moment):
        """sum_k c_k int over [lo, lo+width] ∩ segment k of m^(moment - alpha_k) dm."""
        lo = jnp.asarray(lo, jnp.float32)
        width = jnp.asarray(width, jnp.float32)
        c = self._amps()
        b = self.breaks
        hi = lo + width
        tot = 0.0
        for k in range(self.slopes.shape[0]):
            s_lo = jnp.maximum(lo, b[k])
            # overlap width without forming (hi - lo) from rounded endpoints when inside the segment
            w = width - jnp.maximum(0.0, b[k] - lo) - jnp.maximum(0.0, hi - b[k + 1])
            w = jnp.maximum(w, 0.0)
            s_lo = jnp.minimum(s_lo, b[k + 1])
            tot = tot + c[k] * _powint(s_lo, w, moment + 1.0 - self.slopes[k])
        return tot

    def _norm(self):
        lo, hi = self.mnorm
        return self._integral(lo, hi - lo, 1.0)       # mass in mnorm, unnormalised

    def number(self, lo, width):
        """Stars per Msun formed with initial mass in [lo, lo + width]."""
        return self._integral(lo, width, 0.0) / self._norm()

    def mass(self, lo, width):
        """Msun per Msun formed in [lo, lo + width]."""
        return self._integral(lo, width, 1.0) / self._norm()

    def moment(self, lo, width, k):
        """int over [lo, lo + width] of m^k dN/dm per Msun formed (k = 0: number, 1: mass)."""
        return self._integral(lo, width, float(k)) / self._norm()

    def dndm(self, m):
        """dN/dm per Msun formed (zero outside the IMF range)."""
        m = jnp.asarray(m, jnp.float32)
        c, b, a = self._amps(), self.breaks, self.slopes
        k = jnp.clip(jnp.searchsorted(b, m, side="right") - 1, 0, a.shape[0] - 1)
        inside = (m >= b[0]) & (m <= b[-1])
        return jnp.where(inside, c[k] * m ** (-a[k]), 0.0) / self._norm()


def kroupa(mnorm=(0.08, 100.0), mmax=300.0, slopes=KROUPA_SLOPES):
    return PowerLawIMF(slopes, (0.08, 0.5, mmax), mnorm)


def salpeter(mnorm=(0.08, 100.0), mmin=0.08, mmax=300.0, slope=2.35):
    return PowerLawIMF((slope,), (mmin, mmax), mnorm)
