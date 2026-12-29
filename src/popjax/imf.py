"""Piecewise power-law initial mass functions, integrated analytically in JAX.

The IMF is ``dN/dm = c_k m^(-alpha_k)`` on each segment ``[m_k, m_{k+1}]``,
continuous at the breaks, and normalized to unit *mass* formed between
``mnorm = (mlo, mhi)``.  So the weight of an EEP (number of stars per Msun
formed) is the integral of dN/dm over that EEP's initial-mass interval.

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
    """Continuous piecewise power-law initial mass function.

    The IMF has ``dN/dm = c_k m^(-alpha_k)`` on segment ``k``, which runs
    from ``breaks[k]`` to ``breaks[k + 1]``.  The amplitudes ``c_k`` are
    fixed by requiring dN/dm to be continuous at every interior break, and
    the overall scale is set so that the mass formed between ``mnorm[0]`` and
    ``mnorm[1]`` is exactly 1 Msun.  All the public methods therefore return
    quantities *per Msun formed*, which is what the deposition engine needs
    to turn a stellar mass formed in an SFH component into a number of stars
    per isochrone point.

    Integrals over mass intervals are done analytically, segment by segment,
    in a form that is accurate for very narrow intervals (the EEP intervals
    on the red giant branch have dM/M ~ 1e-5, so in float32 a difference of
    two endpoints would lose most of its precision) and for slopes at which the usual closed form
    has a 0/0 limit (alpha = 1 for the number, alpha = 2 for the mass).
    The results are differentiable with respect to ``slopes``, so the IMF
    slopes can be fit with gradients.

    Parameters
    ----------
    slopes : float or sequence of float or jax.Array, shape ``(K,)``
        Power-law exponents ``alpha_k`` with ``dN/dm ∝ m^-alpha_k``
        (Salpeter = 2.35).  The default is ``KROUPA_SLOPES = (1.3, 2.3)``.
        A scalar is promoted to a one-segment IMF.
    breaks : sequence of float or jax.Array, shape ``(K + 1,)``
        Segment boundaries in increasing order [Msun], e.g. the default
        ``(0.08, 0.5, 300.0)``.  The first and last values are the IMF's
        mass range: dN/dm is zero outside it.
    mnorm : tuple of float, optional
        ``(mlo, mhi)`` [Msun], the mass range over which the IMF integrates
        to 1 Msun of stars formed.  Default ``(0.08, 100.0)``.  Mass that
        lies outside ``breaks`` does not count toward the normalization.

    Attributes
    ----------
    slopes : jax.Array, shape ``(K,)``
        The slopes, as float32.
    breaks : jax.Array, shape ``(K + 1,)``
        The segment boundaries [Msun], as float32.
    mnorm : tuple of float
        The normalization mass range [Msun], stored as given.

    Raises
    ------
    ValueError
        If ``len(breaks) != len(slopes) + 1``.

    See Also
    --------
    kroupa : Two-segment Kroupa (2001) IMF.
    salpeter : Single power-law Salpeter (1955) IMF.

    Notes
    -----
    For an interval ``[lo, lo + width]`` the methods take the lower edge and
    the width rather than the two edges, because for narrow intervals the
    width cannot be recovered accurately from two rounded endpoints.  Each
    segment's piece is computed as

    ``int_lo^(lo + w) m^(p - 1) dm = lo^p L exprel(p L)``, with
    ``L = log1p(w / lo)`` and ``exprel(x) = (e^x - 1) / x``,

    which is exact, has no cancellation for ``w << lo`` and is smooth
    through ``p = 0``.

    The IMF is a plain Python object (not a registered pytree), so it is
    usually built inside the function being traced, from traced slopes.

    Examples
    --------
    >>> from popjax.imf import PowerLawIMF
    >>> imf = PowerLawIMF(slopes=(1.3, 2.3), breaks=(0.08, 0.5, 300.0))
    >>> n = imf.number(0.8, 0.01)   # stars per Msun formed with 0.80 <= m <= 0.81
    >>> f = imf.mass(1.0, 99.0)     # fraction of the formed mass in 1-100 Msun
    """

    def __init__(self, slopes=KROUPA_SLOPES, breaks=(0.08, 0.5, 300.0), mnorm=(0.08, 100.0)):
        self.slopes = jnp.atleast_1d(jnp.asarray(slopes, jnp.float32))
        self.breaks = jnp.asarray(breaks, jnp.float32)
        self.mnorm = mnorm
        if self.breaks.shape[0] != self.slopes.shape[0] + 1:
            raise ValueError("need len(breaks) == len(slopes) + 1")

    # unnormalized segment amplitudes (continuity at the breaks)
    def _amps(self):
        """Unnormalized segment amplitudes ``c_k`` (``c_0 = 1``), shape ``(K,)``."""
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
        """Unnormalized mass in ``mnorm`` (the divisor that makes results per Msun formed)."""
        lo, hi = self.mnorm
        return self._integral(lo, hi - lo, 1.0)       # mass in mnorm, unnormalized

    def number(self, lo, width):
        """Number of stars per Msun formed with initial mass in an interval.

        This is the IMF weight of an isochrone point (an EEP or EEP
        sub-interval): the integral of dN/dm over ``[lo, lo + width]``.
        Parts of the interval outside the IMF's mass range contribute zero.

        Parameters
        ----------
        lo : float or array_like
            Lower edge of the initial-mass interval [Msun], > 0.
        width : float or array_like
            Width of the interval [Msun], >= 0, broadcastable against
            ``lo``.  Passing the width (not the upper edge) keeps narrow
            intervals accurate.

        Returns
        -------
        jax.Array
            Stars per Msun formed, float32, with the broadcast shape of
            ``lo`` and ``width``.

        See Also
        --------
        mass : The same integral weighted by m.
        moment : The general m^k-weighted integral.
        """
        return self._integral(lo, width, 0.0) / self._norm()

    def mass(self, lo, width):
        """Stellar mass per Msun formed in an initial-mass interval.

        The integral of ``m dN/dm`` over ``[lo, lo + width]``, i.e. the
        fraction of the formed mass that is in stars born in that interval.
        Over ``mnorm`` it is 1 by construction.

        Parameters
        ----------
        lo : float or array_like
            Lower edge of the initial-mass interval [Msun], > 0.
        width : float or array_like
            Width of the interval [Msun], >= 0, broadcastable against ``lo``.

        Returns
        -------
        jax.Array
            Msun per Msun formed (dimensionless), float32, with the
            broadcast shape of ``lo`` and ``width``.

        See Also
        --------
        number : The unweighted (number) integral.
        moment : The general m^k-weighted integral.
        """
        return self._integral(lo, width, 1.0) / self._norm()

    def moment(self, lo, width, k):
        """Integral of ``m^k dN/dm`` over an interval, per Msun formed.

        ``k = 0`` gives :meth:`number` and ``k = 1`` gives :meth:`mass`.
        Other moments are used elsewhere, e.g. the -1 moment for the weights
        of orphan binary secondaries whose primaries are already dead.

        Parameters
        ----------
        lo : float or array_like
            Lower edge of the initial-mass interval [Msun], > 0.
        width : float or array_like
            Width of the interval [Msun], >= 0, broadcastable against ``lo``.
        k : int or float
            The moment (power of m).  It is converted with ``float(k)``, so
            it must be a concrete Python/NumPy number, not a traced value.

        Returns
        -------
        jax.Array
            ``int m^k dN/dm dm`` per Msun formed [Msun^k], float32, with the
            broadcast shape of ``lo`` and ``width``.
        """
        return self._integral(lo, width, float(k)) / self._norm()

    def dndm(self, m):
        """The IMF dN/dm per Msun formed, evaluated at given masses.

        Parameters
        ----------
        m : float or array_like
            Initial masses [Msun].

        Returns
        -------
        jax.Array
            dN/dm [stars per Msun of mass interval, per Msun formed],
            float32, same shape as ``m``.  Zero outside the IMF's mass range
            ``[breaks[0], breaks[-1]]``.

        Notes
        -----
        A mass exactly at an interior break is assigned to the upper
        segment; since the IMF is continuous, both give the same value.
        """
        m = jnp.asarray(m, jnp.float32)
        c, b, a = self._amps(), self.breaks, self.slopes
        k = jnp.clip(jnp.searchsorted(b, m, side="right") - 1, 0, a.shape[0] - 1)
        inside = (m >= b[0]) & (m <= b[-1])
        return jnp.where(inside, c[k] * m ** (-a[k]), 0.0) / self._norm()


def kroupa(mnorm=(0.08, 100.0), mmax=300.0, slopes=KROUPA_SLOPES):
    """Two-segment Kroupa (2001) IMF above the brown-dwarf regime.

    Builds a :class:`PowerLawIMF` with breaks at ``(0.08, 0.5, mmax)`` Msun,
    i.e. slope ``slopes[0]`` from 0.08 to 0.5 Msun and ``slopes[1]`` from
    0.5 Msun to ``mmax``.

    Parameters
    ----------
    mnorm : tuple of float, optional
        ``(mlo, mhi)`` [Msun], the range over which the IMF is normalized to
        1 Msun formed.  Default ``(0.08, 100.0)``.
    mmax : float, optional
        Upper mass limit of the IMF [Msun].  Default 300.
    slopes : sequence of float, shape ``(2,)``, optional
        ``(alpha_low, alpha_high)``.  Default ``KROUPA_SLOPES = (1.3, 2.3)``.
        May be traced JAX values (e.g. fitted slopes).

    Returns
    -------
    PowerLawIMF
        The IMF.

    Examples
    --------
    >>> from popjax.imf import kroupa
    >>> imf = kroupa()
    >>> w = imf.number(0.5, 0.1)
    """
    return PowerLawIMF(slopes, (0.08, 0.5, mmax), mnorm)


def salpeter(mnorm=(0.08, 100.0), mmin=0.08, mmax=300.0, slope=2.35):
    """Single power-law Salpeter (1955) IMF.

    Builds a one-segment :class:`PowerLawIMF` with ``dN/dm ∝ m^-slope`` on
    ``[mmin, mmax]``.

    Parameters
    ----------
    mnorm : tuple of float, optional
        ``(mlo, mhi)`` [Msun], the range over which the IMF is normalized to
        1 Msun formed.  Default ``(0.08, 100.0)``.
    mmin : float, optional
        Lower mass limit of the IMF [Msun].  Default 0.08.
    mmax : float, optional
        Upper mass limit of the IMF [Msun].  Default 300.
    slope : float, optional
        The power-law exponent alpha.  Default 2.35 (Salpeter).

    Returns
    -------
    PowerLawIMF
        The IMF.

    Examples
    --------
    >>> from popjax.imf import salpeter
    >>> imf = salpeter(slope=2.35)
    >>> rho = imf.dndm(1.0)
    """
    return PowerLawIMF((slope,), (mmin, mmax), mnorm)
