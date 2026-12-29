"""Simple stellar populations as weighted points: isochrone -> (mags, weights).

One isochrone on popjax EEPs becomes a fixed-size set of points:

1. **Sub-sampling.**  Each EEP stands for the initial-mass interval
   [Mini - dMini/2, Mini + dMini/2].  It is split into ``nsub`` equal
   sub-intervals, with the stellar parameters linearly interpolated in EEP
   between neighboring EEPs.  This spreads the weight along the isochrone so
   that the deposited model is a smooth band rather than a string of dots
   where the EEPs are far apart in the CMD (upper RGB).
2. **Weights.**  Stars per Msun formed = the IMF integrated over each
   sub-interval (:mod:`popjax.imf`).
3. **Binaries.**  A fraction ``fb`` of systems are unresolved binaries with
   mass ratio q drawn from a flat distribution on [qmin, 1], represented by
   ``nq`` q bins.  The secondary lies on the same isochrone at q * M1; its
   flux is added to the primary's.  Secondaries below the isochrone's lowest
   mass are dark.  Primaries above the isochrone's top mass are dead (or in
   masked phases); their secondaries ("orphans") are visible as single stars
   and are added analytically to the single-star weights.  The IMF
   describes primaries; weights are divided by the mass per primary,
   1 + fb <q>, so they stay per Msun formed.
4. **Photometry.**  Absolute magnitudes from the MIST BC tables at A_V = 0,
   plus an extinction coefficient per point and band,
   k = [M(A_V = av_ref) - M(0)] / av_ref, so that the model only needs
   M = M0 + k A_V + mu at fit time (cheap and differentiable).  The
   non-linearity of A_band(A_V) is small for A_V <~ 1; for larger extinction,
   set ``av_ref`` near the expected A_V so the linearization is centered there.

Everything except ``SSPPoints.build`` (numpy-free JAX) is jit/grad friendly.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import jax
import jax.numpy as jnp

from .bc import BCTable


def upsample_isochrone(vals, iq, nsub):
    """Sub-sample an isochrone on EEPs into ``nsub`` points per EEP.

    Each EEP stands for the initial-mass interval ``[Mini - dMini/2,
    Mini + dMini/2]``.  That interval is split into ``nsub`` equal
    sub-intervals, and the stellar parameters of each sub-interval are
    linearly interpolated in EEP number between neighboring EEPs.  This
    spreads the weight along the isochrone, so that a deposited model is a
    smooth band rather than a string of dots where the EEPs are far apart
    in the CMD (e.g., the upper RGB).

    Parameters
    ----------
    vals : jax.Array, shape ``(neep, nquantity)``
        One isochrone, e.g. the output of ``EEPGrid(logage, mh)``.
    iq : dict of str to int
        Column index in ``vals`` of each quantity name.  Must contain
        ``"logTe"``, ``"logL"``, ``"logg"``, ``"logMini"`` and
        ``"logdMini"``; ``"dFeH"`` (change of surface [Fe/H] relative to the
        initial value, dex) is optional and taken as 0 when absent.
    nsub : int
        Number of sub-samples per EEP (>= 1).

    Returns
    -------
    out : dict of str to jax.Array
        Arrays of shape ``(neep * nsub,)``, ordered EEP by EEP:

        ``"logTe"``, ``"logL"``, ``"logg"``, ``"dFeH"``
            Interpolated log10 Teff (K), log10 L (Lsun), log10 g (cgs) and
            surface [Fe/H] change (dex).
        ``"m_lo"``
            Lower edge of each initial-mass sub-interval (Msun).
        ``"dm"``
            Width of each sub-interval, ``dMini / nsub`` (Msun).
        ``"m_mid"``
            Midpoint of each sub-interval, ``m_lo + dm / 2`` (Msun).

    Notes
    -----
    Sub-sample ``i`` of EEP ``e`` sits at the fractional EEP position
    ``e + (i + 0.5) / nsub - 0.5``, clipped to ``[0, neep - 1]``; so the
    outer halves of the first and last EEPs repeat the end values.  The mass
    sub-intervals are computed from each EEP's own Mini and dMini, not
    interpolated.
    """
    neep = vals.shape[0]
    j = (jnp.arange(nsub) + 0.5) / nsub - 0.5                 # offsets within an EEP cell
    pos = jnp.clip((jnp.arange(neep)[:, None] + j[None, :]).ravel(), 0, neep - 1)
    e = jnp.arange(neep, dtype=vals.dtype)
    col = lambda name: jnp.interp(pos, e, vals[:, iq[name]])
    mini = 10 ** vals[:, iq["logMini"]]
    dm = 10 ** vals[:, iq["logdMini"]]
    lo = (mini - 0.5 * dm)[:, None] + (jnp.arange(nsub) / nsub)[None, :] * dm[:, None]
    w = jnp.repeat(dm / nsub, nsub)
    out = dict(logTe=col("logTe"), logL=col("logL"), logg=col("logg"),
               dFeH=col("dFeH") if "dFeH" in iq else jnp.zeros_like(pos),
               m_lo=lo.ravel(), dm=w)
    out["m_mid"] = out["m_lo"] + 0.5 * out["dm"]
    return out


def upsample_columns(arr, nsub):
    """Sub-sample per-EEP columns in the same way as :func:`upsample_isochrone`.

    This is used for any extra per-EEP quantity (e.g., a model set's own
    tabulated magnitudes) that must line up with the sub-sampled points.

    Parameters
    ----------
    arr : jax.Array, shape ``(neep, n)``
        Values at each EEP, one column per quantity.
    nsub : int
        Number of sub-samples per EEP (>= 1).

    Returns
    -------
    out : jax.Array, shape ``(neep * nsub, n)``
        Columns linearly interpolated in EEP number at the sub-sample
        positions of :func:`upsample_isochrone`.
    """
    neep = arr.shape[0]
    j = (jnp.arange(nsub) + 0.5) / nsub - 0.5
    pos = jnp.clip((jnp.arange(neep)[:, None] + j[None, :]).ravel(), 0, neep - 1)
    e = jnp.arange(neep, dtype=arr.dtype)
    return jax.vmap(lambda y: jnp.interp(pos, e, y), in_axes=1, out_axes=1)(arr)


def _flux(m):
    """Relative flux ``10**(-0.4 m)`` of magnitude ``m``."""
    return 10 ** (-0.4 * m)


@dataclass
class SSPPoints:
    """Weighted points of one or many simple stellar populations (SSPs).

    An SSP (one isochrone) is represented by a fixed number ``P = neep *
    nsub`` of primary points, each standing for an initial-mass
    sub-interval, plus ``nq`` binary companions per primary.  The arrays
    hold everything that does not change during a fit: mass intervals,
    absolute magnitudes at A_V = 0 and linear extinction coefficients.
    :meth:`mags` and :meth:`weights` then give the apparent magnitudes and
    weights (stars per Msun formed) for given distance, extinction, IMF and
    binary fraction, cheaply and differentiably, ready for deposition onto
    a Hess diagram (:meth:`popjax.hess.Response.hess`).

    Instances are normally made with :meth:`build`.  The class is a JAX
    pytree, so ``build`` can be vmapped over many isochrones, which gives
    arrays with leading batch dimensions (written ``...`` below).

    Parameters
    ----------
    m_lo : jax.Array, shape ``(..., P)``
        Lower edges of the primaries' initial-mass sub-intervals (Msun).
    dm : jax.Array, shape ``(..., P)``
        Widths of the sub-intervals (Msun).
    M0 : jax.Array, shape ``(..., P, nb)``
        Absolute magnitudes of the primaries at A_V = 0 in each band (mag).
    k : jax.Array, shape ``(..., P, nb)``
        Extinction coefficients of the primaries, ``dM / dA_V`` (mag per
        mag of A_V).
    M0b : jax.Array, shape ``(..., P, nq, nb)``
        Absolute magnitudes of the secondaries at A_V = 0 (mag); 99 marks a
        dark secondary (below the isochrone's lowest mass).
    kb : jax.Array, shape ``(..., P, nq, nb)``
        Extinction coefficients of the secondaries (0 for dark ones).
    q : jax.Array, shape ``(nq,)``
        Centers of the mass-ratio bins.
    dq : jax.Array, shape ``(nq,)``
        Widths of the mass-ratio bins.
    qmin : float
        Lower limit of the flat mass-ratio distribution on ``[qmin, 1]``.
    bands : tuple of str
        Band names, in the order of the last axis of ``M0``, ``k``, ``M0b``
        and ``kb``.

    See Also
    --------
    popjax.model.CMDModel : Builds and combines the points of many isochrones.
    popjax.imf.PowerLawIMF : The IMF used by :meth:`weights`.
    """
    m_lo: jnp.ndarray
    dm: jnp.ndarray
    M0: jnp.ndarray
    k: jnp.ndarray
    M0b: jnp.ndarray
    kb: jnp.ndarray
    q: jnp.ndarray
    dq: jnp.ndarray
    qmin: float
    bands: tuple

    @classmethod
    def build(cls, vals, iq, mh, bct: BCTable, bands=None, nsub=4, nq=10, qmin=0.1, av_ref=0.5, mags_eep=None):
        """Build the points of one isochrone.

        The isochrone is sub-sampled with :func:`upsample_isochrone`.  The
        absolute magnitudes at A_V = 0 and at A_V = ``av_ref`` come from the
        BC tables at each point's (logTe, logL, logg, surface [Fe/H] =
        ``mh + dFeH``); their difference divided by ``av_ref`` is the linear
        extinction coefficient ``k``.  The binary secondaries of mass
        ``q * M1`` lie on the same isochrone: their magnitudes and
        coefficients are interpolated from the primaries' in log10 initial
        mass.  vmap over ``(vals, mh)`` for many isochrones.

        Parameters
        ----------
        vals : jax.Array, shape ``(neep, nquantity)``
            One isochrone on EEPs, e.g. ``EEPGrid(logage, mh)``.
        iq : dict of str to int
            Column index in ``vals`` of each quantity name (see
            :func:`upsample_isochrone` for the required names).
        mh : float
            Initial [Fe/H] of the isochrone (dex).
        bct : popjax.bc.BCTable
            Bolometric-correction table.
        bands : sequence of str, optional
            Bands to compute, a subset of ``bct.bands``, in the order wanted.
            Default None (all of ``bct.bands``).
        nsub : int, optional
            Number of sub-samples per EEP.  Default 4.
        nq : int, optional
            Number of mass-ratio bins of equal width on ``[qmin, 1]``.
            Default 10.
        qmin : float, optional
            Lower limit of the flat mass-ratio distribution.  Default 0.1.
        av_ref : float, optional
            A_V (mag) at which the extinction coefficients are computed.
            Default 0.5 mag.
        mags_eep : jax.Array, shape ``(neep, nb)``, optional
            The model set's own absolute magnitudes at A_V = 0, in ``bands``
            order, used instead of the BC tables for ``M0``.  The extinction
            coefficients still come from the BC tables.  Default None.

        Returns
        -------
        points : SSPPoints
            Points with ``P = neep * nsub`` primaries and ``nb = len(bands)``
            bands.

        Raises
        ------
        ValueError
            If a band in ``bands`` is not in ``bct.bands``.
        KeyError
            If a required quantity is missing from ``iq``.

        Notes
        -----
        The secondaries are interpolated against the running maximum of the
        primaries' log10 initial mass, which guards against tiny
        non-monotonic noise.  Secondaries below the isochrone's lowest mass
        are dark: magnitude 99 and coefficient 0 (finite values keep
        gradients clean).  Secondaries of primaries above the isochrone's top
        mass ("orphans") are not points; :meth:`weights` adds them to the
        single stars.

        Examples
        --------
        >>> iq = {q: k for k, q in enumerate(grid.quantities)}
        >>> pts = SSPPoints.build(grid(9.5, -1.0), iq, -1.0, bct,
        ...                       bands=("DECam_g", "DECam_i"))
        """
        bands = tuple(bands or bct.bands)
        ib = jnp.array([bct.bands.index(b) for b in bands])
        u = upsample_isochrone(vals, iq, nsub)
        feh = mh + u["dFeH"]
        M0 = bct.mags(u["logTe"], u["logL"], u["logg"], feh, 0.0)[..., ib]
        Mr = bct.mags(u["logTe"], u["logL"], u["logg"], feh, av_ref)[..., ib]
        k = (Mr - M0) / av_ref
        if mags_eep is not None:
            M0 = upsample_columns(mags_eep, nsub)
        # secondaries: interpolate the primaries' photometry in log initial mass
        edges = jnp.linspace(qmin, 1.0, nq + 1)
        q = 0.5 * (edges[1:] + edges[:-1])
        dq = jnp.diff(edges)
        lm = jnp.log10(u["m_mid"])
        lm_mono = jax.lax.cummax(lm)                           # guard against tiny non-monotonic noise
        lm2 = lm[:, None] + jnp.log10(q)[None, :]              # (P, nq)
        dark = lm2 < lm_mono[0]
        interp = jax.vmap(lambda y: jnp.interp(lm2, lm_mono, y), in_axes=1, out_axes=-1)
        M0b = jnp.where(dark[..., None], 99.0, interp(M0))   # 99 mag = dark (finite keeps grads clean)
        kb = jnp.where(dark[..., None], 0.0, interp(k))
        return cls(u["m_lo"], u["dm"], M0, k, M0b, kb, q, dq, qmin, bands)

    def mags(self, dmod, av):
        """Apparent magnitudes of the single and binary points.

        Each component's magnitude is ``M = M0 + k * av + dmod``; a binary's
        magnitude is that of the summed flux of the primary and secondary
        (dark secondaries add essentially nothing).

        Parameters
        ----------
        dmod : float or array_like
            Distance modulus (mag).
        av : float or array_like
            V-band extinction A_V (mag).  Usually a scalar; an array must
            broadcast against both the single and the binary point arrays.

        Returns
        -------
        ms : jax.Array, shape ``(..., P, nb)``
            Apparent magnitudes of the primaries as single stars (mag).
        mb : jax.Array, shape ``(..., P, nq, nb)``
            Apparent magnitudes of the unresolved binaries (mag).
        """
        ms = self.M0 + self.k * av + dmod
        m2 = self.M0b + self.kb * av + dmod
        mb = -2.5 * jnp.log10(_flux(ms)[..., None, :] + _flux(m2))
        return ms, mb

    def weights(self, imf, fb):
        """Number of stars per Msun formed for the single and binary points.

        The IMF describes primaries.  A fraction ``1 - fb`` of the systems
        are single and a fraction ``fb`` are binaries, spread over the mass
        ratio bins in proportion to ``dq / (1 - qmin)``.  All weights are
        divided by ``1 + fb <q>``, the mass per primary in units of the
        primary mass (``<q>`` is the mean mass ratio), so that they stay per
        Msun formed including the secondaries.

        Parameters
        ----------
        imf : popjax.imf.PowerLawIMF
            The IMF of the primaries, normalized per Msun formed.  Its
            ``mnorm[1]`` is the upper mass limit of the orphans' primaries.
        fb : float or array_like
            Binary fraction, in ``[0, 1]``.

        Returns
        -------
        ws : jax.Array, shape ``(..., P)``
            Single stars per Msun formed at each point, including the orphan
            secondaries.
        wb : jax.Array, shape ``(..., P, nq)``
            Binary systems per Msun formed at each point and mass-ratio bin.

        Notes
        -----
        Singles include the orphan secondaries of dead primaries: a star of
        mass m2 is the secondary of a primary M1 > M_top with q = m2/M1 in
        [qmin, 1], so its weight is fb/(1-qmin) * dm2 * int ξ(M1)/M1 dM1 over
        max(M_top, m2) < M1 < min(M_max, m2/qmin).  Here M_top is the upper
        edge of the isochrone's last mass sub-interval, M_max is
        ``imf.mnorm[1]``, and m2 is taken at the sub-interval midpoint.
        """
        n1 = imf.number(self.m_lo, self.dm)
        qmean = jnp.sum(self.q * self.dq) / (1.0 - self.qmin)
        norm = 1.0 + fb * qmean
        ws = n1 * (1.0 - fb) / norm
        wb = n1[..., None] * (fb * self.dq / (1.0 - self.qmin)) / norm
        mtop = (self.m_lo[..., -1] + self.dm[..., -1])[..., None]
        m2 = self.m_lo + 0.5 * self.dm
        lo1 = jnp.maximum(mtop, m2)
        hi1 = jnp.minimum(imf.mnorm[1], m2 / self.qmin)
        orphan = imf.moment(lo1, jnp.maximum(hi1 - lo1, 0.0), -1) * self.dm * fb / (1.0 - self.qmin) / norm
        return ws + orphan, wb


def _flatten(p):
    """Pytree flatten: the arrays are children, ``qmin`` and ``bands`` are static."""
    return (p.m_lo, p.dm, p.M0, p.k, p.M0b, p.kb, p.q, p.dq), (p.qmin, p.bands)


def _unflatten(aux, ch):
    """Pytree unflatten: rebuild an :class:`SSPPoints` from children and static data."""
    return SSPPoints(*ch, *aux)


jax.tree_util.register_pytree_node(SSPPoints, _flatten, _unflatten)
