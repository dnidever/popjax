"""Simple stellar populations as weighted points: isochrone -> (mags, weights).

One isochrone on popjax EEPs becomes a fixed-size set of points:

1. **Sub-sampling.**  Each EEP stands for the initial-mass interval
   [Mini - dMini/2, Mini + dMini/2].  It is split into ``nsub`` equal
   sub-intervals, with the stellar parameters linearly interpolated in EEP
   between neighbouring EEPs.  This spreads the weight along the isochrone so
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
   and are added analytically to the single-star weights.  The IMF describes primaries; weights are divided by the
   mass per primary, 1 + fb <q>, so they stay per Msun formed.
4. **Photometry.**  Absolute magnitudes from the MIST BC tables at A_V = 0,
   plus an extinction coefficient per point and band,
   k = [M(A_V = av_ref) - M(0)] / av_ref, so that the model only needs
   M = M0 + k A_V + mu at fit time (cheap and differentiable).  The
   non-linearity of A_band(A_V) is small for A_V <~ 1; use ``exact_av`` for
   large extinction.

Everything except ``SSPPoints.build`` (numpy-free JAX) is jit/grad friendly.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import jax
import jax.numpy as jnp

from .bc import BCTable


def upsample_isochrone(vals, iq, nsub):
    """(neep, nq) -> sub-sampled (neep*nsub,) logTe, logL, logg, dFeH, M_lo, dM, M_mid."""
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
    """(neep, n) per-EEP columns -> (neep*nsub, n), sampled like ``upsample_isochrone``."""
    neep = arr.shape[0]
    j = (jnp.arange(nsub) + 0.5) / nsub - 0.5
    pos = jnp.clip((jnp.arange(neep)[:, None] + j[None, :]).ravel(), 0, neep - 1)
    e = jnp.arange(neep, dtype=arr.dtype)
    return jax.vmap(lambda y: jnp.interp(pos, e, y), in_axes=1, out_axes=1)(arr)


def _flux(m):
    return 10 ** (-0.4 * m)


@dataclass
class SSPPoints:
    """Points of one or many SSPs (leading batch dims allowed), ready for deposition.

    Arrays (``...`` = batch, P = neep*nsub):
      m_lo, dm : (..., P)        primary initial-mass sub-intervals
      M0, k    : (..., P, nb)    primary absolute mags at A_V=0 and extinction coefficients
      M0b, kb  : (..., P, nq, nb) secondary absolute mags / coefficients (99 = dark)
      q        : (nq,), dq (nq,) q-bin centres and widths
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
        """From one isochrone ``vals`` (neep, nq) of initial [Fe/H] ``mh``.

        ``mags_eep`` (neep, nb): the model set's own absolute magnitudes at
        A_V = 0 in ``bands`` order, used instead of the BC tables for M0 (the
        extinction coefficients still come from the BC tables).

        vmap over (vals, mh) for many isochrones.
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
        """Apparent mags of singles (..., P, nb) and binaries (..., P, nq, nb)."""
        ms = self.M0 + self.k * av + dmod
        m2 = self.M0b + self.kb * av + dmod
        mb = -2.5 * jnp.log10(_flux(ms)[..., None, :] + _flux(m2))
        return ms, mb

    def weights(self, imf, fb):
        """Stars per Msun formed: singles (..., P) and binaries (..., P, nq).

        Singles include the orphan secondaries of dead primaries: a star of
        mass m2 is the secondary of a primary M1 > M_top with q = m2/M1 in
        [qmin, 1], so its weight is fb/(1-qmin) * dm2 * int ξ(M1)/M1 dM1 over
        max(M_top, m2) < M1 < min(M_max, m2/qmin).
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
    return (p.m_lo, p.dm, p.M0, p.k, p.M0b, p.kb, p.q, p.dq), (p.qmin, p.bands)


def _unflatten(aux, ch):
    return SSPPoints(*ch, *aux)


jax.tree_util.register_pytree_node(SSPPoints, _flatten, _unflatten)
