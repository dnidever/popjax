"""CMD model: star-formation history components -> expected Hess diagram.

A *component* is a box in (log age, [Fe/H]): constant star formation over
[logage_lo, logage_hi) at one [Fe/H].  It is built from the EEP grid's
isochrones at every grid age inside the box, each weighted by the linear
time it covers, so the component's amplitude is the **stellar mass formed**
in the box (Msun).  Everything that does not change during a fit (isochrone
interpolation, BCs, binary secondaries) is precomputed in ``__init__``; the
model evaluation only applies the fit parameters:

* ``mass``  (ncomp,)  stellar mass formed per component [Msun]
* ``dmod``  distance modulus
* ``av``    V-band extinction (linearised per point, see popjax.population)
* ``alpha`` IMF slopes (len = number of IMF segments)
* ``fb``    binary fraction
* ``zp``    optional (nbands,) photometric zero-point offsets added to every
  model magnitude (absorbs colour systematics of the isochrones/BCs; an
  additive shift is exact for binaries too); absent = 0

``hess(params)`` is jit/grad-able; ``basis(params)`` returns one Hess
diagram per component for linear (fixed-nonlinear-parameter) SFH solves.

**Fixed templates.** ``templates`` (ntemp, nc, nm) are extra Hess diagrams
that do not depend on the population parameters, e.g. a Milky Way
foreground model or an empirical background field.  Their amplitudes are
appended to ``mass``: ``mass`` has ``ncomp + ntemp`` entries, ``basis``
returns ``ncomp + ntemp`` diagrams, and ``hess`` adds sum_j a_j T_j.  Use
:meth:`template_from_points` to make one from a list of stars.
"""

from __future__ import annotations

import numpy as np
import jax
import jax.numpy as jnp

from .imf import PowerLawIMF
from .population import SSPPoints


def components_grid(logage_edges, fehs):
    """All (age box x [Fe/H]) components: list of (lo, hi, feh)."""
    return [(lo, hi, f) for f in fehs for lo, hi in zip(logage_edges[:-1], logage_edges[1:])]


class CMDModel:
    def __init__(self, eepgrid, bct, response, components, nsub=4, nq=10, qmin=0.1, av_ref=0.5,
                 imf_breaks=(0.08, 0.5, 300.0), imf_mnorm=(0.08, 100.0), sub_logage=None, templates=None,
                 build_chunk=256):
        self.response = response
        self.templates = None if templates is None else jnp.asarray(np.asarray(templates), jnp.float32)
        if self.templates is not None and self.templates.ndim == 2:
            self.templates = self.templates[None]
        self.grid = response.grid
        self.components = list(components)
        self.imf_breaks, self.imf_mnorm = imf_breaks, imf_mnorm
        bands = (self.grid.blue, self.grid.red)
        iq = {q: k for k, q in enumerate(eepgrid.quantities)}
        ga = np.asarray(eepgrid.logage)
        # sub-ages per component: grid nodes inside the box (or an explicit grid), time weights
        subs, tws = [], []
        for lo, hi, _ in self.components:
            la = np.asarray(sub_logage) if sub_logage is not None else ga
            sel = la[(la >= lo - 1e-6) & (la < hi - 1e-6)]
            if len(sel) == 0:
                sel = np.array([0.5 * (lo + hi)])
            # each sub-age represents the time between the midpoints to its neighbours
            e = np.concatenate([[lo], 0.5 * (sel[1:] + sel[:-1]), [hi]])
            dt = np.diff(10 ** e)
            subs.append(sel)
            tws.append(dt / dt.sum())
        ns = max(len(s) for s in subs)
        la_pad = np.array([np.pad(s, (0, ns - len(s)), mode="edge") for s in subs])
        tw_pad = np.array([np.pad(t, (0, ns - len(t))) for t in tws])
        feh = np.array([c[2] for c in self.components])
        self.sub_logage = la_pad
        self.tw = jnp.asarray(tw_pad, jnp.float32)                      # (ncomp, ns)
        # isochrones at (sub-age, feh), then points: vmap over the flattened batch
        X = np.asarray(la_pad.ravel(), np.float32)
        Y = np.asarray(np.repeat(feh, ns), np.float32)
        # build in chunks of isochrones (the BC interpolation of all points at
        # once can need >100 GB for a few thousand isochrones); fixed chunk
        # size so it compiles once
        build = jax.jit(jax.vmap(lambda x, y: SSPPoints.build(eepgrid(x, y), iq, y, bct, bands, nsub, nq, qmin, av_ref)))
        n = len(X)
        cs = int(min(n, build_chunk))
        parts = []
        for i0 in range(0, n, cs):
            xs, ys = X[i0:i0 + cs], Y[i0:i0 + cs]
            m = len(xs)
            if m < cs:
                xs = np.concatenate([xs, np.full(cs - m, xs[-1], np.float32)])
                ys = np.concatenate([ys, np.full(cs - m, ys[-1], np.float32)])
            part = build(jnp.asarray(xs), jnp.asarray(ys))
            parts.append(jax.tree_util.tree_map(lambda a, m=m: a[:m] if a.ndim >= 1 and a.shape[0] == cs else a, part))
        pts = jax.tree_util.tree_map(lambda *a: jnp.concatenate(a, 0) if a[0].ndim >= 1 and a[0].shape[0] <= cs else a[0], *parts)
        nc = len(self.components)
        self.points = jax.tree_util.tree_map(lambda a: a.reshape((nc, ns) + a.shape[1:]) if a.ndim >= 2 else a, pts)
        # q, dq are shared (not batched) — undo the vmap batching on them
        self.points.q, self.points.dq = pts.q[0], pts.dq[0]

    @property
    def ncomp(self):
        return len(self.components)

    @property
    def ntemp(self):
        return 0 if self.templates is None else int(self.templates.shape[0])

    @property
    def nmass(self):
        """Length of params["mass"]: SFH components, then template amplitudes."""
        return self.ncomp + self.ntemp

    @staticmethod
    def template_from_points(response, A, B, w=None):
        """Expected observed Hess diagram of a fixed list of stars with true
        magnitudes (A, B) in the grid's two bands (apparent, already reddened),
        passed through the same completeness and errors as the model.
        ``w`` weights (default 1 per star)."""
        A = jnp.asarray(A, jnp.float32)
        B = jnp.asarray(B, jnp.float32)
        w = jnp.ones_like(A) if w is None else jnp.asarray(w, jnp.float32)
        return np.asarray(jax.jit(response.hess)(A, B, w))

    # ------------------------------------------------------------ evaluation
    def imf(self, alpha):
        return PowerLawIMF(alpha, self.imf_breaks, self.imf_mnorm)

    def _points(self, params):
        """Positions (A, B) and per-Msun weights of all points, shapes (ncomp, ns, P[, nq])."""
        p = self.points
        ms, mb = p.mags(params["dmod"], params["av"])
        zp = params.get("zp")
        if zp is not None:
            zp = jnp.asarray(zp, ms.dtype)
            ms, mb = ms + zp, mb + zp
        ws, wb = p.weights(self.imf(params["alpha"]), params["fb"])
        tw = self.tw[..., None]
        return ms, mb, ws * tw, wb * tw[..., None]

    def basis(self, params):
        """(ncomp, nc, nm): Hess diagram per Msun formed for each component."""
        ms, mb, ws, wb = self._points(params)

        def one(ms_, mb_, ws_, wb_):
            A = jnp.concatenate([ms_[..., 0].ravel(), mb_[..., 0].ravel()])
            B = jnp.concatenate([ms_[..., 1].ravel(), mb_[..., 1].ravel()])
            w = jnp.concatenate([ws_.ravel(), wb_.ravel()])
            return self.response.hess(A, B, w)

        b = jax.vmap(one)(ms, mb, ws, wb)
        if self.templates is not None:
            b = jnp.concatenate([b, self.templates.astype(b.dtype)], 0)
        return b

    def hess(self, params):
        """Expected Hess counts (nc, nm) for the full parameter set."""
        ms, mb, ws, wb = self._points(params)
        mass = params["mass"]
        m = mass[: self.ncomp, None, None]
        A = jnp.concatenate([ms[..., 0].ravel(), mb[..., 0].ravel()])
        B = jnp.concatenate([ms[..., 1].ravel(), mb[..., 1].ravel()])
        w = jnp.concatenate([(ws * m).ravel(), (wb * m[..., None]).ravel()])
        h = self.response.hess(A, B, w)
        if self.templates is not None:
            h = h + jnp.tensordot(mass[self.ncomp:], self.templates.astype(h.dtype), 1)
        return h
