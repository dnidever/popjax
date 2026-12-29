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

**HB mass-loss spread.** ``hb_spread`` (Msun, default 0 = off) smears the
phases after the RGB tip (core He burning, early AGB) over a Gaussian
spread in HB mass.  MIST uses one Reimers eta, so every star of a given age
and [Fe/H] lands on the same HB point.  For a degenerate-core star the tip
core mass hardly depends on initial mass, so an HB star with dM more mass
lost looks like the HB star of a slightly older isochrone at the same [Fe/H]
(initial mass lower by dM): the post-tip points are taken from ``hb_nodes``
isochrones at age offsets dla = -dM / (dM_ZAHB/dlogage), each with weight
1/hb_nodes, with Gaussian quantiles staggered across a component's
sub-ages.  The spread tapers to 0 for ZAHB initial masses between
``hb_taper`` (non-degenerate cores, where the trick is wrong and the mass
loss negligible).  Shifted ages are clipped to the grid.  Needs an EEP grid
with the HB segments (more than 3 segments).

**Fixed templates.** ``templates`` (ntemp, nc, nm) are extra Hess diagrams
that do not depend on the population parameters, e.g. a Milky Way
foreground model or an empirical background field.  Their amplitudes are
appended to ``mass``: ``mass`` has ``ncomp + ntemp`` entries, ``basis``
returns ``ncomp + ntemp`` diagrams, and ``hess`` adds sum_j a_j T_j.  Use
:meth:`template_from_points` to make one from a list of stars.
"""

from __future__ import annotations

import dataclasses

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
                 build_chunk=256, hb_spread=0.0, hb_nodes=4, hb_taper=(1.8, 2.2), photometry="bc"):
        """``photometry``: "bc" (magnitudes from the BC tables ``bct``, any grid) or
        "grid" (the EEP grid's own tabulated magnitudes, e.g. BaSTI's or PARSEC's
        DECam mags; extinction coefficients still from ``bct``)."""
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
        self.photometry = photometry
        if photometry == "grid":
            if eepgrid.mags is None:
                raise ValueError("photometry='grid' needs an EEP grid with magnitudes")
            names = [str(n).upper() for n in eepgrid.magnames]
            want = [f"DECAM_{b.split('_')[-1].upper()}MAG" for b in bands]
            imag = jnp.array([names.index(w) for w in want])
            build = jax.jit(jax.vmap(lambda x, y: SSPPoints.build(eepgrid(x, y), iq, y, bct, bands, nsub, nq, qmin, av_ref,
                                                                  mags_eep=eepgrid.interp_mags(x, y)[:, imag])))
        elif photometry == "bc":
            build = jax.jit(jax.vmap(lambda x, y: SSPPoints.build(eepgrid(x, y), iq, y, bct, bands, nsub, nq, qmin, av_ref)))
        else:
            raise ValueError(f"photometry must be 'bc' or 'grid', not {photometry!r}")

        def build_all(X, Y):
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
            return jax.tree_util.tree_map(lambda *a: jnp.concatenate(a, 0) if a[0].ndim >= 1 and a[0].shape[0] <= cs else a[0], *parts)

        pts = build_all(X, Y)
        P = pts.m_lo.shape[-1]
        self.pw = None                                                  # per-point weight multiplier
        self.hb_spread = float(hb_spread)
        if hb_spread > 0:
            seg = list(eepgrid.segments)
            if len(seg) <= 3:
                raise ValueError("hb_spread needs an EEP grid with the post-RGB-tip segments")
            npre = sum(seg[:3]) + 1                                     # rows up to and including the tip
            izahb = sum(seg[:4])                                        # ZACHEB row
            cut = npre * nsub                                           # first post-tip point
            ev = jax.jit(jax.vmap(lambda x, y: 10 ** eepgrid(x, y)[izahb, iq["logMini"]]))
            h = 0.01
            mz = np.asarray(ev(jnp.asarray(X), jnp.asarray(Y)))
            dmdla = (np.asarray(ev(jnp.asarray(X + h), jnp.asarray(Y))) -
                     np.asarray(ev(jnp.asarray(X - h), jnp.asarray(Y)))) / (2 * h)
            lo_t, hi_t = hb_taper
            taper = np.clip((hi_t - mz) / (hi_t - lo_t), 0.0, 1.0)
            ok = np.isfinite(dmdla) & (dmdla < 0) & np.isfinite(taper)
            from scipy.special import ndtri
            K = int(hb_nodes)
            j = np.tile(np.arange(ns), len(self.components))            # sub-age index of each isochrone
            u = (np.arange(K)[None, :] + (j[:, None] + 0.5) / ns) / K   # staggered quantiles (n, K)
            z = ndtri(u)
            # z > 0 = less HB mass = older isochrone (dmdla < 0, so dla > 0)
            dla = np.where(ok[:, None], -hb_spread * taper[:, None] * z / np.where(ok, dmdla, -1.0)[:, None], 0.0)
            self.hb_dlogage = dla
            Xk = np.clip(X[:, None] + dla, float(ga.min()), float(ga.max())).astype(np.float32)
            fields = ("m_lo", "dm", "M0", "k", "M0b", "kb")             # per-point arrays (n, P, ...)
            cat = {f: [getattr(pts, f)[:, :cut]] for f in fields}
            for k in range(K):
                pk = build_all(Xk[:, k], Y)
                for f in fields:
                    cat[f].append(getattr(pk, f)[:, cut:])
            pts = dataclasses.replace(pts, **{f: jnp.concatenate(cat[f], 1) for f in fields})
            self.pw = jnp.asarray(np.concatenate([np.ones(cut), np.full(K * (P - cut), 1.0 / K)]), jnp.float32)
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
        if self.pw is not None:
            tw = tw * self.pw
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
