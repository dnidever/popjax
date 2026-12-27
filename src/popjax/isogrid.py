"""EEP isochrone grid with differentiable JAX interpolation in (log age, [M/H]).

The grid is a dense array ``values[iage, imh, eep, quantity]``.  Interpolation
is a tensor product in log age and [M/H] at fixed EEP:

* ``"linear"``: bilinear (C0: gradients jump at grid nodes)
* ``"cubic"``: non-uniform Catmull-Rom / cubic Hermite with finite-difference
  tangents (C1: gradients are continuous; second derivatives jump at nodes).

Both are linear in the node values, so each interpolation is a 4x4 (or 2x2)
weighted sum of tabulated isochrones: cheap, exactly reproduces the grid at
the nodes, and differentiable with respect to (log age, [M/H]) through the
weights.
"""

from __future__ import annotations

import numpy as np
import jax
import jax.numpy as jnp

from .eep import QUANTITIES, segment_bounds


def _weights_1d(x_nodes, x, method):
    """Indices (4,) and weights (4,) so that f(x) = sum_k w_k f[idx_k]."""
    n = x_nodes.shape[0]
    i = jnp.clip(jnp.searchsorted(x_nodes, x, side="right") - 1, 0, n - 2)
    x0 = x_nodes[i]
    x1 = x_nodes[i + 1]
    h = x1 - x0
    t = jnp.clip((x - x0) / h, 0.0, 1.0)
    im1 = jnp.maximum(i - 1, 0)
    ip1 = i + 1
    ip2 = jnp.minimum(i + 2, n - 1)
    idx = jnp.stack([im1, i, ip1, ip2])
    if method == "linear":
        w = jnp.stack([0.0 * t, 1.0 - t, t, 0.0 * t])
        return idx, w
    t2, t3 = t * t, t * t * t
    h00 = 2 * t3 - 3 * t2 + 1
    h10 = t3 - 2 * t2 + t
    h01 = -2 * t3 + 3 * t2
    h11 = t3 - t2
    ci = h10 * h / (x_nodes[ip1] - x_nodes[im1])   # coefficient of tangent m_i
    cj = h11 * h / (x_nodes[ip2] - x_nodes[i])     # coefficient of tangent m_{i+1}
    w = jnp.stack([-ci, h00 - cj, h01 + ci, cj])
    return idx, w


def interp_grid(values, x_nodes, y_nodes, x, y, method="cubic"):
    """Interpolate values[nx, ny, ...] at scalar (x, y)."""
    ix, wx = _weights_1d(x_nodes, x, method)
    iy, wy = _weights_1d(y_nodes, y, method)
    sub = values[ix][:, iy]  # (4, 4, ...)
    return jnp.einsum("a,b,ab...->...", wx, wy, sub)


class EEPGrid:
    """Isochrones on an EEP x log age x [M/H] grid.

    Attributes
    ----------
    logage : (na,) array
    mh : (nm,) array
    values : (na, nm, neep, nq) array of QUANTITIES
    mags : (na, nm, neep, nmag) array or None (stored photometry, optional)
    """

    def __init__(self, logage, mh, values, quantities=QUANTITIES, mags=None, magnames=None,
                 segments=(200, 80, 200), dtype=jnp.float32):
        self.logage = jnp.asarray(logage, dtype)
        self.mh = jnp.asarray(mh, dtype)
        self.values = jnp.asarray(values, dtype)
        self.quantities = list(quantities)
        self.mags = None if mags is None else jnp.asarray(mags, dtype)
        self.magnames = list(magnames) if magnames is not None else []
        self.segments = list(segments)

    # ---------------------------------------------------------------- io
    @classmethod
    def from_dict(cls, d, **kw):
        return cls(d["logage"], d["mh"], d["values"], quantities=d.get("quantities", QUANTITIES),
                   mags=d.get("mags"), magnames=d.get("magnames"), segments=d.get("segments", (200, 80, 200)), **kw)

    @classmethod
    def load(cls, filename, **kw):
        with np.load(filename, allow_pickle=False) as f:
            d = {k: f[k] for k in f.files}
        d["quantities"] = [str(q) for q in d["quantities"]]
        d["magnames"] = [str(q) for q in d["magnames"]] if "magnames" in d else None
        d["segments"] = [int(s) for s in d["segments"]]
        return cls.from_dict(d, **kw)

    def save(self, filename, dtype=np.float32):
        kw = dict(logage=np.asarray(self.logage, np.float64), mh=np.asarray(self.mh, np.float64),
                  values=np.asarray(self.values, dtype), quantities=np.array(self.quantities),
                  segments=np.array(self.segments))
        if self.mags is not None:
            kw.update(mags=np.asarray(self.mags, dtype), magnames=np.array(self.magnames))
        np.savez_compressed(filename, **kw)

    # ---------------------------------------------------------- basics
    @property
    def neep(self):
        return self.values.shape[2]

    @property
    def nbytes(self):
        n = self.values.size * self.values.dtype.itemsize
        if self.mags is not None:
            n += self.mags.size * self.mags.dtype.itemsize
        return n

    def segment_bounds(self):
        return segment_bounds(tuple(((), n) for n in self.segments))

    def subset(self, iage=None, imh=None):
        ia = np.arange(len(self.logage)) if iage is None else np.asarray(iage)
        im = np.arange(len(self.mh)) if imh is None else np.asarray(imh)
        mags = None if self.mags is None else self.mags[ia][:, im]
        return EEPGrid(self.logage[ia], self.mh[im], self.values[ia][:, im], self.quantities,
                       mags, self.magnames, self.segments, dtype=self.values.dtype)

    # ---------------------------------------------------------- interp
    def __call__(self, logage, mh, method="cubic"):
        """(neep, nq) isochrone at (logage, mh).  jit/grad/vmap friendly."""
        return interp_grid(self.values, self.logage, self.mh, logage, mh, method)

    def interp_mags(self, logage, mh, method="cubic"):
        return interp_grid(self.mags, self.logage, self.mh, logage, mh, method)


def tree_flatten(g):
    return (g.logage, g.mh, g.values, g.mags), (tuple(g.quantities), tuple(g.magnames), tuple(g.segments))


def tree_unflatten(aux, children):
    g = object.__new__(EEPGrid)
    g.logage, g.mh, g.values, g.mags = children
    g.quantities, g.magnames, g.segments = (list(a) for a in aux)
    return g


jax.tree_util.register_pytree_node(EEPGrid, tree_flatten, tree_unflatten)
