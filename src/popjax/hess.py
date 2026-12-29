"""Hess-diagram deposition: weighted points -> expected counts in CMD bins.

Pipeline (all linear in the point weights, differentiable in the positions):

1. **Deposit** each point's weight on a fine grid in the two *true*
   magnitudes (A, B) of the color A - B, by cloud-in-cell (bilinear)
   assignment.  Bilinear weights make the result a continuous, piecewise
   linear function of the point positions (distance, reddening), so their
   gradients exist.
2. **Completeness** multiplies the fine grid cell by cell (per-band
   functions of the true magnitudes, or any 2-D array).
3. **Photometric errors** are independent per band, so the error kernel is
   separable in (A, B): ``X = R_A @ H @ R_B.T`` with two small 1-D
   response matrices.  Gaussian errors with magnitude-dependent sigma (and
   optional bias) are built in; matrices from artificial-star tests can be
   used instead.
4. **Re-bin** the observed (A', B') fine grid to the Hess diagram in
   (color = A' - B', mag = B' or A') by the exact area each fine cell has
   in each Hess bin (a fixed sparse matrix), so the model is integrated over
   the same hard bins as the data.

Working in (A, B) avoids the color-magnitude error correlation entirely.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import jax
import jax.numpy as jnp
from scipy.special import erf


def _cic_1d(u, n):
    """Lower index and upper weight for continuous cell coordinate u (cell centers at 0..n-1)."""
    i0 = jnp.floor(u)
    t = u - i0
    return i0.astype(jnp.int32), t


def deposit_cic(a, b, w, a0, b0, step, na, nb):
    """Bilinear deposition of weights ``w`` at (a, b) on an (na, nb) grid.

    Cell (i, j) has center (a0 + (i + 0.5) step, b0 + (j + 0.5) step).
    Points outside the grid lose their weight (smoothly over the edge cell).
    """
    ua = (a - a0) / step - 0.5
    ub = (b - b0) / step - 0.5
    ia, ta = _cic_1d(ua.ravel(), na)
    ib, tb = _cic_1d(ub.ravel(), nb)
    w = w.ravel()
    out = jnp.zeros(na * nb, w.dtype)
    for da, wa in ((0, 1 - ta), (1, ta)):
        for db, wb in ((0, 1 - tb), (1, tb)):
            i, j = ia + da, ib + db
            ok = (i >= 0) & (i < na) & (j >= 0) & (j < nb)
            idx = jnp.where(ok, i * nb + j, 0)
            out = out.at[idx].add(jnp.where(ok, w * wa * wb, 0.0))
    return out.reshape(na, nb)


@dataclass
class HessGrid:
    """Observed Hess bins plus the fine (A, B) grid used internally.

    color = band ``blue`` - band ``red``; the magnitude axis is ``mag_band``
    (``"red"`` or ``"blue"``).  ``step`` is the fine-grid spacing in mag;
    ``pad`` extends the fine grid beyond the Hess limits so stars scattered in
    from outside are counted.
    """
    color_range: tuple
    dcolor: float
    mag_range: tuple
    dmag: float
    blue: str = "DECam_g"
    red: str = "DECam_i"
    mag_band: str = "red"
    step: float = 0.02
    pad: float = 1.0
    color_edges: np.ndarray = field(init=False)
    mag_edges: np.ndarray = field(init=False)

    def __post_init__(self):
        self.color_edges = np.arange(self.color_range[0], self.color_range[1] + 0.5 * self.dcolor, self.dcolor)
        self.mag_edges = np.arange(self.mag_range[0], self.mag_range[1] + 0.5 * self.dmag, self.dmag)
        c0, c1 = self.color_edges[0], self.color_edges[-1]
        m0, m1 = self.mag_edges[0], self.mag_edges[-1]
        if self.mag_band == "red":      # B = mag, A = mag + color
            blo, bhi = m0 - self.pad, m1 + self.pad
            alo, ahi = m0 + c0 - self.pad, m1 + c1 + self.pad
        else:                           # A = mag, B = mag - color
            alo, ahi = m0 - self.pad, m1 + self.pad
            blo, bhi = m0 - c1 - self.pad, m1 - c0 + self.pad
        self.a0, self.b0 = alo, blo
        self.na = int(np.ceil((ahi - alo) / self.step))
        self.nb = int(np.ceil((bhi - blo) / self.step))

    @property
    def shape(self):
        return (len(self.color_edges) - 1, len(self.mag_edges) - 1)

    @property
    def a_centers(self):
        return self.a0 + (np.arange(self.na) + 0.5) * self.step

    @property
    def b_centers(self):
        return self.b0 + (np.arange(self.nb) + 0.5) * self.step

    def color_mag(self, A, B):
        """Convert magnitudes in the two bands to Hess-diagram coordinates.

        Parameters
        ----------
        A : array_like
            Magnitudes in the blue band (``self.blue``) [mag].
        B : array_like
            Magnitudes in the red band (``self.red``) [mag], broadcastable
            against ``A``.

        Returns
        -------
        color : array_like
            ``A - B`` [mag].
        mag : array_like
            The Hess-diagram magnitude [mag]: ``B`` if ``mag_band`` is
            ``"red"``, otherwise ``A``.
        """
        return A - B, (B if self.mag_band == "red" else A)

    # British-spelling alias, kept so that older scripts keep working
    colour_mag = color_mag

    def bin_data(self, A, B):
        """Histogram observed stars (true observed mags A, B) on the Hess bins."""
        c, m = self.color_mag(np.asarray(A), np.asarray(B))
        h, _, _ = np.histogram2d(c, m, [self.color_edges, self.mag_edges])
        return h


def gaussian_response(centers, step, sigma, bias=None, wing_frac=0.0, wing_scale=3.0):
    """R[k', k] = P(observed in fine cell k' | true value centers[k]) for Gaussian errors.

    ``wing_frac`` > 0 makes it a two-Gaussian mixture: a fraction wing_frac of
    stars has sigma * wing_scale (broad non-Gaussian wings, e.g. from blends
    and bad measurements at the faint end)."""
    x = np.asarray(centers, float)
    s = np.maximum(np.asarray(sigma(x), float), 1e-4)
    mu = x + (0.0 if bias is None else np.asarray(bias(x), float))
    lo = (x - 0.5 * step)[:, None]
    hi = (x + 0.5 * step)[:, None]

    def cell(sd):
        return 0.5 * (erf((hi - mu[None, :]) / (np.sqrt(2) * sd[None, :])) - erf((lo - mu[None, :]) / (np.sqrt(2) * sd[None, :])))
    p = cell(s)
    if wing_frac > 0:
        p = (1 - wing_frac) * p + wing_frac * cell(s * wing_scale)
    return p


@dataclass
class Response:
    """Completeness x per-band error kernels x re-binning, for one HessGrid."""
    grid: HessGrid
    RA: jnp.ndarray            # (na, na) observed x true
    RB: jnp.ndarray            # (nb, nb)
    comp: jnp.ndarray          # (na, nb) completeness on the true fine grid
    rebin_rows: jnp.ndarray    # (nnz,) fine-cell index (flattened)
    rebin_cols: jnp.ndarray    # (nnz,) Hess bin index (flattened)
    rebin_w: jnp.ndarray       # (nnz,) area fraction

    @classmethod
    def gaussian(cls, grid: HessGrid, sigma_blue, sigma_red, comp_blue=None, comp_red=None, comp2d=None,
                 bias_blue=None, bias_red=None, wing_frac=0.0, wing_scale=3.0, dtype=jnp.float32):
        """Gaussian errors sigma_band(true mag), completeness comp_band(true mag) (or comp2d(A, B)).
        ``wing_frac``/``wing_scale``: optional broad error component (see gaussian_response)."""
        A, B = grid.a_centers, grid.b_centers
        RA = gaussian_response(A, grid.step, sigma_blue, bias_blue, wing_frac, wing_scale)
        RB = gaussian_response(B, grid.step, sigma_red, bias_red, wing_frac, wing_scale)
        if comp2d is not None:
            comp = np.asarray(comp2d(A[:, None], B[None, :]), float)
        else:
            ca = np.ones_like(A) if comp_blue is None else np.asarray(comp_blue(A), float)
            cb = np.ones_like(B) if comp_red is None else np.asarray(comp_red(B), float)
            comp = ca[:, None] * cb[None, :]
        rows, cols, w = cls._rebin(grid)
        return cls(grid, jnp.asarray(RA, dtype), jnp.asarray(RB, dtype), jnp.asarray(comp, dtype),
                   jnp.asarray(rows), jnp.asarray(cols), jnp.asarray(w, dtype))

    @staticmethod
    def _rebin(grid, nsub=5):
        """Exact-area assignment of fine (A', B') cells to Hess bins.

        Each fine cell is split into nsub x nsub sub-cells, each sub-cell goes
        to the Hess bin containing its center (hard bins, like the data), and
        the fractions are merged into a sparse (cell, bin, weight) list.
        Sub-cells outside the Hess limits are dropped.
        """
        nc, nm = grid.shape
        off = ((np.arange(nsub) + 0.5) / nsub - 0.5) * grid.step
        da, db = np.meshgrid(off, off, indexing="ij")
        A = grid.a_centers[:, None, None, None] + da[None, None]
        B = grid.b_centers[None, :, None, None] + db[None, None]
        A, B = np.broadcast_arrays(A, B)
        c, m = grid.color_mag(A, B)
        ic = np.floor((c - grid.color_edges[0]) / grid.dcolor).astype(np.int64)
        im = np.floor((m - grid.mag_edges[0]) / grid.dmag).astype(np.int64)
        ok = (ic >= 0) & (ic < nc) & (im >= 0) & (im < nm)
        cell = np.broadcast_to(np.arange(grid.na * grid.nb).reshape(grid.na, grid.nb)[..., None, None], A.shape)
        key = cell[ok].astype(np.int64) * (nc * nm) + ic[ok] * nm + im[ok]
        u, cnt = np.unique(key, return_counts=True)
        return (u // (nc * nm)).astype(np.int32), (u % (nc * nm)).astype(np.int32), cnt / nsub ** 2

    def apply(self, H):
        """True fine grid (na, nb) -> expected Hess counts (nc, nm)."""
        X = self.RA @ (H * self.comp) @ self.RB.T
        x = X.ravel()
        nc, nm = self.grid.shape
        out = jax.ops.segment_sum(x[self.rebin_rows] * self.rebin_w, self.rebin_cols, num_segments=nc * nm)
        return out.reshape(nc, nm)

    def hess(self, A, B, w):
        """Points with true mags (A, B) and weights w -> expected Hess counts."""
        g = self.grid
        H = deposit_cic(A, B, w, g.a0, g.b0, g.step, g.na, g.nb)
        return self.apply(H)


def _flatten(r):
    return (r.RA, r.RB, r.comp, r.rebin_rows, r.rebin_cols, r.rebin_w), r.grid


def _unflatten(grid, ch):
    return Response(grid, *ch)


jax.tree_util.register_pytree_node(Response, _flatten, _unflatten)


# ---------------------------------------------------------------- likelihoods
def poisson_lnlike(model, data, floor=1e-12):
    """Poisson log-likelihood up to a data-only constant: sum(n ln m - m)."""
    m = jnp.maximum(model, floor)
    return jnp.sum(data * jnp.log(m) - m)


def poisson_lr(model, data, floor=1e-12):
    """Dolphin (2002) Poisson likelihood-ratio statistic, 2 sum(m - n + n ln(n/m)); 0 for a perfect model."""
    m = jnp.maximum(model, floor)
    nlog = jnp.where(data > 0, data * jnp.log(jnp.where(data > 0, data, 1.0) / m), 0.0)
    return 2.0 * jnp.sum(m - data + nlog)
