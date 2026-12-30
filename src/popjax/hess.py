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
    """Lower index and upper weight for continuous cell coordinate u (cell centers at 0..n-1).

    ``n`` is not used; out-of-range indices are handled by the caller.
    """
    i0 = jnp.floor(u)
    t = u - i0
    return i0.astype(jnp.int32), t


def deposit_cic(a, b, w, a0, b0, step, na, nb):
    """Bilinear (cloud-in-cell) deposition of weighted points on a 2-D grid.

    Each point's weight is shared among the four cells whose centers
    surround it, with bilinear weights, so the deposited grid is a
    continuous, piecewise-linear function of the point positions.  This is
    what makes the expected Hess diagram differentiable with respect to
    anything that moves the points (distance modulus, extinction, zero
    points); a nearest-cell histogram would be piecewise constant, with zero
    gradient almost everywhere.  The total weight is conserved for points
    well inside the grid.

    Parameters
    ----------
    a : array_like
        Positions along the first axis, here the true blue-band magnitude A
        [mag].  Any shape; it is flattened.
    b : array_like
        Positions along the second axis, the true red-band magnitude B
        [mag], same size as ``a``.
    w : array_like
        Weights (e.g. expected numbers of stars), same size as ``a``.  The
        output has ``w.dtype``.
    a0, b0 : float
        Lower edges of the grid along each axis [mag].
    step : float
        Cell size, the same on both axes [mag].
    na, nb : int
        Number of cells along each axis.

    Returns
    -------
    jax.Array, shape ``(na, nb)``
        Deposited weight per cell.

    See Also
    --------
    Response.hess : Deposition followed by the observational response.

    Notes
    -----
    Cell (i, j) has center (a0 + (i + 0.5) step, b0 + (j + 0.5) step).
    Points outside the grid lose their weight (smoothly over the edge cell):
    the shares that would fall on cells outside the grid are dropped.  The
    function is linear in ``w``.

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> from popjax.hess import deposit_cic
    >>> H = deposit_cic(jnp.array([20.03]), jnp.array([19.51]), jnp.array([1.0]),
    ...                 a0=19.0, b0=19.0, step=0.02, na=100, nb=100)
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


@dataclass(eq=False)
class HessGrid:
    """Observed Hess bins plus the fine (A, B) grid used internally.

    color = band ``blue`` - band ``red``; the magnitude axis is ``mag_band``
    (``"red"`` or ``"blue"``).  ``step`` is the fine-grid spacing in mag;
    ``pad`` extends the fine grid beyond the Hess limits so stars scattered in
    from outside are counted.

    A ``HessGrid`` defines two grids.  The *Hess bins* are the hard
    (color, magnitude) bins in which the data are counted and the model is
    compared with them.  The *fine grid* is a square grid in the two true
    magnitudes A (blue band) and B (red band), on which the model points are
    deposited and the photometric errors are applied: because the errors in
    the two bands are independent, the error kernel is separable on this
    grid, whereas in (color, magnitude) the errors are correlated.  The fine
    grid covers the region of (A, B) that maps into the Hess limits, plus
    ``pad`` mag on every side.

    Parameters
    ----------
    color_range : tuple of float
        ``(cmin, cmax)``, color limits of the Hess diagram [mag].
    dcolor : float
        Width of the color bins [mag].
    mag_range : tuple of float
        ``(mmin, mmax)``, magnitude limits of the Hess diagram [mag].
    dmag : float
        Height of the magnitude bins [mag].
    blue : str, optional
        Name of the blue band (A), as used in the BC tables / isochrones.
        Default ``"DECam_g"``.
    red : str, optional
        Name of the red band (B).  Default ``"DECam_i"``.
    mag_band : {"red", "blue"}, optional
        Which band is the Hess-diagram magnitude axis.  Default ``"red"``.
        Any value other than ``"red"`` is treated as ``"blue"``.
    step : float, optional
        Fine-grid cell size in A and B [mag].  Default 0.02.  It should be
        small compared with the Hess bins and with the photometric errors.
    pad : float, optional
        Margin [mag] by which the fine grid extends beyond the region that
        maps into the Hess limits, so that stars scattered into the Hess
        diagram from outside it are included.  Default 1.0.

    Attributes
    ----------
    color_edges : ndarray, shape ``(nc + 1,)``
        Color bin edges [mag]: ``color_range[0]`` in steps of ``dcolor`` up
        to ``color_range[1]`` (within half a bin).
    mag_edges : ndarray, shape ``(nm + 1,)``
        Magnitude bin edges [mag], built the same way from ``mag_range`` and
        ``dmag``.
    a0 : float
        Lower edge of the fine grid in A [mag].
    b0 : float
        Lower edge of the fine grid in B [mag].
    na : int
        Number of fine cells in A.
    nb : int
        Number of fine cells in B.

    See Also
    --------
    Response : Completeness, errors and re-binning on this grid.

    Notes
    -----
    With ``mag_band="red"`` the Hess axes are (A - B, B), so the fine grid
    spans ``B`` in ``[mmin - pad, mmax + pad]`` and ``A`` in
    ``[mmin + cmin - pad, mmax + cmax + pad]`` (using the actual outer bin
    edges).  With ``mag_band="blue"`` the axes are (A - B, A), and ``A``
    spans ``[mmin - pad, mmax + pad]``, ``B`` spans
    ``[mmin - cmax - pad, mmax - cmin + pad]``.  ``na`` and ``nb`` are
    rounded up, so the fine grid may extend slightly beyond these limits.

    Examples
    --------
    >>> from popjax.hess import HessGrid
    >>> hg = HessGrid(color_range=(-0.5, 2.0), dcolor=0.05, mag_range=(16.0, 26.5), dmag=0.1,
    ...               blue="DECam_g", red="DECam_i", step=0.02, pad=1.0)
    >>> nc, nm = hg.shape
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

    def _key(self):
        """tuple: the constructor arguments, which fully define the grid."""
        return (tuple(self.color_range), self.dcolor, tuple(self.mag_range), self.dmag, self.blue, self.red,
                self.mag_band, self.step, self.pad)

    def __eq__(self, other):
        """Two grids are equal when they were built with the same arguments."""
        return isinstance(other, HessGrid) and self._key() == other._key()

    def __hash__(self):
        """Hash of the constructor arguments, so a grid can be static JAX pytree data."""
        return hash(self._key())

    def __post_init__(self):
        """Build the Hess bin edges and the fine-grid origin and size."""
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
        """tuple of int: ``(nc, nm)``, the number of color and magnitude bins."""
        return (len(self.color_edges) - 1, len(self.mag_edges) - 1)

    @property
    def a_centers(self):
        """ndarray, shape ``(na,)``: fine-grid cell centers in A (blue band) [mag]."""
        return self.a0 + (np.arange(self.na) + 0.5) * self.step

    @property
    def b_centers(self):
        """ndarray, shape ``(nb,)``: fine-grid cell centers in B (red band) [mag]."""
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
        """Histogram observed stars (true observed mags A, B) on the Hess bins.

        This gives the data counts to compare with the model from
        :meth:`Response.apply` / :meth:`Response.hess`, on exactly the same
        bins.

        Parameters
        ----------
        A : array_like, shape ``(nstar,)``
            Observed magnitudes in the blue band [mag].
        B : array_like, shape ``(nstar,)``
            Observed magnitudes in the red band [mag].

        Returns
        -------
        ndarray, shape ``(nc, nm)``
            Number of stars per (color, magnitude) bin, as floats.

        Notes
        -----
        Uses ``np.histogram2d``: stars outside the Hess limits are dropped,
        and the last bin along each axis includes its upper edge.
        """
        c, m = self.color_mag(np.asarray(A), np.asarray(B))
        h, _, _ = np.histogram2d(c, m, [self.color_edges, self.mag_edges])
        return h


def gaussian_response(centers, step, sigma, bias=None, wing_frac=0.0, wing_scale=3.0):
    """R[k', k] = P(observed in fine cell k' | true value centers[k]) for Gaussian errors.

    ``wing_frac`` > 0 makes it a two-Gaussian mixture: a fraction wing_frac of
    stars has sigma * wing_scale (broad non-Gaussian wings, e.g. from blends
    and bad measurements at the faint end).

    This is the 1-D photometric-error kernel of one band on the fine grid.
    Column ``k`` is the distribution of the observed magnitude of a star
    whose true magnitude is ``centers[k]``, integrated exactly (with error
    functions) over each observed fine cell, so it does not depend on how
    finely the Gaussian is sampled.  Multiplying a vector of true counts by
    ``R`` gives the expected observed counts.

    Parameters
    ----------
    centers : array_like, shape ``(n,)``
        Fine-grid cell centers [mag] (both the true and the observed grid).
    step : float
        Fine-grid cell size [mag].
    sigma : callable
        ``sigma(m) -> array``: Gaussian 1-sigma error [mag] as a function of
        the true magnitude, called with a float ndarray of shape ``(n,)``
        and returning values broadcastable to it.  Values are floored at
        1e-4 mag.
    bias : callable or None, optional
        ``bias(m) -> array``: mean offset of the observed from the true
        magnitude (observed - true) [mag] as a function of the true
        magnitude, called like ``sigma``.  Default None (no bias).
    wing_frac : float, optional
        Fraction of stars, in [0, 1], drawn from the broad component.
        Default 0 (pure Gaussian).
    wing_scale : float, optional
        Width of the broad component in units of ``sigma``.  Default 3.

    Returns
    -------
    ndarray, shape ``(n, n)``
        ``R[k', k]``, observed cell x true cell.  Column sums are 1 except
        where the error distribution extends beyond the grid, whose
        probability is lost.

    See Also
    --------
    Response.gaussian : Builds both bands' kernels and the completeness.

    Examples
    --------
    >>> import numpy as np
    >>> from popjax.hess import gaussian_response
    >>> x = 18.0 + 0.02 * (np.arange(200) + 0.5)
    >>> R = gaussian_response(x, 0.02, lambda m: 0.01 + 0.0 * m)
    """
    x = np.asarray(centers, float)
    s = np.maximum(np.asarray(sigma(x), float), 1e-4)
    mu = x + (0.0 if bias is None else np.asarray(bias(x), float))
    lo = (x - 0.5 * step)[:, None]
    hi = (x + 0.5 * step)[:, None]

    def cell(sd):
        """Probability of each observed cell for every true center, for widths ``sd``."""
        return 0.5 * (erf((hi - mu[None, :]) / (np.sqrt(2) * sd[None, :])) - erf((lo - mu[None, :]) / (np.sqrt(2) * sd[None, :])))
    p = cell(s)
    if wing_frac > 0:
        p = (1 - wing_frac) * p + wing_frac * cell(s * wing_scale)
    return p


@dataclass
class Response:
    """Completeness x per-band error kernels x re-binning, for one HessGrid.

    A ``Response`` maps a grid of expected counts in the *true* fine
    (A, B) magnitudes to expected counts in the *observed* Hess bins.  It
    applies, in order, (1) completeness, cell by cell on the true grid,
    (2) the photometric errors as two separable 1-D kernels,
    ``X = RA @ H @ RB.T``, and (3) an exact-area re-binning of the observed
    fine grid onto the Hess bins.  Every step is linear in the counts, so
    the response can be applied to a total model or to one basis diagram per
    SFH component.

    Usually built with :meth:`gaussian` (analytic errors and completeness)
    or :meth:`from_artificial_stars` (measured from artificial-star tests).
    The constructor also takes the matrices directly (they must have the
    shapes and meaning below).

    Parameters
    ----------
    grid : HessGrid
        The Hess bins and fine grid.
    RA : jax.Array, shape ``(na, na)`` or ``(nclass, na, na)``
        Error kernel of the blue band, ``RA[k', k]`` = probability that a
        star with true A in fine cell ``k`` is observed in cell ``k'``.
        A stack of kernels (with ``RB`` stacked the same way) gives
        correlated errors as a sum of separable terms,
        ``sum_s RA[s] @ H @ RB[s].T`` (see
        :meth:`popjax.artstars.ArtificialStars.kernels`).
    RB : jax.Array, shape ``(nb, nb)`` or ``(nclass, nb, nb)``
        The same for the red band.
    comp : jax.Array, shape ``(na, nb)``
        Completeness (detection probability, 0-1) on the true fine grid.
    rebin_rows : jax.Array, shape ``(nnz,)``
        Flattened fine-cell index ``i * nb + j`` of each re-binning entry.
    rebin_cols : jax.Array, shape ``(nnz,)``
        Flattened Hess-bin index ``ic * nm + im`` of each entry.
    rebin_w : jax.Array, shape ``(nnz,)``
        Fraction of the fine cell's area that lies in that Hess bin.

    Attributes
    ----------
    grid, RA, RB, comp, rebin_rows, rebin_cols, rebin_w
        As above.  ``rebin_*`` form a fixed sparse (fine cell -> Hess bin)
        matrix; fine-cell area outside the Hess limits has no entry.

    See Also
    --------
    HessGrid : Defines the bins and the fine grid.
    gaussian_response : The 1-D Gaussian error kernels.

    Notes
    -----
    ``Response`` is registered as a JAX pytree: the arrays are leaves and
    ``grid`` is static auxiliary data.

    Examples
    --------
    >>> import numpy as np
    >>> from popjax.hess import HessGrid, Response
    >>> hg = HessGrid(color_range=(-0.5, 2.0), dcolor=0.05, mag_range=(16.0, 24.0), dmag=0.1)
    >>> sig = lambda m: 0.01 + 0.2 * np.exp(np.asarray(m) - 24.0)
    >>> comp = lambda m: 1.0 / (1.0 + np.exp(2.63 * (np.asarray(m) - 24.0)))
    >>> R = Response.gaussian(hg, sig, sig, comp_blue=comp, comp_red=comp)
    >>> model = R.hess(A, B, w)  # doctest: +SKIP
    """
    grid: HessGrid
    RA: jnp.ndarray            # (na, na) observed x true, or (nclass, na, na)
    RB: jnp.ndarray            # (nb, nb), or (nclass, nb, nb)
    comp: jnp.ndarray          # (na, nb) completeness on the true fine grid
    rebin_rows: jnp.ndarray    # (nnz,) fine-cell index (flattened)
    rebin_cols: jnp.ndarray    # (nnz,) Hess bin index (flattened)
    rebin_w: jnp.ndarray       # (nnz,) area fraction

    @classmethod
    def gaussian(cls, grid: HessGrid, sigma_blue, sigma_red, comp_blue=None, comp_red=None, comp2d=None,
                 bias_blue=None, bias_red=None, wing_frac=0.0, wing_scale=3.0, dtype=jnp.float32):
        """Gaussian errors sigma_band(true mag), completeness comp_band(true mag) (or comp2d(A, B)).

        ``wing_frac``/``wing_scale``: optional broad error component (see
        gaussian_response).

        Builds a :class:`Response` for magnitude-dependent Gaussian errors
        (optionally biased and with broad wings) and a completeness given as
        functions of the true magnitudes.  All callables are evaluated once,
        here, on the fine-grid cell centers, with NumPy arrays.

        Parameters
        ----------
        grid : HessGrid
            The Hess bins and fine grid.
        sigma_blue : callable
            ``sigma_blue(m) -> array``: 1-sigma error [mag] of the blue band
            as a function of the true blue magnitude, called with
            ``grid.a_centers`` (shape ``(na,)``).
        sigma_red : callable
            ``sigma_red(m) -> array``: the same for the red band, called with
            ``grid.b_centers`` (shape ``(nb,)``).
        comp_blue : callable or None, optional
            ``comp_blue(m) -> array``: completeness (0-1) as a function of
            the true blue magnitude.  None (default) means 1.
        comp_red : callable or None, optional
            ``comp_red(m) -> array``: the same for the red band.  None
            (default) means 1.  The total completeness is
            ``comp_blue(A) * comp_red(B)``.
        comp2d : callable or None, optional
            ``comp2d(A, B) -> array``: a 2-D completeness map, called with
            ``A`` of shape ``(na, 1)`` and ``B`` of shape ``(1, nb)`` and
            returning shape ``(na, nb)``.  If given, it replaces
            ``comp_blue`` and ``comp_red``.  Use it when the detection in one
            band depends on the other.
        bias_blue : callable or None, optional
            ``bias_blue(m) -> array``: mean offset observed - true [mag] of
            the blue band as a function of the true blue magnitude.  None
            (default) means no bias.
        bias_red : callable or None, optional
            The same for the red band.
        wing_frac : float, optional
            Fraction of stars, in [0, 1], with errors ``wing_scale`` times
            larger (both bands).  Default 0.
        wing_scale : float, optional
            Width of the broad error component in units of sigma.  Default 3.
        dtype : jax dtype, optional
            Float type of ``RA``, ``RB``, ``comp`` and ``rebin_w``.  Default
            ``jnp.float32``.

        Returns
        -------
        Response
            The response for ``grid``.

        See Also
        --------
        gaussian_response : The 1-D kernel used for each band.
        """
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

    @classmethod
    def from_artificial_stars(cls, grid: HessGrid, ast, **kwargs):
        """Completeness and error kernels measured from artificial-star tests.

        Parameters
        ----------
        grid : HessGrid
            The Hess bins and fine grid.
        ast : popjax.artstars.ArtificialStars
            The artificial stars (input and output magnitudes, recovery flag).
        **kwargs
            Options of :meth:`popjax.artstars.ArtificialStars.response`
            (kernel node spacing, smoothing of the completeness map, dtype).

        Returns
        -------
        Response
            The response for ``grid``.

        See Also
        --------
        popjax.artstars.ArtificialStars : Readers for AST and crowding files.
        """
        return ast.response(grid, **kwargs)

    @staticmethod
    def _rebin(grid, nsub=5):
        """Exact-area assignment of fine (A', B') cells to Hess bins.

        Each fine cell is split into nsub x nsub sub-cells, each sub-cell goes
        to the Hess bin containing its center (hard bins, like the data), and
        the fractions are merged into a sparse (cell, bin, weight) list.
        Sub-cells outside the Hess limits are dropped.

        Returns ``(rows, cols, w)``: int32 flattened fine-cell and Hess-bin
        indices and float area fractions (multiples of ``1 / nsub**2``).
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
        """True fine grid (na, nb) -> expected Hess counts (nc, nm).

        Applies completeness, the two error kernels and the re-binning:
        ``X = RA @ (H * comp) @ RB.T`` (or, for stacked kernels,
        ``sum_s RA[s] @ (H * comp) @ RB[s].T``), then sums ``X`` into the
        Hess bins with the area fractions.

        Parameters
        ----------
        H : jax.Array, shape ``(na, nb)``
            Expected counts on the true fine (A, B) grid, e.g. from
            :func:`deposit_cic`.

        Returns
        -------
        jax.Array, shape ``(nc, nm)``
            Expected counts in the observed Hess bins (``grid.shape``).
        """
        Hc = H * self.comp
        if self.RA.ndim == 2:
            X = self.RA @ Hc @ self.RB.T
        else:   # stacked kernels (correlated errors): sum over classes of RA[s] @ Hc @ RB[s].T
            X = jnp.einsum("sik,slk->il", jnp.einsum("sij,jk->sik", self.RA, Hc), self.RB)
        x = X.ravel()
        nc, nm = self.grid.shape
        out = jax.ops.segment_sum(x[self.rebin_rows] * self.rebin_w, self.rebin_cols, num_segments=nc * nm)
        return out.reshape(nc, nm)

    def hess(self, A, B, w):
        """Points with true mags (A, B) and weights w -> expected Hess counts.

        Deposits the points on the fine grid with :func:`deposit_cic` and
        applies :meth:`apply`.  Differentiable with respect to ``A``, ``B``
        and ``w``.

        Parameters
        ----------
        A : jax.Array
            True (error-free) blue-band magnitudes [mag], any shape
            (flattened), including distance and extinction.
        B : jax.Array
            True red-band magnitudes [mag], same size as ``A``.
        w : jax.Array
            Expected number of stars at each point, same size as ``A``.

        Returns
        -------
        jax.Array, shape ``(nc, nm)``
            Expected counts in the observed Hess bins.
        """
        g = self.grid
        H = deposit_cic(A, B, w, g.a0, g.b0, g.step, g.na, g.nb)
        return self.apply(H)


def _flatten(r):
    """Pytree flatten: arrays as leaves, the HessGrid as static aux data."""
    return (r.RA, r.RB, r.comp, r.rebin_rows, r.rebin_cols, r.rebin_w), r.grid


def _unflatten(grid, ch):
    """Pytree unflatten: rebuild a Response from its grid and arrays."""
    return Response(grid, *ch)


jax.tree_util.register_pytree_node(Response, _flatten, _unflatten)


# ---------------------------------------------------------------- likelihoods
def poisson_lnlike(model, data, floor=1e-12):
    """Poisson log-likelihood up to a data-only constant: sum(n ln m - m).

    The log of the probability of the observed counts given the model,
    summed over all Hess bins, without the ``-ln(n!)`` term (which does not
    depend on the model).  Maximize it (or sample it) to fit the model.

    Parameters
    ----------
    model : jax.Array
        Expected counts per bin, e.g. shape ``(nc, nm)``.
    data : array_like
        Observed counts per bin, same shape as ``model``.
    floor : float, optional
        Model values are clipped below at ``floor`` before the log, so empty
        model bins do not give ``-inf``.  Default 1e-12.

    Returns
    -------
    jax.Array
        Scalar log-likelihood.

    See Also
    --------
    poisson_lr : The equivalent likelihood-ratio statistic.
    """
    m = jnp.maximum(model, floor)
    return jnp.sum(data * jnp.log(m) - m)


def poisson_lr(model, data, floor=1e-12):
    """Dolphin (2002) Poisson likelihood-ratio statistic, 2 sum(m - n + n ln(n/m)); 0 for a perfect model.

    This equals ``-2 * poisson_lnlike(model, data)`` plus a constant that
    depends only on the data, so minimizing it is the same as maximizing the
    Poisson likelihood.  Its value is a goodness-of-fit measure: it is zero
    when ``model == data`` and behaves like a chi-square for large counts.
    Bins with ``n = 0`` contribute ``2 m``.

    Parameters
    ----------
    model : jax.Array
        Expected counts per bin, e.g. shape ``(nc, nm)``.
    data : array_like
        Observed counts per bin, same shape as ``model``.
    floor : float, optional
        Model values are clipped below at ``floor``.  Default 1e-12.

    Returns
    -------
    jax.Array
        Scalar statistic (>= 0).

    See Also
    --------
    poisson_lnlike : The Poisson log-likelihood.
    """
    m = jnp.maximum(model, floor)
    nlog = jnp.where(data > 0, data * jnp.log(jnp.where(data > 0, data, 1.0) / m), 0.0)
    return 2.0 * jnp.sum(m - data + nlog)
