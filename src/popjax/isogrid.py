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

The main object is :class:`EEPGrid`, which holds the tabulated isochrones
(and, optionally, tabulated magnitudes) and is registered as a JAX pytree, so
it can be passed straight into ``jax.jit``-, ``jax.grad``- and
``jax.vmap``-transformed functions.  :func:`interp_grid` is the underlying
functional interpolator and works on any array with two leading grid axes.
"""

from __future__ import annotations

import numpy as np
import jax
import jax.numpy as jnp

from .eep import QUANTITIES, segment_bounds


def _weights_1d(x_nodes, x, method):
    """Indices (4,) and weights (4,) so that f(x) = sum_k w_k f[idx_k].

    Linear weights put zero on the outer two nodes; cubic weights are the
    non-uniform Catmull-Rom (cubic Hermite) weights, with ``x`` clamped to the
    node range and one-sided tangents at the grid edges.
    """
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
    """Interpolate a 2-D gridded array at one point ``(x, y)``.

    Evaluates a tensor-product interpolant over the two leading axes of
    ``values`` and returns the interpolated trailing block.  For each axis a
    set of four node indices and four weights is computed (see Notes), the
    4x4 neighborhood of tabulated blocks is gathered, and the result is their
    weighted sum.  Because the interpolant is linear in the node values and
    the weights are smooth functions of ``(x, y)``, the result is
    differentiable with respect to ``x`` and ``y`` and the function can be
    used inside ``jax.jit``, ``jax.grad`` and ``jax.vmap``.

    Parameters
    ----------
    values : jax.Array, shape ``(nx, ny, ...)``
        Tabulated values.  The first axis corresponds to ``x_nodes`` and the
        second to ``y_nodes``; any number of trailing axes is allowed (for an
        isochrone grid this is ``(nage, nmh, neep, nq)``).
    x_nodes : jax.Array, shape ``(nx,)``
        Strictly increasing node coordinates of the first axis (for
        :class:`EEPGrid`, log10 age in yr).  Need not be uniformly spaced.
        At least two nodes are required.
    y_nodes : jax.Array, shape ``(ny,)``
        Strictly increasing node coordinates of the second axis (for
        :class:`EEPGrid`, [M/H] in dex).  Need not be uniformly spaced.
        At least two nodes are required.
    x : float or scalar jax.Array
        Coordinate along the first axis at which to interpolate.
    y : float or scalar jax.Array
        Coordinate along the second axis at which to interpolate.
    method : {"cubic", "linear"}, optional
        Interpolation scheme.  ``"linear"`` gives bilinear interpolation (C0);
        ``"cubic"`` (default) gives non-uniform Catmull-Rom / cubic Hermite
        interpolation (C1).  Any value other than ``"linear"`` is treated as
        ``"cubic"``.  This is a Python string and must be static under
        ``jax.jit``.

    Returns
    -------
    jax.Array, shape ``values.shape[2:]``
        The interpolated trailing block at ``(x, y)``.

    Notes
    -----
    For the cubic scheme on the interval ``[x_i, x_{i+1}]`` with
    ``h = x_{i+1} - x_i`` and ``t = (x - x_i) / h``, the interpolant is the
    cubic Hermite form

    ``f(x) = h00(t) f_i + h10(t) h m_i + h01(t) f_{i+1} + h11(t) h m_{i+1}``

    with finite-difference (Catmull-Rom) tangents
    ``m_i = (f_{i+1} - f_{i-1}) / (x_{i+1} - x_{i-1})``.  This is linear in
    ``f_{i-1}, ..., f_{i+2}``, so it reduces to four weights per axis.  At
    the first and last intervals the missing neighbor index is clamped to
    the edge, giving one-sided tangents there.

    Points outside the node range are not extrapolated: ``t`` is clamped to
    ``[0, 1]``, so the result is held at the edge value and the gradient
    with respect to the out-of-range coordinate is zero there.

    The interpolant reproduces the tabulated values exactly at the nodes.

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> from popjax.isogrid import interp_grid
    >>> xn = jnp.array([0.0, 1.0, 2.0, 3.0])
    >>> yn = jnp.array([0.0, 1.0, 2.0])
    >>> vals = xn[:, None] + 10.0 * yn[None, :]   # shape (4, 3)
    >>> f = interp_grid(vals, xn, yn, 1.5, 0.5)   # 0-d array, close to 6.5
    """
    ix, wx = _weights_1d(x_nodes, x, method)
    iy, wy = _weights_1d(y_nodes, y, method)
    sub = values[ix][:, iy]  # (4, 4, ...)
    return jnp.einsum("a,b,ab...->...", wx, wy, sub)


class EEPGrid:
    """Isochrones on an EEP x log age x [M/H] grid, with JAX interpolation.

    An ``EEPGrid`` stores a set of isochrones that have been resampled onto
    equivalent evolutionary points (EEPs; see :mod:`popjax.eep` and
    :mod:`popjax.mist`), so that EEP number ``k`` means the same evolutionary
    point at every (log age, [M/H]) node.  Calling the grid returns the
    isochrone at an arbitrary (log age, [M/H]) by interpolating each EEP
    separately across the grid (see :func:`interp_grid`).  The result is
    differentiable with respect to log age and [M/H], which is what lets
    popjax fit star-formation histories and metallicities by gradient-based
    methods.

    Optionally the grid can also carry tabulated magnitudes on the same EEPs
    (``mags``), interpolated by :meth:`interp_mags`, as an alternative to
    computing magnitudes from bolometric corrections.

    The class is registered as a JAX pytree: the arrays ``logage``, ``mh``,
    ``values`` and ``mags`` are leaves and the name lists and segment sizes
    are static auxiliary data, so an ``EEPGrid`` can be passed as an argument
    to jitted functions.

    Parameters
    ----------
    logage : array_like, shape ``(nage,)``
        Strictly increasing grid nodes in log10 age (age in yr).
    mh : array_like, shape ``(nmh,)``
        Strictly increasing grid nodes in metallicity [M/H] (dex).
    values : array_like, shape ``(nage, nmh, neep, nq)``
        Tabulated quantities at each (age, [M/H], EEP).  The last axis
        follows ``quantities``.
    quantities : sequence of str, optional
        Names of the quantities along the last axis of ``values``.  Default
        is :data:`popjax.eep.QUANTITIES`, i.e. ``("logTe", "logL", "logg",
        "logMcur", "logMini", "logdMini")``: log10 effective temperature (K),
        log10 luminosity (Lsun), log10 surface gravity (cgs), log10 current
        mass (Msun), log10 initial mass (Msun) and log10 of the initial-mass
        interval (Msun) represented by each EEP.
    mags : array_like, shape ``(nage, nmh, neep, nmag)``, optional
        Tabulated absolute magnitudes on the same EEPs.  Default ``None``
        (no stored photometry; :meth:`interp_mags` is then unavailable).
    magnames : sequence of str, optional
        Names of the bands along the last axis of ``mags``.  Default
        ``None``, stored as an empty list.
    segments : sequence of int, optional
        Number of EEP intervals in each evolutionary segment, in order
        (the ``n`` values of the segment table used to build the grid).
        ``neep == sum(segments) + 1``.  Default ``(200, 80, 200)``, the
        481-EEP layout of :data:`popjax.eep.PARSEC_SEGMENTS`.
    dtype : jax.numpy dtype, optional
        Floating-point type for all stored arrays.  Default ``jnp.float32``.

    Attributes
    ----------
    logage : jax.Array, shape ``(nage,)``
        Log10 age nodes (yr).
    mh : jax.Array, shape ``(nmh,)``
        [M/H] nodes (dex).
    values : jax.Array, shape ``(nage, nmh, neep, nq)``
        Tabulated quantities, ordered as ``quantities``.
    quantities : list of str
        Names of the quantities along the last axis of ``values``.
    mags : jax.Array, shape ``(nage, nmh, neep, nmag)``, or None
        Stored photometry, optional.
    magnames : list of str
        Band names along the last axis of ``mags`` (empty if none).
    segments : list of int
        Number of EEP intervals per evolutionary segment.

    See Also
    --------
    popjax.eep.build_eep_grid_parsec : Build the input dict from PARSEC.
    popjax.mist.build_eep_grid_mist : Build the input dict from MIST.
    interp_grid : The interpolation used by ``__call__``.

    Examples
    --------
    >>> import jax
    >>> from popjax import EEPGrid
    >>> grid = EEPGrid.load("parsec_grid.npz")
    >>> iso = grid(9.5, -0.5)               # shape (grid.neep, len(grid.quantities))
    >>> logte = iso[:, grid.quantities.index("logTe")]
    >>> dlogl = jax.grad(lambda a: grid(a, -0.5)[300, 1])(9.5)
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
        """Create a grid from a dictionary of arrays.

        This is the bridge between the grid builders, which return plain
        dictionaries, and ``EEPGrid``.  Keys not used here (for example
        ``"mbol"``, ``"bad"`` or ``"feh_surface"`` from the builders) are
        ignored.

        Parameters
        ----------
        d : dict
            Must contain ``"logage"`` ``(nage,)``, ``"mh"`` ``(nmh,)`` and
            ``"values"`` ``(nage, nmh, neep, nq)``.  May contain
            ``"quantities"`` (default :data:`popjax.eep.QUANTITIES`),
            ``"mags"`` ``(nage, nmh, neep, nmag)`` and ``"magnames"``
            (default ``None``), and ``"segments"`` (default
            ``(200, 80, 200)``).  See the class docstring for meanings.
        **kw
            Further keyword arguments passed to the constructor
            (in practice ``dtype``).

        Returns
        -------
        EEPGrid
            The new grid.

        See Also
        --------
        popjax.eep.build_eep_grid_parsec, popjax.mist.build_eep_grid_mist

        Examples
        --------
        >>> from popjax.eep import build_eep_grid_parsec
        >>> grid = EEPGrid.from_dict(build_eep_grid_parsec(table))
        """
        return cls(d["logage"], d["mh"], d["values"], quantities=d.get("quantities", QUANTITIES),
                   mags=d.get("mags"), magnames=d.get("magnames"), segments=d.get("segments", (200, 80, 200)), **kw)

    @classmethod
    def load(cls, filename, **kw):
        """Load a grid written by :meth:`save`.

        Reads a NumPy ``.npz`` archive (without allowing pickled objects),
        converts the stored name and segment arrays back to Python lists,
        and builds the grid with :meth:`from_dict`.

        Parameters
        ----------
        filename : str or path-like
            Path of the ``.npz`` file.
        **kw
            Further keyword arguments passed to the constructor
            (in practice ``dtype``, default ``jnp.float32``).

        Returns
        -------
        EEPGrid
            The loaded grid.

        Raises
        ------
        KeyError
            If the archive lacks ``logage``, ``mh``, ``values``,
            ``quantities`` or ``segments``.

        See Also
        --------
        save

        Examples
        --------
        >>> grid = EEPGrid.load("mist_grid.npz")
        """
        with np.load(filename, allow_pickle=False) as f:
            d = {k: f[k] for k in f.files}
        d["quantities"] = [str(q) for q in d["quantities"]]
        d["magnames"] = [str(q) for q in d["magnames"]] if "magnames" in d else None
        d["segments"] = [int(s) for s in d["segments"]]
        return cls.from_dict(d, **kw)

    def save(self, filename, dtype=np.float32):
        """Write the grid to a compressed NumPy ``.npz`` file.

        The archive holds ``logage``, ``mh``, ``values``, ``quantities`` and
        ``segments``, plus ``mags`` and ``magnames`` if photometry is
        stored.  It contains only plain arrays (no pickles) and can be read
        back with :meth:`load`.

        Parameters
        ----------
        filename : str or path-like
            Output path.  As with :func:`numpy.savez_compressed`, ``.npz``
            is appended if missing.
        dtype : numpy dtype, optional
            Type used to store ``values`` and ``mags``.  Default
            ``np.float32``.  The node arrays ``logage`` and ``mh`` are
            always stored as float64.

        See Also
        --------
        load

        Examples
        --------
        >>> grid.save("mist_grid.npz")
        """
        kw = dict(logage=np.asarray(self.logage, np.float64), mh=np.asarray(self.mh, np.float64),
                  values=np.asarray(self.values, dtype), quantities=np.array(self.quantities),
                  segments=np.array(self.segments))
        if self.mags is not None:
            kw.update(mags=np.asarray(self.mags, dtype), magnames=np.array(self.magnames))
        np.savez_compressed(filename, **kw)

    # ---------------------------------------------------------- basics
    @property
    def neep(self):
        """int : Number of EEPs per isochrone (``values.shape[2]``)."""
        return self.values.shape[2]

    @property
    def nbytes(self):
        """int : Memory used by ``values`` and ``mags`` (if stored), in bytes."""
        n = self.values.size * self.values.dtype.itemsize
        if self.mags is not None:
            n += self.mags.size * self.mags.dtype.itemsize
        return n

    def segment_bounds(self):
        """EEP index range of each evolutionary segment.

        Useful for selecting a phase (e.g. the main sequence or the RGB)
        from an interpolated isochrone.

        Returns
        -------
        list of tuple of int
            One ``(start, stop)`` pair per segment, usable as
            ``slice(start, stop)`` along the EEP axis.  ``stop`` is
            exclusive, except that the last segment includes its end point.

        See Also
        --------
        popjax.eep.segment_bounds

        Examples
        --------
        >>> start, stop = grid.segment_bounds()[0]
        >>> ms = grid(9.5, -0.5)[start:stop]
        """
        return segment_bounds(tuple(((), n) for n in self.segments))

    def subset(self, iage=None, imh=None):
        """Return a new grid restricted to some age and [M/H] nodes.

        Useful for building smaller grids for testing, or for leaving nodes
        out to test the interpolation against held-out isochrones.

        Parameters
        ----------
        iage : array_like of int, optional
            Indices into ``logage`` to keep.  Default ``None`` keeps all.
            Should select increasing node values, since the interpolation
            requires sorted nodes.
        imh : array_like of int, optional
            Indices into ``mh`` to keep.  Default ``None`` keeps all.

        Returns
        -------
        EEPGrid
            A new grid with the selected nodes, the same quantities,
            magnitudes, segments and dtype.

        Examples
        --------
        >>> coarse = grid.subset(iage=range(0, len(grid.logage), 2))
        """
        ia = np.arange(len(self.logage)) if iage is None else np.asarray(iage)
        im = np.arange(len(self.mh)) if imh is None else np.asarray(imh)
        mags = None if self.mags is None else self.mags[ia][:, im]
        return EEPGrid(self.logage[ia], self.mh[im], self.values[ia][:, im], self.quantities,
                       mags, self.magnames, self.segments, dtype=self.values.dtype)

    # ---------------------------------------------------------- interp
    def __call__(self, logage, mh, method="cubic"):
        """Interpolate the isochrone at (log age, [M/H]).

        jit/grad/vmap friendly: each EEP is interpolated independently
        across the grid with :func:`interp_grid`, so the result is a smooth
        (for ``"cubic"``, C1) function of ``logage`` and ``mh``.

        Parameters
        ----------
        logage : float or scalar jax.Array
            Log10 age (yr).  Values outside the node range are clamped to the
            nearest edge (no extrapolation).
        mh : float or scalar jax.Array
            Metallicity [M/H] (dex).  Clamped to the node range like
            ``logage``.
        method : {"cubic", "linear"}, optional
            Interpolation scheme, see :func:`interp_grid`.  Default
            ``"cubic"``.

        Returns
        -------
        jax.Array, shape ``(neep, nq)``
            The isochrone.  Rows are EEPs in order; columns follow
            ``self.quantities`` (by default logTe, logL, logg, logMcur,
            logMini, logdMini).

        Examples
        --------
        >>> iso = grid(9.5, -0.5)
        >>> logl = iso[:, grid.quantities.index("logL")]
        """
        return interp_grid(self.values, self.logage, self.mh, logage, mh, method)

    def interp_mags(self, logage, mh, method="cubic"):
        """Interpolate the stored magnitudes at (log age, [M/H]).

        Same interpolation as :meth:`__call__`, applied to ``mags``.  Only
        available when the grid was built with tabulated photometry.

        Parameters
        ----------
        logage : float or scalar jax.Array
            Log10 age (yr), clamped to the node range.
        mh : float or scalar jax.Array
            Metallicity [M/H] (dex), clamped to the node range.
        method : {"cubic", "linear"}, optional
            Interpolation scheme, see :func:`interp_grid`.  Default
            ``"cubic"``.

        Returns
        -------
        jax.Array, shape ``(neep, nmag)``
            Absolute magnitudes per EEP; columns follow ``self.magnames``.

        Raises
        ------
        TypeError
            If no magnitudes are stored (``mags`` is ``None``).

        Examples
        --------
        >>> m = grid.interp_mags(9.5, -0.5)
        >>> g = m[:, grid.magnames.index("DECAM_GMAG")]
        """
        return interp_grid(self.mags, self.logage, self.mh, logage, mh, method)


def tree_flatten(g):
    """Split an EEPGrid into pytree leaves (arrays) and static auxiliary data."""
    return (g.logage, g.mh, g.values, g.mags), (tuple(g.quantities), tuple(g.magnames), tuple(g.segments))


def tree_unflatten(aux, children):
    """Rebuild an EEPGrid from :func:`tree_flatten` output, bypassing ``__init__``."""
    g = object.__new__(EEPGrid)
    g.logage, g.mh, g.values, g.mags = children
    g.quantities, g.magnames, g.segments = (list(a) for a in aux)
    return g


jax.tree_util.register_pytree_node(EEPGrid, tree_flatten, tree_unflatten)
