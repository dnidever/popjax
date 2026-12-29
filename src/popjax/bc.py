"""MIST bolometric-correction tables, interpolated in JAX.

The MIST v1 BC tables (``BC_tables/v1/<system>.txz``: one file per [Fe/H],
e.g. ``fehm150.DECam``) are full rectangular grids in Teff (70 values,
2500 K - 1e6 K), logg (26, -4 to 9.5), Av (13, 0-6, Rv = 3.1) and
[Fe/H] (18, -4 to +0.75).  Magnitudes are::

    M_band = Mbol - BC_band,   Mbol = 4.74 - 2.5 log L   (MIST convention)

Interpolation is a tensor product over the four axes.  log Teff and logg
use cubic Hermite (C1, same as the isochrone grid); [Fe/H] and Av default
to linear.  Everything is jit/grad/vmap-friendly.
"""

from __future__ import annotations

import glob
import os
import re

import numpy as np
import jax
import jax.numpy as jnp

from .isogrid import _weights_1d

MBOL_SUN_MIST = 4.74


def _feh_from_name(fn):
    """[Fe/H] encoded in a MIST BC file name, e.g. ``fehm150.DECam`` -> -1.5."""
    m = re.search(r"feh([mp])(\d+)", os.path.basename(fn))
    s = -1 if m.group(1) == "m" else 1
    return s * int(m.group(2)) / 100.0


def read_bc_tables(bcdir, bands=("DECam_g", "DECam_r", "DECam_i", "DECam_z"), rv=3.1):
    """Read a directory of MIST BC tables into one rectangular cube.

    Every file in ``bcdir`` whose name starts with ``feh`` (one per [Fe/H],
    as in an unpacked MIST ``BC_tables/v1/<system>.txz`` archive) is read,
    the rows with the requested ``Rv`` are kept, and the requested band
    columns are placed on the (Av, Teff, logg) grid.  The files are stacked
    in order of increasing [Fe/H], which is parsed from the file names.

    Parameters
    ----------
    bcdir : str
        Directory containing the unpacked BC files for one photometric
        system (e.g. ``fehm150.DECam``, ``fehp025.DECam``, ...).
    bands : sequence of str, optional
        Column names of the bands to read, as they appear in the files'
        header.  Default ``("DECam_g", "DECam_r", "DECam_i", "DECam_z")``.
    rv : float, optional
        The extinction-law Rv to keep (rows are matched with
        ``np.isclose``).  Default 3.1.

    Returns
    -------
    dict
        With keys

        ``logteff`` : ndarray, shape ``(nt,)``
            log10 Teff [K] of the grid nodes.
        ``logg`` : ndarray, shape ``(ng,)``
            log g [cgs] of the grid nodes.
        ``feh`` : ndarray, shape ``(nf,)``
            [Fe/H] [dex] of the files, increasing.
        ``av`` : ndarray, shape ``(na,)``
            Av [mag] of the grid nodes.
        ``bc`` : ndarray, shape ``(nf, na, nt, ng, nband)``
            Bolometric corrections [mag].
        ``bands`` : list of str
            The band names, in the order of the last axis of ``bc``.

        The dictionary can be passed directly to :class:`BCTable`
        (``BCTable(**read_bc_tables(...))``).

    Raises
    ------
    ValueError
        If a file, after selecting ``rv``, does not fill the full
        (Av, Teff, logg) grid.

    Notes
    -----
    Column names are taken from the sixth header line of each file.  The
    Teff, logg and Av nodes returned are those of the last file read; all
    files are assumed to share the same grid.

    Examples
    --------
    >>> from popjax.bc import read_bc_tables
    >>> tab = read_bc_tables("BC_tables/DECam", bands=("DECam_g", "DECam_i"))  # doctest: +SKIP
    >>> tab["bc"].shape  # doctest: +SKIP
    """
    files = sorted(glob.glob(os.path.join(bcdir, "feh*")), key=_feh_from_name)
    cube = []
    for fn in files:
        with open(fn) as f:
            hdr = [next(f) for _ in range(6)]
        names = hdr[5].lstrip("#").split()
        d = np.loadtxt(fn, comments="#")
        d = d[np.isclose(d[:, names.index("Rv")], rv)]
        te, lg, av = (np.unique(d[:, names.index(c)]) for c in ("Teff", "logg", "Av"))
        it = np.searchsorted(te, d[:, names.index("Teff")])
        ig = np.searchsorted(lg, d[:, names.index("logg")])
        ia = np.searchsorted(av, d[:, names.index("Av")])
        arr = np.full((len(av), len(te), len(lg), len(bands)), np.nan)
        arr[ia, it, ig] = d[:, [names.index(b) for b in bands]]
        if np.isnan(arr).any():
            raise ValueError(f"{fn}: BC table is not a full grid")
        cube.append(arr)
    return dict(logteff=np.log10(te), logg=lg, feh=np.array([_feh_from_name(f) for f in files]),
                av=av, bc=np.stack(cube), bands=list(bands))


class BCTable:
    """Differentiable BC interpolation: ``bct(logte, logg, feh, av) -> (..., nband)``.

    Holds a rectangular grid of bolometric corrections in ([Fe/H], Av,
    log Teff, log g) for several bands and interpolates it with a tensor
    product of 1-D interpolations.  Calling the object returns the BCs;
    :meth:`mags` turns them into absolute magnitudes.  Everything is
    written in JAX, so the result can be jitted, vmapped and differentiated
    with respect to all four stellar parameters.

    Parameters
    ----------
    logteff : array_like, shape ``(nt,)``
        Grid nodes in log10 Teff [K], increasing.
    logg : array_like, shape ``(ng,)``
        Grid nodes in log g [cgs], increasing.
    feh : array_like, shape ``(nf,)``
        Grid nodes in [Fe/H] [dex], increasing.
    av : array_like, shape ``(na,)``
        Grid nodes in V-band extinction Av [mag], increasing.
    bc : array_like, shape ``(nf, na, nt, ng, nband)``
        Bolometric corrections [mag] on the grid.
    bands : sequence of str
        Band names, in the order of the last axis of ``bc``.
    dtype : jax dtype, optional
        Floating-point type the grid is stored and evaluated in.  Default
        ``jnp.float32``.

    Attributes
    ----------
    logteff, logg, feh, av : jax.Array
        The grid nodes, as ``dtype``.
    bc : jax.Array, shape ``(nf, na, nt, ng, nband)``
        The BC grid, as ``dtype``.
    bands : list of str
        The band names.

    See Also
    --------
    read_bc_tables : Read the MIST tables into the constructor's arguments.

    Notes
    -----
    Along log Teff and log g the interpolation is either cubic Hermite (C1,
    the same scheme as the isochrone grid) or linear; along [Fe/H] and Av
    it is linear or cubic.  Each axis uses a 4-node stencil, so one
    evaluation gathers a ``(4, 4, 4, 4, nband)`` block of the grid.  Inputs
    outside the grid are clamped to the nearest edge along each axis (no
    extrapolation).

    ``BCTable`` is registered as a JAX pytree: the grid arrays are leaves
    and ``bands`` is static auxiliary data, so a table can be passed as an
    argument to jitted functions.

    Examples
    --------
    >>> from popjax.bc import BCTable
    >>> bct = BCTable.load("bc_decam.npz")  # doctest: +SKIP
    >>> bc = bct(3.76, 4.44, 0.0, av=0.1)  # doctest: +SKIP
    >>> M = bct.mags(3.76, 0.0, 4.44, 0.0)  # doctest: +SKIP
    """

    def __init__(self, logteff, logg, feh, av, bc, bands, dtype=jnp.float32):
        self.logteff = jnp.asarray(logteff, dtype)
        self.logg = jnp.asarray(logg, dtype)
        self.feh = jnp.asarray(feh, dtype)
        self.av = jnp.asarray(av, dtype)
        self.bc = jnp.asarray(bc, dtype)
        self.bands = list(bands)

    @classmethod
    def from_dir(cls, bcdir, bands=("DECam_g", "DECam_r", "DECam_i", "DECam_z"), **kw):
        """Build a table from a directory of MIST BC files.

        Parameters
        ----------
        bcdir : str
            Directory with the unpacked ``feh*`` BC files of one photometric
            system (see :func:`read_bc_tables`).
        bands : sequence of str, optional
            Band columns to read.  Default
            ``("DECam_g", "DECam_r", "DECam_i", "DECam_z")``.
        **kw
            Passed to the constructor (e.g. ``dtype``).

        Returns
        -------
        BCTable
            The table, with Rv = 3.1 rows (the :func:`read_bc_tables`
            default).
        """
        return cls(**read_bc_tables(bcdir, bands), **kw)

    def save(self, filename):
        """Save the table to a compressed NumPy ``.npz`` file.

        Reading the text tables is slow, so the usual workflow is to build a
        table once with :meth:`from_dir`, save it, and use :meth:`load`
        afterwards.  The grid nodes are written as float64 and the BCs as
        float32.

        Parameters
        ----------
        filename : str or path-like
            Output file name (``np.savez_compressed`` adds ``.npz`` if it is
            missing).
        """
        np.savez_compressed(filename, logteff=np.asarray(self.logteff, np.float64), logg=np.asarray(self.logg, np.float64),
                            feh=np.asarray(self.feh, np.float64), av=np.asarray(self.av, np.float64),
                            bc=np.asarray(self.bc, np.float32), bands=np.array(self.bands))

    @classmethod
    def load(cls, filename, **kw):
        """Load a table written by :meth:`save`.

        Parameters
        ----------
        filename : str or path-like
            The ``.npz`` file.
        **kw
            Passed to the constructor (e.g. ``dtype``).

        Returns
        -------
        BCTable
            The table.
        """
        with np.load(filename) as f:
            return cls(f["logteff"], f["logg"], f["feh"], f["av"], f["bc"], [str(b) for b in f["bands"]], **kw)

    @property
    def nbytes(self):
        """int: Size of the BC grid ``bc`` in bytes."""
        return self.bc.size * self.bc.dtype.itemsize

    def _one(self, logte, logg, feh, av, cubic_tg, cubic_fa):
        """Interpolated BCs ``(nband,)`` at one scalar (logte, logg, feh, av)."""
        mt, mf = ("cubic" if cubic_tg else "linear"), ("cubic" if cubic_fa else "linear")
        i_f, w_f = _weights_1d(self.feh, feh, mf)
        i_a, w_a = _weights_1d(self.av, av, mf)
        i_t, w_t = _weights_1d(self.logteff, logte, mt)
        i_g, w_g = _weights_1d(self.logg, logg, mt)
        # one combined gather -> (4,4,4,4,nband); chained [i][:, j]... indexing
        # materializes huge intermediates under vmap without jit
        sub = self.bc[i_f[:, None, None, None], i_a[None, :, None, None],
                      i_t[None, None, :, None], i_g[None, None, None, :]]
        return jnp.einsum("a,b,c,d,abcde->e", w_f, w_a, w_t, w_g, sub)

    def __call__(self, logte, logg, feh, av=0.0, cubic_tg=True, cubic_fa=False):
        """Interpolate the bolometric corrections.

        Parameters
        ----------
        logte : float or array_like
            log10 Teff [K].
        logg : float or array_like
            log g [cgs].
        feh : float or array_like
            [Fe/H] [dex].
        av : float or array_like, optional
            V-band extinction Av [mag].  Default 0.
        cubic_tg : bool, optional
            If True (default), cubic Hermite interpolation in log Teff and
            log g; if False, linear.
        cubic_fa : bool, optional
            If True, cubic Hermite interpolation in [Fe/H] and Av; if False
            (default), linear.

        Returns
        -------
        jax.Array, shape ``(..., nband)``
            BC [mag] per band (order of :attr:`bands`), where ``...`` is the
            broadcast shape of the four inputs.

        Notes
        -----
        The inputs are broadcast together, cast to the table's dtype,
        flattened and evaluated with ``jax.vmap``.  Values outside the grid
        are clamped to its edges.
        """
        logte, logg, feh, av = jnp.broadcast_arrays(*(jnp.asarray(x, self.bc.dtype) for x in (logte, logg, feh, av)))
        shp = logte.shape
        f = jax.vmap(lambda a, b, c, d: self._one(a, b, c, d, cubic_tg, cubic_fa))
        r = f(logte.ravel(), logg.ravel(), feh.ravel(), av.ravel())
        return r.reshape(shp + (len(self.bands),))

    def mags(self, logte, logl, logg, feh, av=0.0, **kw):
        """Absolute magnitudes (..., nband) from logTe, logL, logg, [Fe/H], Av.

        Uses the MIST convention ``M_band = Mbol - BC_band`` with
        ``Mbol = 4.74 - 2.5 log10(L / Lsun)`` (``MBOL_SUN_MIST``).  With
        ``av > 0`` the result includes the extinction, since the MIST BCs
        are tabulated as a function of Av.

        Parameters
        ----------
        logte : float or array_like
            log10 Teff [K].
        logl : float or array_like
            log10 (L / Lsun).  Must broadcast against the shape of the BC
            output without its band axis.
        logg : float or array_like
            log g [cgs].
        feh : float or array_like
            [Fe/H] [dex].
        av : float or array_like, optional
            V-band extinction Av [mag].  Default 0.
        **kw
            ``cubic_tg`` / ``cubic_fa``, passed to :meth:`__call__`.

        Returns
        -------
        jax.Array, shape ``(..., nband)``
            Absolute magnitudes [mag] per band (order of :attr:`bands`).
        """
        mbol = MBOL_SUN_MIST - 2.5 * jnp.asarray(logl, self.bc.dtype)
        return mbol[..., None] - self(logte, logg, feh, av, **kw)


def _flatten(t):
    """Pytree flatten: grid arrays as leaves, band names as static aux data."""
    return (t.logteff, t.logg, t.feh, t.av, t.bc), tuple(t.bands)


def _unflatten(aux, ch):
    """Pytree unflatten: rebuild a BCTable without re-casting the leaves."""
    t = object.__new__(BCTable)
    t.logteff, t.logg, t.feh, t.av, t.bc = ch
    t.bands = list(aux)
    return t


jax.tree_util.register_pytree_node(BCTable, _flatten, _unflatten)
