"""MIST bolometric-correction tables, interpolated in JAX.

The MIST v1 BC tables (``BC_tables/v1/<system>.txz``: one file per [Fe/H],
e.g. ``fehm150.DECam``) are full rectangular grids in Teff (70 values,
2500 K - 1e6 K), logg (26, -4 to 9.5), Av (13, 0-6, Rv = 3.1) and
[Fe/H] (18, -4 to +0.75).  Magnitudes are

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
    m = re.search(r"feh([mp])(\d+)", os.path.basename(fn))
    s = -1 if m.group(1) == "m" else 1
    return s * int(m.group(2)) / 100.0


def read_bc_tables(bcdir, bands=("DECam_g", "DECam_r", "DECam_i", "DECam_z"), rv=3.1):
    """-> dict(logteff (nt,), logg (ng,), feh (nf,), av (na,), bc (nf, na, nt, ng, nband), bands)."""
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
    """Differentiable BC interpolation: ``bct(logte, logg, feh, av) -> (..., nband)``."""

    def __init__(self, logteff, logg, feh, av, bc, bands, dtype=jnp.float32):
        self.logteff = jnp.asarray(logteff, dtype)
        self.logg = jnp.asarray(logg, dtype)
        self.feh = jnp.asarray(feh, dtype)
        self.av = jnp.asarray(av, dtype)
        self.bc = jnp.asarray(bc, dtype)
        self.bands = list(bands)

    @classmethod
    def from_dir(cls, bcdir, bands=("DECam_g", "DECam_r", "DECam_i", "DECam_z"), **kw):
        return cls(**read_bc_tables(bcdir, bands), **kw)

    def save(self, filename):
        np.savez_compressed(filename, logteff=np.asarray(self.logteff, np.float64), logg=np.asarray(self.logg, np.float64),
                            feh=np.asarray(self.feh, np.float64), av=np.asarray(self.av, np.float64),
                            bc=np.asarray(self.bc, np.float32), bands=np.array(self.bands))

    @classmethod
    def load(cls, filename, **kw):
        with np.load(filename) as f:
            return cls(f["logteff"], f["logg"], f["feh"], f["av"], f["bc"], [str(b) for b in f["bands"]], **kw)

    @property
    def nbytes(self):
        return self.bc.size * self.bc.dtype.itemsize

    def _one(self, logte, logg, feh, av, cubic_tg, cubic_fa):
        mt, mf = ("cubic" if cubic_tg else "linear"), ("cubic" if cubic_fa else "linear")
        i_f, w_f = _weights_1d(self.feh, feh, mf)
        i_a, w_a = _weights_1d(self.av, av, mf)
        i_t, w_t = _weights_1d(self.logteff, logte, mt)
        i_g, w_g = _weights_1d(self.logg, logg, mt)
        # one combined gather -> (4,4,4,4,nband); chained [i][:, j]... indexing
        # materialises huge intermediates under vmap without jit
        sub = self.bc[i_f[:, None, None, None], i_a[None, :, None, None],
                      i_t[None, None, :, None], i_g[None, None, None, :]]
        return jnp.einsum("a,b,c,d,abcde->e", w_f, w_a, w_t, w_g, sub)

    def __call__(self, logte, logg, feh, av=0.0, cubic_tg=True, cubic_fa=False):
        logte, logg, feh, av = jnp.broadcast_arrays(*(jnp.asarray(x, self.bc.dtype) for x in (logte, logg, feh, av)))
        shp = logte.shape
        f = jax.vmap(lambda a, b, c, d: self._one(a, b, c, d, cubic_tg, cubic_fa))
        r = f(logte.ravel(), logg.ravel(), feh.ravel(), av.ravel())
        return r.reshape(shp + (len(self.bands),))

    def mags(self, logte, logl, logg, feh, av=0.0, **kw):
        """Absolute magnitudes (..., nband) from logTe, logL, logg, [Fe/H], Av."""
        mbol = MBOL_SUN_MIST - 2.5 * jnp.asarray(logl, self.bc.dtype)
        return mbol[..., None] - self(logte, logg, feh, av, **kw)


def _flatten(t):
    return (t.logteff, t.logg, t.feh, t.av, t.bc), tuple(t.bands)


def _unflatten(aux, ch):
    t = object.__new__(BCTable)
    t.logteff, t.logg, t.feh, t.av, t.bc = ch
    t.bands = list(aux)
    return t


jax.tree_util.register_pytree_node(BCTable, _flatten, _unflatten)
