"""Convert SMASH FAKERED artificial-star tables (``FieldNN_complete.fits.gz``) to popjax input.

Each SMASH AST table lists every injected star with its input magnitudes
(``INP_G``, ``INP_I``, apparent, including the field's extinction) and, when
it was recovered, its measured magnitudes and shape parameters.  This script
applies the same selection as the SMASH Field 55 star catalog used for the
fits (detected in g and i, ``|SHARP| < 1``, ``CHI < 2``, errors at or below
the catalog maxima), merges any number of AST runs, and writes an ``.npz``
with ``a_in, b_in, a_out, b_out, recovered`` that
:meth:`popjax.artstars.ArtificialStars.read` loads directly.  It also prints
:meth:`~popjax.artstars.ArtificialStars.summary`.

Usage::

    python benchmarks/smash_ast_prep.py --out f55_asts.npz \\
        /path/GOOD_2/Field55-synth-M3-EBV/Field55_complete.fits.gz [more files ...]
"""

import argparse
import json

import numpy as np


def load_complete(fn, sharp=1.0, chi=2.0, gerr=0.41, ierr=0.45, max_dmag=None):
    """Read one SMASH ``*_complete.fits.gz`` table and apply the catalog cuts.

    Parameters
    ----------
    fn : str
        The FITS table.
    sharp : float, optional
        Keep recovered stars with ``|SHARP| < sharp``.  Default 1.
    chi : float, optional
        Keep recovered stars with ``CHI < chi``.  Default 2.
    gerr, ierr : float, optional
        Maximum g and i errors [mag], the largest values in the Field 55
        catalog (0.40 and 0.44).  Defaults 0.41 and 0.45.
    max_dmag : float or None, optional
        If given, a star counts as recovered only if ``|output - input| <
        max_dmag`` in both bands (the usual AST criterion, e.g. 0.75 mag),
        which rejects matches of faint artificial stars to real stars or
        noise.  Default None (no limit).

    Returns
    -------
    dict
        ``a_in, b_in, a_out, b_out`` (g and i, input and output) [mag] and
        ``recovered`` (bool), one entry per injected star.
    """
    from astropy.io import fits
    d = fits.getdata(fn, 1)
    g_in, i_in = np.asarray(d["INP_G"], float), np.asarray(d["INP_I"], float)
    g, i = np.asarray(d["G"], float), np.asarray(d["I"], float)
    rec = ((np.asarray(d["RECOVERED"]) > 0) & (g < 50) & (i < 50)
           & (np.abs(np.asarray(d["SHARP"], float)) < sharp) & (np.asarray(d["CHI"], float) < chi)
           & (np.asarray(d["GERR"], float) <= gerr) & (np.asarray(d["IERR"], float) <= ierr))
    if max_dmag is not None:
        rec &= (np.abs(g - g_in) < max_dmag) & (np.abs(i - i_in) < max_dmag)
    return dict(a_in=g_in, b_in=i_in, a_out=np.where(rec, g, 99.999), b_out=np.where(rec, i, 99.999), recovered=rec)


def main():
    """Merge the given AST tables, write the ``.npz`` and print a summary."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("files", nargs="+", help="SMASH *_complete.fits.gz tables")
    ap.add_argument("--out", required=True, help="output .npz")
    ap.add_argument("--sharp", type=float, default=1.0)
    ap.add_argument("--chi", type=float, default=2.0)
    ap.add_argument("--gerr", type=float, default=0.41)
    ap.add_argument("--ierr", type=float, default=0.45)
    ap.add_argument("--max-dmag", type=float, default=None, help="recovered only if |out - in| < this in both bands")
    a = ap.parse_args()
    parts = [load_complete(f, a.sharp, a.chi, a.gerr, a.ierr, a.max_dmag) for f in a.files]
    out = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    np.savez_compressed(a.out, **{k: (v.astype(np.float32) if v.dtype.kind == "f" else v) for k, v in out.items()})

    from popjax.artstars import ArtificialStars
    ast = ArtificialStars(out["a_in"], out["b_in"], out["a_out"], out["b_out"], recovered=out["recovered"])
    print(json.dumps(dict(n=len(ast), recovered=float(ast.recovered.mean()),
                          summary=ast.summary(edges=np.arange(15.0, 25.6, 0.5))), indent=1))


if __name__ == "__main__":
    main()
