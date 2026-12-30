"""Validate the artificial-star response against a known error model, and plot its kernels.

Draws artificial stars from magnitude-dependent Gaussian errors with a
faint-end bias and logistic completeness (optionally with a fraction of
blends measured too bright in both bands), builds the response with
:class:`popjax.artstars.ArtificialStars`, and compares it with the exact
analytic :meth:`popjax.hess.Response.gaussian`:

* completeness: mean and maximum absolute error on the fine grid;
* a toy population through the AST response, the analytic response and a
  direct Monte Carlo of the same error model (the truth, which includes the
  correlated errors of blends): L1 difference of the Hess diagrams relative
  to the total;
* a figure of the red-band kernel columns at several magnitudes.

Usage::

    python benchmarks/ast_validate.py --out docs/figures/ast_kernels.png [--blend 0.1]
"""

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tests"))
from test_artstars import COMP_A, COMP_B, bias, correlated_normals, make_ast, sig  # noqa: E402

from popjax.hess import HessGrid, Response  # noqa: E402


def main():
    """Run the validation, print a JSON summary and write the figure."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default="ast_kernels.png", help="figure file")
    ap.add_argument("--nast", type=int, default=300_000, help="number of artificial stars")
    ap.add_argument("--blend", type=float, default=0.0, help="fraction of blends in the ASTs")
    ap.add_argument("--split", type=float, nargs="*", default=None,
                    help="dB class edges (default: popjax's DEFAULT_SPLIT; give none for independent errors)")
    ap.add_argument("--rho", type=float, default=0.0, help="correlation of the two bands' Gaussian errors")
    ap.add_argument("--units", choices=("sigma", "mag"), default="sigma", help="units of the --split edges")
    ap.add_argument("--bandwidth", type=float, default=None, help="kernel smoothing width [mag] (default: automatic)")
    a = ap.parse_args()

    hg = HessGrid(color_range=(-0.5, 1.5), dcolor=0.05, mag_range=(19.0, 24.5), dmag=0.1, step=0.02, pad=0.5)
    ast = make_ast(a.nast, blend_frac=a.blend, rho=a.rho)
    kw = {} if a.split is None else dict(split_edges=(a.split or None))
    kw["bandwidth"] = a.bandwidth
    kw["split_units"] = a.units
    Ra = Response.from_artificial_stars(hg, ast, **kw)
    Rg = Response.gaussian(hg, sig, sig, comp_blue=COMP_A, comp_red=COMP_B, bias_blue=bias, bias_red=bias)

    A, B = np.meshgrid(hg.a_centers, hg.b_centers, indexing="ij")
    c, m = hg.color_mag(A, B)
    inside = (c > -0.4) & (c < 1.4) & (m > 19.0) & (m < 24.5)
    cerr = np.abs(np.asarray(Ra.comp) - COMP_A(A) * COMP_B(B))[inside]

    rng = np.random.default_rng(3)
    Bp = rng.uniform(19.0, 25.0, 20_000)
    Ap = Bp + 0.4 + 0.15 * (Bp - 22.0) + 0.05 * rng.standard_normal(Bp.size)
    w = np.ones_like(Ap, np.float32)
    h_gau = np.asarray(Rg.hess(Ap.astype(np.float32), Bp.astype(np.float32), w))
    h_ast = np.asarray(Ra.hess(Ap.astype(np.float32), Bp.astype(np.float32), w))
    # Monte Carlo truth: observe every point nrep times with the AST error model (blends shift both bands)
    nrep = 200
    At, Bt = np.repeat(Ap, nrep), np.repeat(Bp, nrep)
    za, zb = correlated_normals(rng, At.size, a.rho)
    Ao = At + bias(At) + sig(At) * za
    Bo = Bt + bias(Bt) + sig(Bt) * zb
    if a.blend > 0:
        bl = rng.random(At.size) < a.blend
        Ao, Bo = np.where(bl, Ao - 0.75, Ao), np.where(bl, Bo - 0.75, Bo)
    det = (rng.random(At.size) < COMP_A(At)) & (rng.random(At.size) < COMP_B(Bt))
    h_mc = hg.bin_data(Ao[det], Bo[det]) / nrep
    l1 = lambda h: float(np.abs(h - h_mc).sum() / h_mc.sum())
    res = dict(nast=a.nast, blend=a.blend, rho=a.rho, units=a.units, split=a.split, nclass=int(Ra.RA.shape[0]) if Ra.RA.ndim == 3 else 1, comp_mean_abs_err=float(cerr.mean()), comp_max_abs_err=float(cerr.max()),
               ast_total_ratio=float(h_ast.sum() / h_mc.sum()), ast_l1=l1(h_ast), gaussian_l1=l1(h_gau),
               summary=ast.summary(edges=np.arange(19.0, 25.6, 1.0)))
    print(json.dumps(res, indent=1))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    RB = np.asarray(Ra.RB)
    RB = RB.sum(0) if RB.ndim == 3 else RB
    RBg = np.asarray(Rg.RB)
    x = hg.b_centers
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    for mag, col in zip((22.0, 23.0, 24.0, 24.5), ("C0", "C1", "C2", "C3")):
        k = np.argmin(np.abs(x - mag))
        ax.step(x - x[k], RB[:, k] / hg.step, where="mid", color=col, label=f"i = {mag:.1f} (ASTs)")
        ax.plot(x - x[k], RBg[:, k] / hg.step, color=col, ls=":", lw=1.5)
    ax.set_xlim(-1.0 if a.blend else -0.6, 0.6)
    ax.set_xlabel("observed - true i [mag]")
    ax.set_ylabel("probability density [1/mag]")
    ax.set_title("Error kernel from artificial stars (solid) vs Gaussian errors alone (dotted)"
                 + (f", ASTs with {a.blend:.0%} blends" if a.blend else ""), fontsize=9)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(a.out, dpi=130)


if __name__ == "__main__":
    main()
