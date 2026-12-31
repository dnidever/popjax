#!/usr/bin/env python
"""Field 55 foreground comparison: PLR by CMD region and residual figures for several fits.

For each fit directory (output of ``smash_field55.py fit``) this reads
``fit.json`` and ``samples.npz`` and reports the Poisson likelihood ratio
(PLR) at the MAP summed over regions of the (g-i, i) Hess diagram, the
standard ones of ``smash_residuals.py`` (HB, RC, RGB, MS) plus three
foreground regions:

* ``FR``   faint red: 1.1 <= g-i < 1.9, 22 <= i < 23.5 (the excess of the
  field-template fits; Milky Way dwarfs and background galaxies);
* ``BE``   faint blue edge: g-i < 0.25, i >= 21 (blueward of the LMC MS);
* ``BR``   bright red: g-i >= 1.4, i < 22 (nearby disk dwarfs).

The figure has one column per fit: the fitted foreground (templates x MAP
amplitudes), the residual (data - model) / sqrt(model), and the faint-end
color distributions of data and model.

python benchmarks/mw_compare.py DIR [DIR ...] --labels A B ... --png out.png --json out.json
"""

import argparse
import json

import numpy as np

from smash_residuals import REGIONS

FG_REGIONS = dict(
    FR=lambda C, M: (C >= 1.1) & (C < 1.9) & (M >= 22.0) & (M < 23.5),
    BE=lambda C, M: (C < 0.25) & (M >= 21.0),
    BR=lambda C, M: (C >= 1.4) & (M < 22.0),
)


def load(d, bkg=0.05):
    """Data, MAP model (+ flat background), MAP foreground and grids of one fit.

    Parameters
    ----------
    d : str
        Fit directory with ``fit.json`` and ``samples.npz``.
    bkg : float, optional
        Flat background (counts per bin) added to the model, as in the fit.

    Returns
    -------
    dict
        ``data``, ``model``, ``fg`` (ncolor, nmag) arrays, bin centers
        ``cc``, ``mm`` (mag), the fit record ``rec`` and the template
        amplitudes ``amps``.
    """
    rec = json.load(open(f"{d}/fit.json"))
    z = np.load(f"{d}/samples.npz")
    data, mod = z["data"], z["model_map"] + bkg
    ce, me = z["color_edges"], z["mag_edges"]
    nt = rec["info"]["ntemplates"]
    mass = np.asarray(rec["map"]["mass"])
    fg = np.tensordot(mass[-nt:], z["basis_map"][-nt:], 1)
    return dict(data=data, model=mod, fg=fg, cc=0.5 * (ce[1:] + ce[:-1]), mm=0.5 * (me[1:] + me[:-1]),
                rec=rec, amps=mass[-nt:].tolist(), ce=ce, me=me)


def plr_regions(f):
    """PLR at the MAP, total and summed over the regions (dict of region -> PLR)."""
    C, M = np.meshgrid(f["cc"], f["mm"], indexing="ij")
    d, m = f["data"], f["model"]
    plr = 2 * (m - d + np.where(d > 0, d * np.log(np.maximum(d, 1e-30) / m), 0))
    out = dict(total=float(plr.sum()))
    for k, fn in {**REGIONS, **FG_REGIONS}.items():
        out[k] = float(plr[fn(C, M)].sum())
    out["FR_data_model"] = float(d[FG_REGIONS["FR"](C, M)].sum() / m[FG_REGIONS["FR"](C, M)].sum())
    out["BE_data_model"] = float(d[FG_REGIONS["BE"](C, M)].sum() / m[FG_REGIONS["BE"](C, M)].sum())
    return out, plr


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--labels", nargs="*")
    ap.add_argument("--png")
    ap.add_argument("--json")
    a = ap.parse_args()
    labels = a.labels or a.dirs
    fits = [load(d) for d in a.dirs]
    res = {}
    for lab, d, f in zip(labels, a.dirs, fits):
        r, _ = plr_regions(f)
        m = f["rec"]["map"]
        r.update(dmod=float(np.ravel(m["dmod"])[0]), av=float(np.ravel(m["av"])[0]),
                 fb=float(np.ravel(m.get("fb", [np.nan]))[0]), amps=f["amps"], ok=f["rec"]["ok"],
                 fg_total=float(f["fg"].sum()), dir=d,
                 mw_counts=f["rec"]["info"].get("mw_counts"), template_counts=f["rec"]["info"].get("template_counts"))
        res[lab] = r
        print(f"{lab:14s} PLR {r['total']:8.0f} " + " ".join(f"{k} {r[k]:6.0f}" for k in
              ("HB", "RC", "RGB", "MS", "FR", "BE", "BR")) +
              f"  FR d/m {r['FR_data_model']:.3f} BE d/m {r['BE_data_model']:.3f}  fg {r['fg_total']:.0f}"
              f"  amps {np.round(r['amps'], 3).tolist()}  dmod {r['dmod']:.3f} ok {r['ok']}")
    if a.json:
        json.dump(res, open(a.json, "w"), indent=1)
    if a.png:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        n = len(fits)
        fig, ax = plt.subplots(3, n, figsize=(3.6 * n, 11), squeeze=False)
        for j, (lab, f) in enumerate(zip(labels, fits)):
            ext = [f["ce"][0], f["ce"][-1], f["me"][-1], f["me"][0]]
            im = ax[0, j].imshow(np.log10(np.maximum(f["fg"], 1e-2)).T, origin="upper", extent=ext, aspect="auto",
                                 vmin=-1.5, vmax=2.0, cmap="viridis")
            ax[0, j].set_title(f"{lab}\nforeground {f['fg'].sum() / 1e3:.1f}k", fontsize=9)
            r = (f["data"] - f["model"]) / np.sqrt(f["model"])
            im2 = ax[1, j].imshow(r.T, origin="upper", extent=ext, aspect="auto", vmin=-5, vmax=5, cmap="RdBu_r")
            ax[1, j].set_title(f"(d - m)/sqrt(m), PLR {res[lab]['total'] / 1e3:.1f}k", fontsize=9)
            for k in range(2):
                ax[k, j].set_xlabel("g - i")
                ax[k, j].set_ylabel("i")
            # faint-end color distributions
            for lo, hi, col in ((20.0, 21.5, "C0"), (21.5, 22.5, "C1"), (22.5, 23.5, "C3")):
                s = (f["mm"] >= lo) & (f["mm"] < hi)
                ax[2, j].semilogy(f["cc"], f["data"][:, s].sum(1), "o", ms=2.5, color=col, label=f"i {lo}-{hi}")
                ax[2, j].semilogy(f["cc"], f["model"][:, s].sum(1), "-", color=col, lw=1)
                ax[2, j].semilogy(f["cc"], f["fg"][:, s].sum(1), ":", color=col, lw=1)
            ax[2, j].set_xlabel("g - i")
            ax[2, j].set_ylim(1, None)
            ax[2, j].set_title("data (dots), model (line), foreground (dotted)", fontsize=8)
            if j == 0:
                ax[2, j].legend(fontsize=7)
        fig.colorbar(im, ax=ax[0, :].tolist(), shrink=0.8, label="log10 foreground counts / bin")
        fig.colorbar(im2, ax=ax[1, :].tolist(), shrink=0.8, label="residual (sigma)")
        fig.savefig(a.png, dpi=110, bbox_inches="tight")
        print("wrote", a.png)


if __name__ == "__main__":
    main()
