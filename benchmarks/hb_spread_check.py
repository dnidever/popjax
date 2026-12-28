"""Check the HB mass-loss spread (CMDModel(hb_spread=...)).

One SFH component per (age box, [Fe/H]), noise-free Hess diagrams at small
photometric errors for several spreads:
* the pre-tip part of the diagram must not change;
* the number of post-tip stars must be conserved (to the accuracy of the
  smooth change of the HB number with age);
* figure of the HB morphology.

python benchmarks/hb_spread_check.py --grid G.npz --bc bc.npz --out DIR
"""
import argparse
import json
import os

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", required=True); ap.add_argument("--bc", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--spreads", type=float, nargs="+", default=[0.0, 0.02, 0.04])
    ap.add_argument("--boxes", nargs="+", default=["10.0 10.1 -1.5", "10.0 10.1 -1.0", "9.6 9.7 -0.5"])
    a = ap.parse_args()
    import jax
    import jax.numpy as jnp
    from popjax.bc import BCTable
    from popjax.hess import HessGrid, Response
    from popjax.isogrid import EEPGrid
    from popjax.model import CMDModel

    os.makedirs(a.out, exist_ok=True)
    grid, bct = EEPGrid.load(a.grid), BCTable.load(a.bc)
    hg = HessGrid(color_range=(-0.6, 2.0), dcolor=0.02, mag_range=(15.5, 21.0), dmag=0.04,
                  blue="DECam_g", red="DECam_i", step=0.005, pad=0.5)
    R = Response.gaussian(hg, lambda m: 0.01 + 0 * np.asarray(m), lambda m: 0.01 + 0 * np.asarray(m))
    comps = [tuple(float(x) for x in b.split()) for b in a.boxes]
    p = dict(mass=jnp.full(len(comps), 1e6, jnp.float32), dmod=18.5, av=0.0, alpha=jnp.array([1.3, 2.3]), fb=0.0)
    H = {}
    res = {}
    for s in a.spreads:
        m = CMDModel(grid, bct, R, comps, nsub=4, nq=10, hb_spread=s)
        b = np.asarray(jax.jit(m.basis)(p)) * 1e6                    # (ncomp, nc, nm)
        H[s] = b
        if s > 0:
            res[f"dlogage_{s}"] = {"min": float(m.hb_dlogage.min()), "max": float(m.hb_dlogage.max())}
    s0 = a.spreads[0]
    # RGB tip region / HB region: the HB is brighter than the MSTO and bluer than the RGB at
    # i < 19.5; compare total counts and counts in the HB box and outside
    me = np.asarray(hg.mag_edges); ce = np.asarray(hg.color_edges)
    mm = 0.5 * (me[1:] + me[:-1]); cc = 0.5 * (ce[1:] + ce[:-1])
    hbbox = (mm[None, :] > 17.5) & (mm[None, :] < 19.6) & (cc[:, None] < 1.2)
    shape = H[s0].shape[1:]
    if hbbox.shape != shape:
        hbbox = hbbox.T
    for k, c in enumerate(comps):
        row = {}
        for s in a.spreads:
            h = H[s][k]
            row[str(s)] = dict(total=float(h.sum()), hb_box=float(h[hbbox].sum()),
                               outside_hb_box_absdiff=float(np.abs(h - H[s0][k])[~hbbox].sum()))
        res[" ".join(map(str, c))] = row
        print(c, json.dumps(row))
    json.dump(res, open(os.path.join(a.out, "hb_spread_check.json"), "w"), indent=1)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(len(comps), len(a.spreads), figsize=(3.2 * len(a.spreads), 3.6 * len(comps)), squeeze=False)
    for k, c in enumerate(comps):
        for j, s in enumerate(a.spreads):
            h = H[s][k]
            img = h if h.shape == (len(cc), len(mm)) else h.T
            ax[k, j].imshow(np.log10(img.T + 1e-1), origin="lower", aspect="auto", cmap="viridis",
                            extent=[ce[0], ce[-1], me[0], me[-1]], vmin=-1, vmax=np.log10(img.max()))
            ax[k, j].set_ylim(19.8, 16.5); ax[k, j].set_xlim(-0.5, 1.6)
            ax[k, j].set_title(f"logage {c[0]}-{c[1]} [Fe/H] {c[2]}\nhb_spread {s} Msun", fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, "hb_spread.png"), dpi=110)


if __name__ == "__main__":
    main()
