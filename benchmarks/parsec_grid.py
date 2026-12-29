"""PARSEC EEP grid through core He burning, and a MIST grid at the same ages.

  build   chronos PARSEC table -> parsec_hb.npz (PARSEC_HB_SEGMENTS, 731 EEPs)
          plus mist_hb_coarse.npz: the MIST HB grid cut to the PARSEC log ages
          (for a like-for-like test of the isochrone physics at the same node
          spacing)
  plot    PARSEC vs MIST isochrones in (g-i, i) through the same MIST BCs

The chronos table has 0.12 dex in log age and 0.25 dex in [M/H]; both grids are
interpolated by CMDModel the same way.
"""

import argparse
import json
import os
import time

import numpy as np


def cmd_build(a):
    from astropy.table import Table
    from popjax.eep import PARSEC_HB_SEGMENTS, build_eep_grid_parsec
    from popjax.isogrid import EEPGrid

    os.makedirs(a.workdir, exist_ok=True)
    t0 = time.time()
    tab = Table.read(a.parsec)
    d = build_eep_grid_parsec(tab, min_logage=a.min_logage, segments=PARSEC_HB_SEGMENTS, fill_bad=True)
    bad = d.pop("bad")
    g = EEPGrid.from_dict(d)
    g.save(os.path.join(a.workdir, "parsec_hb.npz"))
    m = EEPGrid.load(a.mist)
    mla = np.asarray(m.logage)
    ia = [int(np.argmin(np.abs(mla - x))) for x in d["logage"] if mla[0] - 1e-3 <= x <= mla[-1] + 1e-3]
    ia = sorted(set(ia))
    mc = EEPGrid(mla[ia], m.mh, np.asarray(m.values)[ia], quantities=m.quantities,
                 mags=None if m.mags is None else np.asarray(m.mags)[ia], magnames=m.magnames, segments=m.segments)
    mc.save(os.path.join(a.workdir, "mist_hb_coarse.npz"))
    info = dict(parsec_logage=list(map(float, d["logage"])), parsec_mh=list(map(float, d["mh"])),
                mist_coarse_logage=list(map(float, mla[ia])), segments=d["segments"], seconds=time.time() - t0,
                filled_nodes=bad)
    json.dump(info, open(os.path.join(a.workdir, "parsec_grid.json"), "w"), indent=1)
    print(json.dumps(info))


def cmd_plot(a):
    import jax.numpy as jnp
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from popjax.bc import BCTable
    from popjax.isogrid import EEPGrid

    bct = BCTable.load(a.bc)
    grids = {"MIST": EEPGrid.load(a.mist), "PARSEC": EEPGrid.load(os.path.join(a.workdir, "parsec_hb.npz"))}
    cases = [(10.0, -1.5), (10.0, -1.0), (9.7, -1.0), (9.5, -0.75), (9.2, -0.5), (8.8, -0.5)]
    fig, axs = plt.subplots(2, 3, figsize=(13, 9))
    out = {}
    for ax, (la, fe) in zip(axs.flat, cases):
        for name, col in (("MIST", "C0"), ("PARSEC", "C3")):
            g = grids[name]
            v = np.asarray(g(jnp.asarray(la), jnp.asarray(fe)))
            q = {k: v[:, i] for i, k in enumerate(g.quantities)}
            bc = np.asarray(bct(jnp.asarray(q["logTe"]), jnp.asarray(q["logg"]), jnp.asarray(fe)))
            mbol = 4.77 - 2.5 * q["logL"]
            gm, im = mbol - bc[:, 0], mbol - bc[:, 2]
            ax.plot(gm - im, im + 18.5, col, lw=1, label=name)
            seg = np.cumsum([0] + list(g.segments))
            ito = int(np.argmin((gm - im)[:seg[1]]))   # bluest MS point = turnoff
            out[f"{la} {fe} {name}"] = dict(to_color=float((gm - im)[ito]), to_i=float(im[ito] + 18.5),
                                            tip_i=float(im[seg[3]] + 18.5),
                                            rgb_color_at_i20=float(np.interp(20 - 18.5, im[seg[2]:seg[3]][::-1],
                                                                             (gm - im)[seg[2]:seg[3]][::-1])))
        ax.set_xlim(-0.3, 1.8); ax.set_ylim(23.5, 16.5)
        ax.set_title(f"log age {la}, [Fe/H] {fe}"); ax.set_xlabel("g-i"); ax.set_ylabel("i (dmod 18.5)")
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(a.workdir, "parsec_vs_mist.png"), dpi=110)
    json.dump(out, open(os.path.join(a.workdir, "parsec_vs_mist.json"), "w"), indent=1)
    for k, v in out.items():
        print(k, {kk: round(vv, 3) for kk, vv in v.items()})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "plot"])
    ap.add_argument("--parsec", default=os.path.expanduser("~/projects/chronos/chronos/data/parsec_grid.fits.gz"))
    ap.add_argument("--mist", required=True, help="MIST HB EEP grid (mist_v12_eepgrid_hb_d002.npz)")
    ap.add_argument("--bc", help="BC table npz (for plot)")
    ap.add_argument("--workdir", required=True)
    ap.add_argument("--min-logage", type=float, default=7.4)
    a = ap.parse_args()
    {"build": cmd_build, "plot": cmd_plot}[a.cmd](a)
