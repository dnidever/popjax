"""Where a Field 55 fit misses: PLR by CMD region, and the MS luminosity
function and colour width (data vs MAP model) in i bins.

python benchmarks/smash_residuals.py work_smash/base [work_smash/other ...] [--json out.json]
"""
import argparse
import json

import numpy as np

REGIONS = dict(
    HB=lambda C, M: (M > 17.8) & (M < 19.6) & (C < 0.85),
    RC=lambda C, M: (M > 18) & (M < 19) & (C >= 0.85) & (C < 1.15),
    RGB=lambda C, M: (M < 21.5) & (C > 0.85) & (C < 1.4) & ~((M > 18) & (M < 19)),
    MS=lambda C, M: M >= 21.5,
)


def analyse(d, bkg=0.05):
    z = np.load(f"{d}/samples.npz")
    data, mod = z["data"], z["model_map"] + bkg
    ce, me = z["color_edges"], z["mag_edges"]
    cc, mm = 0.5 * (ce[1:] + ce[:-1]), 0.5 * (me[1:] + me[:-1])
    if data.shape != (len(cc), len(mm)):
        data, mod = data.T, mod.T
    C, M = np.meshgrid(cc, mm, indexing="ij")
    plr = 2 * (mod - data + np.where(data > 0, data * np.log(np.maximum(data, 1e-30) / mod), 0))
    out = dict(plr={k: float(plr[f(C, M)].sum()) for k, f in REGIONS.items()}, plr_total=float(plr.sum()),
               nbins=int((mod > 0.5).sum()))
    cs = (cc > -0.3) & (cc < 1.3)

    def q(w, p):
        c = np.cumsum(w) / w.sum()
        return float(np.interp(p, c, cc[cs]))

    lf = []
    for lo in np.arange(20.0, 23.5, 0.5):
        s = (mm >= lo) & (mm < lo + 0.5)
        dd, mo = data[cs][:, s].sum(1), mod[cs][:, s].sum(1)
        wd = q(dd, .84) - q(dd, .16)
        wm = q(mo, .84) - q(mo, .16)
        lf.append(dict(i=float(lo + 0.25), data=float(dd.sum()), model=float(mo.sum()),
                       ratio=float(dd.sum() / mo.sum()), width_ratio=float(wd / wm)))
    out["ms_lf"] = lf
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--json")
    a = ap.parse_args()
    res = {}
    for d in a.dirs:
        r = analyse(d)
        res[d] = r
        p = r["plr"]
        print(f"{d}: total {r['plr_total']:.0f}  " + "  ".join(f"{k} {v:.0f}" for k, v in p.items()))
        print("   i:     " + " ".join(f"{x['i']:6.2f}" for x in r["ms_lf"]))
        print("   d/m:   " + " ".join(f"{x['ratio']:6.3f}" for x in r["ms_lf"]))
        print("   width: " + " ".join(f"{x['width_ratio']:6.2f}" for x in r["ms_lf"]))
    if a.json:
        json.dump(res, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
