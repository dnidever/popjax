"""BaSTI-IAC isochrones -> a PARSEC-format table for ``parsec_grid.py build``.

The BaSTI-IAC pre-computed isochrones (http://basti-iac.oa-abruzzo.inaf.it,
grid P00O1D1E1Y247: solar-scaled, overshooting, diffusion, eta = 0.3, the
set thestorm's mother file uses) have Np = 2100 points per isochrone and no
phase labels. The point index is itself an EEP: the key points sit at the
same indices for every age and metallicity (found from jumps in the point
spacing; 0-based):

    0-419      MS (lowest mass 0.1 Msun to past the turnoff)
    419-489    SGB (489 = base of the RGB)
    489-1289   RGB (1289 = RGB tip)
    1290-1298  tip -> ZAHB (He flash / ignition)
    1299-1809  core He burning (sub key points 1449, 1549, 1649, 1729)
    1809-2099  early AGB

They are given PARSEC labels (1, 2, 3, 4, 7) so that ``build_eep_grid_parsec``
with ``PARSEC_HB_SEGMENTS`` resamples them onto the 731-EEP layout. The flash
points 1290-1298 are dropped: the 20-EEP bridge segment spans the tip -> ZAHB
interval, so the mass in it is kept.

    python benchmarks/basti_grid.py table --raw work_basti/raw --out work_basti/basti_table.fits
"""
import argparse
import glob
import os
import re

import numpy as np

KEY = dict(ms_end=419, rgb_base=489, tip=1289, zahb=1299, tacheb=1809)
BANDS = ("u", "g", "r", "i", "z", "Y")


def labels(n=2100):
    k = np.arange(n)
    lab = np.full(n, -1, int)
    lab[k <= KEY["ms_end"]] = 1
    lab[(k > KEY["ms_end"]) & (k <= KEY["rgb_base"])] = 2
    lab[(k > KEY["rgb_base"]) & (k <= KEY["tip"])] = 3
    lab[(k >= KEY["zahb"]) & (k < KEY["tacheb"])] = 4
    lab[k >= KEY["tacheb"]] = 7
    return lab                      # -1 = flash points, dropped


def read_iso(fn):
    with open(fn) as f:
        head = [next(f) for _ in range(8)]
    h = " ".join(head)
    mh = float(re.search(r"\[M/H\]\s*=\s*([-+0-9.]+)", h).group(1))
    age = float(re.search(r"Age \(Myr\)\s*=\s*([0-9.]+)", h).group(1))
    a = np.loadtxt(fn)
    return mh, age, a


def select_ages(ages_myr, lo, hi, dmin):
    la = np.log10(np.asarray(sorted(ages_myr)) * 1e6)
    la = la[(la >= lo - 1e-6) & (la <= hi + 1e-6)]
    keep = [la[0]]
    for x in la[1:]:
        if x - keep[-1] >= dmin - 1e-9:
            keep.append(x)
    return np.array(keep)


def cmd_table(a):
    from astropy.table import Table
    files = sorted(glob.glob(os.path.join(a.raw, "z*", "FEH*", "*.isc_decam")))
    ages = sorted({float(re.match(r"(\d+)z", os.path.basename(f)).group(1)) for f in files})
    keep = select_ages(ages, a.min_logage, a.max_logage, a.dmin)
    keepset = {round(x, 6) for x in keep}
    lab = labels()
    ok = lab >= 0
    cols = {c: [] for c in ["LOGAGE", "MH", "MINI", "MASS", "LOGL", "LOGTE", "LOGG", "LABEL", "MBOLMAG",
                            *[f"DECAM_{b.upper()}MAG" for b in BANDS]]}
    n = 0
    for f in files:
        age = float(re.match(r"(\d+)z", os.path.basename(f)).group(1))
        la = np.log10(age * 1e6)
        if round(la, 6) not in keepset:
            continue
        mh, age_h, d = read_iso(f)
        if d.shape[0] != 2100:
            raise ValueError(f"{f}: {d.shape[0]} points, expected 2100")
        d = d[ok]
        mini, mfin, logl, logte = d[:, 0], d[:, 1], d[:, 2], d[:, 3]
        m = len(d)
        cols["LOGAGE"].append(np.full(m, round(la, 4)))
        cols["MH"].append(np.full(m, round(mh, 3)))
        cols["MINI"].append(mini)
        cols["MASS"].append(mfin)
        cols["LOGL"].append(logl)
        cols["LOGTE"].append(logte)
        cols["LOGG"].append(np.log10(mfin) + 4 * logte - logl - 10.6071)   # log g_sun 4.438, Teff_sun 5772 K
        cols["LABEL"].append(lab[ok])
        cols["MBOLMAG"].append(4.74 - 2.5 * logl)
        for i, b in enumerate(BANDS):
            cols[f"DECAM_{b.upper()}MAG"].append(d[:, 4 + i])
        n += 1
    t = Table({k: np.concatenate(v) for k, v in cols.items()})
    t.write(a.out, overwrite=True)
    print(f"{n} isochrones, {len(keep)} ages ({keep[0]:.3f}-{keep[-1]:.3f}), "
          f"{len(np.unique(t['MH']))} [M/H]: {sorted(set(np.round(t['MH'], 2)))} -> {a.out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("table")
    p.add_argument("--raw", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--min-logage", type=float, default=7.38)
    p.add_argument("--max-logage", type=float, default=10.15)
    p.add_argument("--dmin", type=float, default=0.008, help="minimum log-age spacing between kept isochrones")
    a = ap.parse_args()
    {"table": cmd_table}[a.cmd](a)


if __name__ == "__main__":
    main()
