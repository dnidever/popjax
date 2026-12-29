"""Download a fine PARSEC v1.2S (+COLIBRI) DECam isochrone grid from the CMD web
service (stev.oapd.inaf.it), one request per [M/H], and combine into one FITS
table with chronos-style column names (MH, LOGAGE, MINI, LABEL, DECAM_GMAG, ...)
that ``popjax.eep.build_eep_grid_parsec`` reads.

  fetch     one file per [M/H] in OUTDIR/raw/ (skips files that exist; polite
            pause between requests)
  combine   raw/*.dat.gz -> OUTDIR/parsec_fine.fits

The server sends no intermediate certificate: build a CA bundle with it (see
--cafile); verification stays on.  The request follows the CMD 3.8 form (field names as in the ezpadova package).
"""

import argparse
import glob
import gzip
import os
import re
import ssl
import time
import urllib.parse
import urllib.request

import numpy as np

URL = "https://stev.oapd.inaf.it/cgi-bin/cmd"
FORM = {
    "cmd_version": "3.8", "track_omegai": "0.00", "track_parsec": "parsec_CAF09_v1.2S",
    "track_colibri": "parsec_CAF09_v1.2S_S_LMC_08_web", "track_postagb": "no", "n_inTPC": "10",
    "eta_reimers": "0.2", "kind_interp": "1", "kind_postagb": "-1",
    "photsys_file": "YBC_tab_mag_odfnew/tab_mag_decam.dat", "photsys_version": "YBCnewVega",
    "dust_sourceM": "dpmod60alox40", "dust_sourceC": "AMCSIC15", "kind_mag": "2", "kind_dust": "0",
    "extinction_av": "0.0", "extinction_coeff": "constant", "extinction_curve": "cardelli",
    "kind_LPV": "3", "imf_file": "tab_imf/imf_kroupa_orig.dat",
    "isoc_isagelog": "1", "isoc_agelow": "1.0e9", "isoc_ageupp": "1.0e10", "isoc_dage": "0.0",
    "isoc_ismetlog": "1", "isoc_zlow": "0.0152", "isoc_zupp": "0.03", "isoc_dz": "0.0",
    "isoc_dmet": "0.0", "output_kind": "0", "output_evstage": "1",
    "lf_maginf": "-15", "lf_magsup": "20", "lf_deltamag": "0.5", "sim_mtot": "1.0e4",
    "submit_form": "Submit",
}


def fetch_one(mh, a):
    kw = dict(FORM, isoc_lagelow=f"{a.lagelow:.2f}", isoc_lageupp=f"{a.lageupp:.2f}", isoc_dlage=f"{a.dlage:.3f}",
              isoc_metlow=f"{mh:.2f}", isoc_metupp=f"{mh:.2f}")
    req = urllib.request.Request(URL, data=urllib.parse.urlencode(kw).encode(), method="POST",
                                 headers={"User-Agent": "python-urllib (isochrone grid download)"})
    ctx = ssl.create_default_context(cafile=a.cafile)
    html = urllib.request.urlopen(req, timeout=1800, context=ctx).read().decode("latin-1")
    m = re.findall(r"output\d+", html)
    if not m:
        raise RuntimeError(f"no output link for [M/H]={mh}: " + re.sub(r"<[^>]+>", " ", html)[-800:])
    data = urllib.request.urlopen(f"https://stev.oapd.inaf.it/tmp/{m[0]}.dat", timeout=1800, context=ctx).read()
    if data[:2] == b"\x1f\x8b":
        data = gzip.decompress(data)
    return data


def cmd_fetch(a):
    os.makedirs(os.path.join(a.outdir, "raw"), exist_ok=True)
    for mh in np.round(np.arange(a.mhlow, a.mhupp + 1e-6, a.dmh), 3):
        fn = os.path.join(a.outdir, "raw", f"parsec_mh{mh:+.2f}.dat.gz")
        if os.path.exists(fn):
            continue
        t0 = time.time()
        for attempt in range(3):
            try:
                data = fetch_one(mh, a)
                break
            except Exception as e:  # noqa: BLE001
                print(f"[M/H]={mh}: attempt {attempt + 1} failed: {e}", flush=True)
                time.sleep(60)
        else:
            continue
        nrow = sum(1 for l in data.splitlines() if l and not l.startswith(b"#"))
        tmp = fn + ".tmp"
        with gzip.open(tmp, "wb") as f:
            f.write(data)
        os.replace(tmp, fn)
        print(f"[M/H]={mh:+.2f}: {nrow} rows, {len(data) / 1e6:.1f} MB, {time.time() - t0:.0f}s", flush=True)
        time.sleep(a.pause)


def read_cmd(fn):
    hdr, rows = None, []
    with gzip.open(fn, "rt") as f:
        for line in f:
            if line.startswith("#"):
                if "Zini" in line and "logAge" in line:
                    hdr = line[1:].split()
                continue
            if line.strip():
                rows.append(line.split())
    arr = np.array(rows, dtype=float)
    names = []
    for n in hdr:
        u = n.upper()
        if u.endswith("MAG") and u not in ("MBOLMAG",):
            u = "DECAM_" + u
        names.append(u)
    return names, arr


def cmd_combine(a):
    from astropy.table import Table, vstack
    files = sorted(glob.glob(os.path.join(a.outdir, "raw", "parsec_mh*.dat.gz")))
    tabs = []
    for fn in files:
        names, arr = read_cmd(fn)
        t = Table(arr, names=names)
        t["LABEL"] = t["LABEL"].astype(int)
        tabs.append(t)
        print(os.path.basename(fn), len(t), "ages", len(np.unique(t["LOGAGE"])), "MH", np.unique(t["MH"]))
    t = vstack(tabs)
    t["LOGAGE"] = np.round(t["LOGAGE"], 3)
    t["MH"] = np.round(t["MH"], 3)
    out = os.path.join(a.outdir, "parsec_fine.fits")
    t.write(out, overwrite=True)
    print(out, len(t), t.colnames)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["fetch", "combine"])
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--lagelow", type=float, default=7.37)
    ap.add_argument("--lageupp", type=float, default=10.13)
    ap.add_argument("--dlage", type=float, default=0.02)
    ap.add_argument("--mhlow", type=float, default=-2.1)
    ap.add_argument("--mhupp", type=float, default=0.3)
    ap.add_argument("--dmh", type=float, default=0.1)
    ap.add_argument("--pause", type=float, default=10.0)
    ap.add_argument("--cafile", default=None,
                    help="CA bundle; the server omits its intermediate (ZeroSSL RSA DV SSL CA 2), so pass the "
                         "system bundle plus that certificate (from http://crt.sectigo.com/ZeroSSLRSADVSSLCA2.crt)")
    a = ap.parse_args()
    {"fetch": cmd_fetch, "combine": cmd_combine}[a.cmd](a)
