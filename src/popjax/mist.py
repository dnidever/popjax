"""Read MIST isochrones (``*.iso.cmd`` packages) and put them on popjax EEPs.

MIST isochrones already carry EEP numbers (primary EEPs: PreMS 1, ZAMS 202,
IAMS 353, TAMS 454, RGB tip 605, ZAHB 631, ...).  Above the TAMS these are
in correspondence across ages and metallicities, but the low-mass end of
each isochrone (the 0.1 Msun star) sits at an age-dependent EEP, so the
lower main sequence is not anchored by EEP number.  We therefore reuse the
popjax resampler (:func:`popjax.eep.iso_to_eep`) with segments anchored on
MIST's own primary EEPs:

* seg 0: lowest mass (PMS/MS) -> TAMS (EEP 454)
* seg 1: TAMS -> base of the RGB (end of the SGB / Hertzsprung gap)
* seg 2: base of the RGB -> RGB tip (EEP 605)

MIST has no primary EEP at the base of the RGB; see :func:`mist_labels`.
"""

from __future__ import annotations

import glob
import os

import numpy as np

from .eep import PARSEC_SEGMENTS, QUANTITIES, iso_to_eep

MIST_TAMS = 454
MIST_RGBTIP = 605
MIST_ZACHEB = 631
MIST_TACHEB = 707
MIST_TPAGB = 808
MBOL_SUN = 4.77  # same convention as PARSEC MBOLMAG (BCs are relative to this)


def read_iso_cmd(filename):
    """Read a MIST .iso / .iso.cmd file -> (header dict, list of structured arrays)."""
    hdr = {}
    blocks = []
    with open(filename) as f:
        lines = f.readlines()
    i = 0
    names = None
    while i < len(lines):
        ln = lines[i]
        if ln.startswith("#  Yinit"):
            vals = lines[i + 1].lstrip("#").split()
            hdr.update(Yinit=float(vals[0]), Zinit=float(vals[1]), feh=float(vals[2]),
                       afe=float(vals[3]), vvcrit=float(vals[4]))
        if ln.startswith("# number of EEPs"):
            neep = int(ln.split("=")[1].split()[0])
            names = lines[i + 2].lstrip("#").split()
            data = np.loadtxt(lines[i + 3:i + 3 + neep], ndmin=2)
            blocks.append(np.rec.fromarrays(data.T, names=[n.replace("[", "").replace("]", "").replace("/", "_")
                                                          for n in names]))
            i += 3 + neep
            continue
        i += 1
    return hdr, blocks


def mist_labels(eep, logte, logl, phase, frac=0.08, hb=False):
    """Popjax segment labels (1 MS, 2 SGB, 3 RGB, 9 masked) for one MIST isochrone.

    With ``hb=True`` the phases after the RGB tip get labels too:
    4 = RGB tip -> ZACHEB (EEP 605-630: He flash or ignition), 5 = core He
    burning (631-706), 6 = early AGB (707-808, up to the first thermal
    pulse); later phases stay 9.  The tip point itself (EEP 605) starts
    segment 4, so the RGB still ends at the tip.

    RGB base: the first point after the post-TAMS luminosity minimum where
    logL has risen by ``frac`` of the way from that minimum to the RGB tip.
    For old isochrones the minimum is at the TAMS and this lands at the
    SGB/RGB knee; for younger ones it lands just after the dimming at the end
    of the Hertzsprung gap.  The criterion always exists and moves
    continuously with age except where the physics changes character.
    """
    lab = np.full(len(eep), 9)
    lab[(eep < MIST_TAMS) & (phase <= 0)] = 1
    post = np.where((eep >= MIST_TAMS) & (eep <= MIST_RGBTIP))[0]
    n = len(post)
    if n < 6:
        return lab
    l = logl[post]
    imin = int(np.argmin(l[:-1]))
    target = l[imin] + frac * (l[-1] - l[imin])
    above = np.where((np.arange(n) > imin) & (l >= target))[0]
    k = int(above[0]) if len(above) else n // 2
    k = int(np.clip(k, 2, n - 3))
    lab[post[:k]] = 2
    lab[post[k:]] = 3
    if hb:
        e = np.asarray(eep)
        lab[(e >= MIST_RGBTIP) & (e < MIST_ZACHEB)] = 4
        lab[(e >= MIST_ZACHEB) & (e < MIST_TACHEB)] = 5
        lab[(e >= MIST_TACHEB) & (e <= MIST_TPAGB)] = 6
    return lab


def build_eep_grid_mist(isodir, min_logage=7.0, max_logage=10.2,
                        bands=("DECam_g", "DECam_r", "DECam_i", "DECam_z"),
                        segments=PARSEC_SEGMENTS, pattern="*.iso.cmd"):
    """EEP grid from a directory of MIST .iso.cmd files (one per [Fe/H])."""
    files = sorted(glob.glob(os.path.join(isodir, pattern)))
    per_feh = []
    for fn in files:
        hdr, blocks = read_iso_cmd(fn)
        per_feh.append((hdr["feh"], blocks))
    per_feh.sort(key=lambda x: x[0])
    mh = np.array([p[0] for p in per_feh])
    ages_all = np.array([b["log10_isochrone_age_yr"][0] for b in per_feh[0][1]])
    sel = (ages_all >= min_logage - 1e-6) & (ages_all <= max_logage + 1e-6)
    la = np.round(ages_all[sel], 4)
    ne = sum(n for _, n in segments) + 1
    values = np.zeros((len(la), len(mh), ne, len(QUANTITIES)))
    mags = np.zeros((len(la), len(mh), ne, len(bands)))
    mbol = np.zeros((len(la), len(mh), ne))
    feh_now = np.zeros((len(la), len(mh), ne))
    for j, (feh, blocks) in enumerate(per_feh):
        bl = {round(float(b["log10_isochrone_age_yr"][0]), 4): b for b in blocks}
        for i, a in enumerate(la):
            b = bl[a]
            lab = mist_labels(b["EEP"], b["log_Teff"], b["log_L"], b["phase"])
            mg = {"MBOL": MBOL_SUN - 2.5 * b["log_L"], "FEH": b["Fe_H"], **{n: b[n] for n in bands}}
            v, mv = iso_to_eep(b["initial_mass"], b["log_Teff"], b["log_L"], b["log_g"], b["star_mass"],
                               lab, mags=mg, segments=segments)
            values[i, j] = v
            mbol[i, j] = mv[:, 0]
            feh_now[i, j] = mv[:, 1]
            mags[i, j] = mv[:, 2:]
    return dict(logage=la, mh=mh, values=values, mags=mags, mbol=mbol, feh_surface=feh_now,
                magnames=list(bands), quantities=list(QUANTITIES), segments=[n for _, n in segments])
