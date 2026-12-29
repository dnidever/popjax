"""Resample isochrones onto equivalent evolutionary points (EEPs).

PARSEC CMD-style isochrones (as loaded by ``chronos.isochrone.load()``) are
tabulated at adaptively chosen initial masses with a phase LABEL, but no EEPs.
Here each isochrone is split into segments by LABEL and every segment is
resampled to a fixed number of points equally spaced in a CMD-like path
length (MIST-style "equal distance" EEPs).  After resampling, EEP number k
means the same evolutionary point at every (age, [M/H]) node, so the grid can
be interpolated (or emulated) at fixed EEP.

Default segments (``MIST_HB_SEGMENTS`` adds the He flash, core He burning and
the early AGB for MIST; see below):

====  ==============  =======  =====================================
seg   PARSEC labels   n EEPs   meaning
====  ==============  =======  =====================================
0     0, 1            200      (PMS +) main sequence, up to end of MS
1     2               80       subgiant branch / Hertzsprung gap
2     3               200(+1)  red giant branch, last point = RGB tip
====  ==============  =======  =====================================

Segment k ends where segment k+1 starts, so EEPs are continuous across
segment boundaries; the boundary point belongs to the later segment.

Stored quantities per EEP (``QUANTITIES``):

* ``logTe``, ``logL``, ``logg``
* ``logMcur``: log10 current mass
* ``logMini``: log10 initial mass
* ``logdMini``: log10 of the initial-mass interval [M(e-1/2), M(e+1/2)] that
  EEP e represents.  The IMF weight of an EEP is the IMF integrated over that
  interval.  Storing the interval itself (not only Mini) matters on the RGB,
  where the whole branch spans ~1e-3 Msun of initial mass and differences of
  interpolated Mini would be useless.
"""

from __future__ import annotations

import numpy as np
from scipy.interpolate import PchipInterpolator

PARSEC_SEGMENTS = (((0, 1), 200), ((2,), 80), ((3,), 200))
# Through core-He burning to the start of the TP-AGB (MIST tracks only; labels
# from popjax.mist.mist_labels(..., hb=True)).  The first 481 EEPs are the same
# as PARSEC_SEGMENTS; then 4 = RGB tip -> ZACHEB (He flash / ignition),
# 5 = core He burning (HB, red clump, blue loops), 6 = early AGB up to the
# first thermal pulse.
MIST_HB_SEGMENTS = PARSEC_SEGMENTS + (((4,), 20), ((5,), 150), ((6,), 80))
# The same layout for PARSEC isochrones, which jump from the RGB tip (last
# LABEL 3 point) straight to the ZAHB (first LABEL 4 point): the tip is
# relabelled TIP_LABEL and segment 3 is a 20-EEP straight bridge between the two
# (it carries a negligible initial-mass interval, like the real He flash).
# PARSEC labels 4-6 (core He burning incl. blue loops) -> segment 4; 7 (early
# AGB) -> segment 5, ending at the first thermal pulse.
TIP_LABEL = 40
PARSEC_HB_SEGMENTS = PARSEC_SEGMENTS + (((TIP_LABEL,), 20), ((4, 5, 6), 150), ((7,), 80))
QUANTITIES = ("logTe", "logL", "logg", "logMcur", "logMini", "logdMini")
# path-length weights for (logTe, logL, logMini): roughly mag per dex, so the
# EEPs are spread evenly along the isochrone in a (colour, magnitude) sense.
DEFAULT_WEIGHTS = (8.0, 2.5, 1.0)


def neep(segments=PARSEC_SEGMENTS) -> int:
    return int(sum(n for _, n in segments) + 1)


def segment_bounds(segments=PARSEC_SEGMENTS):
    """List of (start, stop) EEP index ranges of each segment (stop exclusive,
    last segment includes its end point)."""
    out, i0 = [], 0
    for k, (_, n) in enumerate(segments):
        stop = i0 + n + (1 if k == len(segments) - 1 else 0)
        out.append((i0, stop))
        i0 += n
    return out


def _path(logte, logl, logmini, weights):
    wt, wl, wm = weights
    d = np.sqrt((wt * np.diff(logte)) ** 2 + (wl * np.diff(logl)) ** 2 + (wm * np.diff(logmini)) ** 2)
    return np.concatenate([[0.0], np.cumsum(d)])


def iso_to_eep(mini, logte, logl, logg, mcur, label, mags=None,
               segments=PARSEC_SEGMENTS, weights=DEFAULT_WEIGHTS):
    """Resample one isochrone onto EEPs.

    Parameters
    ----------
    mini, logte, logl, logg, mcur, label : array
        Isochrone columns, ordered by increasing initial mass.
    mags : dict of name -> array, optional
        Magnitudes to resample as well.

    Returns
    -------
    values : (neep, len(QUANTITIES)) array
    magvals : (neep, nmags) array or None
    """
    mini = np.asarray(mini, float)
    label = np.asarray(label)
    mags = mags or {}
    magnames = list(mags)
    cols = np.column_stack([logte, logl, logg, np.log10(mcur), np.log10(mini)]
                           + [np.asarray(mags[m], float) for m in magnames])
    first = []
    for k, (labs, _) in enumerate(segments):
        idx = np.where(np.isin(label, labs))[0]
        # an inner segment runs to the next one's first point, so one point is enough
        if len(idx) < (2 if k == len(segments) - 1 else 1):
            raise ValueError(f"segment with labels {labs} has too few points")
        first.append(idx[0])
    last = np.where(np.isin(label, segments[-1][0]))[0][-1]
    if np.any(np.diff(first) <= 0):
        raise ValueError("segments out of order")

    nseg = len(segments)
    ne = neep(segments)
    out = np.zeros((ne, cols.shape[1]))
    dmini = np.zeros(ne)
    carry = 0.0
    i0 = 0
    for k, (_, n) in enumerate(segments):
        lo = first[k]
        hi = first[k + 1] if k < nseg - 1 else last
        c = cols[lo:hi + 1]
        d = _path(c[:, 0], c[:, 1], c[:, 4], weights)
        keep = np.concatenate([[True], np.diff(d) > 0])
        c, d = c[keep], d[keep]
        if len(d) < 2:
            raise ValueError("degenerate segment")
        L = d[-1]
        de = np.linspace(0.0, L, n + 1)
        interp = PchipInterpolator(d, c, axis=0)
        ce = interp(de)
        mi = PchipInterpolator(d, 10 ** c[:, 4])
        half = np.clip(np.concatenate([[0.0], 0.5 * (de[1:] + de[:-1]), [L]]), 0, L)
        mh = mi(half)
        dm = np.diff(mh)  # n+1 intervals: [0,h1], [h1,h2], ..., [hn,L]
        nkeep = n + 1 if k == nseg - 1 else n
        out[i0:i0 + nkeep] = ce[:nkeep]
        dmini[i0:i0 + nkeep] = dm[:nkeep]
        dmini[i0] += carry  # left half of the boundary EEP lies in the previous segment
        carry = dm[n]
        i0 += n
    dmini = np.maximum(dmini, 1e-30)
    vals = np.column_stack([out[:, :5], np.log10(dmini)])
    magvals = out[:, 5:] if magnames else None
    return vals, magvals


def parsec_hb_labels(label):
    """PARSEC LABELs with the RGB tip (last LABEL 3 point) set to TIP_LABEL,
    for ``PARSEC_HB_SEGMENTS``."""
    label = np.array(label, copy=True)
    # a few isochrones step back (3 after 4, 7 after 8): use the running maximum
    # past the main sequence (the PMS/MS labels 0 and 1 interleave and are kept)
    cm = np.maximum.accumulate(np.maximum(label, 1))
    label = np.where(cm <= 1, label, cm)
    i3 = np.where(label == 3)[0]
    if len(i3):
        label[i3[-1]] = TIP_LABEL
    # a few metal-poor isochrones (log age ~9.14) go from core He burning
    # straight to the TP-AGB: end the early-AGB segment on its first 2 points
    if np.sum(label == 7) < 2:
        i8 = np.where((label >= 8) & (label != TIP_LABEL))[0]
        label[i8[:2]] = 7
    return label


def build_eep_grid_parsec(table, min_logage=7.05, magnames=("DECAM_GMAG", "DECAM_RMAG", "DECAM_IMAG", "DECAM_ZMAG"),
                          segments=PARSEC_SEGMENTS, weights=DEFAULT_WEIGHTS, fill_bad=False):
    """Build an EEP grid from a chronos/PARSEC isochrone table.

    With ``segments=PARSEC_HB_SEGMENTS`` the grid runs through core He burning
    to the start of the TP-AGB, in the same 731-EEP layout as the MIST HB grid.

    ``fill_bad=True``: isochrones that cannot be resampled (missing phases)
    are filled by linear interpolation in log age between the nearest good
    nodes at the same [M/H]; they are listed in the output's ``bad``.

    Returns dict with logage (na,), mh (nm,), values (na,nm,neep,nq),
    mags (na,nm,neep,nmag), magnames, quantities, mbol (na,nm,neep).
    """
    la_all = np.unique(np.asarray(table["LOGAGE"]))
    mh = np.unique(np.asarray(table["MH"]))
    la = la_all[la_all >= min_logage]
    ne = neep(segments)
    values = np.zeros((len(la), len(mh), ne, len(QUANTITIES)), np.float64)
    mags = np.zeros((len(la), len(mh), ne, len(magnames) + 1), np.float64)
    bad = []
    tla = np.asarray(table["LOGAGE"])
    tmh = np.asarray(table["MH"])
    for i, a in enumerate(la):
        for j, m in enumerate(mh):
            s = (tla == a) & (tmh == m)
            t = {c: np.asarray(table[c])[s] for c in ["MINI", "LOGTE", "LOGL", "LOGG", "MASS", "LABEL", "MBOLMAG", *magnames]}
            o = np.argsort(t["MINI"], kind="stable")
            t = {c: v[o] for c, v in t.items()}
            mg = {"MBOLMAG": t["MBOLMAG"], **{n: t[n] for n in magnames}}
            lab = parsec_hb_labels(t["LABEL"]) if any(TIP_LABEL in l for l, _ in segments) else t["LABEL"]
            try:
                v, mv = iso_to_eep(t["MINI"], t["LOGTE"], t["LOGL"], t["LOGG"], t["MASS"], lab,
                                   mags=mg, segments=segments, weights=weights)
            except ValueError as e:
                if not fill_bad:
                    raise ValueError(f"log age {a}, [M/H] {m}: {e}") from e
                bad.append((i, j, str(e)))
                continue
            values[i, j] = v
            mags[i, j] = mv
    badset = {(i, j) for i, j, _ in bad}
    for i, j, _ in bad:
        good = [k for k in range(len(la)) if (k, j) not in badset]
        lo = max([k for k in good if k < i], default=None)
        hi = min([k for k in good if k > i], default=None)
        if lo is None or hi is None:
            k = hi if lo is None else lo
            values[i, j], mags[i, j] = values[k, j], mags[k, j]
        else:
            w = (la[i] - la[lo]) / (la[hi] - la[lo])
            values[i, j] = (1 - w) * values[lo, j] + w * values[hi, j]
            mags[i, j] = (1 - w) * mags[lo, j] + w * mags[hi, j]
    return dict(logage=la, mh=mh, values=values, mags=mags[..., 1:], mbol=mags[..., 0],
                magnames=list(magnames), quantities=list(QUANTITIES),
                segments=[n for _, n in segments],
                bad=[(float(la[i]), float(mh[j]), e) for i, j, e in bad])
