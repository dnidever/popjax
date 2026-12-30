"""Resample isochrones onto equivalent evolutionary points (EEPs).

PARSEC CMD-style isochrones (as loaded by ``chronos.isochrone.load()``) are
tabulated at adaptively chosen initial masses with a phase LABEL, but no EEPs.
Here each isochrone is split into segments by LABEL and every segment is
resampled to a fixed number of points equally spaced in a CMD-like path
length (MIST-style "equal distance" EEPs).  After resampling, EEP number k
means the same evolutionary point at every (age, [M/H]) node, so the grid can
be interpolated (or emulated) at fixed EEP.

Default segments (``PARSEC_SEGMENTS``; ``MIST_HB_SEGMENTS`` and
``PARSEC_HB_SEGMENTS`` add the He flash, core He burning and the early AGB;
see below):

====  ==============  =======  =====================================
seg   PARSEC labels   n EEPs   meaning
====  ==============  =======  =====================================
0     0, 1            200      (PMS +) main sequence, up to end of MS
1     2               80       subgiant branch / Hertzsprung gap
2     3               200(+1)  red giant branch, last point = RGB tip
====  ==============  =======  =====================================

Segment k ends where segment k+1 starts, so EEPs are continuous across
segment boundaries; the boundary point belongs to the later segment.  A grid
with segments of n_0, n_1, ... intervals therefore has ``sum(n_k) + 1`` EEPs
(481 for the default layout; see :func:`neep`).

**Segment tables.**  A segment table is a tuple of ``(labels, n)`` pairs, one per segment, in
evolutionary order: ``labels`` is a tuple of phase LABEL values that make up
the segment and ``n`` is the number of EEP intervals it is resampled to.

``PARSEC_SEGMENTS``
    The three-segment table above (MS, SGB, RGB to the tip); 481 EEPs.
``MIST_HB_SEGMENTS``
    ``PARSEC_SEGMENTS`` plus three segments past the RGB tip, for MIST
    tracks labeled by ``popjax.mist.mist_labels(..., hb=True)``: label 4 =
    RGB tip -> ZACHEB (He flash / ignition, 20 EEPs), 5 = core He burning
    (HB, red clump, blue loops; 150 EEPs), 6 = early AGB up to the first
    thermal pulse (80 EEPs).  731 EEPs; the first 481 match
    ``PARSEC_SEGMENTS``.
``PARSEC_HB_SEGMENTS``
    The same 731-EEP layout for PARSEC.  PARSEC isochrones jump from the RGB
    tip straight to the ZAHB, so the tip point is relabeled ``TIP_LABEL``
    (= 40) by :func:`parsec_hb_labels` and the 20-EEP segment 3 is a straight
    bridge from the tip to the ZAHB (carrying a negligible initial-mass
    interval, like the real He flash).  PARSEC labels 4, 5, 6 (core He
    burning, including blue loops) form the 150-EEP segment 4, and label 7
    (early AGB, ending at the first thermal pulse) the 80-EEP segment 5.

``DEFAULT_WEIGHTS`` = (8.0, 2.5, 1.0) are the path-length weights for
(logTe, logL, log10 Mini): roughly magnitudes per dex, so EEPs are spread
evenly along the isochrone in a (color, magnitude) sense.

Stored quantities per EEP (``QUANTITIES``):

* ``logTe``, ``logL``, ``logg``
* ``logMcur``: log10 current mass
* ``logMini``: log10 initial mass
* ``logdMini``: log10 of the initial-mass interval [M(e-1/2), M(e+1/2)] that
  EEP e represents.  The IMF weight of an EEP is the IMF integrated over that
  interval.  Storing the interval itself (not only Mini) matters on the RGB,
  where the whole branch spans ~1e-3 Msun of initial mass and differences of
  interpolated Mini would be useless.

Units: Te in K, L in Lsun, g in cm s^-2, masses in Msun.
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
# relabeled TIP_LABEL and segment 3 is a 20-EEP straight bridge between the two
# (it carries a negligible initial-mass interval, like the real He flash).
# PARSEC labels 4-6 (core He burning incl. blue loops) -> segment 4; 7 (early
# AGB) -> segment 5, ending at the first thermal pulse.
TIP_LABEL = 40
PARSEC_HB_SEGMENTS = PARSEC_SEGMENTS + (((TIP_LABEL,), 20), ((4, 5, 6), 150), ((7,), 80))
QUANTITIES = ("logTe", "logL", "logg", "logMcur", "logMini", "logdMini")
# path-length weights for (logTe, logL, logMini): roughly mag per dex, so the
# EEPs are spread evenly along the isochrone in a (color, magnitude) sense.
DEFAULT_WEIGHTS = (8.0, 2.5, 1.0)


def neep(segments=PARSEC_SEGMENTS) -> int:
    """Number of EEPs produced by a segment table.

    Adjacent segments share their boundary point, so the total is the sum
    of the per-segment interval counts plus one (the end point of the last
    segment).

    Parameters
    ----------
    segments : sequence of (tuple, int), optional
        Segment table of ``(labels, n)`` pairs (see the module docstring).
        Only the ``n`` values are used.  Default ``PARSEC_SEGMENTS``.

    Returns
    -------
    int
        ``sum(n) + 1``: 481 for ``PARSEC_SEGMENTS``, 731 for
        ``PARSEC_HB_SEGMENTS`` and ``MIST_HB_SEGMENTS``.

    Examples
    --------
    >>> from popjax.eep import neep, PARSEC_HB_SEGMENTS
    >>> neep(PARSEC_HB_SEGMENTS)
    731
    """
    return int(sum(n for _, n in segments) + 1)


def segment_bounds(segments=PARSEC_SEGMENTS):
    """EEP index ranges of each segment.

    Gives, for each segment of a table, the slice of EEP indices that
    belongs to it, so a phase can be selected from a resampled isochrone or
    a grid.  Because a boundary point belongs to the later segment, each
    range stops just before the next segment's first EEP; only the last
    segment also includes its own end point.

    Parameters
    ----------
    segments : sequence of (tuple, int), optional
        Segment table of ``(labels, n)`` pairs (see the module docstring).
        Only the ``n`` values are used.  Default ``PARSEC_SEGMENTS``.

    Returns
    -------
    list of tuple of int
        One ``(start, stop)`` pair per segment, with ``stop`` exclusive
        (usable as ``slice(start, stop)``).  For ``PARSEC_SEGMENTS`` this is
        ``[(0, 200), (200, 280), (280, 481)]``.

    See Also
    --------
    neep, popjax.isogrid.EEPGrid.segment_bounds
    """
    out, i0 = [], 0
    for k, (_, n) in enumerate(segments):
        stop = i0 + n + (1 if k == len(segments) - 1 else 0)
        out.append((i0, stop))
        i0 += n
    return out


def _path(logte, logl, logmini, weights):
    """Cumulative weighted path length along an isochrone, starting at 0."""
    wt, wl, wm = weights
    d = np.sqrt((wt * np.diff(logte)) ** 2 + (wl * np.diff(logl)) ** 2 + (wm * np.diff(logmini)) ** 2)
    return np.concatenate([[0.0], np.cumsum(d)])


def iso_to_eep(mini, logte, logl, logg, mcur, label, mags=None,
               segments=PARSEC_SEGMENTS, weights=DEFAULT_WEIGHTS):
    """Resample one isochrone onto EEPs.

    The isochrone is split into segments by phase label, and each segment is
    resampled to a fixed number of points equally spaced in a weighted
    CMD-like path length.  This puts every isochrone of a grid on the same
    set of equivalent evolutionary points, so they can be interpolated at
    fixed EEP.  Along with the stellar quantities, the initial-mass interval
    represented by each EEP is computed for the IMF weights.

    Parameters
    ----------
    mini : array_like, shape ``(npts,)``
        Initial mass (Msun), increasing.
    logte : array_like, shape ``(npts,)``
        log10 effective temperature (K).
    logl : array_like, shape ``(npts,)``
        log10 luminosity (Lsun).
    logg : array_like, shape ``(npts,)``
        log10 surface gravity (cgs).
    mcur : array_like, shape ``(npts,)``
        Current (present-day) mass (Msun); stored as log10.
    label : array_like of int, shape ``(npts,)``
        Phase label of each point, matching the labels in ``segments``
        (PARSEC LABEL, or the labels from :func:`popjax.mist.mist_labels`).
        Segment k covers every point from the first point carrying one
        of its labels up to the first point of segment k+1, whatever their
        labels; points before the first segment, or after the last point
        labeled for the last segment, are ignored.
    mags : dict of str -> array_like, optional
        Extra columns (e.g. magnitudes), each of shape ``(npts,)``, to
        resample at the same EEPs.  Default ``None`` (none).
    segments : sequence of (tuple, int), optional
        Segment table (see the module docstring).  Default
        ``PARSEC_SEGMENTS``.
    weights : tuple of 3 float, optional
        Path-length weights for (logTe, logL, log10 Mini).  Default
        ``DEFAULT_WEIGHTS`` = (8.0, 2.5, 1.0).

    Returns
    -------
    values : numpy.ndarray, shape ``(neep, len(QUANTITIES))``
        Quantities per EEP in the order of ``QUANTITIES``: logTe, logL,
        logg, logMcur, logMini, logdMini.
    magvals : numpy.ndarray, shape ``(neep, nmags)``, or None
        The ``mags`` columns per EEP, in the dict's iteration order, or
        ``None`` if ``mags`` was empty.

    Raises
    ------
    ValueError
        If a segment has too few points (fewer than 1 for an inner segment,
        fewer than 2 for the last), if the segments' first points are not
        in increasing order along the isochrone, or if a segment has fewer
        than 2 points of increasing path length (degenerate segment).

    Notes
    -----
    Segment k runs from its first point to the first point of segment k+1
    (the last segment runs to its own last point).  Within it the cumulative
    path length is

    ``d = sum sqrt((w_T dlogTe)^2 + (w_L dlogL)^2 + (w_M dlog10 Mini)^2)``

    and points that do not increase ``d`` are dropped.  All columns are
    interpolated with a PCHIP (monotone cubic) interpolant in ``d`` at
    ``n + 1`` equally spaced values; the end point of an inner segment is
    left to the next segment.

    The initial-mass interval of EEP e runs between the PCHIP-interpolated
    initial masses at the path-length midpoints to its neighbors (clipped to
    the segment).  The boundary EEP of two segments gets the left half of its
    interval from the earlier segment.  Intervals are floored at 1e-30 Msun
    before taking log10.

    Examples
    --------
    >>> from popjax.eep import iso_to_eep
    >>> vals, mv = iso_to_eep(t["MINI"], t["LOGTE"], t["LOGL"], t["LOGG"],
    ...                       t["MASS"], t["LABEL"], mags={"g": t["DECAM_GMAG"]})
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
    """Prepare PARSEC LABELs for ``PARSEC_HB_SEGMENTS``.

    Returns a copy of the PARSEC phase labels with the RGB tip (last LABEL 3
    point) set to ``TIP_LABEL``, so that the tip starts the 20-EEP bridge
    segment to the ZAHB.  It also cleans up two irregularities so that
    :func:`iso_to_eep` sees the phases in order (see Notes).

    Parameters
    ----------
    label : array_like of int, shape ``(npts,)``
        PARSEC LABEL column of one isochrone, ordered by increasing initial
        mass.

    Returns
    -------
    numpy.ndarray of int, shape ``(npts,)``
        The modified labels (the input is not changed).

    Notes
    -----
    * A few isochrones step back in label (3 after 4, 7 after 8).  Past the
      main sequence each label is replaced by the running maximum, so labels
      never decrease.  The PMS/MS labels 0 and 1 interleave and are kept
      as they are.
    * A few metal-poor isochrones (log age ~9.14) go from core He burning
      straight to the TP-AGB, with fewer than 2 points of LABEL 7.  Then the
      first two points with label >= 8 are set to 7, so that the early-AGB
      segment ends on them.

    See Also
    --------
    build_eep_grid_parsec : Calls this when the segments use ``TIP_LABEL``.
    """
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

    Every (log age, [M/H]) isochrone in the table is sorted by initial mass
    and resampled onto EEPs with :func:`iso_to_eep`, along with the
    bolometric magnitude and the requested bands.  The result is a
    dictionary that :meth:`popjax.isogrid.EEPGrid.from_dict` turns into an
    interpolable grid.

    With ``segments=PARSEC_HB_SEGMENTS`` the grid runs through core He burning
    to the start of the TP-AGB, in the same 731-EEP layout as the MIST HB grid.
    Labels are then passed through :func:`parsec_hb_labels` first (this
    happens whenever any segment uses ``TIP_LABEL``).

    Parameters
    ----------
    table : table-like
        PARSEC isochrone table, e.g. from ``chronos.isochrone.load()``,
        indexable by column name.  Required columns: ``LOGAGE`` (log10 yr),
        ``MH`` (dex), ``MINI`` and ``MASS`` (Msun), ``LOGTE``, ``LOGL``,
        ``LOGG``, ``LABEL``, ``MBOLMAG`` and every name in ``magnames``.
    min_logage : float, optional
        Smallest log10 age (yr) to include.  Default 7.05.
    magnames : sequence of str, optional
        Magnitude columns to resample and store.  Default the four DECam
        bands ``("DECAM_GMAG", "DECAM_RMAG", "DECAM_IMAG", "DECAM_ZMAG")``.
    segments : sequence of (tuple, int), optional
        Segment table (see the module docstring).  Default
        ``PARSEC_SEGMENTS`` (481 EEPs, up to the RGB tip).
    weights : tuple of 3 float, optional
        Path-length weights for :func:`iso_to_eep`.  Default
        ``DEFAULT_WEIGHTS``.
    fill_bad : bool, optional
        If False (default), any isochrone that cannot be resampled raises.
        If True, isochrones that cannot be resampled (missing phases) are
        filled by linear interpolation in log age between the nearest good
        nodes at the same [M/H] (or copied from the only good neighbor at the
        edge of the age range); they are listed in the output's ``bad``.

    Returns
    -------
    dict
        With keys

        * ``logage`` : ``(nage,)`` log10 age nodes (yr), unique and sorted.
        * ``mh`` : ``(nmh,)`` [M/H] nodes (dex), unique and sorted.
        * ``values`` : ``(nage, nmh, neep, nq)`` quantities in the order of
          ``QUANTITIES``.
        * ``mags`` : ``(nage, nmh, neep, nmag)`` magnitudes, in the order of
          ``magnames``.
        * ``mbol`` : ``(nage, nmh, neep)`` bolometric magnitude.
        * ``magnames`` : list of str.
        * ``quantities`` : list of str, ``list(QUANTITIES)``.
        * ``segments`` : list of int, the ``n`` of each segment.
        * ``bad`` : list of ``(logage, mh, message)`` for the filled
          isochrones (empty unless ``fill_bad=True``).

    Raises
    ------
    ValueError
        If ``fill_bad`` is False and an isochrone cannot be resampled; the
        message gives its log age and [M/H] and the reason.

    See Also
    --------
    iso_to_eep, parsec_hb_labels, popjax.mist.build_eep_grid_mist,
    popjax.isogrid.EEPGrid.from_dict

    Examples
    --------
    >>> from popjax.eep import build_eep_grid_parsec, PARSEC_HB_SEGMENTS
    >>> from popjax.isogrid import EEPGrid
    >>> d = build_eep_grid_parsec(table, segments=PARSEC_HB_SEGMENTS, fill_bad=True)
    >>> grid = EEPGrid.from_dict(d)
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
        if lo is None and hi is None:   # nothing to fill from at this [M/H]
            raise ValueError(f"[M/H] {mh[j]}: no age could be resampled, so fill_bad cannot fill it "
                             f"(first error: {bad[0][2]})")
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
