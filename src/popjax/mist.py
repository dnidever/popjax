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

With ``hb=True`` in :func:`mist_labels` and ``popjax.eep.MIST_HB_SEGMENTS``,
three more segments follow the RGB tip (to the ZACHEB, through core He
burning, and up the early AGB to the first thermal pulse).

Module constants (MIST primary EEP numbers and a photometric zero point):

* ``MIST_TAMS`` = 454: terminal-age main sequence.
* ``MIST_RGBTIP`` = 605: tip of the red giant branch.
* ``MIST_ZACHEB`` = 631: zero-age core He burning (ZAHB).
* ``MIST_TACHEB`` = 707: terminal-age core He burning.
* ``MIST_TPAGB`` = 808: start of the thermally pulsing AGB.
* ``MBOL_SUN`` = 4.77: solar bolometric magnitude used to compute
  ``Mbol = MBOL_SUN - 2.5 log10(L/Lsun)``, the same convention as PARSEC
  MBOLMAG (bolometric corrections are relative to it).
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
    """Read a MIST ``.iso`` or ``.iso.cmd`` isochrone file.

    A MIST isochrone file holds one metallicity and many ages.  It starts
    with a header giving the initial composition and rotation, followed by
    one block per age, each introduced by a ``# number of EEPs`` line and a
    column-name line.  This parser returns the composition header and every
    age block as a record array.

    Parameters
    ----------
    filename : str or path-like
        Path of the MIST file (plain text, not compressed).

    Returns
    -------
    hdr : dict
        Header values as floats: ``Yinit`` and ``Zinit`` (initial He and
        metal mass fractions), ``feh`` (initial [Fe/H], dex), ``afe``
        ([alpha/Fe], dex) and ``vvcrit`` (initial rotation, v/v_crit).
    blocks : list of numpy.recarray
        One record array per age, in file order, with one record per EEP.
        Field names are the MIST column names with ``[`` and ``]`` removed
        and ``/`` replaced by ``_`` (e.g. ``[Fe/H]`` becomes ``Fe_H``); for
        example ``EEP``, ``log10_isochrone_age_yr``, ``initial_mass``,
        ``star_mass``, ``log_Teff``, ``log_g``, ``log_L``, ``phase`` and,
        for ``.iso.cmd`` files, the band magnitudes such as ``DECam_g``.

    Examples
    --------
    >>> from popjax.mist import read_iso_cmd
    >>> hdr, blocks = read_iso_cmd("MIST_v1.2_feh_m0.50_afe_p0.0_vvcrit0.4_DECam.iso.cmd")
    >>> hdr["feh"], len(blocks)
    """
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

    MIST isochrones carry EEP numbers and a phase flag but no label that
    separates the subgiant branch from the RGB.  This function assigns the
    phase labels that :func:`popjax.eep.iso_to_eep` uses to cut the
    isochrone into segments, so MIST and PARSEC grids end up in the same EEP
    layout.

    Parameters
    ----------
    eep : array_like of int, shape ``(npts,)``
        MIST EEP numbers (column ``EEP``).
    logte : array_like, shape ``(npts,)``
        log10 effective temperature (K).  Currently not used by the labeling.
    logl : array_like, shape ``(npts,)``
        log10 luminosity (Lsun); used to locate the base of the RGB.
    phase : array_like, shape ``(npts,)``
        MIST phase flag (column ``phase``); points before the TAMS with
        ``phase <= 0`` (pre-main sequence and main sequence) are labeled 1.
    frac : float, optional
        Fraction of the logL rise from the post-TAMS minimum to the RGB tip
        that defines the base of the RGB (see Notes).  Default 0.08.
    hb : bool, optional
        If True, also label the phases after the RGB tip (for
        ``popjax.eep.MIST_HB_SEGMENTS``).  Default False.

    Returns
    -------
    numpy.ndarray of int, shape ``(npts,)``
        Labels: 1 = main sequence (EEP < 454, ``phase <= 0``), 2 = subgiant
        branch / Hertzsprung gap (TAMS up to the RGB base), 3 = RGB (RGB
        base through the tip, EEP 605), and with ``hb=True`` 4, 5, 6 as
        described in Notes.  All other points are 9 (not in any segment).

    Notes
    -----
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

    If no point reaches the threshold, the midpoint of the TAMS-to-tip range
    is used.  The split is kept at least two points from either end of that
    range, so both the SGB and the RGB have points.

    If the isochrone has fewer than 6 points between the TAMS and the RGB
    tip (EEP 454-605), only the main-sequence labels are set and the result
    is returned early (no SGB, RGB or ``hb`` labels); resampling it with
    :func:`popjax.eep.iso_to_eep` will then raise.

    Examples
    --------
    >>> from popjax.mist import read_iso_cmd, mist_labels
    >>> hdr, blocks = read_iso_cmd(filename)
    >>> b = blocks[0]
    >>> lab = mist_labels(b["EEP"], b["log_Teff"], b["log_L"], b["phase"], hb=True)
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
    """EEP grid from a directory of MIST .iso.cmd files (one per [Fe/H]).

    Reads every matching MIST file, sorts them by [Fe/H], selects the ages
    in ``[min_logage, max_logage]``, labels each isochrone with
    :func:`mist_labels` and resamples it onto popjax EEPs with
    :func:`popjax.eep.iso_to_eep`, together with the bolometric magnitude,
    the surface [Fe/H] and the requested bands.  The output dictionary has
    the same layout as :func:`popjax.eep.build_eep_grid_parsec` and can be
    passed to :meth:`popjax.isogrid.EEPGrid.from_dict`.

    Parameters
    ----------
    isodir : str or path-like
        Directory holding the MIST isochrone files.
    min_logage : float, optional
        Smallest log10 age (yr) to include.  Default 7.0.
    max_logage : float, optional
        Largest log10 age (yr) to include.  Default 10.2.
    bands : sequence of str, optional
        Magnitude columns to resample and store, as named in the record
        arrays from :func:`read_iso_cmd`.  Default the four DECam bands
        ``("DECam_g", "DECam_r", "DECam_i", "DECam_z")``.
    segments : sequence of (tuple, int), optional
        Segment table (see :mod:`popjax.eep`).  Default
        ``popjax.eep.PARSEC_SEGMENTS`` (481 EEPs, up to the RGB tip).
        If the table uses any label above 3 (e.g.
        ``popjax.eep.MIST_HB_SEGMENTS``), the isochrones are labeled with
        ``mist_labels(..., hb=True)`` so the post-RGB phases are included.
    pattern : str, optional
        Glob pattern for the files in ``isodir``.  Default ``"*.iso.cmd"``.

    Returns
    -------
    dict
        With keys

        * ``logage`` : ``(nage,)`` log10 age nodes (yr), rounded to 4
          decimals, taken from the lowest-[Fe/H] file.
        * ``mh`` : ``(nmh,)`` initial [Fe/H] of each file (dex), sorted;
          used as the [M/H] axis.
        * ``values`` : ``(nage, nmh, neep, nq)`` quantities in the order of
          ``popjax.eep.QUANTITIES``.
        * ``mags`` : ``(nage, nmh, neep, nmag)`` magnitudes, in the order of
          ``bands``.
        * ``mbol`` : ``(nage, nmh, neep)`` bolometric magnitude,
          ``MBOL_SUN - 2.5 log_L``.
        * ``feh_surface`` : ``(nage, nmh, neep)`` surface [Fe/H] (dex) at
          each EEP (the MIST ``[Fe/H]`` column).
        * ``magnames`` : list of str, ``list(bands)``.
        * ``quantities`` : list of str, ``list(QUANTITIES)``.
        * ``segments`` : list of int, the ``n`` of each segment.

    Raises
    ------
    KeyError
        If an age selected from the lowest-[Fe/H] file is missing from
        another file.
    ValueError
        If an isochrone cannot be resampled (from
        :func:`popjax.eep.iso_to_eep`), or a name in ``bands`` is not a
        column of the files (from NumPy field access).
    IndexError
        If no file in ``isodir`` matches ``pattern``.

    See Also
    --------
    read_iso_cmd, mist_labels, popjax.eep.build_eep_grid_parsec

    Examples
    --------
    >>> from popjax.mist import build_eep_grid_mist
    >>> from popjax.isogrid import EEPGrid
    >>> grid = EEPGrid.from_dict(build_eep_grid_mist("MIST_v1.2_DECam"))
    """
    files = sorted(glob.glob(os.path.join(isodir, pattern)))
    # label the post-RGB phases only if the segment table asks for them (labels 4-6)
    hb = any(any(x > 3 for x in labels) for labels, _ in segments)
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
            lab = mist_labels(b["EEP"], b["log_Teff"], b["log_L"], b["phase"], hb=hb)
            mg = {"MBOL": MBOL_SUN - 2.5 * b["log_L"], "FEH": b["Fe_H"], **{n: b[n] for n in bands}}
            v, mv = iso_to_eep(b["initial_mass"], b["log_Teff"], b["log_L"], b["log_g"], b["star_mass"],
                               lab, mags=mg, segments=segments)
            values[i, j] = v
            mbol[i, j] = mv[:, 0]
            feh_now[i, j] = mv[:, 1]
            mags[i, j] = mv[:, 2:]
    return dict(logage=la, mh=mh, values=values, mags=mags, mbol=mbol, feh_surface=feh_now,
                magnames=list(bands), quantities=list(QUANTITIES), segments=[n for _, n in segments])
