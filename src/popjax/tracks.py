"""Build isochrones from MIST EEP tracks (``*.track.eep``).

MIST publishes its isochrones at a fixed set of ages (log age 5.0-10.3 in
0.05 dex steps).  That spacing is too coarse around the RGB phase
transition (log age ~8.9-9.35), where the isochrone changes character
between neighboring ages.  The EEP tracks the isochrones were made from
are public, so here we make isochrones at any age, the same way MIST's own
``iso`` code does it (Dotter 2016, ApJS 222, 8):

* at fixed EEP, collect the tracks that reach that EEP;
* log age is a function of log initial mass across those tracks: find the
  mass where it equals the target age, between the two bracketing tracks;
* interpolate every other quantity at that mass.

Interpolation is linear in log initial mass by default: that reproduces
the published MIST isochrones (median CMD offset < 0.1 mmag, p95 1-8 mmag),
while PCHIP overshoots at the ZAMS kink.

Every EEP at which some mass has the target age gives one isochrone point,
so the isochrone comes out ordered by EEP, with the lowest-mass track (0.1
Msun) at its low end.  The result has the same columns as a MIST isochrone
and goes through :func:`popjax.mist.mist_labels` and
:func:`popjax.eep.iso_to_eep` like the published ones.
"""

from __future__ import annotations

import glob
import os

import numpy as np
from scipy.interpolate import PchipInterpolator

from .eep import PARSEC_SEGMENTS, QUANTITIES, iso_to_eep
from .mist import MIST_RGBTIP, MIST_TAMS, mist_labels

TRACK_COLS = ("star_age", "star_mass", "log_L", "log_Teff", "log_g", "log_surf_z", "surface_h1")
# MIST primary EEPs (row numbers, 1-based): PreMS, ZAMS, IAMS, TAMS, RGBTip, ZAHB, TAHB, ...
MIST_ZAMS = 202


def read_track_eep(filename, cols=TRACK_COLS):
    """Read one MIST ``.track.eep`` file -> ``dict(initial_mass, Yinit, Zinit, feh, afe, vvcrit, **cols)``.

    A MIST EEP track is the evolution of one initial mass, resampled onto
    equivalent evolutionary points (one row per EEP, starting at EEP 1).
    The header gives the initial composition, rotation and initial mass,
    and a comment line gives the column names; the requested columns are
    then read from the data rows.

    Parameters
    ----------
    filename : str or path-like
        Path to a MIST ``*.track.eep`` file.
    cols : sequence of str, optional
        Names of the track columns to read, as they appear in the file
        header.  Default ``TRACK_COLS``: ``star_age`` [yr], ``star_mass``
        (current mass) [Msun], ``log_L`` [log Lsun], ``log_Teff`` [log K],
        ``log_g`` [log cgs], ``log_surf_z`` (log surface metal mass
        fraction) and ``surface_h1`` (surface hydrogen mass fraction).

    Returns
    -------
    track : dict
        ``initial_mass`` [Msun], ``Yinit`` and ``Zinit`` (initial helium
        and metal mass fractions), ``feh`` ([Fe/H] [dex]), ``afe``
        ([alpha/Fe] [dex]) and ``vvcrit`` (v/vcrit) as floats, plus one
        1-D array of length ``neep`` per name in ``cols``.  Row ``e`` is
        MIST EEP ``e + 1``.

    Raises
    ------
    ValueError
        If no column-name line is found in the first 12 lines of the file.
        A name in ``cols`` that is not in the file also raises
        ``ValueError`` (from ``list.index``).

    See Also
    --------
    TrackSet.from_dir : Read all the tracks of one set.

    Examples
    --------
    >>> t = read_track_eep("00100M.track.eep")       # doctest: +SKIP
    >>> t["initial_mass"], t["star_age"].shape       # doctest: +SKIP
    """
    out = {}
    names = None
    with open(filename) as f:
        lines = [next(f) for _ in range(12)]
    for i, ln in enumerate(lines):
        if ln.startswith("#  Yinit"):
            v = lines[i + 1].lstrip("#").split()
            out.update(Yinit=float(v[0]), Zinit=float(v[1]), feh=float(v[2]), afe=float(v[3]), vvcrit=float(v[4]))
        elif ln.startswith("#     initial_mass"):
            out["initial_mass"] = float(lines[i + 1].lstrip("#").split()[0])
        elif "star_age" in ln and "star_mass" in ln:
            names = ln.lstrip("#").split()
    if names is None:
        raise ValueError(f"no column names in {filename}")
    use = [names.index(c) for c in cols]
    data = np.loadtxt(filename, comments="#", usecols=use, ndmin=2)
    for k, c in enumerate(cols):
        out[c] = data[:, k]
    return out


class TrackSet:
    """All EEP tracks of one MIST ([Fe/H], [a/Fe], v/vcrit) set.

    ``data[name]`` is (ntrack, maxeep), NaN beyond the end of each track;
    row ``e`` of a track is MIST EEP ``e + 1``.

    A track set is the input to :func:`make_isochrones`: it holds every
    initial mass of one composition as rectangular arrays, so that the
    tracks can be compared at fixed EEP.  The tracks are sorted by
    increasing initial mass on construction.  Tracks end at different
    EEPs (low-mass stars do not evolve past the main sequence within the
    age of the universe), so the arrays are padded with NaN.

    Parameters
    ----------
    mass : array_like, shape (ntrack,)
        Initial mass of each track [Msun].
    data : dict of str -> array_like, shape (ntrack, maxeep)
        Track columns (see :func:`read_track_eep` for names and units),
        NaN past the end of each track.
    nrow : array_like of int, shape (ntrack,)
        Number of valid rows (EEPs) of each track.
    feh : float
        Initial [Fe/H] of the set [dex].
    Yinit, Zinit : float
        Initial helium and metal mass fractions.

    Attributes
    ----------
    mass : numpy.ndarray, shape (ntrack,)
        Initial masses [Msun], sorted ascending.
    data : dict of str -> numpy.ndarray, shape (ntrack, maxeep)
        Track columns, in the same (sorted) track order.
    nrow : numpy.ndarray of int, shape (ntrack,)
        Number of valid rows of each track.
    feh, Yinit, Zinit : float
        Initial composition.
    maxeep : int
        Length of the longest track (read-only property).
    repaired_masses : list of float
        Only on a set returned by :meth:`repaired` that replaced tracks:
        the initial masses [Msun] of the replaced tracks.

    See Also
    --------
    make_isochrones : Build isochrones from a track set.
    interpolate_tracksets : Make a track set at a new [Fe/H].

    Examples
    --------
    >>> ts = TrackSet.from_dir("MIST_v1.2_feh_m1.00_afe_p0.0_vvcrit0.4_EEPS")  # doctest: +SKIP
    >>> ts.save("tracks_feh_m1.00.npz")                                          # doctest: +SKIP
    >>> ts = TrackSet.load("tracks_feh_m1.00.npz").repaired()                    # doctest: +SKIP
    """

    def __init__(self, mass, data, nrow, feh, Yinit, Zinit):
        o = np.argsort(mass)
        self.mass = np.asarray(mass, float)[o]
        self.data = {k: np.asarray(v, float)[o] for k, v in data.items()}
        self.nrow = np.asarray(nrow, int)[o]
        self.feh, self.Yinit, self.Zinit = float(feh), float(Yinit), float(Zinit)

    @property
    def maxeep(self):
        """int: Number of rows (EEPs) of the longest track."""
        return int(self.nrow.max())

    @classmethod
    def from_dir(cls, trackdir, cols=TRACK_COLS):
        """Read every ``*.track.eep`` file in a directory.

        The directory should hold one MIST track set (one composition and
        rotation), as unpacked from a MIST EEP-track tarball.  The
        composition is taken from the first file.

        Parameters
        ----------
        trackdir : str or path-like
            Directory with the ``*.track.eep`` files.
        cols : sequence of str, optional
            Columns to read (see :func:`read_track_eep`).  Default
            ``TRACK_COLS``.

        Returns
        -------
        ts : TrackSet
            The track set, sorted by initial mass.

        Raises
        ------
        FileNotFoundError
            If the directory has no ``*.track.eep`` files.

        Notes
        -----
        A full MIST v1.2 set is about 200 text files.  popjax reads a cached
        copy instead, one ``.npz`` per [Fe/H], written with :meth:`save` and
        read with :meth:`load`.
        """
        files = sorted(glob.glob(os.path.join(trackdir, "*.track.eep")))
        if not files:
            raise FileNotFoundError(f"no .track.eep files in {trackdir}")
        tr = [read_track_eep(f, cols) for f in files]
        ne = max(len(t[cols[0]]) for t in tr)
        data = {c: np.full((len(tr), ne), np.nan) for c in cols}
        for k, t in enumerate(tr):
            n = len(t[cols[0]])
            for c in cols:
                data[c][k, :n] = t[c]
        return cls([t["initial_mass"] for t in tr], data, [len(t[cols[0]]) for t in tr],
                   tr[0]["feh"], tr[0]["Yinit"], tr[0]["Zinit"])

    def save(self, filename):
        """Save the track set to a NumPy ``.npz`` file.

        The file is written to a temporary name and then renamed, so an
        interrupted write never leaves a partial file under ``filename``.

        Parameters
        ----------
        filename : str
            Output file name, used as given (no extension is added; ``.npz``
            is conventional).
        """
        tmp = filename + ".tmp.npz"
        np.savez(tmp, mass=self.mass, nrow=self.nrow, feh=self.feh, Yinit=self.Yinit, Zinit=self.Zinit,
                 names=np.array(list(self.data)), **{"d_" + k: v for k, v in self.data.items()})
        os.replace(tmp, filename)

    @classmethod
    def load(cls, filename):
        """Load a track set saved with :meth:`save`.

        Parameters
        ----------
        filename : str or path-like
            Path to the ``.npz`` file.

        Returns
        -------
        ts : TrackSet
            The track set.
        """
        with np.load(filename) as f:
            data = {str(k): f["d_" + str(k)] for k in f["names"]}
            return cls(f["mass"], data, f["nrow"], f["feh"], f["Yinit"], f["Zinit"])

    def bad_tracks(self, tol=0.1, rows=(201, 453)):
        """Tracks out of age order on the MS by more than ``tol`` dex.

        At fixed EEP a lighter star must be older.  A track is bad if it is
        out of order with a neighbor by more than ``tol`` (median over the MS
        rows both have) while its two neighbors are in order with each other.
        Physical near-ties (convective-core onset, massive stars) are < 0.05 dex.

        This catches broken tracks in the MIST distribution, such as the
        0.35 Msun track at [Fe/H] = +0.25 in v1.2, which evolves faster than
        its heavier neighbor and folds the low-mass end of every isochrone
        made from it back on itself.  The first and last tracks are never
        flagged, because they have only one neighbor.

        Parameters
        ----------
        tol : float, optional
            Largest allowed age inversion [dex in log age].  Default 0.1.
        rows : tuple of int, optional
            ``(first, last)`` 0-based rows compared; the range is
            ``first <= row < last``.  Default ``(201, 453)``: MIST EEP 202
            (ZAMS) to EEP 453, just before the TAMS (EEP 454).  Pairs that
            share fewer than 10 rows in this range are not compared.

        Returns
        -------
        bad : list of int
            Indices (into the mass-sorted tracks) of the bad tracks.

        See Also
        --------
        repaired : Replace the bad tracks.
        """
        la = np.log10(self.data["star_age"])

        def order(i, j):            # median log age(i) - log age(j) over common MS rows, i lighter than j
            r = np.arange(rows[0], min(self.nrow[i], self.nrow[j], rows[1]))
            return np.nan if len(r) < 10 else float(np.median(la[i, r] - la[j, r]))

        bad = []
        for k in range(1, len(self.mass) - 1):
            l, r = order(k - 1, k), order(k, k + 1)
            if (l < -tol or r < -tol) and order(k - 1, k + 1) > 0:
                bad.append(k)
        return bad

    def repaired(self, tol=0.1, rows=(201, 453)):
        """Copy with bad tracks replaced by interpolation (linear in log mass) between their neighbors.

        Each track flagged by :meth:`bad_tracks` is replaced, row by row,
        by interpolation between the tracks just below and just above it in
        mass.  ``star_age`` and ``star_mass`` are interpolated in log; the
        other columns linearly.  The new track is as long as the shorter of
        its two neighbors.

        Parameters
        ----------
        tol, rows
            Passed to :meth:`bad_tracks`.

        Returns
        -------
        ts : TrackSet
            ``self`` itself (not a copy) if no track is bad.  Otherwise a
            new track set with the replaced tracks, whose
            ``repaired_masses`` attribute lists their initial masses
            [Msun].
        """
        bad = self.bad_tracks(tol, rows)
        if not bad:
            return self
        data = {k: v.copy() for k, v in self.data.items()}
        nrow = self.nrow.copy()
        lm = np.log10(self.mass)
        for k in bad:
            w = (lm[k] - lm[k - 1]) / (lm[k + 1] - lm[k - 1])
            n = min(self.nrow[k - 1], self.nrow[k + 1])
            for name, v in data.items():
                f = (lambda x: np.log10(x)) if name in ("star_age", "star_mass") else (lambda x: x)
                g = (lambda x: 10 ** x) if name in ("star_age", "star_mass") else (lambda x: x)
                v[k, :] = np.nan
                v[k, :n] = g((1 - w) * f(self.data[name][k - 1, :n]) + w * f(self.data[name][k + 1, :n]))
            nrow[k] = n
        out = TrackSet(self.mass, data, nrow, self.feh, self.Yinit, self.Zinit)
        out.repaired_masses = [float(self.mass[k]) for k in bad]
        return out

    def surface_feh(self):
        """Surface [Fe/H] from surface Z/X relative to the initial Z/X (diffusion, dredge-up).

        The surface metallicity changes along a track through atomic
        diffusion on the main sequence and dredge-up on the giant branch.
        It is computed as
        ``feh + log10((Z_surf / X_surf) / (Zinit / Xinit))`` with
        ``Xinit = 1 - Yinit - Zinit``, assuming the surface metal mixture
        keeps its initial proportions.  The bolometric corrections depend
        on it.

        Returns
        -------
        feh_surf : numpy.ndarray, shape (ntrack, maxeep)
            Surface [Fe/H] [dex].  Where the surface hydrogen fraction is
            at most 1e-4 (H-free surfaces), or the value is not finite, the
            initial ``feh`` is used instead.  NaN past the end of each
            track.

        Notes
        -----
        Requires the ``surface_h1`` and ``log_surf_z`` columns.
        """
        zx0 = self.Zinit / (1.0 - self.Yinit - self.Zinit)
        h1 = self.data["surface_h1"]
        with np.errstate(divide="ignore", invalid="ignore"):
            f = self.feh + np.log10(10 ** self.data["log_surf_z"] / np.maximum(h1, 1e-6) / zx0)
        # H-free surfaces (Wolf-Rayet, late phases that popjax masks): keep the initial value
        return np.where(np.isfinite(h1), np.where((h1 > 1e-4) & np.isfinite(f), f, self.feh), np.nan)


def _weights_np(x_nodes, x, method):
    """numpy twin of popjax.isogrid._weights_1d: (indices (4,), weights (4,)).

    ``method`` is "linear" or anything else for non-uniform Catmull-Rom
    weights over the four nearest nodes; ``x`` is clipped to the node range.
    """
    n = len(x_nodes)
    i = int(np.clip(np.searchsorted(x_nodes, x, side="right") - 1, 0, n - 2))
    x0, x1 = x_nodes[i], x_nodes[i + 1]
    h = x1 - x0
    t = float(np.clip((x - x0) / h, 0.0, 1.0))
    im1, ip1, ip2 = max(i - 1, 0), i + 1, min(i + 2, n - 1)
    idx = np.array([im1, i, ip1, ip2])
    if method == "linear":
        return idx, np.array([0.0, 1 - t, t, 0.0])
    h00, h10 = 2 * t**3 - 3 * t**2 + 1, t**3 - 2 * t**2 + t
    h01, h11 = -2 * t**3 + 3 * t**2, t**3 - t**2
    ci = h10 * h / (x_nodes[ip1] - x_nodes[im1])
    cj = h11 * h / (x_nodes[ip2] - x_nodes[i])
    return idx, np.array([-ci, h00 - cj, h01 + ci, cj])


def interpolate_tracksets(tracksets, feh, method="cubic"):
    """A TrackSet at a new [Fe/H], interpolated between MIST track sets.

    At fixed initial mass and EEP row, a star's properties vary smoothly with
    metallicity, so tracks are interpolated in [Fe/H] there (log age, log L,
    log Teff, log g, log current mass, surface H and the surface log Z
    relative to the initial one).  ``method`` is "linear" or "cubic"
    (Catmull-Rom over the four nearest sets, as in the EEP grid).  The new
    track at each mass stops at the shortest of the tracks it uses.

    This is the alternative to interpolating finished isochrones in [Fe/H]
    (which :class:`popjax.isogrid.EEPGrid` does at fixed popjax EEP).
    ``docs/isochrone_representation.md`` compares the two; neither wins
    overall.  Each input set is repaired with :meth:`TrackSet.repaired`
    before interpolating.

    Parameters
    ----------
    tracksets : sequence of TrackSet
        MIST track sets at different [Fe/H], all with the same initial
        masses.  They need not be sorted.
    feh : float
        Target [Fe/H] [dex].  Values outside the range of the sets are
        clipped to it (no extrapolation).
    method : {"cubic", "linear"}, optional
        Interpolation in [Fe/H].  Default "cubic".  Any value other than
        "linear" gives the cubic weights.

    Returns
    -------
    ts : TrackSet
        Track set at ``feh`` with ``star_age``, ``star_mass``, ``log_L``,
        ``log_Teff``, ``log_g``, ``surface_h1`` and ``log_surf_z``.  Its
        ``Yinit`` is interpolated with the same weights, and
        ``Zinit`` is ``10**`` the interpolated ``log10(Zinit)``.

    Raises
    ------
    ValueError
        If the track sets have different mass grids.

    Examples
    --------
    >>> sets = [TrackSet.load(f) for f in files]           # doctest: +SKIP
    >>> ts = interpolate_tracksets(sets, -1.25)            # doctest: +SKIP
    >>> iso = make_isochrones(ts, [9.0, 10.0])             # doctest: +SKIP
    """
    tracksets = sorted((t.repaired() for t in tracksets), key=lambda t: t.feh)
    fehs = np.array([t.feh for t in tracksets])
    mass = tracksets[0].mass
    for t in tracksets:
        if len(t.mass) != len(mass) or not np.allclose(t.mass, mass):
            raise ValueError("track sets have different mass grids")
    idx, w = _weights_np(fehs, feh, method)
    use = [(k, wk) for k, wk in zip(idx, w) if wk != 0.0]
    nrow = np.min([tracksets[k].nrow for k, _ in use], axis=0)
    ne = int(nrow.max())

    def comb(f):
        """Weighted sum of ``f(trackset)`` over the sets used."""
        return sum(wk * f(tracksets[k])[:, :ne] for k, wk in use)

    data = {
        "star_age": 10 ** comb(lambda t: np.log10(t.data["star_age"])),
        "star_mass": 10 ** comb(lambda t: np.log10(t.data["star_mass"])),
        "log_L": comb(lambda t: t.data["log_L"]),
        "log_Teff": comb(lambda t: t.data["log_Teff"]),
        "log_g": comb(lambda t: t.data["log_g"]),
        "surface_h1": comb(lambda t: t.data["surface_h1"]),
    }
    dlz = comb(lambda t: t.data["log_surf_z"] - np.log10(t.Zinit))
    lzi = sum(wk * np.log10(tracksets[k].Zinit) for k, wk in use)
    Yi = sum(wk * tracksets[k].Yinit for k, wk in use)
    data["log_surf_z"] = dlz + lzi
    rows = np.arange(ne)[None, :]
    for v in data.values():
        v[rows >= nrow[:, None]] = np.nan
    return TrackSet(mass, data, nrow, feh, Yi, 10 ** lzi)


def make_isochrones(ts: TrackSet, logages, nbisect=50, method="linear", track_idx=None):
    """Isochrones at ``logages`` from one track set.

    Returns dict of (nage, maxeep) arrays, NaN where no star of that age is
    at that EEP: ``initial_mass``, ``star_mass``, ``log_L``, ``log_Teff``,
    ``log_g``, ``feh_surf`` and ``eep`` (1-based, (maxeep,)).

    ``method``: "linear" in log initial mass (default; this reproduces the
    published MIST isochrones, median CMD offset < 0.1 mmag) or "pchip"
    (overshoots at the ZAMS kink, EEP 202, by up to ~0.08 mag).
    ``track_idx``: optional subset of tracks to use (for leave-out tests).

    This follows MIST's own ``iso`` code (Dotter 2016).  At each EEP row,
    the tracks that reach it give log age as a function of log initial
    mass.  For each target age, the lowest-mass pair of neighboring tracks
    that brackets it is found, and the initial mass with exactly that age is
    located by bisection on the interpolated age-mass relation.  The other
    quantities are then interpolated at that mass.  An EEP gives no point
    if fewer than two tracks reach it or no pair brackets the age.

    Because the 0.1 Msun track is the lightest, the first integer EEP with
    a solution jumps in mass from one age to the next.  The low-mass end is
    therefore also anchored on the 0.1 Msun track itself, at the fractional
    EEP where it has the target age; this is returned separately under
    ``lowend`` and merged in by :func:`iso_columns`.

    Parameters
    ----------
    ts : TrackSet
        Tracks of one composition (preferably :meth:`TrackSet.repaired`).
    logages : float or array_like, shape (nage,)
        Target ages, log10(age / yr).
    nbisect : int, optional
        Number of bisection steps for the initial mass.  Default 50.
    method : {"linear", "pchip", "hybrid"}, optional
        Interpolation in log initial mass.  "linear" (default) and "pchip"
        are described above; "hybrid" uses PCHIP for the age-mass relation
        only and linear interpolation for the other quantities.
    track_idx : array_like of int, optional
        Indices of the tracks to use.  Default None (all tracks).

    Returns
    -------
    iso : dict
        ``initial_mass`` and ``star_mass`` [Msun], ``log_L`` [log Lsun],
        ``log_Teff`` [log K], ``log_g`` [log cgs] and ``feh_surf`` (surface
        [Fe/H], see :meth:`TrackSet.surface_feh`) [dex], each of shape
        ``(nage, maxeep)``; ``eep``, shape ``(maxeep,)``, the 1-based MIST
        EEP of each column; and ``lowend``, a dict with the same quantity
        keys plus ``eep`` (fractional), each of shape ``(nage,)``, for the
        point on the lowest-mass track (NaN where the target age is outside
        that track's age range).

    Raises
    ------
    ValueError
        If ``method`` is not one of the allowed values.

    See Also
    --------
    iso_columns : Extract one isochrone, ordered by EEP.
    build_eep_grid_tracks : Build a popjax EEP grid from track sets.

    Examples
    --------
    >>> ts = TrackSet.load("tracks_feh_m1.00.npz").repaired()  # doctest: +SKIP
    >>> iso = make_isochrones(ts, np.arange(9.0, 10.01, 0.01))  # doctest: +SKIP
    >>> c = iso_columns(iso, 0)                                 # doctest: +SKIP
    """
    from scipy.interpolate import interp1d

    if method not in ("linear", "pchip", "hybrid"):
        raise ValueError(method)

    def interp(x, y, age=False):
        """1-D interpolator in log mass for ``method`` (``age`` marks the age-mass relation)."""
        if method == "pchip" or (method == "hybrid" and age):
            return PchipInterpolator(x, y)
        return interp1d(x, y, assume_sorted=True)

    T = np.atleast_1d(np.asarray(logages, float))
    na, ne = len(T), ts.maxeep
    fs = ts.surface_feh()
    qsrc = {"star_mass": np.log10(ts.data["star_mass"]), "log_L": ts.data["log_L"],
            "log_Teff": ts.data["log_Teff"], "log_g": ts.data["log_g"], "feh_surf": fs}
    out = {k: np.full((na, ne), np.nan) for k in ["initial_mass", *qsrc]}
    logm_all = np.log10(ts.mass)
    for e in range(ne):
        k = np.where(ts.nrow > e)[0]
        if track_idx is not None:
            k = np.intersect1d(k, track_idx)
        if len(k) < 2:
            continue
        lm = logm_all[k]
        lt = np.log10(ts.data["star_age"][k, e])
        d = lt[None, :] - T[:, None]                        # (na, nk)
        br = (d[:, :-1] * d[:, 1:] <= 0) & ~((d[:, :-1] == 0) & (d[:, 1:] == 0))
        has = br.any(1)
        if not has.any():
            continue
        j = np.argmax(br, 1)[has]                           # lowest-mass bracket
        Th = T[has]
        p = interp(lm, lt, age=True)
        lo, hi = lm[j].copy(), lm[j + 1].copy()
        flo = lt[j] - Th
        for _ in range(nbisect):                            # PCHIP is monotone between data points
            mid = 0.5 * (lo + hi)
            fm = p(mid) - Th
            left = np.sign(fm) == np.sign(flo)
            lo = np.where(left, mid, lo)
            flo = np.where(left, fm, flo)
            hi = np.where(left, hi, mid)
        x = 0.5 * (lo + hi)
        out["initial_mass"][has, e] = 10 ** x
        for q, arr in qsrc.items():
            y = arr[k, e]
            g = np.isfinite(y)
            if g.sum() >= 2:
                out[q][has, e] = interp(lm[g], y[g])(x)
    out["star_mass"] = 10 ** out["star_mass"]
    out["eep"] = np.arange(1, ne + 1)
    # Low-mass end: the lowest-mass track itself at the target age (fractional
    # EEP, linear in log age along the track).  Without it the isochrone starts
    # at the first integer EEP with a solution, whose mass jumps between 0.100
    # and ~0.103 Msun from one age to the next.
    n0 = ts.nrow[0]
    t0 = np.log10(ts.data["star_age"][0, :n0])
    r = np.clip(np.searchsorted(t0, T, side="right") - 1, 0, n0 - 2)
    w = (T - t0[r]) / (t0[r + 1] - t0[r])
    inside = (T >= t0[0]) & (T <= t0[-1])
    lo = {"initial_mass": np.full(na, ts.mass[0])}
    for q, arr in qsrc.items():
        lo[q] = (1 - w) * arr[0, r] + w * arr[0, r + 1]
    lo["star_mass"] = 10 ** lo["star_mass"]
    lo["eep"] = r + 1 + w
    out["lowend"] = {k: np.where(inside, v, np.nan) for k, v in lo.items()}
    return out


def mist_phase_from_eep(eep):
    """MIST phase code by primary-EEP interval (-1 PMS, 0 MS, 2 post-MS/RGB, 3 CHeB and later).

    The codes follow the MIST ``phase`` column, which isochrones built from
    tracks do not have.  The intervals are: EEP < 202 (ZAMS) is -1, EEP <
    454 (TAMS) is 0, EEP < 606 (through the RGB tip, EEP 605) is 2, and
    later EEPs are 3.

    Parameters
    ----------
    eep : array_like
        MIST EEP numbers (1-based; may be fractional).

    Returns
    -------
    phase : numpy.ndarray of int
        Phase code for each EEP, same shape as ``eep``.
    """
    eep = np.asarray(eep)
    return np.select([eep < MIST_ZAMS, eep < MIST_TAMS, eep < MIST_RGBTIP + 1], [-1, 0, 2], 3)


def iso_columns(iso, i):
    """Pull isochrone i (valid EEPs only) out of make_isochrones output, ordered by EEP.

    Only the EEPs with a solution are kept.  The ``lowend`` point on the
    lowest-mass track is prepended when it exists, lies at least 1e-3
    EEP before the first point, and has a lower initial mass.  A MIST-like
    ``phase`` column is added with :func:`mist_phase_from_eep`, so the
    result can go through :func:`popjax.mist.mist_labels` and
    :func:`popjax.eep.iso_to_eep`.

    Parameters
    ----------
    iso : dict
        Output of :func:`make_isochrones`.
    i : int
        Index of the age in the ``logages`` passed to
        :func:`make_isochrones`.

    Returns
    -------
    columns : dict of str -> numpy.ndarray, shape (npoint,)
        ``initial_mass``, ``star_mass``, ``log_L``, ``log_Teff``,
        ``log_g``, ``feh_surf``, ``eep`` (float) and ``phase``, ordered by
        EEP.
    """
    ok = np.isfinite(iso["initial_mass"][i])
    c = {k: v[i][ok] for k, v in iso.items() if k not in ("eep", "lowend")}
    c["eep"] = iso["eep"][ok].astype(float)
    lo = iso.get("lowend")
    if lo is not None and np.isfinite(lo["eep"][i]) and len(c["eep"]) and lo["eep"][i] < c["eep"][0] - 1e-3 \
            and lo["initial_mass"][i] < c["initial_mass"][0]:
        for k in c:
            c[k] = np.concatenate([[lo[k][i]], c[k]])
    c["phase"] = mist_phase_from_eep(c["eep"])
    return c


def build_eep_grid_tracks(tracksets, logages, segments=PARSEC_SEGMENTS, method="linear", repair=True):
    """Popjax EEP grid from MIST track sets (one per [Fe/H]) at arbitrary ages.

    ``segments``: PARSEC_SEGMENTS (up to the RGB tip) or MIST_HB_SEGMENTS
    (through core He burning and the early AGB).
    The stored quantities are QUANTITIES plus ``dFeH`` (surface minus
    initial [Fe/H]), which the bolometric corrections need.
    Returns the same dict layout as :func:`popjax.mist.build_eep_grid_mist`,
    plus ``ok`` (na, nm) flags for nodes that could be resampled.

    For each track set, isochrones are built at every age with
    :func:`make_isochrones`, labeled with :func:`popjax.mist.mist_labels`
    and resampled onto popjax EEPs with :func:`popjax.eep.iso_to_eep`.
    An isochrone that cannot be labeled or resampled is skipped (its
    values stay NaN, ``ok`` is False) and the reason is recorded in
    ``notes``.  Unlike the published MIST isochrones, this works at any
    set of ages, which matters around the RGB phase transition.

    Parameters
    ----------
    tracksets : sequence of TrackSet
        One MIST track set per [Fe/H] (any order; they are sorted).
    logages : array_like, shape (na,)
        Ages of the grid, log10(age / yr).
    segments : tuple, optional
        EEP segment layout, ``((labels, npoints), ...)``.  Default
        ``PARSEC_SEGMENTS``.  A layout with more than three segments is
        labeled with ``hb=True`` in :func:`popjax.mist.mist_labels`.
    method : {"linear", "pchip", "hybrid"}, optional
        Mass interpolation passed to :func:`make_isochrones`.  Default
        "linear".
    repair : bool, optional
        If True (default), replace broken tracks first with
        :meth:`TrackSet.repaired`.

    Returns
    -------
    grid : dict
        ``logage`` (na,) and ``mh`` (nm,) [dex], the grid axes;
        ``values`` (na, nm, neep, nq), the stored quantities, NaN where a
        node failed; ``ok`` (na, nm) bool; ``notes``, a list of
        ``(logage, feh, message)`` for the failed nodes; ``quantities``,
        the names of the last axis of ``values`` (QUANTITIES plus
        ``dFeH``); ``repaired``, a dict mapping each [Fe/H] to the list of
        repaired track masses [Msun]; and ``segments``, the number of EEPs
        in each segment.  ``neep`` is the sum of the segment lengths plus 1.

    See Also
    --------
    popjax.isogrid.EEPGrid : Interpolates the grid.
    make_isochrones : Builds the isochrones at one [Fe/H].

    Examples
    --------
    >>> sets = [TrackSet.load(f) for f in files]                       # doctest: +SKIP
    >>> grid = build_eep_grid_tracks(sets, np.arange(7.0, 10.201, 0.01))  # doctest: +SKIP
    """
    tracksets = sorted(tracksets, key=lambda t: t.feh)
    if repair:
        tracksets = [t.repaired() for t in tracksets]
    la = np.asarray(logages, float)
    mh = np.array([t.feh for t in tracksets])
    ne = sum(n for _, n in segments) + 1
    quantities = list(QUANTITIES) + ["dFeH"]
    values = np.full((len(la), len(mh), ne, len(quantities)), np.nan)
    ok = np.zeros((len(la), len(mh)), bool)
    notes = []
    for j, ts in enumerate(tracksets):
        iso = make_isochrones(ts, la, method=method)
        for i in range(len(la)):
            c = iso_columns(iso, i)
            try:
                lab = mist_labels(c["eep"], c["log_Teff"], c["log_L"], c["phase"], hb=len(segments) > 3)
                v, mv = iso_to_eep(c["initial_mass"], c["log_Teff"], c["log_L"], c["log_g"], c["star_mass"],
                                   lab, mags={"dFeH": c["feh_surf"] - ts.feh}, segments=segments)
            except ValueError as err:
                notes.append((float(la[i]), float(ts.feh), str(err)))
                continue
            values[i, j, :, :len(QUANTITIES)] = v
            values[i, j, :, -1] = mv[:, 0]
            ok[i, j] = True
    repaired = {float(t.feh): getattr(t, "repaired_masses", []) for t in tracksets}
    return dict(logage=la, mh=mh, values=values, ok=ok, notes=notes, quantities=quantities, repaired=repaired,
                segments=[n for _, n in segments])
