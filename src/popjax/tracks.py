"""Build isochrones from MIST EEP tracks (``*.track.eep``).

MIST publishes its isochrones at a fixed set of ages (log age 5.0-10.3 in
0.05 dex steps).  That spacing is too coarse around the RGB phase
transition (log age ~8.9-9.35), where the isochrone changes character
between neighbouring ages.  The EEP tracks the isochrones were made from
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
    """Read one MIST ``.track.eep`` file -> dict(initial_mass, Yinit, Zinit, feh, afe, vvcrit, **cols)."""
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
    """

    def __init__(self, mass, data, nrow, feh, Yinit, Zinit):
        o = np.argsort(mass)
        self.mass = np.asarray(mass, float)[o]
        self.data = {k: np.asarray(v, float)[o] for k, v in data.items()}
        self.nrow = np.asarray(nrow, int)[o]
        self.feh, self.Yinit, self.Zinit = float(feh), float(Yinit), float(Zinit)

    @property
    def maxeep(self):
        return int(self.nrow.max())

    @classmethod
    def from_dir(cls, trackdir, cols=TRACK_COLS):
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
        tmp = filename + ".tmp.npz"
        np.savez(tmp, mass=self.mass, nrow=self.nrow, feh=self.feh, Yinit=self.Yinit, Zinit=self.Zinit,
                 names=np.array(list(self.data)), **{"d_" + k: v for k, v in self.data.items()})
        os.replace(tmp, filename)

    @classmethod
    def load(cls, filename):
        with np.load(filename) as f:
            data = {str(k): f["d_" + str(k)] for k in f["names"]}
            return cls(f["mass"], data, f["nrow"], f["feh"], f["Yinit"], f["Zinit"])

    def surface_feh(self):
        """Surface [Fe/H] from surface Z/X relative to the initial Z/X (diffusion, dredge-up)."""
        zx0 = self.Zinit / (1.0 - self.Yinit - self.Zinit)
        h1 = self.data["surface_h1"]
        with np.errstate(divide="ignore", invalid="ignore"):
            f = self.feh + np.log10(10 ** self.data["log_surf_z"] / np.maximum(h1, 1e-6) / zx0)
        # H-free surfaces (Wolf-Rayet, late phases that popjax masks): keep the initial value
        return np.where(np.isfinite(h1), np.where((h1 > 1e-4) & np.isfinite(f), f, self.feh), np.nan)


def make_isochrones(ts: TrackSet, logages, nbisect=50, method="linear", track_idx=None):
    """Isochrones at ``logages`` from one track set.

    Returns dict of (nage, maxeep) arrays, NaN where no star of that age is
    at that EEP: ``initial_mass``, ``star_mass``, ``log_L``, ``log_Teff``,
    ``log_g``, ``feh_surf`` and ``eep`` (1-based, (maxeep,)).

    ``method``: "linear" in log initial mass (default; this reproduces the
    published MIST isochrones, median CMD offset < 0.1 mmag) or "pchip"
    (overshoots at the ZAMS kink, EEP 202, by up to ~0.08 mag).
    ``track_idx``: optional subset of tracks to use (for leave-out tests).
    """
    from scipy.interpolate import interp1d

    if method not in ("linear", "pchip", "hybrid"):
        raise ValueError(method)

    def interp(x, y, age=False):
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
    """MIST phase code by primary-EEP interval (-1 PMS, 0 MS, 2 post-MS/RGB, 3 CHeB and later)."""
    eep = np.asarray(eep)
    return np.select([eep < MIST_ZAMS, eep < MIST_TAMS, eep < MIST_RGBTIP + 1], [-1, 0, 2], 3)


def iso_columns(iso, i):
    """Pull isochrone i (valid EEPs only) out of make_isochrones output, ordered by EEP."""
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


def build_eep_grid_tracks(tracksets, logages, segments=PARSEC_SEGMENTS, method="linear"):
    """Popjax EEP grid from MIST track sets (one per [Fe/H]) at arbitrary ages.

    The stored quantities are QUANTITIES plus ``dFeH`` (surface minus
    initial [Fe/H]), which the bolometric corrections need.
    Returns the same dict layout as :func:`popjax.mist.build_eep_grid_mist`,
    plus ``ok`` (na, nm) flags for nodes that could be resampled.
    """
    tracksets = sorted(tracksets, key=lambda t: t.feh)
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
                lab = mist_labels(c["eep"], c["log_Teff"], c["log_L"], c["phase"])
                v, mv = iso_to_eep(c["initial_mass"], c["log_Teff"], c["log_L"], c["log_g"], c["star_mass"],
                                   lab, mags={"dFeH": c["feh_surf"] - ts.feh}, segments=segments)
            except ValueError as err:
                notes.append((float(la[i]), float(ts.feh), str(err)))
                continue
            values[i, j, :, :len(QUANTITIES)] = v
            values[i, j, :, -1] = mv[:, 0]
            ok[i, j] = True
    return dict(logage=la, mh=mh, values=values, ok=ok, notes=notes, quantities=quantities,
                segments=[n for _, n in segments])
