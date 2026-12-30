"""Artificial-star tests (ASTs) and crowding files -> a popjax :class:`~popjax.hess.Response`.

An artificial-star test injects stars of known (input) magnitudes into the
real images, runs the same photometry, and records whether each star was
recovered and with what (output) magnitudes.  This module turns such a list
into the two ingredients of a :class:`~popjax.hess.Response`:

* the **completeness** ``comp[i, j]``: the probability that a star with true
  magnitudes (A_i, B_j) on the fine grid is recovered, from the recovered
  fraction of the ASTs, smoothed in Hess-diagram (color, magnitude)
  coordinates;
* the **error kernels** ``RA`` and ``RB``: for each band, the empirical
  distribution of ``output - input`` magnitude of the recovered stars as a
  function of the input magnitude.  The kernels are non-parametric, so they
  carry the faint-end bias, the asymmetric bright tail from blends and any
  other non-Gaussian shape that the ASTs show.

The errors of the two bands are correlated: crowding and sky errors add a
shared part to the ordinary scatter, and a blend brightens a star in both
bands.  To keep that, the artificial stars are split into a few classes by
their red-band error (in units of its local scatter), and the response
becomes a short sum of separable terms, ``X = sum_s RA[s] @ (H * comp) @ RB[s].T``
(:meth:`ArtificialStars.kernels`).  With ``split_edges=None`` it is a
single term, i.e. independent errors.  :meth:`ArtificialStars.summary`
reports the correlation of the two bands' errors per magnitude bin.

Supported inputs: arrays (:class:`ArtificialStars`), MATCH-style "fake"
files with four columns ``in1 in2 out1-in1 out2-in2``
(:meth:`ArtificialStars.from_match`), and tables (FITS / ASCII / ``.npz``)
with named columns (:meth:`ArtificialStars.read`).

Examples
--------
>>> from popjax.artstars import ArtificialStars
>>> ast = ArtificialStars.from_match("field55.fake")       # doctest: +SKIP
>>> R = ast.response(hg)                                    # doctest: +SKIP
>>> model = CMDModel(grid, bct, R, comps)                   # doctest: +SKIP
"""

import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import distance_transform_edt, gaussian_filter, gaussian_filter1d

__all__ = ["ArtificialStars", "empirical_response", "DEFAULT_SPLIT"]

#: Default interior edges of the classes of red-band error used to keep the
#: correlation between the two bands' errors, in units of the local robust
#: scatter (see ArtificialStars.kernels).
DEFAULT_SPLIT = (-3.0, -1.5, -0.5, 0.5, 1.5, 3.0)
MIN_BW = 0.15    # floor of the automatic kernel smoothing width, in fine-grid steps


def _robust_sigma(x):
    """Robust standard deviation, 1.4826 x the median absolute deviation.

    Parameters
    ----------
    x : ndarray
        Sample values.

    Returns
    -------
    float
        The robust sigma, or 0 for an empty sample.
    """
    if x.size == 0:
        return 0.0
    return float(1.4826 * np.median(np.abs(x - np.median(x))))


def empirical_response(centers, step, x_in, dx, bin_width=0.2, min_stars=50, bandwidth=None, window=None):
    """Error kernel ``R[k', k]`` of one band from the AST errors ``dx`` at input mags ``x_in``.

    For a set of nodes spaced ``bin_width`` in input magnitude, the
    distribution of ``dx = output - input`` is histogrammed on the fine-grid
    step, using triangular weights in input magnitude (width ``bin_width``
    on each side), and smoothed with a small Gaussian.  Each fine-grid true
    cell then gets the linear interpolation of the profiles of its two
    neighboring nodes, placed at its own position: column ``k`` of ``R`` is
    the probability that a recovered star with true magnitude
    ``centers[k]`` is observed in fine cell ``k'``.

    Parameters
    ----------
    centers : array_like, shape ``(n,)``
        Fine-grid cell centers [mag] (true and observed grid).
    step : float
        Fine-grid cell size [mag].
    x_in : array_like, shape ``(nstar,)``
        Input magnitudes of the recovered artificial stars in this band [mag].
    dx : array_like, shape ``(nstar,)``
        Output - input magnitudes of the same stars [mag].
    bin_width : float, optional
        Spacing of the nodes in input magnitude, and the half-width of their
        triangular weights [mag].  Default 0.2.
    min_stars : int, optional
        Minimum effective number of stars per node.  A node with fewer is
        widened (up to 8 x ``bin_width``); a node that still has fewer is
        dropped and its neighbors are used.  Default 50.
    bandwidth : float or None, optional
        Width [mag] of the Gaussian that smooths each node's histogram.
        None (default) uses a Silverman-like rule,
        ``0.9 * sigma_robust * neff**-0.2``, floored at ``0.5 * step``, so
        the smoothing is small compared with the error itself.
    window : tuple of float or None, optional
        ``(lo, hi)`` [mag]: keep only the part of each (normalized) profile
        with ``lo <= dx < hi``, measured at the fine-cell offsets.  The
        columns then sum to the probability that the error falls in the
        window, and the kernels of a set of windows that tile the real line
        add up to the full kernel.  None (default) keeps everything.

    Returns
    -------
    ndarray, shape ``(n, n)``
        ``R[k', k]``, observed cell x true cell.  Every column sums to 1,
        except for probability that falls outside the fine grid, which is
        lost (as in :func:`popjax.hess.gaussian_response`).  True cells
        brighter or fainter than all nodes use the nearest node's profile.

    Raises
    ------
    ValueError
        If no node has ``min_stars`` stars.

    See Also
    --------
    popjax.hess.gaussian_response : The analytic (Gaussian) counterpart.
    ArtificialStars.response : Builds both bands' kernels and the completeness.
    """
    x = np.asarray(centers, float)
    n = x.size
    xin = np.asarray(x_in, float)
    d = np.asarray(dx, float)
    ok = np.isfinite(xin) & np.isfinite(d)
    xin, d = xin[ok], d[ok]

    # offsets (in fine cells) spanned by the observed errors, capped by the grid size
    kmax = int(min(n - 1, np.ceil(np.max(np.abs(d)) / step) + 4)) if d.size else 0
    offs = np.arange(-kmax, kmax + 1)
    edges = (np.arange(-kmax, kmax + 2) - 0.5) * step     # histogram edges around each offset

    # nodes in input magnitude, and one smoothed, normalized Delta-profile per node
    nodes = np.arange(xin.min(), xin.max() + 0.5 * bin_width, bin_width) if xin.size else np.array([])
    keep, prof = [], []
    for c in nodes:
        for widen in (1, 2, 4, 8):
            h = widen * bin_width
            w = np.clip(1.0 - np.abs(xin - c) / h, 0.0, None)    # triangular weights
            neff = w.sum() ** 2 / max((w ** 2).sum(), 1e-300)
            if neff >= min_stars:
                break
        if neff < min_stars:
            continue
        sel = w > 0
        p, _ = np.histogram(d[sel], edges, weights=w[sel])
        if bandwidth is None:
            s = _robust_sigma(d[sel])
            bw = max(0.9 * s * neff ** -0.2, MIN_BW * step)
        else:
            bw = max(float(bandwidth), 1e-6)
        if bw > 0.05 * step:            # narrower smoothing would not change the histogram
            p = gaussian_filter1d(p.astype(float), bw / step, mode="constant")
        keep.append(c)
        prof.append(p / p.sum())
    if not keep:
        raise ValueError(f"no input-magnitude node has {min_stars} artificial stars")
    nodes = np.array(keep)
    prof = np.array(prof)                                   # (nnode, noff)
    if window is not None:                                  # truncate to lo <= offset < hi
        o = offs * step
        prof = prof * ((o >= window[0]) & (o < window[1]))[None, :]

    # linear interpolation between neighboring nodes (nearest node outside the range)
    if nodes.size == 1:
        P = np.repeat(prof, n, axis=0)
    else:
        j = np.clip(np.searchsorted(nodes, x) - 1, 0, nodes.size - 2)
        t = np.clip((x - nodes[j]) / (nodes[j + 1] - nodes[j]), 0.0, 1.0)
        P = (1 - t)[:, None] * prof[j] + t[:, None] * prof[j + 1]   # (n, noff)

    # place each true cell's profile at its own position: R[k + off, k] = P[k, off]
    R = np.zeros((n, n))
    rows = np.arange(n)[:, None] + offs[None, :]
    cols = np.broadcast_to(np.arange(n)[:, None], rows.shape)
    inside = (rows >= 0) & (rows < n)
    R[rows[inside], cols[inside]] = P[inside]
    return R


def _local_stats(x, d, x_eval, bin_width=0.2, min_stars=50):
    """Local median and robust sigma of ``d`` as functions of ``x``, evaluated at ``x_eval``.

    Parameters
    ----------
    x : ndarray, shape ``(nstar,)``
        Input magnitudes [mag].
    d : ndarray, shape ``(nstar,)``
        Errors (output - input) [mag].
    x_eval : array_like
        Magnitudes at which to evaluate the statistics [mag].
    bin_width : float, optional
        Node spacing and half-width of the windows [mag].  Windows with
        fewer than ``min_stars`` stars are widened up to 8 times.
    min_stars : int, optional
        Minimum number of stars per node.

    Returns
    -------
    med, sig : ndarray
        Median and robust sigma (1.4826 x MAD) of ``d`` [mag], linearly
        interpolated between nodes (constant beyond the end nodes), with the
        shape of ``x_eval``.
    """
    nodes = np.arange(x.min(), x.max() + 0.5 * bin_width, bin_width)
    order = np.argsort(x)
    xs, ds = x[order], d[order]
    keep, med, sig = [], [], []
    for c in nodes:
        for widen in (1, 2, 4, 8):
            lo, hi = np.searchsorted(xs, [c - widen * bin_width, c + widen * bin_width])
            if hi - lo >= min_stars:
                break
        if hi - lo < min_stars:
            continue
        v = ds[lo:hi]
        m = np.median(v)
        keep.append(c)
        med.append(m)
        sig.append(1.4826 * np.median(np.abs(v - m)))
    if not keep:
        raise ValueError(f"no input-magnitude node has {min_stars} artificial stars")
    return np.interp(x_eval, keep, med), np.interp(x_eval, keep, sig)


def _class_fractions(x, cls, ncls, x_eval, bin_width=0.2):
    """Fraction of stars in each class as a smooth function of input magnitude.

    Parameters
    ----------
    x : ndarray, shape ``(nstar,)``
        Input magnitudes [mag].
    cls : ndarray of int, shape ``(nstar,)``
        Class index (0 .. ncls-1) of each star.
    ncls : int
        Number of classes.
    x_eval : ndarray, shape ``(n,)``
        Magnitudes at which to evaluate the fractions [mag].
    bin_width : float, optional
        Half-width of the triangular weights in magnitude [mag].

    Returns
    -------
    ndarray, shape ``(ncls, n)``
        ``P(class | x)`` at each ``x_eval``; the columns sum to 1.  Beyond
        the range of ``x`` the end values are used.
    """
    nodes = np.arange(x.min(), x.max() + 0.5 * bin_width, bin_width)
    # triangular-weight histogram: linear interpolation of each star between its two nodes
    t = np.clip((x - nodes[0]) / bin_width, 0, nodes.size - 1)
    j = np.minimum(np.floor(t).astype(int), nodes.size - 2) if nodes.size > 1 else np.zeros(x.size, int)
    f = t - j
    cnt = np.zeros((ncls, nodes.size))
    np.add.at(cnt, (cls, j), 1 - f)
    if nodes.size > 1:
        np.add.at(cnt, (cls, j + 1), f)
    tot = cnt.sum(0)
    ok = tot > 0
    frac = cnt[:, ok] / tot[ok]
    return np.array([np.interp(x_eval, nodes[ok], fr) for fr in frac])


class ArtificialStars:
    """A set of artificial-star tests in two bands.

    Parameters
    ----------
    a_in, b_in : array_like, shape ``(nstar,)``
        Input (true) magnitudes in the blue (A) and red (B) bands [mag], in
        the same system as the data (apparent magnitudes, as observed).
    a_out, b_out : array_like, shape ``(nstar,)``
        Output (recovered) magnitudes [mag].  Values for stars that were not
        recovered are ignored.
    recovered : array_like of bool or None, optional
        True for the stars that were recovered (detected and passing the same
        quality cuts as the data).  None (default) counts a star as recovered
        when both output magnitudes are finite and below ``bad_mag``.
    bad_mag : float, optional
        Output magnitudes at or above this value are sentinels for "not
        recovered" (e.g. 99.999).  Default 50.

    Attributes
    ----------
    a_in, b_in, a_out, b_out : ndarray, shape ``(nstar,)``
        As above, as floats.
    recovered : ndarray of bool, shape ``(nstar,)``
        The recovery flag.

    See Also
    --------
    popjax.hess.Response : What :meth:`response` returns.

    Notes
    -----
    The quality cuts applied to the recovered artificial stars must be the
    same as those applied to the observed catalog, otherwise the completeness
    is wrong.  The input magnitudes should cover the whole fine grid of the
    :class:`~popjax.hess.HessGrid` (the Hess limits plus ``pad``), and in
    particular extend fainter than the faint Hess limit, so that stars
    scattered into the diagram from below it are modeled.
    """

    def __init__(self, a_in, b_in, a_out, b_out, recovered=None, bad_mag=50.0):
        self.a_in = np.asarray(a_in, float).ravel()
        self.b_in = np.asarray(b_in, float).ravel()
        self.a_out = np.asarray(a_out, float).ravel()
        self.b_out = np.asarray(b_out, float).ravel()
        n = self.a_in.size
        if not (self.b_in.size == self.a_out.size == self.b_out.size == n):
            raise ValueError("a_in, b_in, a_out and b_out must have the same length")
        if recovered is None:
            recovered = (np.isfinite(self.a_out) & np.isfinite(self.b_out)
                         & (self.a_out < bad_mag) & (self.b_out < bad_mag))
        self.recovered = np.asarray(recovered, bool).ravel()
        if self.recovered.size != n:
            raise ValueError("recovered must have the same length as the magnitudes")
        good = np.isfinite(self.a_in) & np.isfinite(self.b_in)
        if not good.all():                 # drop stars without valid input magnitudes
            for k in ("a_in", "b_in", "a_out", "b_out", "recovered"):
                setattr(self, k, getattr(self, k)[good])

    def __len__(self):
        """int: the number of artificial stars."""
        return self.a_in.size

    # ------------------------------------------------------------------ readers
    @classmethod
    def from_match(cls, path, bad_delta=9.9):
        """Read a MATCH-style "fake" (crowding) file.

        The file has four whitespace-separated columns per artificial star:
        input blue mag, input red mag, (output - input) blue, (output - input)
        red.  Stars that were not recovered have a large difference
        (MATCH uses 99.99).

        Parameters
        ----------
        path : str or path-like
            The text file.  Lines starting with ``#`` are skipped.
        bad_delta : float, optional
            A star with ``|output - input| >= bad_delta`` in either band, or a
            non-finite difference, is not recovered.  Default 9.9.

        Returns
        -------
        ArtificialStars
        """
        t = np.loadtxt(path, ndmin=2, usecols=(0, 1, 2, 3))
        a, b, da, db = t.T
        rec = np.isfinite(da) & np.isfinite(db) & (np.abs(da) < bad_delta) & (np.abs(db) < bad_delta)
        return cls(a, b, a + np.where(rec, da, 0.0), b + np.where(rec, db, 0.0), recovered=rec)

    @classmethod
    def read(cls, path, a_in="a_in", b_in="b_in", a_out="a_out", b_out="b_out", recovered=None,
             bad_mag=50.0):
        """Read artificial stars from a table with named columns.

        Parameters
        ----------
        path : str or path-like
            A FITS table, a ``.npz`` file, or any table astropy can read
            (e.g. ASCII with a header line).  A file ending in ``.fake`` or
            ``.match`` is passed to :meth:`from_match` instead.
        a_in, b_in, a_out, b_out : str, optional
            Column names of the input and output magnitudes in the blue and
            red bands.  Defaults ``"a_in"``, ``"b_in"``, ``"a_out"``,
            ``"b_out"``.
        recovered : str or None, optional
            Name of a boolean (or 0/1) column flagging recovered stars.  None
            (default) infers the flag from the output magnitudes (see
            :class:`ArtificialStars`).
        bad_mag : float, optional
            Sentinel threshold for unrecovered output magnitudes.  Default 50.

        Returns
        -------
        ArtificialStars
        """
        p = str(path)
        if p.endswith((".fake", ".match")):
            return cls.from_match(p)
        if p.endswith(".npz"):
            t = np.load(p)
        else:
            from astropy.table import Table
            t = Table.read(p)
        rec = None if recovered is None else np.asarray(t[recovered]).astype(bool)
        return cls(t[a_in], t[b_in], t[a_out], t[b_out], recovered=rec, bad_mag=bad_mag)

    # ----------------------------------------------------------------- products
    def completeness(self, grid, dcolor=0.05, dmag=0.02, smooth_color=0.15, smooth_mag=0.05,
                     faint_zero=True):
        """Completeness on the true fine grid of ``grid``, from the recovered fraction.

        The input and recovered stars are counted in fine bins of the Hess
        coordinates (color, magnitude) of their *input* magnitudes; both
        counts are smoothed with a Gaussian (wider in color, where the
        completeness changes slowly, than in magnitude) and divided.  Bins
        with no artificial stars take the value of the nearest bin that has
        some.  The map is then interpolated to the (color, magnitude) of each
        fine (A, B) cell.

        Parameters
        ----------
        grid : popjax.hess.HessGrid
            The Hess bins and fine grid.
        dcolor, dmag : float, optional
            Bin size of the completeness map in color and magnitude [mag].
            Defaults 0.05 and 0.02.
        smooth_color, smooth_mag : float, optional
            Gaussian smoothing widths (1 sigma) in color and magnitude [mag].
            Defaults 0.15 and 0.05.
        faint_zero : bool, optional
            If True (default), cells fainter than the faintest input star (in
            the Hess magnitude) get completeness 0 instead of the nearest
            value.

        Returns
        -------
        ndarray, shape ``(na, nb)``
            Completeness (0-1) on the true fine grid.
        """
        A, B = grid.a_centers, grid.b_centers
        c_in, m_in = grid.color_mag(self.a_in, self.b_in)
        Aa, Bb = np.meshgrid(A, B, indexing="ij")         # (na, nb) true fine-cell centers
        Cf, Mf = grid.color_mag(Aa, Bb)
        # completeness-map bins covering both the ASTs and the fine grid
        clo, chi = min(c_in.min(), Cf.min()) - dcolor, max(c_in.max(), Cf.max()) + dcolor
        mlo, mhi = min(m_in.min(), Mf.min()) - dmag, max(m_in.max(), Mf.max()) + dmag
        ce = np.arange(clo, chi + dcolor, dcolor)
        me = np.arange(mlo, mhi + dmag, dmag)
        nall, _, _ = np.histogram2d(c_in, m_in, [ce, me])
        nrec, _, _ = np.histogram2d(c_in[self.recovered], m_in[self.recovered], [ce, me])
        sig = (smooth_color / dcolor, smooth_mag / dmag)
        sall = gaussian_filter(nall, sig, mode="constant")
        srec = gaussian_filter(nrec, sig, mode="constant")
        # bins with negligible smoothed input density are filled from the nearest good bin
        good = sall > 1e-3 * max(sall.max(), 1e-300)
        comp = np.where(good, srec / np.where(good, sall, 1.0), 0.0)
        if not good.all():
            idx = distance_transform_edt(~good, return_distances=False, return_indices=True)
            comp = comp[tuple(idx)]
        cc, mc = 0.5 * (ce[1:] + ce[:-1]), 0.5 * (me[1:] + me[:-1])
        f = RegularGridInterpolator((cc, mc), comp, bounds_error=False, fill_value=None)
        out = f(np.stack([Cf.ravel(), Mf.ravel()], -1)).reshape(Mf.shape)
        if faint_zero:
            out = np.where(Mf > m_in.max(), 0.0, out)
        return np.clip(out, 0.0, 1.0)

    def kernels(self, grid, bin_width=0.2, min_stars=50, bandwidth=None, split_edges=DEFAULT_SPLIT,
                split_units="sigma"):
        """Error kernels ``(RA, RB)`` of the two bands on the fine grid of ``grid``.

        With ``split_edges=None`` the two bands are independent and each
        kernel is a single matrix.  Otherwise the artificial stars are split
        into classes ``s`` by their red-band error ``dB = b_out - b_in``, and
        the kernels become stacks with one pair per class:

        * ``RB[s][k', k]`` = P(observed in cell k' and in class s | true B_k)
          = ``pi_s(B_k)`` x the dB distribution of the class-s stars, so
          ``sum_s RB[s]`` is the full red-band kernel;
        * ``RA[s][k', k]`` = P(observed in cell k' | true A_k, class s), from
          only the stars in that class.

        The response is then ``sum_s RA[s] @ (H * comp) @ RB[s].T``.  It keeps
        the correlation between the two bands' errors: both the shared part
        of the ordinary scatter (in the SMASH Field 55 ASTs the g and i errors
        correlate at 0.5-0.6 per star) and blends, which make a star brighter
        in both bands.  The cost is one matrix pair per class.

        Parameters
        ----------
        grid : popjax.hess.HessGrid
            The Hess bins and fine grid.
        bin_width, min_stars, bandwidth
            Passed to :func:`empirical_response` for each band and class.
            ``bin_width`` and ``min_stars`` also set the nodes at which the
            class fractions and the local median and scatter of dB are
            measured.
        split_edges : sequence of float or None, optional
            Interior class edges.  Default ``DEFAULT_SPLIT = (-3, -1.5, -0.5,
            0.5, 1.5, 3)`` (in units of the local scatter, see
            ``split_units``).  None means a single class (independent
            errors).  A class with too few stars for
            :func:`empirical_response` uses the kernel of all stars.
        split_units : {"sigma", "mag"}, optional
            ``"sigma"`` (default): the edges are in units of the local robust
            scatter of dB about its local median, both measured as functions
            of the input B, so the classes follow the errors from the bright
            end (mmag) to the faint end (tenths of a mag), and blends fall in
            the outer classes.  ``"mag"``: the edges are in dB itself [mag].

        Returns
        -------
        RA : ndarray, shape ``(na, na)`` or ``(nclass, na, na)``
            Blue-band kernel(s), observed cell x true cell.
        RB : ndarray, shape ``(nb, nb)`` or ``(nclass, nb, nb)``
            Red-band kernel(s).

        Raises
        ------
        ValueError
            If ``split_units`` is not ``"sigma"`` or ``"mag"``.
        """
        r = self.recovered
        a, da = self.a_in[r], self.a_out[r] - self.a_in[r]
        b, db = self.b_in[r], self.b_out[r] - self.b_in[r]
        kw = dict(bin_width=bin_width, min_stars=min_stars, bandwidth=bandwidth)
        RA = empirical_response(grid.a_centers, grid.step, a, da, **kw)
        RB = empirical_response(grid.b_centers, grid.step, b, db, **kw)
        if split_edges is None:
            return RA, RB
        if split_units == "sigma":      # standardized red-band error
            med, sig = _local_stats(b, db, b, bin_width, min_stars)
            z = (db - med) / np.maximum(sig, 1e-4)
        elif split_units == "mag":
            z = db
        else:
            raise ValueError(f"split_units must be 'sigma' or 'mag', not {split_units!r}")
        e = np.concatenate([[-np.inf], np.sort(np.asarray(split_edges, float)), [np.inf]])
        cls = np.digitize(z, e[1:-1])                      # class index 0 .. nclass-1 of each star
        pi = _class_fractions(b, cls, len(e) - 1, grid.b_centers, bin_width)   # (nclass, nb)
        RAs, RBs = [], []
        for k in range(len(e) - 1):
            sel = cls == k
            try:
                ra = empirical_response(grid.a_centers, grid.step, a[sel], da[sel], **kw)
            except ValueError:          # too few stars in this class: fall back to all stars
                ra = RA
            try:
                rb = empirical_response(grid.b_centers, grid.step, b[sel], db[sel], **kw)
            except ValueError:
                rb = RB
            RAs.append(ra)
            RBs.append(rb * pi[k][None, :])                # column k' scaled by P(class | true B)
        return np.array(RAs), np.array(RBs)

    def response(self, grid, bin_width=0.2, min_stars=50, bandwidth=None, split_edges=DEFAULT_SPLIT,
                 split_units="sigma", extra_sigma=0.0, dcolor=0.05, dmag=0.02, smooth_color=0.15, smooth_mag=0.05, faint_zero=True, dtype=None):
        """Build a :class:`~popjax.hess.Response` from these artificial stars.

        Parameters
        ----------
        grid : popjax.hess.HessGrid
            The Hess bins and fine grid.
        extra_sigma : float or tuple of float, optional
            Additional Gaussian scatter [mag] convolved into the kernels
            (one value for both bands, or ``(blue, red)``), for broadening
            that the artificial stars do not contain, e.g. residual
            differential reddening or model discreteness.  Default 0.
        bin_width, min_stars, bandwidth, split_edges, split_units
            Error-kernel options (see :meth:`kernels` and
            :func:`empirical_response`).  ``split_edges=None`` gives
            independent errors in the two bands (one matrix pair, the
            fastest); the default keeps their correlation.
        dcolor, dmag, smooth_color, smooth_mag, faint_zero
            Completeness options (see :meth:`completeness`).
        dtype : jax dtype or None, optional
            Float type of the response arrays.  None (default) means
            ``jnp.float32``.

        Returns
        -------
        popjax.hess.Response
            Drop-in replacement for :meth:`popjax.hess.Response.gaussian`.
        """
        from .hess import Response
        import jax.numpy as jnp
        dtype = jnp.float32 if dtype is None else dtype
        RA, RB = self.kernels(grid, bin_width, min_stars, bandwidth, split_edges, split_units)
        sa, sb = (extra_sigma, extra_sigma) if np.isscalar(extra_sigma) else extra_sigma
        if sa > 0 or sb > 0:            # convolve with an extra Gaussian: R <- G @ R (per class)
            from .hess import gaussian_response
            if sa > 0:
                GA = gaussian_response(grid.a_centers, grid.step, lambda m: sa + 0.0 * m)
                RA = GA @ RA if RA.ndim == 2 else np.einsum("ij,sjk->sik", GA, RA)
            if sb > 0:
                GB = gaussian_response(grid.b_centers, grid.step, lambda m: sb + 0.0 * m)
                RB = GB @ RB if RB.ndim == 2 else np.einsum("ij,sjk->sik", GB, RB)
        comp = self.completeness(grid, dcolor, dmag, smooth_color, smooth_mag, faint_zero)
        rows, cols, w = Response._rebin(grid)
        return Response(grid, jnp.asarray(RA, dtype), jnp.asarray(RB, dtype), jnp.asarray(comp, dtype),
                        jnp.asarray(rows), jnp.asarray(cols), jnp.asarray(w, dtype))

    def summary(self, band="red", edges=None):
        """Completeness and error statistics in bins of input magnitude.

        Parameters
        ----------
        band : {"red", "blue"}, optional
            Which band's input magnitude to bin in.  Default ``"red"``.
        edges : array_like or None, optional
            Bin edges [mag].  None (default) uses 0.5-mag bins over the input
            range.

        Returns
        -------
        list of dict
            One dict per bin with keys ``mag`` (bin center), ``n`` (input
            stars), ``completeness`` (recovered fraction), ``bias_blue`` and
            ``bias_red`` (median output - input), ``sigma_blue`` and
            ``sigma_red`` (robust sigma of output - input), ``tail_bright``
            (fraction of recovered stars more than 0.3 mag too bright in the
            binned band, a blending indicator) and ``corr`` (Pearson
            correlation of the two bands' errors among recovered stars).
            A large ``corr`` means correlated errors, which the separable
            response does not model.
        """
        x = self.b_in if band == "red" else self.a_in
        if edges is None:
            edges = np.arange(np.floor(2 * x.min()) / 2, x.max() + 0.5, 0.5)
        da = self.a_out - self.a_in
        db = self.b_out - self.b_in
        dx = db if band == "red" else da
        out = []
        for lo, hi in zip(edges[:-1], edges[1:]):
            s = (x >= lo) & (x < hi)
            r = s & self.recovered
            rec = dict(mag=0.5 * (lo + hi), n=int(s.sum()),
                       completeness=float(r.sum() / s.sum()) if s.any() else float("nan"))
            if r.sum() >= 3:
                rec.update(bias_blue=float(np.median(da[r])), bias_red=float(np.median(db[r])),
                           sigma_blue=_robust_sigma(da[r]), sigma_red=_robust_sigma(db[r]),
                           tail_bright=float(np.mean(dx[r] < -0.3)),
                           corr=float(np.corrcoef(da[r], db[r])[0, 1]))
            out.append(rec)
        return out
