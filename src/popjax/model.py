"""CMD model: star-formation history components -> expected Hess diagram.

A *component* is a box in (log age, [Fe/H]): constant star formation over
[logage_lo, logage_hi) at one [Fe/H].  It is built from the EEP grid's
isochrones at every grid age inside the box, each weighted by the linear
time it covers, so the component's amplitude is the **stellar mass formed**
in the box (Msun).  Everything that does not change during a fit (isochrone
interpolation, BCs, binary secondaries) is precomputed in ``__init__``; the
model evaluation only applies the fit parameters:

* ``mass``  (ncomp,)  stellar mass formed per component [Msun]
* ``dmod``  distance modulus
* ``av``    V-band extinction (linearized per point, see popjax.population)
* ``alpha`` IMF slopes (len = number of IMF segments)
* ``fb``    binary fraction
* ``zp``    optional (nbands,) photometric zero-point offsets added to every
  model magnitude (absorbs color systematics of the isochrones/BCs; an
  additive shift is exact for binaries too); absent = 0

``hess(params)`` is jit/grad-able; ``basis(params)`` returns one Hess
diagram per component for linear (fixed-nonlinear-parameter) SFH solves.

**HB mass-loss spread.** ``hb_spread`` (Msun, default 0 = off) smears the
phases after the RGB tip (core He burning, early AGB) over a Gaussian
spread in HB mass.  MIST uses one Reimers eta, so every star of a given age
and [Fe/H] lands on the same HB point.  For a degenerate-core star the tip
core mass hardly depends on initial mass, so an HB star with dM more mass
lost looks like the HB star of a slightly older isochrone at the same [Fe/H]
(initial mass lower by dM): the post-tip points are taken from ``hb_nodes``
isochrones at age offsets dla = -dM / (dM_ZAHB/dlogage), each with weight
1/hb_nodes, with Gaussian quantiles staggered across a component's
sub-ages.  The spread tapers to 0 for ZAHB initial masses between
``hb_taper`` (non-degenerate cores, where the trick is wrong and the mass
loss negligible).  Shifted ages are clipped to the grid.  Needs an EEP grid
with the HB segments (more than 3 segments).

**Fixed templates.** ``templates`` (ntemp, nc, nm) are extra Hess diagrams
that do not depend on the population parameters, e.g. a Milky Way
foreground model or an empirical background field.  Their amplitudes are
appended to ``mass``: ``mass`` has ``ncomp + ntemp`` entries, ``basis``
returns ``ncomp + ntemp`` diagrams, and ``hess`` adds sum_j a_j T_j.  Use
:meth:`CMDModel.template_from_points` to make one from a list of stars.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import jax
import jax.numpy as jnp

from .imf import PowerLawIMF
from .population import SSPPoints


def components_grid(logage_edges, fehs):
    """Build the full grid of SFH components from age-bin edges and metallicities.

    Every combination of one log-age box and one [Fe/H] value becomes one
    component, i.e. one box of constant star formation that
    :class:`CMDModel` turns into a basis Hess diagram.  This is the usual
    way to set up a "grid in age and metallicity" SFH solution.

    Parameters
    ----------
    logage_edges : sequence of float, shape ``(nage + 1,)``
        Edges of the log-age boxes, log10(age / yr), in increasing order.
        Box ``i`` covers ``[logage_edges[i], logage_edges[i + 1])``.
    fehs : sequence of float, shape ``(nfeh,)``
        Initial metallicities [Fe/H] of the components, in dex.

    Returns
    -------
    components : list of tuple of float
        ``nfeh * nage`` tuples ``(logage_lo, logage_hi, feh)``.  The order is
        metallicity-major: all age boxes of ``fehs[0]`` first (in increasing
        age), then all age boxes of ``fehs[1]``, and so on.

    See Also
    --------
    CMDModel : Takes this list as its ``components`` argument.

    Examples
    --------
    >>> import numpy as np
    >>> comps = components_grid(np.arange(8.0, 10.21, 0.2), [-2.0, -1.5, -1.0, -0.5])
    >>> len(comps)
    44
    """
    return [(lo, hi, f) for f in fehs for lo, hi in zip(logage_edges[:-1], logage_edges[1:])]


class CMDModel:
    """Expected Hess diagram of a composite stellar population.

    The model is a sum of SFH *components*.  Each component is a box of
    constant star formation over ``[logage_lo, logage_hi)`` at one initial
    [Fe/H], and its amplitude is the stellar mass formed in the box (Msun).
    For each component, the EEP grid is interpolated to isochrones at the
    grid ages inside the box (the "sub-ages"); each sub-age is weighted by
    the linear time it represents.  Every isochrone is turned into weighted
    points by :meth:`popjax.population.SSPPoints.build` (IMF sub-sampling,
    unresolved binaries, absolute magnitudes and linear extinction
    coefficients), and the points are deposited through the observational
    ``response`` (completeness, photometric errors, binning) into a Hess
    diagram.

    Everything that does not depend on the fit parameters (isochrone
    interpolation, bolometric corrections, binary secondaries, HB mass-loss
    spread) is computed once, here in the constructor.  Evaluating the model
    (:meth:`hess`, :meth:`basis`) only applies the distance modulus,
    extinction, zero points, IMF slopes and binary fraction to the stored
    points, which is cheap and can be jitted and differentiated with JAX.

    Parameters
    ----------
    eepgrid : popjax.isogrid.EEPGrid
        Isochrone grid on EEPs in (log age, [M/H]).  It must contain the
        quantities ``logTe``, ``logL``, ``logg``, ``logMini`` and
        ``logdMini`` (``dFeH`` is used when present).  ``eepgrid(logage,
        feh)`` must return a ``(neep, nquantity)`` isochrone.
    bct : popjax.bc.BCTable
        Bolometric-correction table.  It must contain the two bands of
        ``response.grid`` (``grid.blue`` and ``grid.red``).  It gives the
        absolute magnitudes when ``photometry="bc"``, and the extinction
        coefficients in both photometry modes.
    response : popjax.hess.Response
        Observational response: the Hess grid (bands, bins and fine
        deposition grid), completeness and photometric-error kernels.  All
        model Hess diagrams have shape ``response.grid.shape = (ncolor,
        nmag)``.
    components : sequence of tuple of float
        The SFH components, one ``(logage_lo, logage_hi, feh)`` tuple each:
        log10 age box edges in log10(yr) and initial [Fe/H] in dex.  Usually
        made with :func:`components_grid`.
    nsub : int, optional
        Number of initial-mass sub-intervals (and photometry sub-samples)
        per EEP, passed to :meth:`popjax.population.SSPPoints.build`.
        Larger values give a smoother model band along the isochrone where
        EEPs are far apart in the CMD, at proportionally more points.
        Default 4.
    nq : int, optional
        Number of mass-ratio bins used to represent unresolved binaries.
        Default 10.
    qmin : float, optional
        Lower limit of the flat binary mass-ratio distribution on
        ``[qmin, 1]``.  Default 0.1.
    av_ref : float, optional
        V-band extinction (mag) at which the linear extinction coefficients
        ``k = [M(A_V = av_ref) - M(0)] / av_ref`` are computed.  Choose it
        close to the expected extinction.  Default 0.5 mag.
    imf_breaks : sequence of float, optional
        Mass breaks of the piecewise power-law IMF in Msun (``nseg + 1``
        values; the first and last are the IMF mass range).  The length of
        ``params["alpha"]`` must be ``len(imf_breaks) - 1``.  Default
        ``(0.08, 0.5, 300.0)`` (two segments, Kroupa-like).
    imf_mnorm : tuple of float, optional
        ``(mlo, mhi)``, the mass range (Msun) over which the IMF is
        normalized to 1 Msun formed, so that component amplitudes are the
        mass formed in this range.  ``mhi`` is also the upper limit of the
        primaries of orphan secondaries.  Default ``(0.08, 100.0)``.
    sub_logage : array_like, optional
        Log10 ages (yr) to use as sub-ages instead of the EEP grid's own
        ages.  The values inside each component's box are used for that
        component.  Default None (use ``eepgrid.logage``).
    templates : array_like, optional
        Fixed Hess diagrams with free amplitudes, shape ``(ntemp, ncolor,
        nmag)``, or ``(ncolor, nmag)`` for a single template.  They do not
        depend on the population parameters (e.g., a Milky Way foreground
        model or an empirical background field).  Their amplitudes follow
        the component masses in ``params["mass"]``.  Default None (no
        templates).
    build_chunk : int, optional
        Number of isochrones built per jitted, vmapped call of
        :meth:`popjax.population.SSPPoints.build`.  The chunk size is fixed
        (the last chunk is padded), so the build compiles only once; it
        bounds the memory of the BC interpolation.  Default 256.
    hb_spread : float, optional
        Gaussian standard deviation of the horizontal-branch mass spread,
        in Msun (see Notes).  Default 0.0 (off: one HB point per isochrone).
    hb_nodes : int, optional
        Number of shifted isochrones (Gaussian quantiles) used to represent
        the HB mass spread when ``hb_spread > 0``.  The post-tip points are
        repeated ``hb_nodes`` times.  Default 4.
    hb_taper : tuple of float, optional
        ``(lo, hi)`` ZAHB initial masses in Msun.  The HB spread is applied
        in full below ``lo``, falls linearly to zero between ``lo`` and
        ``hi``, and is zero above ``hi`` (non-degenerate helium cores).
        Default ``(1.8, 2.2)``.
    photometry : {"bc", "grid"}, optional
        Source of the absolute magnitudes at A_V = 0.  ``"bc"`` computes them
        from the BC tables ``bct`` (works with any EEP grid).  ``"grid"``
        uses the EEP grid's own tabulated magnitudes (e.g., BaSTI's or
        PARSEC's DECam magnitudes); the extinction coefficients still come
        from ``bct``.  For ``"grid"`` the band ``"DECam_g"`` is looked up as
        ``"DECAM_GMAG"`` in ``eepgrid.magnames`` (case-insensitive), and so
        on.  Default ``"bc"``.

    Attributes
    ----------
    response : popjax.hess.Response
        The observational response passed in.
    grid : popjax.hess.HessGrid
        ``response.grid``: the Hess bins and the two bands.
    components : list of tuple of float
        The SFH components ``(logage_lo, logage_hi, feh)``.
    templates : jax.Array or None
        Fixed templates, float32, shape ``(ntemp, ncolor, nmag)``, or None.
    imf_breaks, imf_mnorm : tuple of float
        IMF breaks and normalization range (Msun), as passed in.
    sub_logage : numpy.ndarray, shape ``(ncomp, ns)``
        Log10 sub-ages (yr) of each component, padded to the largest number
        of sub-ages ``ns`` by repeating the last one (with zero weight).
    tw : jax.Array, shape ``(ncomp, ns)``
        Time weights of the sub-ages; each row sums to 1.
    photometry : str
        ``"bc"`` or ``"grid"``.
    hb_spread : float
        HB mass spread in Msun (0 = off).
    hb_dlogage : numpy.ndarray, shape ``(ncomp * ns, hb_nodes)``
        Log-age offsets of the shifted HB isochrones for each (component,
        sub-age) isochrone.  Only set when ``hb_spread > 0``.
    pw : jax.Array or None
        Per-point weight multipliers, shape ``(npoint,)``: 1 for the points
        up to the RGB tip and ``1 / hb_nodes`` for the repeated post-tip
        points.  None when ``hb_spread == 0``.
    points : popjax.population.SSPPoints
        The precomputed points of all isochrones, with batch shape
        ``(ncomp, ns)`` (``q`` and ``dq`` are shared, shape ``(nq,)``).

    Raises
    ------
    ValueError
        If ``photometry`` is not ``"bc"`` or ``"grid"``; if
        ``photometry="grid"`` and the EEP grid has no magnitudes; or if
        ``hb_spread > 0`` and the EEP grid has no post-RGB-tip segments
        (3 or fewer segments).

    See Also
    --------
    components_grid : Make the component list.
    popjax.population.SSPPoints : The points of one isochrone.
    popjax.hess.Response : Completeness, errors and binning.
    popjax.fit.Posterior : Likelihood and priors for fitting this model.

    Notes
    -----
    **Sub-ages.**  For each component the sub-ages are the grid ages (or
    ``sub_logage`` values) ``la`` with ``lo - 1e-6 <= la < hi - 1e-6``; a box
    with none uses its midpoint ``(lo + hi) / 2``.  Each sub-age represents
    the linear time between the midpoints (in log age) to its neighbors,
    bounded by the box edges, so the time weights are proportional to
    ``diff(10**edges)`` and normalized to sum to 1.  The component's
    amplitude is therefore the total stellar mass formed in the box.

    **HB mass-loss spread.**  MIST uses one Reimers eta, so every star of a
    given age and [Fe/H] lands on the same HB point.  For a star with a
    degenerate helium core, the core mass at the RGB tip hardly depends on
    initial mass, so an HB star that lost dM more mass looks like the HB
    star of a slightly older isochrone at the same [Fe/H] (with initial mass
    lower by dM).  With ``hb_spread > 0``, the points after the RGB tip
    (core He burning, early AGB) are taken from ``hb_nodes`` isochrones at
    log-age offsets ``dla = -dM / (dM_ZAHB / dlogage)``, each with weight
    ``1 / hb_nodes``, where dM are Gaussian quantiles (standard deviation
    ``hb_spread``) staggered across a component's sub-ages.  dM_ZAHB /
    dlogage is computed by central differences (step 0.01 dex) of the ZAHB
    initial mass.  The spread is multiplied by the ``hb_taper`` factor, and
    is zero where the derivative is not finite or not negative.  Shifted
    ages are clipped to the grid's age range.  This needs an EEP grid with
    the HB segments (more than 3 segments).

    **Fixed templates.**  With ``ntemp`` templates, ``params["mass"]`` has
    ``ncomp + ntemp`` entries, :meth:`basis` returns ``ncomp + ntemp``
    diagrams, and :meth:`hess` adds ``sum_j a_j T_j``.

    **Parameters of** :meth:`hess` **and** :meth:`basis`.  Both take a dict
    ``params`` with these keys:

    ``"mass"`` : array_like, shape ``(nmass,)``
        Stellar mass formed per component (Msun), followed by the template
        amplitudes (``nmass = ncomp + ntemp``).  Used by :meth:`hess` only.
    ``"dmod"`` : float
        Distance modulus (mag).
    ``"av"`` : float
        V-band extinction A_V (mag), applied linearly per point and band.
    ``"alpha"`` : array_like, shape ``(len(imf_breaks) - 1,)``
        IMF slopes, ``dN/dm ∝ m**-alpha`` in each segment.
    ``"fb"`` : float
        Binary fraction, in ``[0, 1]``.
    ``"zp"`` : array_like, shape ``(2,)``, optional
        Photometric zero-point offsets (mag) in (blue, red) band order,
        added to every model magnitude.  They absorb color systematics of
        the isochrones or BCs; an additive shift is exact for binaries too.
        Absent means 0.

    Examples
    --------
    >>> import jax, jax.numpy as jnp
    >>> from popjax import CMDModel
    >>> comps = [(9.0, 9.5, -1.0), (9.5, 10.0, -0.5)]
    >>> model = CMDModel(grid, bct, response, comps, nsub=2, nq=3)
    >>> params = dict(mass=jnp.array([2e5, 5e5]), dmod=18.5, av=0.1,
    ...               alpha=jnp.array([1.3, 2.3]), fb=0.3)
    >>> expected = jax.jit(model.hess)(params)      # (ncolor, nmag)
    >>> B = model.basis(params)                     # (ncomp, ncolor, nmag)
    """

    def __init__(self, eepgrid, bct, response, components, nsub=4, nq=10, qmin=0.1, av_ref=0.5,
                 imf_breaks=(0.08, 0.5, 300.0), imf_mnorm=(0.08, 100.0), sub_logage=None, templates=None,
                 build_chunk=256, hb_spread=0.0, hb_nodes=4, hb_taper=(1.8, 2.2), photometry="bc"):
        """Precompute the points of every component; see the class docstring."""
        self.response = response
        self.templates = None if templates is None else jnp.asarray(np.asarray(templates), jnp.float32)
        if self.templates is not None and self.templates.ndim == 2:
            self.templates = self.templates[None]
        self.grid = response.grid
        self.components = list(components)
        self.imf_breaks, self.imf_mnorm = imf_breaks, imf_mnorm
        bands = (self.grid.blue, self.grid.red)
        iq = {q: k for k, q in enumerate(eepgrid.quantities)}
        ga = np.asarray(eepgrid.logage)
        # sub-ages per component: grid nodes inside the box (or an explicit grid), time weights
        subs, tws = [], []
        for lo, hi, _ in self.components:
            la = np.asarray(sub_logage) if sub_logage is not None else ga
            sel = la[(la >= lo - 1e-6) & (la < hi - 1e-6)]
            if len(sel) == 0:
                sel = np.array([0.5 * (lo + hi)])
            # each sub-age represents the time between the midpoints to its neighbors
            e = np.concatenate([[lo], 0.5 * (sel[1:] + sel[:-1]), [hi]])
            dt = np.diff(10 ** e)
            subs.append(sel)
            tws.append(dt / dt.sum())
        ns = max(len(s) for s in subs)
        la_pad = np.array([np.pad(s, (0, ns - len(s)), mode="edge") for s in subs])
        tw_pad = np.array([np.pad(t, (0, ns - len(t))) for t in tws])
        feh = np.array([c[2] for c in self.components])
        self.sub_logage = la_pad
        self.tw = jnp.asarray(tw_pad, jnp.float32)                      # (ncomp, ns)
        # isochrones at (sub-age, feh), then points: vmap over the flattened batch
        X = np.asarray(la_pad.ravel(), np.float32)
        Y = np.asarray(np.repeat(feh, ns), np.float32)
        # build in chunks of isochrones (the BC interpolation of all points at
        # once can need >100 GB for a few thousand isochrones); fixed chunk
        # size so it compiles once
        self.photometry = photometry
        if photometry == "grid":
            if eepgrid.mags is None:
                raise ValueError("photometry='grid' needs an EEP grid with magnitudes")
            names = [str(n).upper() for n in eepgrid.magnames]
            want = [f"DECAM_{b.split('_')[-1].upper()}MAG" for b in bands]
            imag = jnp.array([names.index(w) for w in want])
            build = jax.jit(jax.vmap(lambda x, y: SSPPoints.build(eepgrid(x, y), iq, y, bct, bands, nsub, nq, qmin, av_ref,
                                                                  mags_eep=eepgrid.interp_mags(x, y)[:, imag])))
        elif photometry == "bc":
            build = jax.jit(jax.vmap(lambda x, y: SSPPoints.build(eepgrid(x, y), iq, y, bct, bands, nsub, nq, qmin, av_ref)))
        else:
            raise ValueError(f"photometry must be 'bc' or 'grid', not {photometry!r}")

        def build_all(X, Y):
            """Build the points of isochrones at (log age X, [Fe/H] Y) in fixed-size chunks."""
            n = len(X)
            cs = int(min(n, build_chunk))
            parts = []
            for i0 in range(0, n, cs):
                xs, ys = X[i0:i0 + cs], Y[i0:i0 + cs]
                m = len(xs)
                if m < cs:
                    xs = np.concatenate([xs, np.full(cs - m, xs[-1], np.float32)])
                    ys = np.concatenate([ys, np.full(cs - m, ys[-1], np.float32)])
                part = build(jnp.asarray(xs), jnp.asarray(ys))
                parts.append(jax.tree_util.tree_map(lambda a, m=m: a[:m] if a.ndim >= 1 and a.shape[0] == cs else a, part))
            return jax.tree_util.tree_map(lambda *a: jnp.concatenate(a, 0) if a[0].ndim >= 1 and a[0].shape[0] <= cs else a[0], *parts)

        pts = build_all(X, Y)
        P = pts.m_lo.shape[-1]
        self.pw = None                                                  # per-point weight multiplier
        self.hb_spread = float(hb_spread)
        if hb_spread > 0:
            seg = list(eepgrid.segments)
            if len(seg) <= 3:
                raise ValueError("hb_spread needs an EEP grid with the post-RGB-tip segments")
            npre = sum(seg[:3]) + 1                                     # rows up to and including the tip
            izahb = sum(seg[:4])                                        # ZACHEB row
            cut = npre * nsub                                           # first post-tip point
            ev = jax.jit(jax.vmap(lambda x, y: 10 ** eepgrid(x, y)[izahb, iq["logMini"]]))
            h = 0.01
            mz = np.asarray(ev(jnp.asarray(X), jnp.asarray(Y)))
            dmdla = (np.asarray(ev(jnp.asarray(X + h), jnp.asarray(Y))) -
                     np.asarray(ev(jnp.asarray(X - h), jnp.asarray(Y)))) / (2 * h)
            lo_t, hi_t = hb_taper
            taper = np.clip((hi_t - mz) / (hi_t - lo_t), 0.0, 1.0)
            ok = np.isfinite(dmdla) & (dmdla < 0) & np.isfinite(taper)
            from scipy.special import ndtri
            K = int(hb_nodes)
            j = np.tile(np.arange(ns), len(self.components))            # sub-age index of each isochrone
            u = (np.arange(K)[None, :] + (j[:, None] + 0.5) / ns) / K   # staggered quantiles (n, K)
            z = ndtri(u)
            # z > 0 = less HB mass = older isochrone (dmdla < 0, so dla > 0)
            dla = np.where(ok[:, None], -hb_spread * taper[:, None] * z / np.where(ok, dmdla, -1.0)[:, None], 0.0)
            self.hb_dlogage = dla
            Xk = np.clip(X[:, None] + dla, float(ga.min()), float(ga.max())).astype(np.float32)
            fields = ("m_lo", "dm", "M0", "k", "M0b", "kb")             # per-point arrays (n, P, ...)
            cat = {f: [getattr(pts, f)[:, :cut]] for f in fields}
            for k in range(K):
                pk = build_all(Xk[:, k], Y)
                for f in fields:
                    cat[f].append(getattr(pk, f)[:, cut:])
            pts = dataclasses.replace(pts, **{f: jnp.concatenate(cat[f], 1) for f in fields})
            self.pw = jnp.asarray(np.concatenate([np.ones(cut), np.full(K * (P - cut), 1.0 / K)]), jnp.float32)
        nc = len(self.components)
        self.points = jax.tree_util.tree_map(lambda a: a.reshape((nc, ns) + a.shape[1:]) if a.ndim >= 2 else a, pts)
        # q, dq are shared (not batched) — undo the vmap batching on them
        self.points.q, self.points.dq = pts.q[0], pts.dq[0]

    @property
    def ncomp(self):
        """int: Number of SFH components."""
        return len(self.components)

    @property
    def ntemp(self):
        """int: Number of fixed templates (0 if there are none)."""
        return 0 if self.templates is None else int(self.templates.shape[0])

    @property
    def nmass(self):
        """int: Length of ``params["mass"]``: SFH components, then template amplitudes."""
        return self.ncomp + self.ntemp

    @staticmethod
    def template_from_points(response, A, B, w=None):
        """Make a fixed template from a list of stars.

        The stars are passed through the same completeness, photometric
        errors and binning as the model, so the result is the expected
        observed Hess diagram of that list.  This is how a foreground model
        (e.g., a Besancon or TRILEGAL star list) or an empirical control
        field becomes a template for the ``templates`` argument.

        Parameters
        ----------
        response : popjax.hess.Response
            The observational response, normally the same one given to the
            model.
        A : array_like, shape ``(nstar,)``
            True magnitudes of the stars in the grid's blue band
            (``response.grid.blue``), in mag.  These are apparent magnitudes
            that already include extinction, before photometric errors.
        B : array_like, shape ``(nstar,)``
            True magnitudes in the grid's red band (``response.grid.red``),
            in mag, likewise.
        w : array_like, shape ``(nstar,)``, optional
            Weight of each star.  Default None (1 per star).

        Returns
        -------
        template : numpy.ndarray, shape ``(ncolor, nmag)``
            Expected observed counts per Hess bin for the weighted stars.
            Its amplitude in ``params["mass"]`` scales it (1 = the list as
            given).

        Examples
        --------
        >>> T = CMDModel.template_from_points(response, g_fg, i_fg)
        >>> model = CMDModel(grid, bct, response, comps, templates=[T])
        """
        A = jnp.asarray(A, jnp.float32)
        B = jnp.asarray(B, jnp.float32)
        w = jnp.ones_like(A) if w is None else jnp.asarray(w, jnp.float32)
        return np.asarray(jax.jit(response.hess)(A, B, w))

    # ------------------------------------------------------------ evaluation
    def imf(self, alpha):
        """Return the model's IMF for the given slopes.

        Parameters
        ----------
        alpha : array_like, shape ``(len(imf_breaks) - 1,)``
            Power-law slopes, ``dN/dm ∝ m**-alpha`` in each IMF segment.

        Returns
        -------
        imf : popjax.imf.PowerLawIMF
            IMF with breaks ``self.imf_breaks``, normalized to 1 Msun formed
            over ``self.imf_mnorm``.
        """
        return PowerLawIMF(alpha, self.imf_breaks, self.imf_mnorm)

    def _points(self, params):
        """Apparent magnitudes and per-Msun weights of all points for ``params``.

        Returns singles' mags (ncomp, ns, P, 2), binaries' mags
        (ncomp, ns, P, nq, 2) and their weights (ncomp, ns, P[, nq]), the
        weights including the sub-age time weights and HB node weights.
        """
        p = self.points
        ms, mb = p.mags(params["dmod"], params["av"])
        zp = params.get("zp")
        if zp is not None:
            zp = jnp.asarray(zp, ms.dtype)
            ms, mb = ms + zp, mb + zp
        ws, wb = p.weights(self.imf(params["alpha"]), params["fb"])
        tw = self.tw[..., None]
        if self.pw is not None:
            tw = tw * self.pw
        return ms, mb, ws * tw, wb * tw[..., None]

    def basis(self, params):
        """Hess diagram per Msun formed for each component (and each template).

        Each component's diagram is computed at unit mass formed, so the full
        model is linear in the masses: ``hess(params) == tensordot(mass,
        basis(params), 1)``.  This is for SFH solves in which the non-linear
        parameters are fixed and only the (linear) amplitudes are fitted.

        Parameters
        ----------
        params : dict
            Model parameters; see the class Notes for the keys.  ``"mass"``
            is not used and may be absent.  ``"dmod"``, ``"av"``,
            ``"alpha"`` and ``"fb"`` are required; ``"zp"`` is optional.

        Returns
        -------
        basis : jax.Array, shape ``(ncomp + ntemp, ncolor, nmag)``
            Expected counts per Hess bin for 1 Msun formed in each component,
            followed by the fixed templates as given (unit amplitude).

        See Also
        --------
        hess : The model for given masses.
        """
        ms, mb, ws, wb = self._points(params)

        def one(ms_, mb_, ws_, wb_):
            """Deposit the single and binary points of one component."""
            A = jnp.concatenate([ms_[..., 0].ravel(), mb_[..., 0].ravel()])
            B = jnp.concatenate([ms_[..., 1].ravel(), mb_[..., 1].ravel()])
            w = jnp.concatenate([ws_.ravel(), wb_.ravel()])
            return self.response.hess(A, B, w)

        b = jax.vmap(one)(ms, mb, ws, wb)
        if self.templates is not None:
            b = jnp.concatenate([b, self.templates.astype(b.dtype)], 0)
        return b

    def hess(self, params):
        """Expected Hess-diagram counts for the full parameter set.

        All components' points are weighted by their masses and deposited
        through the response in one pass; the template amplitudes times the
        templates are then added.  The result is jit-compilable and
        differentiable with respect to every parameter.

        Parameters
        ----------
        params : dict
            Model parameters; see the class Notes for the keys.  ``"mass"``,
            ``"dmod"``, ``"av"``, ``"alpha"`` and ``"fb"`` are required;
            ``"zp"`` is optional.  ``params["mass"]`` must have ``nmass``
            entries if there are templates (at least ``ncomp`` otherwise).

        Returns
        -------
        hess : jax.Array, shape ``(ncolor, nmag)``
            Expected number of observed stars in each Hess bin.

        See Also
        --------
        basis : One diagram per component, for linear solves.

        Examples
        --------
        >>> h = jax.jit(model.hess)(params)
        >>> dh = jax.grad(lambda d: model.hess({**params, "dmod": d}).sum())(18.5)
        """
        ms, mb, ws, wb = self._points(params)
        mass = params["mass"]
        m = mass[: self.ncomp, None, None]
        A = jnp.concatenate([ms[..., 0].ravel(), mb[..., 0].ravel()])
        B = jnp.concatenate([ms[..., 1].ravel(), mb[..., 1].ravel()])
        w = jnp.concatenate([(ws * m).ravel(), (wb * m[..., None]).ravel()])
        h = self.response.hess(A, B, w)
        if self.templates is not None:
            h = h + jnp.tensordot(mass[self.ncomp:], self.templates.astype(h.dtype), 1)
        return h
