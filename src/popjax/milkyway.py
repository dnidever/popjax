"""Milky Way foreground: a physical, differentiable model of Galactic stars along a line of sight.

The foreground of an extragalactic CMD (thin disk, thick disk and halo stars
of the Milky Way, seen at every distance between the Sun and far behind the
target) is modeled the same way as the target population: isochrones turned
into weighted points (:class:`popjax.population.SSPPoints`, through
:class:`popjax.model.CMDModel`), shifted to the distance of each slice of the
line of sight, reddened by the dust in front of that slice, and deposited
through the *same* :class:`popjax.hess.Response` (completeness, error kernels,
re-binning) as the target.

**Line-of-sight integral.**  For a field of solid angle Omega (sr) in the
direction (l, b), the number of stars of one Galactic component in a Hess bin
is

    N = Omega * int rho(d) d**2 dd * n(M | dmod(d), A(d)),

with rho the density of stellar mass *formed* (Msun / pc**3) and n the
expected Hess counts per Msun formed of the component's population.  In
distance modulus, dd = d ln(10) / 5 dmod, so the weight of a slice of width
Delta(dmod) is ``Omega * rho(d) * d**3 * ln(10) / 5 * Delta(dmod)``.

**Shells.**  The line of sight is cut into *shells* of width ``shell`` in
distance modulus (default 0.25 mag), each made of sub-slices ``ddmod`` apart
(default 0.05 mag, well below the Hess bins).  Inside a shell the sub-slices
are weighted with the *default* density profile, normalized to the density at
the shell center; the model then multiplies each shell by the density of the
requested parameters at the shell center.  So the default model is the exact
quadrature, and other structural parameters (scale heights, halo slope,
flattening) change the model to first order inside a shell, smoothly and
differentiably.

**Metallicity.**  Each component has a Gaussian metallicity distribution,
represented on ``nfeh`` fixed [Fe/H] nodes.  Its mean may depend on height
above the plane (``feh0 + dfeh * exp(-|Z| / hfeh)``, the form of Ivezic et
al. 2008); the node weights are evaluated at each shell center.

**Default Galaxy.**  :data:`JURIC08` holds the structural parameters of the
"bias-corrected" best fit of Juric et al. (2008, ApJ 673, 864, Table 10):
R_sun = 8 kpc, Z_sun = 25 pc, a thin disk with H = 300 pc and L = 2600 pc, a
thick disk with H = 900 pc, L = 3600 pc and 12% of the thin disk's local
density, and a power-law halo with n = 2.77, flattening q = 0.64 and 0.51% of
the local disk density.  The metallicities follow Ivezic et al. (2008, ApJ
684, 287): disk mean -0.78 + 0.35 exp(-|Z| / 1 kpc), halo -1.46 with a
dispersion of 0.3 dex.  The local thin-disk density of stellar mass formed,
0.05 Msun / pc**3, is set from the local stellar plus remnant density of
McKee et al. (2015, ApJ 814, 13; ~0.033 Msun / pc**3) divided by a surviving
fraction of ~0.65 for constant star formation over 10 Gyr; the amplitudes are
free in a fit anyway, so these are starting values whose fitted ratios
(amplitude 1 = default) are directly interpretable.

**Dust.**  A(d) = A_V * (1 - exp(-|d sin b| / h_dust)): a single dust layer of
scale height ``h_dust`` (default 125 pc, e.g. Marshall et al. 2006, A&A 453,
635; Drimmel & Spergel 2001, ApJ 556, 181), so at high latitude the
extinction reaches its full value within a few hundred pc.

:func:`galaxy_template` adds an optional smooth template for unresolved
background galaxies that pass the stellar selection.
"""

from __future__ import annotations

import copy
import dataclasses

import numpy as np
import jax
import jax.numpy as jnp

from .hess import deposit_cic
from .model import CMDModel


#: Galactic structure of Juric et al. (2008, Table 10, bias-corrected) plus
#: the metallicities of Ivezic et al. (2008), ages and the local density of
#: mass formed (see the module docstring).  Distances in pc, ages in log10 yr,
#: [Fe/H] in dex, ``rho0`` in Msun formed / pc**3 at (R_sun, Z = 0).
JURIC08 = dict(
    R0=8000.0,
    Z0=25.0,
    components=dict(
        thin=dict(kind="disk", rho0=0.05, H=300.0, L=2600.0, logage=(8.0, 10.0),
                  feh0=-0.10, dfeh=0.0, hfeh=1000.0, feh_sigma=0.20),
        thick=dict(kind="disk", rho0=0.05 * 0.12, H=900.0, L=3600.0, logage=(10.0, 10.08),
                   feh0=-0.78, dfeh=0.35, hfeh=1000.0, feh_sigma=0.20),
        halo=dict(kind="halo", rho0=0.05 * 0.0051, n=2.77, q=0.64, rcore=500.0, logage=(10.04, 10.12),
                  feh0=-1.46, dfeh=0.0, hfeh=1000.0, feh_sigma=0.30),
    ),
)

#: Nonlinear (structural and metallicity) parameters of each component kind,
#: as accepted by :meth:`MilkyWayModel.hess`.
DISK_KEYS = ("rho0", "H", "L", "feh0", "dfeh", "hfeh", "feh_sigma")
HALO_KEYS = ("rho0", "n", "q", "rcore", "feh0", "dfeh", "hfeh", "feh_sigma")

# J2000 equatorial -> Galactic rotation matrix (Hipparcos / Liu et al. 2011)
_EQ2GAL = np.array([[-0.0548755604162154, -0.8734370902348850, -0.4838350155487132],
                    [+0.4941094278755837, -0.4448296299600112, +0.7469822444972189],
                    [-0.8676661490190047, -0.1980763734312015, +0.4559837761750669]])


def radec_to_lb(ra, dec):
    """Convert J2000 equatorial coordinates to Galactic coordinates.

    Parameters
    ----------
    ra, dec : float or array_like
        Right ascension and declination (deg, J2000 / ICRS).

    Returns
    -------
    l, b : float or numpy.ndarray
        Galactic longitude in [0, 360) and latitude in [-90, 90] (deg).

    Examples
    --------
    >>> l, b = radec_to_lb(80.894, -69.756)     # LMC center
    >>> round(float(l), 1), round(float(b), 1)
    (280.5, -32.9)
    """
    ra, dec = np.radians(ra), np.radians(dec)
    v = np.stack([np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)])
    x, y, z = np.tensordot(_EQ2GAL, v, 1)
    return np.degrees(np.arctan2(y, x)) % 360.0, np.degrees(np.arcsin(np.clip(z, -1, 1)))


def line_of_sight(d, l, b, R0=8000.0, Z0=25.0, xp=jnp):
    """Galactocentric cylindrical radius and height of points along a line of sight.

    Parameters
    ----------
    d : array_like
        Heliocentric distances (pc).
    l, b : float
        Galactic longitude and latitude of the line of sight (deg).
    R0 : float, optional
        Distance of the Sun from the Galactic center (pc).  Default 8000.
    Z0 : float, optional
        Height of the Sun above the Galactic plane (pc).  Default 25.
    xp : module, optional
        Array module, ``jax.numpy`` (default) or ``numpy`` (float64).

    Returns
    -------
    R : jax.Array
        Galactocentric cylindrical radius (pc), same shape as ``d``.
    Z : jax.Array
        Height above the Galactic mid-plane, ``d sin b + Z0`` (pc).
    """
    lr, br = np.radians(l), np.radians(b)
    d = xp.asarray(d)
    x = R0 - d * np.cos(br) * np.cos(lr)
    y = -d * np.cos(br) * np.sin(lr)
    return xp.sqrt(x ** 2 + y ** 2), d * np.sin(br) + Z0


def density(comp, R, Z, R0=8000.0, xp=jnp):
    """Density of stellar mass formed of one Galactic component.

    Parameters
    ----------
    comp : dict
        Component parameters (see :data:`JURIC08`).  ``kind`` is ``"disk"``
        (keys ``rho0``, ``H``, ``L``) or ``"halo"`` (``rho0``, ``n``, ``q``,
        ``rcore``).  Values may be JAX scalars (differentiable).
    R, Z : array_like
        Galactocentric cylindrical radius and height above the mid-plane
        (pc).
    R0 : float, optional
        Solar galactocentric radius (pc), where ``rho0`` is defined.
    xp : module, optional
        Array module, ``jax.numpy`` (default, differentiable) or ``numpy``
        (float64, used at construction so that far-out densities do not
        underflow).

    Returns
    -------
    rho : jax.Array or numpy.ndarray
        Density (Msun formed / pc**3), same shape as ``R``.

    Notes
    -----
    Disk: ``rho0 * exp(-(R - R0) / L - |Z| / H)`` (Juric et al. 2008, eq. 22).
    Halo: ``rho0 * ((R0**2 + rcore**2) / (R**2 + (Z / q)**2 + rcore**2))**(n / 2)``,
    the power law of Juric et al. (2008, eq. 24) with a small core that
    only keeps it finite near the Galactic center.
    """
    if comp["kind"] == "disk":
        return comp["rho0"] * xp.exp(-(R - R0) / comp["L"] - xp.abs(Z) / comp["H"])
    if comp["kind"] == "halo":
        rc2 = comp["rcore"] ** 2
        r2 = R ** 2 + (Z / comp["q"]) ** 2 + rc2
        return comp["rho0"] * ((R0 ** 2 + rc2) / r2) ** (0.5 * comp["n"])
    raise ValueError(f"unknown component kind {comp['kind']!r}")


def feh_mean(comp, Z):
    """Mean [Fe/H] of a component at height Z: ``feh0 + dfeh * exp(-|Z| / hfeh)`` (dex).

    Parameters
    ----------
    comp : dict
        Component parameters with ``feh0``, ``dfeh`` and ``hfeh`` (pc).
    Z : array_like
        Height above the mid-plane (pc).

    Returns
    -------
    jax.Array
        Mean [Fe/H] (dex), same shape as ``Z``.
    """
    return comp["feh0"] + comp["dfeh"] * jnp.exp(-jnp.abs(Z) / comp["hfeh"])


def _node_weights(nodes, mu, sigma):
    """Normalized Gaussian weights of fixed [Fe/H] nodes for means ``mu`` (shape (nshell,)).

    Each node stands for the [Fe/H] interval between the midpoints to its
    neighbors; the weight is the Gaussian probability of that interval (the
    outer nodes take the tails).  Returns shape ``(nshell, nnode)``, rows
    summing to 1.
    """
    from jax.scipy.special import ndtr
    mid = 0.5 * (nodes[1:] + nodes[:-1])
    z = (mid[None, :] - mu[:, None]) / sigma
    c = jnp.concatenate([jnp.zeros_like(mu)[:, None], ndtr(z), jnp.ones_like(mu)[:, None]], 1)
    return jnp.diff(c, axis=1)


class MilkyWayModel:
    """Expected Hess diagram of Milky Way stars along one line of sight.

    Every Galactic component (thin disk, thick disk, halo by default) is a
    population of constant star formation over its log-age range, with a
    Gaussian [Fe/H] distribution on ``nfeh`` nodes.  The points of these
    populations (IMF, unresolved binaries, BC photometry, as in
    :class:`popjax.model.CMDModel`) are placed at every sub-slice of the line
    of sight, from distance modulus ``dmod_range[0]`` to ``dmod_range[1]``,
    with the extinction of the dust in front of the slice, weighted by
    ``Omega * rho(d) * d**3 * ln(10) / 5 * ddmod``, and deposited through
    ``response``.  The result is one basis diagram per (component, [Fe/H]
    node, shell), computed once here; :meth:`hess` then combines them for
    any structural parameters, cheaply and differentiably.

    Parameters
    ----------
    eepgrid : popjax.isogrid.EEPGrid
        Isochrone grid (as for :class:`popjax.model.CMDModel`).  It should
        reach down to ~0.1 Msun: nearby M dwarfs are a large part of a
        high-latitude foreground.
    bct : popjax.bc.BCTable
        Bolometric-correction table with the two bands of ``response.grid``.
    response : popjax.hess.Response
        The observational response, normally the same as the target model's.
    l, b : float
        Galactic longitude and latitude of the field (deg).
    area : float
        Solid angle of the field (deg**2).
    galaxy : dict, optional
        Galaxy model; default :data:`JURIC08`.  Keys ``R0``, ``Z0`` (pc) and
        ``components``, a dict of component name -> parameter dict (see
        :data:`JURIC08`; ``kind`` is ``"disk"`` or ``"halo"``, ``logage`` is
        the ``(lo, hi)`` log10 age range in yr).  A deep copy is stored.
    av : float, optional
        Total V-band extinction A_V (mag) at infinity along the line of
        sight.  Default 0.
    h_dust : float, optional
        Scale height of the dust layer (pc).  Default 125.
    dmod_range : tuple of float, optional
        Range of distance modulus covered (mag).  Default ``(2.0, 21.0)``
        (25 pc to 160 kpc).
    shell : float, optional
        Width of one shell in distance modulus (mag).  Default 0.25.
    ddmod : float, optional
        Spacing of the sub-slices inside a shell (mag).  Default 0.05.
    nfeh : int, optional
        Number of [Fe/H] nodes per component, spread over the mean +- 2.5
        sigma range met along the line of sight and clipped to the grid.
        Default 5.
    dlogage : float, optional
        Spacing of the sub-ages (dex) used for each component's age range.
        Default 0.1.
    nsub, nq, qmin : int, int, float, optional
        Passed to :class:`popjax.model.CMDModel`.  Defaults 2, 10, 0.1.
    fb : float, optional
        Binary fraction of the Galactic populations.  Default 0.3.
    alpha : sequence of float, optional
        IMF slopes (Kroupa default ``(1.3, 2.3)`` with breaks
        ``imf_breaks``).
    imf_breaks, imf_mnorm : tuple of float, optional
        Passed to :class:`popjax.model.CMDModel`.
    photometry : {"bc", "grid"}, optional
        Passed to :class:`popjax.model.CMDModel`.  Default ``"bc"``.
    min_frac : float, optional
        Shells whose default stellar mass is below ``min_frac`` times the
        component's total along the line of sight are skipped (their basis
        is zero).  Default 1e-6.
    av_ref : float, optional
        Passed to :class:`popjax.model.CMDModel` (extinction linearization).
        Default 0.5.

    Attributes
    ----------
    names : list of str
        Component names, in the order of :meth:`templates`.
    galaxy : dict
        The default galaxy model (deep copy).
    omega : float
        Solid angle (sr).
    shell_dmod : numpy.ndarray, shape ``(nshell,)``
        Shell centers in distance modulus (mag).
    shell_d : numpy.ndarray, shape ``(nshell,)``
        Shell-center distances (pc).
    feh_nodes : list of numpy.ndarray
        The [Fe/H] nodes of each component (dex).
    B : jax.Array, shape ``(ncomp, nfeh, nshell, ncolor, nmag)``
        Basis: expected counts per (Msun formed / pc**3) at the shell
        center, for each [Fe/H] node, with the default density profile
        inside the shell.
    mass_shell : numpy.ndarray, shape ``(ncomp, nshell)``
        Default stellar mass formed in each shell (Msun).
    cmd : popjax.model.CMDModel
        The model holding the populations' points.

    See Also
    --------
    galaxy_template : Smooth template for unresolved background galaxies.
    popjax.model.CMDModel : Takes :meth:`templates` as its ``templates``.

    Notes
    -----
    The extinction, IMF, binary fraction and ages are fixed at construction;
    the density laws and metallicity distributions can vary through
    :meth:`hess`.  The fitter in :mod:`popjax.fit` treats the result as fixed
    templates with free amplitudes (amplitude 1 = :data:`JURIC08` density).

    Examples
    --------
    >>> l, b = radec_to_lb(97.40, -70.34)
    >>> mw = MilkyWayModel(grid, bct, response, l, b, area=2.9, av=0.24)
    >>> T = mw.templates()                       # (3, ncolor, nmag)
    >>> model = CMDModel(grid, bct, response, comps, templates=T)
    """

    def __init__(self, eepgrid, bct, response, l, b, area, galaxy=None, av=0.0, h_dust=125.0,
                 dmod_range=(2.0, 21.0), shell=0.25, ddmod=0.05, nfeh=5, dlogage=0.1, nsub=2, nq=10,
                 qmin=0.1, fb=0.3, alpha=(1.3, 2.3), imf_breaks=(0.08, 0.5, 300.0), imf_mnorm=(0.08, 100.0),
                 photometry="bc", min_frac=1e-6, av_ref=0.5):
        """Build the basis of every (component, [Fe/H] node, shell); see the class docstring."""
        self.galaxy = copy.deepcopy(JURIC08 if galaxy is None else galaxy)
        self.names = list(self.galaxy["components"])
        self.R0, self.Z0 = float(self.galaxy["R0"]), float(self.galaxy["Z0"])
        self.l, self.b = float(l), float(b)
        self.area = float(area)
        self.omega = self.area * (np.pi / 180.0) ** 2
        self.av, self.h_dust = float(av), float(h_dust)
        self.response = response
        # shells and sub-slices in distance modulus
        nsh = int(round((dmod_range[1] - dmod_range[0]) / shell))
        edges = dmod_range[0] + shell * np.arange(nsh + 1)
        self.shell_dmod = 0.5 * (edges[1:] + edges[:-1])
        self.shell_d = 10 ** (0.2 * self.shell_dmod + 1.0)
        nsl = max(int(round(shell / ddmod)), 1)
        dsub = edges[:-1, None] + (np.arange(nsl) + 0.5)[None, :] * (shell / nsl)       # (nshell, nsl)
        self.sub_dmod = dsub
        dist = 10 ** (0.2 * dsub + 1.0)
        self.sub_av = self.extinction(dist)
        vol = self.omega * dist ** 3 * np.log(10.0) / 5.0 * (shell / nsl)                # pc**3 per sub-slice
        Rs, Zs = line_of_sight(dist, self.l, self.b, self.R0, self.Z0, xp=np)
        Rc, Zc = line_of_sight(self.shell_d, self.l, self.b, self.R0, self.Z0, xp=np)
        # [Fe/H] nodes and the population components (one CMDModel component per (MW component, node))
        mh_lo, mh_hi = float(np.min(eepgrid.mh)), float(np.max(eepgrid.mh))
        comps, self.feh_nodes, sub_w = [], [], []
        for name in self.names:
            c = self.galaxy["components"][name]
            mu = np.asarray(feh_mean(c, Zc))
            lo = np.clip(mu.min() - 2.5 * c["feh_sigma"], mh_lo, mh_hi)
            hi = np.clip(mu.max() + 2.5 * c["feh_sigma"], mh_lo, mh_hi)
            nodes = np.linspace(lo, hi, nfeh) if hi > lo else np.full(nfeh, lo)
            self.feh_nodes.append(nodes)
            comps += [(float(c["logage"][0]), float(c["logage"][1]), float(f)) for f in nodes]
            # default density inside each shell, relative to the shell center (exact quadrature at defaults)
            rho_s = density(c, Rs, Zs, self.R0, xp=np)
            rho_c = density(c, Rc, Zc, self.R0, xp=np)
            with np.errstate(invalid="ignore", divide="ignore"):
                sub_w.append(np.where(rho_c[:, None] > 0, vol * rho_s / rho_c[:, None], 0.0))  # pc**3 (nshell, nsl)
        self.nfeh = int(nfeh)
        # sub-ages: at least 3 per component, at most dlogage apart (the union is used for every box)
        la_all = np.concatenate([np.linspace(c["logage"][0], c["logage"][1],
                                             max(3, int(np.ceil((c["logage"][1] - c["logage"][0]) / dlogage))),
                                             endpoint=False)
                                 for c in self.galaxy["components"].values()])
        la_all = np.clip(la_all, float(np.min(eepgrid.logage)), float(np.max(eepgrid.logage)))
        self.cmd = CMDModel(eepgrid, bct, response, comps, nsub=nsub, nq=nq, qmin=qmin, av_ref=av_ref,
                            imf_breaks=imf_breaks, imf_mnorm=imf_mnorm, sub_logage=np.unique(la_all),
                            photometry=photometry)
        self.fb, self.alpha = float(fb), tuple(float(x) for x in alpha)
        p0 = self.default_params()
        self.mass_shell = np.stack([density(p0[n], Rc, Zc, self.R0, xp=np) * w.sum(1)
                                    for n, w in zip(self.names, sub_w)])                 # Msun (ncomp, nshell)
        # deposit: one (component, node, shell) at a time, summing its sub-slices on the fine grid
        _, _, ws_all, wb_all = self.cmd._points(dict(dmod=0.0, av=0.0, alpha=jnp.asarray(self.alpha),
                                                     fb=self.fb))
        pts = self.cmd.points
        fields = ("m_lo", "dm", "M0", "k", "M0b", "kb")
        g = response.grid

        @jax.jit
        def shell_hess(ci, dmods, avs, wts):
            """Observed counts of CMDModel component ``ci`` summed over sub-slices (dmod, av, weight)."""
            p = dataclasses.replace(pts, **{f: getattr(pts, f)[ci] for f in fields})
            ws, wb = ws_all[ci], wb_all[ci]

            def step(H, x):
                dm, a, wt = x
                ms, mb = p.mags(dm, a)
                A = jnp.concatenate([ms[..., 0].ravel(), mb[..., 0].ravel()])
                Bm = jnp.concatenate([ms[..., 1].ravel(), mb[..., 1].ravel()])
                w = jnp.concatenate([ws.ravel(), wb.ravel()]) * wt
                return H + deposit_cic(A, Bm, w, g.a0, g.b0, g.step, g.na, g.nb), None

            H, _ = jax.lax.scan(step, jnp.zeros((g.na, g.nb), ws.dtype),
                                (jnp.asarray(dmods, ws.dtype), jnp.asarray(avs, ws.dtype),
                                 jnp.asarray(wts, ws.dtype)))
            return response.apply(H)

        nc = len(self.names)
        B = np.zeros((nc, self.nfeh, nsh) + tuple(g.shape), np.float32)
        tot = self.mass_shell.sum(1, keepdims=True)
        self.shell_used = self.mass_shell > min_frac * tot
        for ic in range(nc):
            for k in np.nonzero(self.shell_used[ic])[0]:
                for j in range(self.nfeh):
                    B[ic, j, k] = np.asarray(shell_hess(ic * self.nfeh + j, dsub[k], self.sub_av[k], sub_w[ic][k]))
        self.B = jnp.asarray(B)
        self._Rc, self._Zc = jnp.asarray(Rc), jnp.asarray(Zc)

    # ------------------------------------------------------------------ helpers
    def extinction(self, d):
        """V-band extinction in front of distance ``d`` (pc): ``av * (1 - exp(-|d sin b| / h_dust))`` (mag)."""
        return self.av * (1.0 - np.exp(-np.abs(np.asarray(d) * np.sin(np.radians(self.b))) / self.h_dust))

    def default_params(self):
        """The default (construction) parameters of every component.

        Returns
        -------
        params : dict of str to dict
            Component name -> its parameter dict (a deep copy of the
            ``galaxy`` given to the constructor).  Change values and pass it
            to :meth:`hess`; the numeric values may be JAX tracers.
        """
        return copy.deepcopy(self.galaxy["components"])

    def components(self, params=None):
        """Expected Hess diagram of each Galactic component.

        Parameters
        ----------
        params : dict, optional
            Component name -> parameter dict, as from :meth:`default_params`
            (missing names or keys take the default).  Default None (the
            defaults).

        Returns
        -------
        jax.Array, shape ``(ncomp, ncolor, nmag)``
            Expected observed counts of each component, in the order of
            :attr:`names`.  Differentiable with respect to the numeric
            parameters (densities, scale lengths and heights, halo slope and
            flattening, metallicity mean and dispersion).
        """
        p0 = self.default_params()
        out = []
        for ic, name in enumerate(self.names):
            c = dict(p0[name])
            if params is not None and name in params:
                c.update(params[name])
            rho = density(c, self._Rc, self._Zc, self.R0)                               # (nshell,)
            mw = _node_weights(jnp.asarray(self.feh_nodes[ic], self.B.dtype), feh_mean(c, self._Zc),
                               c["feh_sigma"])                                         # (nshell, nfeh)
            coef = (rho[:, None] * mw).T.astype(self.B.dtype)                           # (nfeh, nshell)
            out.append(jnp.tensordot(coef, self.B[ic], 2))
        return jnp.stack(out)

    def hess(self, params=None):
        """Total expected Milky Way Hess diagram (sum of :meth:`components`).

        Parameters
        ----------
        params : dict, optional
            As for :meth:`components`.

        Returns
        -------
        jax.Array, shape ``(ncolor, nmag)``
            Expected observed counts.
        """
        return self.components(params).sum(0)

    def templates(self):
        """Default component diagrams, for ``CMDModel(templates=...)``.

        Returns
        -------
        numpy.ndarray, shape ``(ncomp, ncolor, nmag)``
            Expected counts of each component at the default parameters.  A
            template amplitude ``a`` in a fit means a local density
            ``a * rho0`` (default ``rho0`` in :attr:`galaxy`).
        """
        return np.asarray(self.components())

    def density_profile(self, params=None):
        """Default stellar mass formed per shell, and the densities at the shell centers.

        Parameters
        ----------
        params : dict, optional
            As for :meth:`components`.

        Returns
        -------
        rho : numpy.ndarray, shape ``(ncomp, nshell)``
            Density of mass formed at the shell centers (Msun / pc**3).
        """
        p0 = self.default_params()
        out = []
        for name in self.names:
            c = dict(p0[name])
            if params is not None and name in params:
                c.update(params[name])
            out.append(np.asarray(density(c, self._Rc, self._Zc, self.R0)))
        return np.stack(out)


def galaxy_template(response, mag_slope=0.35, mag_ref=22.0, color_mean=1.4, color_slope=0.0, color_sigma=0.5,
                    mag_on=20.0, on_width=0.5, mag_range=None, color_range=None, step=0.02):
    """Smooth template for unresolved background galaxies that pass the star selection.

    Faint compact galaxies are counted as stars at the faint end of deep
    photometry.  Their counts rise steeply with magnitude and their colors
    are broad, so they are modeled as a smooth distribution of true
    magnitudes,

        dN / dB dC ∝ 10**(mag_slope (B - mag_ref)) * S(B) * N(C | mu(B), color_sigma),

    with B the red-band (Hess) magnitude, C the color, S(B) a logistic
    turn-on at ``mag_on`` (width ``on_width``) that keeps it out of the bright
    CMD, and mu(B) = ``color_mean + color_slope (B - mag_ref)``.  The points
    go through ``response`` (completeness and errors) like the stars.

    Parameters
    ----------
    response : popjax.hess.Response
        The observational response.
    mag_slope : float, optional
        Logarithmic slope of the counts, d log10 N / dB (dex / mag).  Default
        0.35.
    mag_ref : float, optional
        Reference magnitude (mag) of the slope and color terms; the template
        is normalized to 1 galaxy per mag per mag of color at ``mag_ref``
        before completeness.  Default 22.
    color_mean, color_slope, color_sigma : float, optional
        Mean color at ``mag_ref`` (mag), its change per mag, and the Gaussian
        dispersion (mag).  Defaults 1.4, 0, 0.5.
    mag_on, on_width : float, optional
        Logistic turn-on magnitude and width (mag).  Defaults 20, 0.5.
    mag_range, color_range : tuple of float, optional
        Ranges of the true points (mag).  Default: the Hess limits plus 1 mag.
    step : float, optional
        Spacing of the true points in both axes (mag).  Default 0.02.

    Returns
    -------
    numpy.ndarray, shape ``(ncolor, nmag)``
        Expected observed counts (to be scaled by a free amplitude).

    Examples
    --------
    >>> G = galaxy_template(response)
    >>> model = CMDModel(grid, bct, response, comps, templates=np.concatenate([mw.templates(), G[None]]))
    """
    g = response.grid
    mr = mag_range or (g.mag_edges[0] - 1.0, g.mag_edges[-1] + 1.0)
    cr = color_range or (g.color_edges[0] - 1.0, g.color_edges[-1] + 1.0)
    m = np.arange(mr[0], mr[1], step) + 0.5 * step
    c = np.arange(cr[0], cr[1], step) + 0.5 * step
    M, C = np.meshgrid(m, c, indexing="ij")
    mu = color_mean + color_slope * (M - mag_ref)
    w = (10 ** (mag_slope * (M - mag_ref)) / (1.0 + np.exp(-(M - mag_on) / on_width))
         * np.exp(-0.5 * ((C - mu) / color_sigma) ** 2) / (np.sqrt(2 * np.pi) * color_sigma) * step * step)
    if g.mag_band == "red":
        Bm, A = M, M + C
    else:
        A, Bm = M, M - C
    return CMDModel.template_from_points(response, A.ravel(), Bm.ravel(), w.ravel())
