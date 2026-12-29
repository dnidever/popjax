"""Fitting a CMD model to an observed Hess diagram: MAP and NUTS.

The free parameters live in an unconstrained vector ``theta``:

======== ================== ========================================
param    theta              default prior (on the physical value)
======== ================== ========================================
mass_k   ln mass_k          ln f_k ~ Normal(ln f0_k, ``lnmass_sigma``) [*]
dmod     dmod               flat, or Normal(mu, sigma) if given
av       softplus^-1(av)    flat on av >= 0, or Normal if given
alpha_j  alpha_j            Normal(alpha0_j, sigma_j) (see below)
fb       logit(fb)          flat on [0, 1]
======== ================== ========================================

[*] The default ``mass_prior="fraction"`` puts the prior on each box's
fraction of the total mass, f_k = mass_k / sum(mass), with a flat prior on
ln(total).  f0_k is the fraction that would give every box an equal share of
the observed stars at the starting point.  The prior is weak (default
sigma = 3 in ln f, a factor of 20) and only matters for boxes the data do not
constrain, which otherwise drift to ln mass -> -inf.  Because it is
invariant to rescaling all masses together, it does not pull on parameters
that are degenerate with the overall mass scale, chiefly the low-mass IMF
slope.  ``mass_prior="absolute"`` (a prior on each ln mass_k around the
equal-share mass) does: with many nearly empty boxes sitting far below their
prior centers it biased alpha_1 and the total mass high by ~10% in the
mock tests (docs/fitting.md).

The low-mass IMF slope is mostly degenerate with the mass formed (stars
below ~0.5 Msun are usually fainter than the completeness limit, yet carry
most of the mass), so the IMF slopes get Gaussian priors by default
(Kroupa +- 0.3 / 0.5).  Fix them with ``fit=`` if you prefer.

Likelihood: Poisson, model = hess(params) + bkg (a fixed per-bin background,
scalar or array; it also keeps empty-model bins finite).

``Posterior.logdensity(theta)`` is the log-posterior in theta, including
the Jacobian of the transforms, so NUTS samples the right distribution.
``map_fit`` finds the starting point (multiplicative mass updates at fixed
non-linear parameters, then L-BFGS on everything); ``nuts`` runs blackjax
NUTS with window adaptation, chains run one after another (memory) or
vmapped.  ``fast_fit`` does both on a ``BasisExpansion`` surrogate (a
quadratic expansion of the basis in the non-linear parameters) and checks
the draws against the exact model (docs/fitting.md).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import jax
import jax.numpy as jnp

NONLIN = ("dmod", "av", "alpha", "fb", "zp")     # every non-linear parameter the fitter knows
FIT_DEFAULT = ("dmod", "av", "alpha", "fb")       # fitted by default (zp only on request)


def _softplus_inv(y):
    """Inverse softplus, ``log(expm1(y))``, computed stably (identity above 20).

    Inputs are clipped to ``[1e-12, 20]`` before the log, so ``y <= 0`` maps to a
    large negative but finite number.
    """
    y = np.asarray(y, float)
    return np.where(y > 20, y, np.log(np.expm1(np.clip(y, 1e-12, 20.0))))


def _logit(p):
    """Logit, ``log(p / (1 - p))``, of a probability in (0, 1) (numpy)."""
    p = np.asarray(p, float)
    return np.log(p) - np.log1p(-p)


class Posterior:
    """Log-posterior of a CMD model given an observed Hess diagram.

    A ``Posterior`` ties together a model (something that turns physical
    parameters into an expected Hess diagram), the observed Hess counts, the
    priors, and the mapping between the physical parameters and the
    unconstrained vector ``theta`` that the optimizers and samplers work in.
    Its central method is :meth:`logdensity`, the log-posterior in ``theta``
    including the Jacobian of the transforms, which is what
    :func:`map_fit`, :func:`nuts` and :func:`fast_fit` use.

    The component masses are always free.  Of the non-linear parameters
    (``dmod``, ``av``, ``alpha``, ``fb``, ``zp``) only those named in ``fit``
    are free; the others are held at their ``start`` values.  The layout of
    ``theta`` is: the ``ncomp`` mass coordinates first (ln mass, or the
    softplus coordinate, see ``mass_param``), then each free non-linear
    parameter in the order of ``NONLIN`` (``alpha`` and ``zp`` take one
    entry per free element), then ``sfh_lnsigma`` if the random-walk width
    is sampled.  ``names`` and ``slices`` describe this layout.

    Parameters
    ----------
    model : object
        Anything with ``hess(params)``, returning the expected Hess counts,
        and ``basis(params)``, returning one Hess diagram per unit mass for
        each component, shape ``(nmass, *hess_shape)`` (e.g. a
        :class:`~popjax.model.CMDModel` or a :class:`BasisExpansion`).  An
        optional attribute ``smooth = True`` tells :func:`curvature` that
        exact autodiff Hessians of the model are meaningful.
    data : array_like
        Observed Hess counts, the same shape as ``model.hess(params)``
        (``(nc, nm)`` for a CMDModel).
    start : dict
        Starting values, and the fixed values of the parameters that are not
        fitted.  Must contain ``"alpha"`` (array of IMF slopes, length
        ``nalpha``) and every other non-linear parameter the model needs:
        ``"dmod"`` (distance modulus, mag), ``"av"`` (V-band extinction,
        mag), ``"fb"`` (binary fraction).  Optional keys: ``"mass"``, shape
        ``(nmass,)``, the stellar mass formed per component in Msun (default:
        the equal-share mass, which gives every component the same share of
        the observed stars); ``"zp"``, shape ``(nbands,)``, photometric
        zero-point offsets in mag, one per band in the model's band order
        (``(blue, red)`` for CMDModel), required if ``"zp"`` is fitted;
        ``"sfh_sigma"``, the starting random-walk width when it is sampled.
    fit : sequence of str, optional
        Which non-linear parameters are free, any of ``"dmod"``, ``"av"``,
        ``"alpha"``, ``"fb"``, ``"zp"`` (the order given does not matter;
        ``NONLIN`` order is used).  Default ``FIT_DEFAULT`` = ``("dmod",
        "av", "alpha", "fb")``; add ``"zp"`` to fit photometric zero points.
    bkg : float or array_like, optional
        Fixed expected background counts per bin, added to the model, scalar
        or an array broadcastable to the shape of ``data``.  Besides modeling
        a real background it keeps the Poisson likelihood finite in bins the
        model cannot reach.  Default 0.0.
    priors : dict, optional
        Gaussian priors on the physical values of the non-linear parameters,
        ``{name: (mu, sigma)}``; for ``alpha`` (and ``zp``) ``mu`` and
        ``sigma`` are arrays (one entry per IMF slope, or per free band).  A
        value of None gives a flat prior on the physical value (on ``av >=
        0`` and ``fb`` in [0, 1] because of the transforms).  The entries
        update the defaults: ``alpha`` ~ Normal((1.3, 2.3, 2.3), (0.3, 0.5,
        0.5)) (Kroupa, truncated to ``nalpha`` slopes) and ``zp`` ~ Normal(0,
        0.05 mag) per free band; ``dmod``, ``av`` and ``fb`` are flat unless
        given.  Priors on parameters that are not fitted are ignored.
    lnmass_sigma : float, optional
        Width, in ln units, of the Gaussian mass prior (on ln fraction or ln
        mass, see ``mass_prior``).  Default 3.0 (a factor of ~20).
    mass_prior : {"fraction", "absolute"}, optional
        ``"fraction"`` (default): Gaussian prior on each component's ln
        fraction of the total mass, centered on the equal-share fraction,
        flat in ln total mass.  ``"absolute"``: Gaussian prior on each ln mass
        around the equal-share mass (biases the overall mass scale; see
        Notes).
    mass_param : {"log", "softplus"}, optional
        Coordinate used for the masses in ``theta``.  ``"log"`` (default):
        ``theta[k] = ln mass_k`` (names ``lnmass[k]``).  ``"softplus"``:
        ``mass_k = a_k * softplus(v_k)`` (names ``spmass[k]``), which is
        linear in ``v`` above about ``soft_stars`` expected stars and
        logarithmic below; the Jacobian keeps the prior density defined in ln
        mass.
    soft_stars : float, optional
        For ``mass_param="softplus"``: the number of expected stars in the
        Hess grid at which a component switches from logarithmic to linear
        behavior; sets the scale ``a_k``.  Default 1.0.
    sfh_prior : dict, optional
        Optional extra prior on the SFH (opt-in; the default None keeps the
        ln-fraction prior alone).  A dict with any of the keys

        ``order`` : {1, 2}
            Random walk of that order on ln SFR (ln mass minus ln linear age
            width) along log age, separately for each [Fe/H].
        ``sigma`` : float
            The step width of the random walk, fixed (default 1.0).
        ``sigma_scale`` : float
            Sample the width instead, with a half-normal prior of this scale
            (``theta`` gains ``"sfh_lnsigma"``).  Needs ``order``.
        ``nu`` : float
            Student-t steps with ``nu`` degrees of freedom instead of
            Gaussian ones (heavy tails let bursts through).
        ``feh_sigma`` : float
            Also a Gaussian step of this width in ln SFR between neighboring
            [Fe/H] at the same age.
        ``dirichlet_a`` : float
            Replace the Gaussian ln-fraction prior with Dirichlet(a) on the
            fractions: ln p = a * sum(ln f).  ``a < 1`` lets boxes be
            effectively empty.
    components : list of tuple, optional
        ``(log age lo, log age hi, [Fe/H])`` per mass (CMDModel's
        ``components``), needed for the random-walk terms (``order`` or
        ``feh_sigma``).  Masses past the end of the list, or whose entry is
        None or non-numeric, are templates (e.g. a foreground): they get no
        random-walk terms, only the fraction (or Dirichlet) prior shared by
        all masses.  Must not be longer than the number of masses.
    zp_free : sequence of int, optional
        Indices of the bands whose zero point is free when ``"zp"`` is
        fitted (default: all bands).  For example ``(0,)`` frees the blue
        band only, since ``dmod`` already shifts both.
    dtype : jax dtype, optional
        Floating-point type of the data and of the computation.  Default
        ``jnp.float32``.

    Attributes
    ----------
    model : object
        The model (replace it with :meth:`with_model`).
    data, bkg : jax.Array
        Observed counts and background, as ``dtype``.
    fit : tuple of str
        The free non-linear parameters, in ``NONLIN`` order.
    start : dict
        Starting / fixed values (as jax arrays), with ``"mass"`` filled in.
    priors : dict
        Gaussian priors ``{name: (mu, sigma)}`` after merging the defaults.
    ncomp : int
        Number of masses (SFH components plus templates).
    nalpha : int
        Number of IMF slopes.
    zp_free : numpy.ndarray of int
        Indices of the free zero-point bands.
    lnm0, lnf0 : jax.Array, shape ``(ncomp,)``
        ln of the equal-share masses and the corresponding ln fractions (the
        centers of the mass priors).
    lna : jax.Array, shape ``(ncomp,)``
        ln of the softplus mass scale ``a_k``.
    names : list of str
        Name of each entry of ``theta``, length ``ndim``.
    slices : dict
        ``{name: slice}`` locating each free non-mass parameter in ``theta``
        (including ``"sfh_sigma"`` when sampled).
    ndim : int
        Length of ``theta``.
    sfh_prior : dict
        The SFH prior options; ``sfh_free_sigma`` (bool) says whether the
        random-walk width is sampled and ``dirichlet_a`` holds the Dirichlet
        concentration or None.

    Raises
    ------
    ValueError
        If ``"zp"`` is fitted without ``start["zp"]``; if ``mass_prior`` or
        ``mass_param`` is not one of the allowed values; if ``sfh_prior``
        has unknown keys, an ``order`` other than 1 or 2, or ``sigma_scale``
        without ``order``; or if the random walk is requested without
        ``components`` (or with more components than masses).

    Warns
    -----
    UserWarning
        If ``sfh_prior`` combines Student-t steps (``nu``) with a sampled
        width (``sigma_scale``): sigma can collapse to 0 (a funnel, seen with
        nu=1 on every mock); prefer a fixed sigma with ``nu``.

    See Also
    --------
    map_fit : Maximum a-posteriori point of the posterior.
    nuts : NUTS sampling of the posterior.
    fast_fit : MAP and NUTS on a quadratic surrogate of the model.

    Notes
    -----
    The likelihood is Poisson, with expected counts ``model.hess(params) +
    bkg`` (see :meth:`lnlike`).  The transforms from ``theta`` to the
    physical values are: ln (or softplus) for the masses, identity for
    ``dmod``, ``alpha`` and ``zp``, softplus for ``av`` (so ``av >= 0``),
    logistic for ``fb`` (so ``0 <= fb <= 1``), and exp for the random-walk
    width.

    The default ``mass_prior="fraction"`` is invariant to rescaling all
    masses together, so it does not pull on parameters that are degenerate
    with the overall mass scale, chiefly the low-mass IMF slope.
    ``"absolute"`` does: with many nearly empty boxes sitting far below
    their prior centers it biased alpha_1 and the total mass high by ~10% in
    the mock tests (docs/fitting.md).

    The random-walk prior acts on ln SFR = ln mass - ln(10**hi - 10**lo),
    with the age width in yr, between neighboring age boxes (sorted by
    lower age edge) at each [Fe/H]; see :meth:`lnprior_sfh`.

    Examples
    --------
    >>> import numpy as np
    >>> from popjax import Posterior
    >>> start = dict(dmod=18.5, av=0.26, alpha=np.array([1.3, 2.3]), fb=0.5)
    >>> post = Posterior(model, data, start, fit=("dmod", "av", "fb"),
    ...                  priors=dict(dmod=(18.5, 0.3), av=(0.26, 0.3)), bkg=0.05)
    >>> post.ndim, post.names[-3:]

    With a first-order random-walk SFH prior whose width is sampled:

    >>> post = Posterior(model, data, start, sfh_prior=dict(order=1, sigma_scale=1.0),
    ...                  components=model.components)
    """

    def __init__(self, model, data, start, fit=FIT_DEFAULT, bkg=0.0, priors=None,
                 lnmass_sigma=3.0, mass_prior="fraction", mass_param="log", soft_stars=1.0,
                 sfh_prior=None, components=None, zp_free=None, dtype=jnp.float32):
        self.model = model
        self.data = jnp.asarray(data, dtype)
        self.bkg = jnp.asarray(bkg, dtype)
        self.fit = tuple(f for f in NONLIN if f in fit)
        self.start = {k: jnp.asarray(v, dtype) for k, v in start.items()}
        self.nalpha = int(np.size(start["alpha"]))
        if "zp" in self.fit and "zp" not in self.start:
            raise ValueError('fitting "zp" needs start["zp"] (one value per band)')
        nb = int(np.size(self.start["zp"])) if "zp" in self.start else 0
        self.zp_free = np.asarray(range(nb) if zp_free is None else zp_free, int)
        if "zp" in self.start:
            self.start["zp"] = jnp.atleast_1d(self.start["zp"])
        pri = dict(alpha=(np.array([1.3, 2.3, 2.3][: self.nalpha]), np.array([0.3, 0.5, 0.5][: self.nalpha])),
                   zp=(np.zeros(len(self.zp_free)), np.full(len(self.zp_free), 0.05)))
        pri.update(priors or {})
        self.priors = pri
        self.lnmass_sigma = lnmass_sigma
        if mass_prior not in ("fraction", "absolute"):
            raise ValueError("mass_prior must be 'fraction' or 'absolute'")
        if mass_param not in ("log", "softplus"):
            raise ValueError("mass_param must be 'log' or 'softplus'")
        self.mass_prior, self.mass_param, self.soft_stars = mass_prior, mass_param, soft_stars
        if "mass" not in self.start:
            self.start["mass"] = self._equal_share_mass()
        self.ncomp = int(self.start["mass"].shape[0])
        self.lnm0 = jnp.log(self._equal_share_mass())
        self.lnf0 = self.lnm0 - jax.scipy.special.logsumexp(self.lnm0)
        # softplus mass scale: the mass giving ``soft_stars`` expected stars in the Hess grid
        nstar = float(jnp.sum(self.data)) / self.ncomp                    # stars per box at lnm0
        self.lna = self.lnm0 + np.log(soft_stars / max(nstar, 1e-30))
        self._setup_sfh_prior(sfh_prior, components)
        # layout of theta
        sizes = dict(dmod=1, av=1, alpha=self.nalpha, fb=1, zp=len(self.zp_free))
        mn = "lnmass" if self.mass_param == "log" else "spmass"
        self.names = [f"{mn}[{k}]" for k in range(self.ncomp)]
        self.slices, i = {}, self.ncomp
        for f in self.fit:
            self.slices[f] = slice(i, i + sizes[f])
            jj = self.zp_free if f == "zp" else range(sizes[f])
            self.names += [f] if f in ("dmod", "av", "fb") else [f"{f}[{j}]" for j in jj]
            i += sizes[f]
        if self.sfh_free_sigma:
            self.slices["sfh_sigma"] = slice(i, i + 1)
            self.names.append("sfh_lnsigma")
            i += 1
        self.ndim = i

    def _setup_sfh_prior(self, sfh_prior, components):
        """Validate ``sfh_prior`` and build the random-walk difference matrices.

        Sets ``ln_dt`` (ln linear age width per mass, 0 for templates) and the
        ``_rw_D`` / ``_feh_D`` difference operators (None when unused).
        """
        sp = dict(sfh_prior or {})
        unknown = set(sp) - {"order", "sigma", "sigma_scale", "nu", "feh_sigma", "dirichlet_a"}
        if unknown:
            raise ValueError(f"unknown sfh_prior keys {sorted(unknown)}")
        self.sfh_prior = sp
        self.sfh_free_sigma = sp.get("sigma_scale") is not None
        if self.sfh_free_sigma and sp.get("nu") is not None:
            import warnings
            warnings.warn("sfh_prior: Student-t steps with a sampled sigma can collapse sigma to 0 (a funnel: "
                          "seen with nu=1 on every mock); prefer a fixed sigma with nu", stacklevel=3)
        self.dirichlet_a = sp.get("dirichlet_a")
        self._rw_D = self._feh_D = None
        if sp.get("order") is None and sp.get("feh_sigma") is None:
            if self.sfh_free_sigma:
                raise ValueError("sigma_scale needs a random walk (order)")
            return
        if components is None or len(components) > self.ncomp:
            raise ValueError("the random-walk SFH prior needs components=(lo, hi, feh) for the SFH masses")
        # masses past len(components), or with a non-numeric / None entry, are templates
        # (e.g. a foreground): they get no random-walk terms
        def num(c):
            """True if c is a (lo, hi, feh) entry with three finite numbers."""
            try:
                return c is not None and all(np.isfinite(float(x)) for x in c[:3])
            except (TypeError, ValueError):
                return False
        comps = list(components) + [None] * (self.ncomp - len(components))
        sfh = np.array([num(c) for c in comps])
        lo = np.array([float(c[0]) if ok else np.nan for c, ok in zip(comps, sfh)])
        hi = np.array([float(c[1]) if ok else np.nan for c, ok in zip(comps, sfh)])
        fe = np.array([float(c[2]) if ok else np.nan for c, ok in zip(comps, sfh)])
        self.ln_dt = jnp.asarray(np.where(sfh, np.log(np.where(sfh, 10 ** hi - 10 ** lo, 1.0)), 0.0), self.data.dtype)
        rows = []
        order = sp.get("order")
        if order is not None:
            if order not in (1, 2):
                raise ValueError("sfh_prior order must be 1 or 2")
            coef = [-1.0, 1.0] if order == 1 else [1.0, -2.0, 1.0]
            for f in np.unique(fe[sfh]):
                idx = np.where(sfh & (fe == f))[0]
                idx = idx[np.argsort(lo[idx])]
                for k in range(len(idx) - order):
                    r = np.zeros(self.ncomp)
                    r[idx[k:k + order + 1]] = coef
                    rows.append(r)
            self._rw_D = jnp.asarray(np.array(rows), self.data.dtype)
        if sp.get("feh_sigma") is not None:
            rows = []
            for a0 in np.unique(lo[sfh]):
                idx = np.where(sfh & (lo == a0))[0]
                idx = idx[np.argsort(fe[idx])]
                for k in range(len(idx) - 1):
                    r = np.zeros(self.ncomp)
                    r[idx[k]], r[idx[k + 1]] = -1.0, 1.0
                    rows.append(r)
            self._feh_D = jnp.asarray(np.array(rows), self.data.dtype)
        if self.sfh_free_sigma:
            self.start.setdefault("sfh_sigma", jnp.asarray(sp.get("sigma", sp["sigma_scale"]), self.data.dtype))

    def with_model(self, model):
        """Return a copy of this posterior that uses another model.

        Everything else is shared: the data, background, priors, prior
        centers (``lnm0``, ``lnf0``, ``lna``, computed from the original
        model), the SFH prior and the ``theta`` layout.  This is how a
        surrogate replaces the exact model while keeping the posterior
        otherwise identical, so ``theta`` vectors and draws are
        interchangeable between the two.

        Parameters
        ----------
        model : object
            The new model, with the same ``hess`` / ``basis`` interface and
            the same number of components and Hess shape, e.g. a
            :class:`BasisExpansion` surrogate of this posterior's model.

        Returns
        -------
        Posterior
            A shallow copy with ``model`` replaced; attributes other than
            ``model`` are the same objects as in ``self``.

        Examples
        --------
        >>> sur = BasisExpansion(post.model, post.unpack(theta)[0], post.fit)
        >>> post_s = post.with_model(sur)
        """
        import copy
        new = copy.copy(self)
        new.model = model
        return new

    # ------------------------------------------------------------ transforms
    def _equal_share_mass(self):
        """Mass per component giving each an equal share of the observed counts.

        Evaluated with the model basis at ``start``; returns shape ``(ncomp,)``
        in Msun.
        """
        p = dict(self.start, mass=jnp.ones(1))
        B = jax.jit(self.model.basis)(p)
        per = jnp.maximum(B.reshape(B.shape[0], -1).sum(1), 1e-30)
        return jnp.sum(self.data) / B.shape[0] / per

    def to_theta(self, params):
        """Convert physical parameters to the unconstrained vector ``theta``.

        This is the inverse of :meth:`unpack`: masses go to ln mass (or the
        softplus coordinate), ``av`` to inverse softplus, ``fb`` to logit,
        and ``dmod``, ``alpha`` and ``zp`` are copied (only the free
        ``zp_free`` bands).  Use it to build a starting point from a
        dictionary of physical values.

        Parameters
        ----------
        params : dict
            Physical values.  Must contain ``"mass"``, shape ``(ncomp,)``, in
            Msun (strictly positive), and every parameter in ``fit``:
            ``"dmod"`` (mag), ``"av"`` (mag, > 0), ``"alpha"`` (shape
            ``(nalpha,)``), ``"fb"`` (in (0, 1)), ``"zp"`` (shape
            ``(nbands,)``, mag; only the ``zp_free`` entries are used).  If
            the random-walk width is sampled, ``"sfh_sigma"`` may be given
            (default: ``start["sfh_sigma"]``).  Other keys are ignored.

        Returns
        -------
        numpy.ndarray, shape ``(ndim,)``
            The unconstrained vector, float64.

        See Also
        --------
        unpack : The inverse transform.

        Examples
        --------
        >>> theta0 = post.to_theta(dict(post.start, dmod=18.4))
        """
        m = np.asarray(params["mass"], float)
        if self.mass_param == "log":
            th = [np.log(m)]
        else:
            th = [_softplus_inv(m / np.exp(np.asarray(self.lna, float)))]
        for f in self.fit:
            v = np.atleast_1d(np.asarray(params[f], float))
            if f == "zp":
                v = v[self.zp_free]
            th.append(v if f in ("dmod", "alpha", "zp") else _softplus_inv(v) if f == "av" else _logit(v))
        if self.sfh_free_sigma:
            th.append(np.log(np.atleast_1d(np.asarray(params.get("sfh_sigma", self.start["sfh_sigma"]), float))))
        return np.concatenate(th)

    def unpack(self, theta):
        """Convert ``theta`` to physical parameters and the log-Jacobian.

        The returned dictionary is ``start`` with the free parameters
        replaced by their values at ``theta``, so it can be passed directly
        to ``model.hess`` or ``model.basis``.  The log-Jacobian is
        ``ln abs(d physical / d theta)`` summed over the transformed
        coordinates (softplus masses, ``av``, ``fb``, the random-walk width);
        ln mass, ``dmod``, ``alpha`` and ``zp`` contribute nothing.  For
        softplus masses the term is ``d ln m / d v``, so the prior density
        stays defined in ln mass.  The function is pure JAX and can be
        jitted, differentiated and vmapped.

        Parameters
        ----------
        theta : jax.Array, shape ``(ndim,)``
            Unconstrained parameter vector.

        Returns
        -------
        params : dict
            Physical values: everything in ``start``, plus ``"mass"`` (shape
            ``(ncomp,)``, Msun), ``"lnmass"`` (its natural log), each free
            non-linear parameter (``"zp"`` is the full ``(nbands,)`` vector
            with the free bands replaced) and ``"sfh_sigma"`` if sampled.
        logj : jax.Array or float
            The log-Jacobian of the transform, a scalar.

        See Also
        --------
        to_theta : The inverse transform.
        physical : Batched version returning numpy arrays.
        """
        p = dict(self.start)
        u = theta[: self.ncomp]
        if self.mass_param == "log":
            lnm, logj = u, 0.0
        else:
            # m = a softplus(v): linear in v above ~soft_stars expected stars, logarithmic below
            lsp = jnp.where(u < -15.0, u, jnp.log(jax.nn.softplus(jnp.maximum(u, -15.0))))
            lnm = self.lna.astype(u.dtype) + lsp
            logj = jnp.sum(jax.nn.log_sigmoid(u) - lsp)          # d ln m / dv: density stays one in ln m
        p["mass"] = jnp.exp(lnm)
        p["lnmass"] = lnm
        for f, s in self.slices.items():
            u = theta[s]
            if f == "dmod":
                p[f] = u[0]
            elif f == "alpha":
                p[f] = u
            elif f == "zp":
                p[f] = self.start["zp"].astype(u.dtype).at[self.zp_free].set(u)
            elif f == "av":
                p[f] = jax.nn.softplus(u[0])
                logj = logj + jax.nn.log_sigmoid(u[0])          # d softplus / du = sigmoid
            elif f == "fb":
                p[f] = jax.nn.sigmoid(u[0])
                logj = logj + jax.nn.log_sigmoid(u[0]) + jax.nn.log_sigmoid(-u[0])
            elif f == "sfh_sigma":
                p[f] = jnp.exp(u[0])
                logj = logj + u[0]                              # d sigma / d ln sigma
        return p, logj

    def physical(self, theta):
        """Convert a batch of ``theta`` vectors (e.g. posterior draws) to physical values.

        :meth:`unpack` is vmapped over all leading dimensions; only the
        quantities that vary with ``theta`` are returned.

        Parameters
        ----------
        theta : array_like, shape ``(..., ndim)``
            Unconstrained vectors with any number of leading dimensions, e.g.
            ``(nchains, ndraws, ndim)``.

        Returns
        -------
        dict of numpy.ndarray
            ``"mass"`` with shape ``(..., ncomp)`` (Msun), each free
            non-linear parameter (``"dmod"``, ``"av"``, ``"fb"`` with shape
            ``(...)``; ``"alpha"`` ``(..., nalpha)``; ``"zp"`` ``(...,
            nbands)``), and ``"sfh_sigma"`` ``(...)`` if it is sampled.

        Examples
        --------
        >>> phys = post.physical(result.theta)
        >>> phys["mass"].shape          # (nchains, ndraws, ncomp)
        """
        th = jnp.asarray(theta)
        f = jax.vmap(lambda t: self.unpack(t)[0])
        flat = th.reshape(-1, self.ndim)
        out = f(flat)
        return {k: np.asarray(v).reshape(th.shape[:-1] + np.shape(v)[1:]) for k, v in out.items()
                if k == "mass" or k in self.fit or (k == "sfh_sigma" and self.sfh_free_sigma)}

    # ------------------------------------------------------------ densities
    def lnlike(self, params):
        """Poisson log-likelihood relative to the saturated model.

        With expected counts ``m = max(model.hess(params) + bkg, 1e-12)`` and
        observed counts ``d``, this is

            ln L = -sum[(m - d) + d ln(d / m)]

        (the ``d ln(d / m)`` term is 0 where ``d = 0``), which equals minus
        half the Poisson likelihood ratio, -PLR/2, and is always <= 0.
        Subtracting the saturated model (``m = d``) changes ln L only by a
        constant, but keeps its size of order the number of bins rather than
        of order ``sum(d ln m)``: float32 then resolves it to ~1e-3, which
        the NUTS energy checks need.

        Parameters
        ----------
        params : dict
            Physical parameters as returned by :meth:`unpack` (at least what
            ``model.hess`` needs, including ``"mass"``).

        Returns
        -------
        jax.Array
            Scalar log-likelihood.
        """
        m = jnp.maximum(self.model.hess(params) + self.bkg, 1e-12)
        d = self.data
        nlog = jnp.where(d > 0, d * jnp.log(jnp.where(d > 0, d, 1.0) / m), 0.0)
        return -jnp.sum((m - d) + nlog)

    def lnprior(self, params, theta):
        """Log-prior density on the physical parameters (no transform Jacobian).

        The sum of three parts:

        * the mass prior, on ln mass: a Dirichlet(``dirichlet_a``) on the
          mass fractions if set in ``sfh_prior``; otherwise a Gaussian of
          width ``lnmass_sigma`` on the ln fractions around ``lnf0``
          (``mass_prior="fraction"``) or on ln mass around ``lnm0``
          (``"absolute"``);
        * the optional random-walk SFH prior, :meth:`lnprior_sfh`;
        * the Gaussian priors in ``priors`` on the free non-linear parameters
          (for ``zp`` only the ``zp_free`` bands).

        Normalization constants that do not depend on the parameters are
        dropped.

        Parameters
        ----------
        params : dict
            Physical parameters from :meth:`unpack`.  ln mass is taken from
            ``params["lnmass"]`` if present, otherwise from the first
            ``ncomp`` entries of ``theta``.
        theta : jax.Array, shape ``(ndim,)``
            The unconstrained vector; also sets the dtype of the prior
            constants.

        Returns
        -------
        jax.Array
            Scalar log-prior.
        """
        u = params["lnmass"] if "lnmass" in params else theta[: self.ncomp]
        if self.dirichlet_a is not None:
            # Dirichlet(a) on the fractions, flat in ln total: ln p = a sum ln f
            lnf = u - jax.scipy.special.logsumexp(u)
            lp = self.dirichlet_a * jnp.sum(lnf)
        elif self.mass_prior == "fraction":
            lnf = u - jax.scipy.special.logsumexp(u)
            lp = -0.5 * jnp.sum(((lnf - self.lnf0) / self.lnmass_sigma) ** 2)
        else:
            lp = -0.5 * jnp.sum(((u - self.lnm0) / self.lnmass_sigma) ** 2)
        lp = lp + self.lnprior_sfh(params, u)
        for f in self.fit:
            pr = self.priors.get(f)
            if pr is not None:
                mu, sig = (jnp.asarray(x, theta.dtype) for x in pr)
                v = jnp.atleast_1d(params[f])
                v = v[self.zp_free] if f == "zp" else v
                lp = lp - 0.5 * jnp.sum(((v - mu) / sig) ** 2)
        return lp

    def lnprior_sfh(self, params, lnm):
        """Random-walk smoothness prior on ln SFR (see ``sfh_prior``).

        The SFH components are treated as a function ln SFR = ln mass -
        ln(age width in yr) of age at each [Fe/H].  For ``order=1`` each
        step between neighboring age boxes, and for ``order=2`` each second
        difference, gets a Gaussian (or, with ``nu``, Student-t) prior of
        width sigma.  When sigma is sampled the prior also includes its
        half-normal hyperprior of scale ``sigma_scale`` and the ``-n ln
        sigma`` normalization of the n steps (which matters only when sigma
        is free).  With ``feh_sigma`` the steps in ln SFR between neighboring
        [Fe/H] at the same age get a Gaussian prior of that width.
        Templates get no terms.

        Parameters
        ----------
        params : dict
            Physical parameters; ``params["sfh_sigma"]`` is used when the
            width is sampled.
        lnm : jax.Array, shape ``(ncomp,)``
            ln mass per component (Msun).

        Returns
        -------
        jax.Array or float
            Scalar log-prior; 0.0 if no random-walk prior is set.
        """
        lp = 0.0
        if self._rw_D is not None:
            sp = self.sfh_prior
            s = lnm - self.ln_dt
            d = self._rw_D @ s
            if self.sfh_free_sigma:
                sig = params["sfh_sigma"]
                lp = lp - 0.5 * (sig / sp["sigma_scale"]) ** 2          # half-normal hyperprior
            else:
                sig = sp.get("sigma", 1.0)
            r2 = (d / sig) ** 2
            nu = sp.get("nu")
            lp = lp + (-0.5 * jnp.sum(r2) if nu is None else -0.5 * (nu + 1.0) * jnp.sum(jnp.log1p(r2 / nu)))
            lp = lp - d.shape[0] * jnp.log(sig)                           # normalization (matters if sigma is free)
        if self._feh_D is not None:
            d = self._feh_D @ (lnm - self.ln_dt)
            lp = lp - 0.5 * jnp.sum((d / self.sfh_prior["feh_sigma"]) ** 2)
        return lp

    def canonical(self, theta):
        """Map draws to one representative ``theta`` per physical point.

        A hook for parametrizations in which several ``theta`` vectors give
        the same physical parameters; :func:`nuts` applies it to its draws
        before computing diagnostics.  For the current parametrizations the
        mapping is one-to-one, so this is the identity.

        Parameters
        ----------
        theta : numpy.ndarray, shape ``(..., ndim)``
            Unconstrained vectors.

        Returns
        -------
        numpy.ndarray, shape ``(..., ndim)``
            ``theta`` unchanged.
        """
        return theta

    def default_floor(self):
        """Default lower bound on curvature eigenvalues for Laplace and Newton steps.

        Weakly constrained directions can have flat or even negative
        curvature; :func:`laplace` and the Newton polish in :func:`map_fit`
        raise eigenvalues below this floor to it.

        Returns
        -------
        float
            0.1 for ``mass_param="log"`` (a width of ~3 in ln mass, about the
            width of the default ln-mass prior); 1e-4 for ``"softplus"``,
            whose coordinates have widths ~sqrt(stars) for well-measured
            boxes.
        """
        return 0.1 if self.mass_param == "log" else 1e-4

    def logdensity(self, theta, jacobian=True):
        """Log-posterior density at ``theta`` (up to a constant).

        ``lnlike + lnprior`` at the physical parameters of ``theta``, plus
        the log-Jacobian of the transforms when ``jacobian`` is True.  With
        the Jacobian this is the density of ``theta`` itself, which is what a
        sampler such as NUTS must use to sample the right distribution.
        Without it, it is the posterior density of the physical parameters
        evaluated at ``theta``, whose maximum is the usual MAP point.  The
        function is pure JAX (jit/grad/vmap-able).

        Parameters
        ----------
        theta : jax.Array, shape ``(ndim,)``
            Unconstrained parameter vector.
        jacobian : bool, optional
            Include the log-Jacobian of the transforms.  Default True.

        Returns
        -------
        jax.Array
            Scalar log-density, in the dtype of ``theta``.

        Examples
        --------
        >>> import jax
        >>> logp = jax.jit(post.logdensity)
        >>> grad = jax.grad(post.logdensity)(theta)
        """
        p, logj = self.unpack(theta)
        lp = self.lnlike(p) + self.lnprior(p, theta)
        lp = lp + logj if jacobian else lp
        return jnp.asarray(lp, theta.dtype)


# ---------------------------------------------------------------- MAP
def em_masses(post, params, niter=300):
    """Poisson maximum-likelihood masses at fixed non-linear parameters (EM).

    At fixed non-linear parameters the model is linear in the masses,
    ``mu = sum_k mass_k B_k + bkg``, and the multiplicative
    (Richardson-Lucy / expectation-maximization) update

        mass_k <- mass_k * sum_i B_ki d_i / mu_i / sum_i B_ki

    increases the Poisson likelihood at every step and keeps the masses
    positive.  It needs one basis evaluation and is used for the starting
    point of :func:`map_fit` and :func:`fast_fit`.  The priors are not
    included.

    Parameters
    ----------
    post : Posterior
        Supplies the model, the observed counts and the background.
    params : dict
        Physical parameters at which the basis is evaluated (all the
        non-linear parameters the model needs), with the starting masses in
        ``params["mass"]``, shape ``(ncomp,)``, Msun.  They must be positive:
        a mass that starts at 0 stays at 0.
    niter : int, optional
        Number of EM iterations.  Default 300.

    Returns
    -------
    jax.Array, shape ``(ncomp,)``
        The masses in Msun, floored at ``1e-6`` times the largest one so that
        their logarithms stay finite.
    """
    B = jax.jit(post.model.basis)(params).reshape(post.ncomp, -1)
    d = post.data.ravel()
    bk = jnp.broadcast_to(post.bkg, post.data.shape).ravel()
    norm = jnp.maximum(B.sum(1), 1e-30)

    def step(m, _):
        """One multiplicative EM update of the masses."""
        mu = m @ B + bk
        return m * (B @ (d / jnp.maximum(mu, 1e-12))) / norm, None

    m, _ = jax.lax.scan(step, jnp.asarray(params["mass"]), None, length=niter)
    return jnp.maximum(m, 1e-6 * jnp.max(m))


def map_fit(post, theta0=None, maxiter=500, tol=1e-2, em_iter=300, jacobian=False, newton_iter=15,
            curv_floor=None, verbose=False):
    """Find the maximum a-posteriori (MAP) point of a posterior.

    The optimization runs in three stages:

    1. Unless ``theta0`` is given, the masses at ``post.start`` are replaced
       by their Poisson maximum-likelihood values from :func:`em_masses`.
    2. L-BFGS (optax) on ``-post.logdensity``, stopped when ``-lnP`` changed
       by less than ``tol`` for 5 iterations in a row, or after ``maxiter``
       iterations.  A bad line search can throw L-BFGS far out (seen once:
       -lnP 8e16), so the best finite iterate is kept and the loop stops on a
       non-finite value or a rise of more than 1e3.
    3. Damped Fisher-scoring (Gauss-Newton) Newton steps with the
       :func:`curvature` matrix, its eigenvalues floored at ``curv_floor``,
       and a backtracking line search.  These converge in a few iterations
       where L-BFGS crawls (the problem has curvatures from ~0.1 to ~1e6).
       The polish stops when no step length down to 1e-3 lowers ``-lnP``,
       when the predicted decrease is below 1e-2, or when the actual
       decrease is below 1e-3.

    Parameters
    ----------
    post : Posterior
        The posterior to maximize (exact model or surrogate).
    theta0 : array_like, shape ``(ndim,)``, optional
        Starting point in ``theta``.  Default: ``post.start`` with EM masses.
    maxiter : int, optional
        Maximum number of L-BFGS iterations.  Default 500.
    tol : float, optional
        Absolute change in ``-lnP`` below which L-BFGS stops (checked over
        the last 5 iterations, after the first 10).  Default 1e-2.
    em_iter : int, optional
        Number of EM iterations for the starting masses when ``theta0`` is
        None; 0 uses ``post.start["mass"]`` as is.  Default 300.
    jacobian : bool, optional
        Include the transform Jacobian in the objective.  False (default)
        gives the MAP of the physical parameters (the usual meaning); True
        gives the mode of the density in ``theta``.  NUTS can start from
        either.
    newton_iter : int, optional
        Maximum number of Newton steps; 0 skips the polish.  Default 15.
    curv_floor : float, optional
        Lower bound on the curvature eigenvalues in the Newton steps.
        Default ``post.default_floor()``.
    verbose : bool, optional
        Print progress every 20 L-BFGS iterations and at every Newton step.
        Default False.

    Returns
    -------
    theta : jax.Array, shape ``(ndim,)``
        The MAP point, in the dtype of the posterior.
    info : dict
        ``niter`` (L-BFGS iterations), ``newton_iter`` (Newton steps taken),
        ``neg_logpost`` (``-lnP`` at ``theta``), ``grad_norm`` (norm of its
        gradient), ``seconds`` (wall time) and ``history`` (list of ``-lnP``
        values over the iterations).

    Raises
    ------
    ImportError
        If optax is not installed (the ``fit`` extra).

    See Also
    --------
    nuts : Sample the posterior, starting from the MAP point.
    fast_fit : MAP and NUTS on a quadratic surrogate.

    Examples
    --------
    >>> theta, info = map_fit(post)
    >>> params = post.physical(theta)
    """
    import optax
    t0 = time.time()
    curv_floor = post.default_floor() if curv_floor is None else curv_floor
    if theta0 is None:
        p0 = dict(post.start)
        p0["mass"] = em_masses(post, p0, em_iter) if em_iter else p0["mass"]
        theta0 = post.to_theta(p0)
    x = jnp.asarray(theta0, post.data.dtype)
    f = jax.jit(lambda t: -post.logdensity(t, jacobian))
    opt = optax.lbfgs()
    vg = optax.value_and_grad_from_state(f)

    @jax.jit
    def step(x, state):
        """One L-BFGS update; returns the new point, state, and value/gradient at x."""
        v, g = vg(x, state=state)
        u, state = opt.update(g, state, x, value=v, grad=g, value_fn=f)
        return optax.apply_updates(x, u), state, v, g

    state = opt.init(x)
    hist, it = [], 0
    best_x, best_v = x, np.inf
    for it in range(maxiter):
        x_in = x
        x, state, v, g = step(x_in, state)
        v = float(v)                                   # value at x_in
        if verbose and it % 20 == 0:
            print(f"  map iter {it}  -lnP {v:.3f}  |g| {float(jnp.linalg.norm(g)):.3g}", flush=True)
        # a bad line search can throw L-BFGS far out (seen once: -lnP 8e16);
        # keep the best finite iterate and stop on a blow-up
        if not np.isfinite(v) or v > best_v + 1e3:
            if verbose:
                print(f"  map iter {it}: -lnP {v:.3g} blew up, keeping best {best_v:.3f}", flush=True)
            break
        hist.append(v)
        if v < best_v:
            best_x, best_v = x_in, v
        # stop when -lnP changed by < tol (absolute) for 5 iterations in a row
        if it > 10 and max(abs(hist[-k - 1] - hist[-k]) for k in range(1, 6)) < tol:
            break
    fx = float(f(x))
    if np.isfinite(fx) and fx < best_v:
        best_x = x
    x = best_x
    nlbfgs = it + 1
    # damped Fisher-scoring (Gauss-Newton) polish
    gf = jax.jit(jax.grad(f))
    k = -1
    for k in range(newton_iter):
        g = np.asarray(gf(x), np.float64)
        w, V = np.linalg.eigh(curvature(post, x, jacobian))
        w = np.maximum(w, curv_floor)
        stepv = -V @ ((V.T @ g) / w)
        dec = -0.5 * g @ stepv                                         # predicted decrease
        f0, t, ok = float(f(x)), 1.0, False
        while t > 1e-3:
            xn = x + jnp.asarray(t * stepv, x.dtype)
            fn = float(f(xn))
            if np.isfinite(fn) and fn < f0:
                ok = True
                break
            t *= 0.5
        if verbose:
            print(f"  newton {k}  -lnP {f0:.4f} -> {fn:.4f}  predicted decrease {dec:.3g}  t {t:.3g}  ok {ok}", flush=True)
        if not ok:
            break
        x = xn
        hist.append(fn)
        if dec < 1e-2 or f0 - fn < 1e-3:
            break
    g = gf(x)
    info = dict(niter=nlbfgs, newton_iter=k + 1 if newton_iter else 0, neg_logpost=float(f(x)),
                grad_norm=float(jnp.linalg.norm(g)), seconds=time.time() - t0, history=hist)
    return x, info


def hessian(logd, theta):
    """Dense Hessian of a scalar function, one Hessian-vector product at a time.

    The columns are computed with forward-over-reverse Hessian-vector
    products in a ``jax.lax.map`` loop, so memory stays at that of one
    gradient, unlike ``jax.hessian``, which vmaps all tangents at once.  The
    result is symmetrized.

    Parameters
    ----------
    logd : callable
        Scalar function of a ``(ndim,)`` vector, differentiable with JAX
        (e.g. ``post.logdensity``).
    theta : jax.Array, shape ``(ndim,)``
        Point at which to evaluate the Hessian.

    Returns
    -------
    jax.Array, shape ``(ndim, ndim)``
        The symmetric Hessian of ``logd`` (not of ``-logd``).

    See Also
    --------
    curvature : Curvature of -log posterior (uses this for smooth models).
    """
    g = jax.grad(logd)
    hvp = lambda v: jax.jvp(g, (theta,), (v,))[1]
    H = jax.lax.map(hvp, jnp.eye(theta.shape[0], dtype=theta.dtype))
    return 0.5 * (H + H.T)


def fisher(post, theta, jacobian=True):
    """Curvature of -log posterior from the Poisson Fisher information.

    The likelihood part is the expected (Fisher) information
    ``J diag(1/m) J^T``, where ``m`` are the expected counts (model plus
    background) and ``J = d m / d theta`` is computed with one JVP per
    parameter.  The prior part (and the transform Jacobian, if
    ``jacobian``) is added with its exact autodiff Hessian.  Unlike the
    autodiff Hessian of the full posterior, the Fisher form needs only first
    derivatives of the model: the CIC deposition is piecewise linear, so its
    second derivatives are zero almost everywhere.  The likelihood part is
    always positive semi-definite.

    Parameters
    ----------
    post : Posterior
        The posterior.
    theta : array_like, shape ``(ndim,)``
        Point at which to evaluate the curvature.
    jacobian : bool, optional
        Include the Hessian of the log-Jacobian of the transforms.  Default
        True.

    Returns
    -------
    numpy.ndarray, shape ``(ndim, ndim)``
        Symmetric curvature matrix of ``-log posterior``, float64.

    See Also
    --------
    curvature : Chooses between this and the exact Hessian.
    """
    theta = jnp.asarray(theta)

    def model_m(t):
        """Flattened expected counts (model plus background) at theta t."""
        p, _ = post.unpack(t)
        return (post.model.hess(p) + post.bkg).ravel()

    m = jnp.maximum(model_m(theta), 1e-12)
    J = jax.lax.map(lambda v: jax.jvp(model_m, (theta,), (v,))[1], jnp.eye(theta.shape[0], dtype=theta.dtype))
    F = np.asarray((J / m[None]) @ J.T, np.float64)

    def prior_fn(t):
        """Log-prior at theta t, plus the log-Jacobian if requested."""
        p, logj = post.unpack(t)
        lp = post.lnprior(p, t)
        return lp + logj if jacobian else lp

    Hp = np.asarray(jax.hessian(prior_fn)(theta), np.float64)
    C = F - Hp

    return 0.5 * (C + C.T)


def curvature(post, theta, jacobian=True):
    """Curvature matrix of -log posterior at ``theta``.

    For a model flagged ``smooth`` (a :class:`BasisExpansion` surrogate,
    which is a polynomial in the parameters) this is the exact autodiff
    Hessian, from :func:`hessian`.  For any other model it is the Fisher form
    from :func:`fisher`, because the CIC model's second derivatives vanish
    almost everywhere and its autodiff Hessian would miss the curvature.

    Parameters
    ----------
    post : Posterior
        The posterior; ``post.model.smooth`` (default False) selects the
        method.
    theta : array_like, shape ``(ndim,)``
        Point at which to evaluate the curvature.
    jacobian : bool, optional
        Include the transform Jacobian in the log posterior.  Default True.

    Returns
    -------
    numpy.ndarray, shape ``(ndim, ndim)``
        Symmetric curvature matrix (minus the Hessian of the log posterior),
        float64.  It need not be positive definite.
    """
    if getattr(post.model, "smooth", False):
        th = jnp.asarray(theta)
        H = np.asarray(hessian(lambda t: post.logdensity(t, jacobian), th), np.float64)
        return -H
    return fisher(post, theta, jacobian)


def laplace(post, theta, floor=None, jacobian=True):
    """Gaussian (Laplace) approximation of the posterior at ``theta``.

    The covariance is the inverse of the :func:`curvature` matrix,
    ``cov = L L^T = (-H)^-1``, computed through its eigendecomposition with
    eigenvalues below ``floor`` (absolute) raised to it.  The floor matters:
    weakly constrained SFH boxes have flat or even convex ln-mass posteriors
    (upper limits), and the default floor 0.1 (for ln mass) gives them about
    the width of the default ln-mass prior (sigma 3).  ``L`` is used to
    whiten the posterior for NUTS (``theta = theta0 + L z``) and its
    diagonal widths to measure parameter moves in :func:`fast_fit`.

    Parameters
    ----------
    post : Posterior
        The posterior.
    theta : array_like, shape ``(ndim,)``
        Center of the approximation, usually the MAP point.
    floor : float, optional
        Lower bound on the curvature eigenvalues.  Default
        ``post.default_floor()``.
    jacobian : bool, optional
        Include the transform Jacobian in the log posterior.  Default True.

    Returns
    -------
    L : numpy.ndarray, shape ``(ndim, ndim)``
        Square root of the covariance, ``V diag(1 / sqrt(w_floored))`` with
        ``V`` the curvature eigenvectors (not a Cholesky factor).
    cov : numpy.ndarray, shape ``(ndim, ndim)``
        Covariance ``L L^T``.
    eig : numpy.ndarray, shape ``(ndim,)``
        Curvature eigenvalues before flooring (non-positive values flag flat
        or convex directions).

    Examples
    --------
    >>> L, cov, eig = laplace(post, theta)
    >>> sd = np.sqrt(np.diag(cov))
    """
    floor = post.default_floor() if floor is None else floor
    w, V = np.linalg.eigh(curvature(post, theta, jacobian))
    wc = np.maximum(w, floor)
    L = V / np.sqrt(wc)[None, :]
    return L, L @ L.T, w


# ---------------------------------------------------------------- NUTS
@dataclass
class NUTSResult:
    """Posterior draws and diagnostics from :func:`nuts` (or :func:`fast_fit`).

    Parameters
    ----------
    theta : numpy.ndarray, shape ``(nchains, ndraws, ndim)``
        The draws in the unconstrained ``theta`` coordinates (after
        ``Posterior.canonical``).
    names : list of str
        Name of each ``theta`` entry (``Posterior.names``), length ``ndim``.
    samples : dict of numpy.ndarray
        The draws in physical units, from ``Posterior.physical``: ``"mass"``
        with shape ``(nchains, ndraws, ncomp)`` (Msun) and each free
        non-linear parameter with shape ``(nchains, ndraws, ...)``.
    diagnostics : dict, optional
        Sampler diagnostics (default empty).  :func:`nuts` fills in
        ``rhat`` and ``ess`` (lists, one value per ``theta`` entry),
        ``rhat_max``, ``ess_min``, ``ess_per_second`` (minimum ESS per
        second of total wall time), ``divergences`` (total count),
        ``step_size`` (list, one per chain), ``mean_leapfrogs``, ``accept``
        (mean acceptance rate), ``warmup_seconds`` and ``sample_seconds``
        (lists, per chain, or one entry for vmapped chains),
        ``laplace_seconds``, ``laplace`` (preconditioning summary or None)
        and ``logdensity`` (the log-density with Jacobian at each draw,
        shape ``(nchains, ndraws)``).  :func:`fast_fit` adds
        ``"surrogate"`` (the :func:`check_surrogate` result) and ``"fast"``.

    See Also
    --------
    nuts, fast_fit
    """
    theta: np.ndarray                     # (nchains, ndraws, ndim)
    names: list
    samples: dict                         # physical, (nchains, ndraws, ...)
    diagnostics: dict = field(default_factory=dict)

    def summary(self, q=(0.16, 0.5, 0.84)):
        """Quantiles of each physical parameter over all chains and draws.

        Parameters
        ----------
        q : sequence of float, optional
            Quantiles to compute, each in [0, 1].  Default ``(0.16, 0.5,
            0.84)``: the median and the central 68% interval.

        Returns
        -------
        dict of numpy.ndarray
            For each key of ``samples``, an array of shape ``(len(q), ...)``
            (e.g. ``(3, ncomp)`` for ``"mass"``), with the chains pooled.

        Examples
        --------
        >>> lo, med, hi = result.summary()["dmod"]
        """
        out = {}
        for k, v in self.samples.items():
            flat = v.reshape(-1, *v.shape[2:])
            out[k] = np.quantile(flat, q, axis=0)
        return out


def nuts(post, theta0, nchains=4, nwarmup=500, ndraws=1000, seed=0, jitter=0.3,
         dense_mass=False, target_accept=0.9, max_tree_depth=10, precondition="laplace",
         chain_method="sequential", chunk=100, pilot=200, verbose=True):
    """Sample a posterior with the No-U-Turn Sampler (blackjax).

    Each chain runs blackjax's window adaptation (step size and mass matrix)
    for ``nwarmup`` steps and then draws ``ndraws`` samples, independently of
    the other chains.  To make the sampler efficient on a posterior whose
    widths span many orders of magnitude, the sampled variable is by default
    a whitened version of ``theta`` (see ``precondition``).  The draws are
    returned in ``theta`` and in physical units, with split-chain R-hat,
    effective sample sizes and other diagnostics.

    Parameters
    ----------
    post : Posterior
        The posterior to sample (exact model or surrogate).
    theta0 : array_like, shape ``(ndim,)``
        Reference point, normally the MAP from :func:`map_fit`; the chains
        start near it and the Laplace preconditioner is computed there.
    nchains : int, optional
        Number of chains.  Default 4.
    nwarmup : int, optional
        Number of window-adaptation steps per chain.  Default 500.
    ndraws : int, optional
        Number of draws kept per chain.  Default 1000.
    seed : int, optional
        Seed of the JAX random key.  Default 0.
    jitter : float, optional
        Chains start at ``z = jitter * N(0, 1)`` in the whitened
        coordinates, i.e. ``theta0`` plus this fraction of the Laplace widths.
        With ``precondition=None`` it is applied directly in ``theta`` and
        capped at 0.01.  Default 0.3.
    dense_mass : bool, optional
        Adapt a dense mass matrix (in the whitened coordinates) instead of a
        diagonal one.  Default False.
    target_accept : float, optional
        Target acceptance rate of the step-size adaptation, in (0, 1).
        Default 0.9.
    max_tree_depth : int, optional
        Maximum number of trajectory doublings per NUTS step (blackjax
        ``max_num_doublings``).  Default 10.
    precondition : {"laplace", "pilot", None}, optional
        ``"laplace"`` (default): sample ``z`` with ``theta = theta0 + L z``,
        where ``L L^T`` is the Laplace covariance (inverse curvature) at
        ``theta0`` (see :func:`laplace`).  The posterior in ``z`` is then
        close to a unit Gaussian, so a short warmup suffices and trees stay
        shallow; the window adaptation still tunes a mass matrix in ``z``
        for what Laplace misses.  ``"pilot"``: as ``"laplace"``, then a short
        pilot run (``pilot`` warmup steps and ``pilot`` draws per chain); the
        final run whitens with the pilot draws' dense covariance (with mild
        shrinkage toward its diagonal), centered on their mean.  Use it when
        the Laplace curvature is poor (boundary MAPs, skewed mass
        posteriors).  Any other value (None) samples ``theta`` directly.
    chain_method : {"sequential", "vmap"}, optional
        ``"sequential"`` (default) runs the chains one after another (one
        model evaluation in memory at a time); ``"vmap"`` runs them together,
        which is much faster when one log-density evaluation does not fill
        the device (surrogates).  A vmapped step lasts as long as the
        deepest tree among the chains.
    chunk : int, optional
        Number of draws per compiled ``lax.scan`` call; draws are copied to
        host memory between chunks.  Default 100.
    pilot : int, optional
        Warmup steps and draws per chain of the pilot run for
        ``precondition="pilot"``.  Default 200.
    verbose : bool, optional
        Print the preconditioning and per-chain timings, step sizes, mean
        number of leapfrog steps, divergences and acceptance.  Default True.

    Returns
    -------
    NUTSResult
        Draws ``theta`` with shape ``(nchains, ndraws, ndim)``, their
        physical values in ``samples``, and ``diagnostics``.  With
        preconditioning, ``diagnostics["laplace"]`` holds ``sd`` (the
        preconditioner's widths in ``theta``) and either ``eig_min``,
        ``eig_max``, ``n_nonpos`` (curvature eigenvalues, ``"laplace"``) or
        ``pilot`` (its mean leapfrogs and seconds, ``"pilot"``).

    Raises
    ------
    ImportError
        If blackjax is not installed.

    See Also
    --------
    map_fit : The starting point.
    fast_fit : NUTS on a quadratic surrogate of the model.
    NUTSResult : The returned container.

    Notes
    -----
    The sampled density is ``post.logdensity`` (with the transform
    Jacobian); the whitening is linear, so it adds only a constant.  Each
    step on the exact model evaluates the full model; see docs/fitting.md
    for timings.

    Examples
    --------
    >>> theta, info = map_fit(post)
    >>> result = nuts(post, theta, nchains=4, nwarmup=500, ndraws=1000)
    >>> result.diagnostics["rhat_max"], result.diagnostics["ess_min"]
    >>> print(result.summary())
    """
    import blackjax
    logd_theta = jax.jit(post.logdensity)
    key = jax.random.PRNGKey(seed)
    dt = post.data.dtype
    th0 = jnp.asarray(theta0, dt)
    t_lap = time.time()
    if precondition == "pilot":
        pr = nuts(post, theta0, nchains=nchains, nwarmup=pilot, ndraws=pilot, seed=seed + 1000, jitter=jitter,
                  target_accept=target_accept, max_tree_depth=max_tree_depth, precondition="laplace",
                  chain_method=chain_method, chunk=chunk, verbose=verbose)
        X = pr.theta.reshape(-1, post.ndim).astype(np.float64)
        cen = X.mean(0)
        cov = np.cov(X, rowvar=False)
        cov = 0.95 * cov + 0.05 * np.diag(np.diag(cov))                 # mild shrinkage
        L = np.linalg.cholesky(cov + 1e-10 * np.diag(np.diag(cov)))
        th0 = jnp.asarray(cen, dt)
        Lj = jnp.asarray(L, dt)
        logd = jax.jit(lambda z: logd_theta(th0 + Lj @ z))
        to_theta = lambda Z: np.asarray(th0)[None] + Z @ L.T
        lap = dict(pilot=dict(mean_leapfrogs=pr.diagnostics["mean_leapfrogs"],
                              seconds=sum(pr.diagnostics["warmup_seconds"]) + sum(pr.diagnostics["sample_seconds"])),
                   sd=np.sqrt(np.diag(cov)).tolist())
        z0 = jnp.zeros_like(th0)
        if verbose:
            print(f"  pilot: {lap['pilot']['mean_leapfrogs']:.0f} leapfrogs, {lap['pilot']['seconds']:.0f}s; "
                  f"re-whitened with the pilot covariance", flush=True)
    elif precondition == "laplace":
        L, cov, eig = laplace(post, th0)
        Lj = jnp.asarray(L, dt)
        logd = jax.jit(lambda z: logd_theta(th0 + Lj @ z))
        to_theta = lambda Z: np.asarray(th0)[None] + Z @ L.T
        lap = dict(eig_min=float(eig.min()), eig_max=float(eig.max()), n_nonpos=int((eig <= 0).sum()),
                   sd=np.sqrt(np.diag(cov)).tolist())
        if verbose:
            print(f"  laplace: curvature eigenvalues {eig.min():.3g} .. {eig.max():.3g} "
                  f"({lap['n_nonpos']} non-positive) in {time.time() - t_lap:.1f}s", flush=True)
        z0 = jnp.zeros_like(th0)
    else:
        logd, to_theta, lap, z0 = logd_theta, (lambda Z: Z), None, th0
        jitter = min(jitter, 0.01)
    t_lap = time.time() - t_lap

    def run_chain(key):
        """Warm up one chain; return its state, tuned parameters and step function."""
        kj, kw, ks = jax.random.split(key, 3)
        start = z0 + jitter * jax.random.normal(kj, z0.shape)
        warm = blackjax.window_adaptation(blackjax.nuts, logd, is_mass_matrix_diagonal=not dense_mass,
                                          target_acceptance_rate=target_accept, max_num_doublings=max_tree_depth)
        (state, params), winfo = warm.run(kw, start, num_steps=nwarmup)
        params = dict(params, max_num_doublings=max_tree_depth)
        kernel = jax.jit(blackjax.nuts(logd, **params).step)

        def one(state, k):
            """One NUTS step; returns the new state and the per-draw outputs."""
            state, info = kernel(k, state)
            return state, (state.position, state.logdensity, info.is_divergent,
                           info.num_integration_steps, info.acceptance_rate)

        return state, params, winfo, one, ks

    def sample(state, one, ks):
        """Draw ``ndraws`` samples in chunks; return positions, log-densities, divergences, steps, acceptance."""
        outs = []
        keys = jax.random.split(ks, ndraws)
        scan = jax.jit(lambda s, k: jax.lax.scan(one, s, k))
        for i0 in range(0, ndraws, chunk):
            state, o = scan(state, keys[i0:i0 + chunk])
            outs.append(jax.tree_util.tree_map(np.asarray, o))
        return [np.concatenate([o[j] for o in outs]) for j in range(5)]

    keys = jax.random.split(key, nchains)
    res, steps, t_warm, t_samp = [], [], [], []
    if chain_method == "vmap":
        res, steps, t_warm, t_samp = _nuts_vmap(logd, z0, keys, nwarmup, ndraws, jitter, dense_mass,
                                                target_accept, max_tree_depth, chunk, verbose)
    for c in range(nchains if chain_method != "vmap" else 0):
        t0 = time.time()
        state, params, winfo, one, ks = run_chain(keys[c])
        jax.block_until_ready(state.position)
        t1 = time.time()
        out = sample(state, one, ks)
        t2 = time.time()
        t_warm.append(t1 - t0); t_samp.append(t2 - t1)
        res.append(out)
        steps.append(float(params["step_size"]))
        if verbose:
            print(f"  chain {c}: warmup {t1 - t0:.0f}s sample {t2 - t1:.0f}s  step {steps[-1]:.3g}  "
                  f"mean leapfrogs {out[3].mean():.1f}  div {int(out[2].sum())}  accept {out[4].mean():.2f}", flush=True)
    theta = post.canonical(np.stack([to_theta(r[0]) for r in res]))
    nint = np.stack([r[3] for r in res])
    diag = dict(rhat=_rhat(theta).tolist(), ess=_ess(theta).tolist(),
                divergences=int(sum(r[2].sum() for r in res)), step_size=steps,
                mean_leapfrogs=float(nint.mean()), accept=float(np.mean([r[4].mean() for r in res])),
                warmup_seconds=t_warm, sample_seconds=t_samp, laplace_seconds=t_lap, laplace=lap,
                logdensity=np.stack([r[1] for r in res]))
    diag["ess_min"] = float(np.min(diag["ess"]))
    diag["rhat_max"] = float(np.max(diag["rhat"]))
    diag["ess_per_second"] = diag["ess_min"] / float(sum(t_warm) + sum(t_samp) + t_lap)
    return NUTSResult(theta, post.names, post.physical(theta), diag)


# ---------------------------------------------------------------- fast fitting
class BasisExpansion:
    """Quadratic surrogate of a model: its basis expanded to second order.

    Around a point ``x0`` in the free non-linear parameters ``x = (dmod, av,
    alpha..., fb, zp...)``, in physical units, each component's basis
    diagram is approximated by

        B_k(x) ~ B_k(x0) + sum_i J_ki dx_i + 1/2 sum_ij H_kij dx_i dx_j

    and stored as a table of shape ``(features x components, bins)``.  The
    model ``hess = sum_k mass_k B_k`` is then one matrix-vector product,
    microseconds to a millisecond instead of re-depositing millions of
    points, which makes MAP and NUTS on the surrogate cheap.  Because the
    surrogate is a polynomial, its exact autodiff Hessians are meaningful
    (``smooth = True``); it is only accurate near ``x0``, which is why
    :func:`fast_fit` re-expands it as the fit moves and checks it against
    the exact model.

    It is a drop-in replacement for a CMDModel in a :class:`Posterior`:
    ``post.with_model(BasisExpansion(post.model, params0, post.fit))``.

    Parameters
    ----------
    model : object
        The exact model; only ``model.basis(params)`` is used, returning
        shape ``(ncomp, *hess_shape)`` (templates included).
    params0 : dict
        Physical parameters at the expansion point: every non-linear
        parameter the model needs (``"mass"`` is ignored), e.g. from
        ``post.unpack(theta)[0]``.
    fit : sequence of str, optional
        The non-linear parameters to expand in (any of ``NONLIN``; ``NONLIN``
        order is used).  The others are held at their ``params0`` values.
        Default ``FIT_DEFAULT``.
    h : dict, optional
        Finite-difference step per parameter name, in physical units (mag for
        ``dmod``, ``av`` and ``zp``; dimensionless for ``alpha`` and
        ``fb``), overriding ``H_DEFAULT`` = ``dict(dmod=0.01, av=0.01,
        alpha=0.03, fb=0.03, zp=0.01)``.  For ``method="jac"`` it is the
        step of the differences of the tangent.
    second_order : iterable of str, optional
        Parameters that get second-order terms: their diagonal terms and all
        cross terms that involve at least one of them.  An empty tuple gives
        a first-order (linear) expansion.  Default ``NONLIN`` (all).
    method : {"fd", "jac"}, optional
        ``"fd"`` (default): ``J`` and ``H`` from central finite differences
        of the basis over steps ``h``.  ``"jac"`` (any other value): the
        exact tangent (``jax.jacfwd``) for ``J`` and central differences of
        it for ``H`` (slower).
    trim : bool, optional
        Keep only the bins that some component can reach (where any feature
        is above 1e-9 of its maximum); the others are constant zero.  Default
        True.
    zp_free : sequence of int, optional
        Indices of the bands whose zero point is expanded in when ``"zp"`` is
        in ``fit`` (default: all bands); use ``Posterior.zp_free``.
    dtype : jax dtype, optional
        Floating-point type of the table.  Default ``jnp.float32``.

    Attributes
    ----------
    H_DEFAULT : dict
        Default finite-difference steps (class attribute).
    smooth : bool
        True: exact autodiff Hessians of this model are meaningful (see
        :func:`curvature`).
    fit : tuple of str
        Expanded parameters.
    p0 : dict
        The non-mass parameters at the expansion point.
    keys : list of tuple
        ``(name, index)`` of each expansion coordinate (``index`` is None for
        scalar parameters); its length ``n`` is the number of coordinates.
    x0 : jax.Array, shape ``(n,)``
        The expansion point.
    pairs, pair_c : list
        The ``(i, j)`` index pairs (``i <= j``) of the second-order terms and
        their coefficients (0.5 on the diagonal, 1 off it).
    nfeat : int
        Number of features: 1 + n + ``len(pairs)``.
    ncomp, nbins : int
        Number of components and of Hess bins.
    shape : tuple
        Shape of one Hess diagram.
    active : jax.Array of int32
        Indices of the kept (flattened) bins; ``nactive`` is their number.
    C2 : jax.Array, shape ``(nfeat * ncomp, nactive)``
        The coefficient table.
    build_seconds : float
        Wall time spent building the expansion.

    See Also
    --------
    fast_fit : The fitter built on this surrogate.
    check_surrogate : Compare a surrogate posterior with the exact one.

    Notes
    -----
    The CIC deposition is piecewise linear, so its autodiff second
    derivatives are zero almost everywhere.  The default ``method="fd"``
    instead takes the slope and curvature of the model on the scale the
    posterior explores (steps ``h``, by default 0.01 mag in ``dmod`` and
    ``av``), from 1 + 2n + n(n-1) basis evaluations when every pair has a
    second-order term (31 for 5 parameters), or 1 + 2n for a first-order
    expansion.

    Examples
    --------
    >>> p0, _ = post.unpack(theta)
    >>> sur = BasisExpansion(post.model, p0, post.fit, zp_free=post.zp_free)
    >>> post_s = post.with_model(sur)
    >>> theta_s, info = map_fit(post_s, theta)
    """
    H_DEFAULT = dict(dmod=0.01, av=0.01, alpha=0.03, fb=0.03, zp=0.01)
    smooth = True                 # exact autodiff Hessians are meaningful (see curvature())

    def __init__(self, model, params0, fit=FIT_DEFAULT, h=None, second_order=NONLIN, method="fd", trim=True,
                 zp_free=None, dtype=jnp.float32):
        t0 = time.time()
        self.fit = tuple(f for f in NONLIN if f in fit)
        self.p0 = {k: jnp.asarray(v, dtype) for k, v in params0.items() if k != "mass"}
        hh = dict(self.H_DEFAULT, **(h or {}))
        self.keys = []
        for f in self.fit:
            n = int(np.size(self.p0[f]))
            if f == "zp":
                self.keys += [(f, int(j)) for j in (range(n) if zp_free is None else zp_free)]
            else:
                self.keys += [(f, j) for j in range(n)] if f == "alpha" else [(f, None)]
        n = len(self.keys)
        self.x0 = self._x(self.p0)
        so = [i for i, (f, _) in enumerate(self.keys) if f in second_order]
        hv = jnp.asarray([hh[f] for f, _ in self.keys], dtype)
        E = jnp.eye(n, dtype=dtype) * hv[None]                            # rows: h_i e_i
        self.pairs, self.pair_c = [], []
        if method == "fd":
            # finite differences of the basis itself: secant slopes and curvatures on the
            # scale h, 1 + 2n + 2 per off-diagonal pair evaluations (31 for 5 parameters)
            pts = [self.x0] + [self.x0 + E[i] for i in range(n)] + [self.x0 - E[i] for i in range(n)]
            offd = [(i, j) for i in range(n) for j in range(i + 1, n) if i in so or j in so]
            for i, j in offd:
                pts += [self.x0 + E[i] + E[j], self.x0 - E[i] - E[j]]
            ev = jax.jit(lambda X: jax.lax.map(lambda x: model.basis(self._params(x)), X))(jnp.stack(pts))
            K, self.shape = ev.shape[1], ev.shape[2:]
            ev = ev.reshape(ev.shape[0], K, -1)
            B0, Bp, Bm = ev[0], ev[1:n + 1], ev[n + 1:2 * n + 1]
            feats = [B0] + [(Bp[i] - Bm[i]) / (2 * hv[i]) for i in range(n)]
            for i in range(n):
                for j in range(i, n):
                    if i == j and i in so:
                        h2 = (Bp[i] - 2 * B0 + Bm[i]) / hv[i] ** 2
                    elif i != j and (i, j) in offd:
                        k = 2 * n + 1 + 2 * offd.index((i, j))
                        h2 = (ev[k] + ev[k + 1] - Bp[i] - Bm[i] - Bp[j] - Bm[j] + 2 * B0) / (2 * hv[i] * hv[j])
                    else:
                        continue
                    feats.append(h2)
                    self.pairs.append((i, j))
                    self.pair_c.append(0.5 if i == j else 1.0)
        else:
            # exact tangent J (jacfwd) and central differences of J for the curvature
            B0 = jax.jit(model.basis)(self._params(self.x0))
            K, self.shape = B0.shape[0], B0.shape[1:]
            bfun = lambda x: model.basis(self._params(x)).reshape(K, -1)
            jac = jax.jit(jax.jacfwd(bfun))
            J0 = jac(self.x0)                                              # (K, Nb, n)
            D = {i: (jac(self.x0 + E[i]) - jac(self.x0 - E[i])) / (2 * hv[i]) for i in so}
            feats = [B0.reshape(K, -1)] + [J0[..., i] for i in range(n)]
            for i in range(n):
                for j in range(i, n):
                    terms = [D[a][..., b] for a, b in ((i, j), (j, i)) if a in D]
                    if not terms:
                        continue
                    feats.append(sum(terms) / len(terms))
                    self.pairs.append((i, j))
                    self.pair_c.append(0.5 if i == j else 1.0)
        C = jnp.stack(feats).astype(dtype)                                 # (F, K, Nb)
        self.nfeat = C.shape[0]
        self.ncomp = K
        self.nbins = C.shape[-1]
        # bins no component can reach contribute a constant: keep only the others
        # (per feature: curvature features are ~B/h^2, far larger than B itself)
        amax = jnp.max(jnp.abs(C), axis=1)                                # (F, Nb)
        keep = jnp.any(amax > 1e-9 * jnp.max(amax, axis=1, keepdims=True), axis=0)
        act = np.flatnonzero(np.asarray(keep)) if trim else np.arange(self.nbins)
        self.active = jnp.asarray(act, jnp.int32)
        self.nactive = len(act)
        self.C2 = C.reshape(-1, self.nbins)[:, self.active]                # (F*K, Nactive)
        self._pi = jnp.asarray([p[0] for p in self.pairs], jnp.int32)
        self._pj = jnp.asarray([p[1] for p in self.pairs], jnp.int32)
        self._pc = jnp.asarray(self.pair_c, dtype)
        jax.block_until_ready(self.C2)
        self.build_seconds = time.time() - t0

    def _x(self, params):
        """Expansion coordinates ``(n,)`` of a physical parameter dict, in ``keys`` order."""
        return jnp.stack([jnp.asarray(params[f])[j] if j is not None else jnp.asarray(params[f]).reshape(())
                          for f, j in self.keys])

    def _params(self, x):
        """Physical parameter dict at coordinates ``x`` (``p0`` with the expanded entries replaced)."""
        p = dict(self.p0)
        for i, (f, j) in enumerate(self.keys):
            p[f] = p[f].at[j].set(x[i]) if j is not None else x[i]
        return p

    def features(self, params):
        """Feature vector of the expansion at ``params``.

        With ``dx = x - x0`` the features are ``[1, dx_1 ... dx_n, c_p dx_i
        dx_j for each pair p = (i, j)]``, with ``c_p`` from ``pair_c``; the
        surrogate basis is this vector times the coefficient table.

        Parameters
        ----------
        params : dict
            Physical parameters; the expanded ones are read (``"mass"`` and
            others are ignored).

        Returns
        -------
        jax.Array, shape ``(nfeat,)``
            The features, in the dtype of the table.
        """
        d = self._x(params).astype(self.C2.dtype) - self.x0
        return jnp.concatenate([jnp.ones(1, d.dtype), d, self._pc * d[self._pi] * d[self._pj]])

    def basis(self, params):
        """Surrogate basis: one Hess diagram per unit mass for each component.

        Parameters
        ----------
        params : dict
            Physical parameters (masses are not needed).

        Returns
        -------
        jax.Array, shape ``(ncomp, *shape)``
            The expanded basis diagrams; bins dropped by ``trim`` are 0.
        """
        phi = self.features(params)
        b = (phi @ self.C2.reshape(self.nfeat, -1)).reshape(self.ncomp, -1)
        out = jnp.zeros((self.ncomp, self.nbins), b.dtype).at[:, self.active].set(b)
        return out.reshape((self.ncomp,) + tuple(self.shape))

    def hess(self, params):
        """Surrogate expected Hess diagram, ``sum_k mass_k B_k(x)``.

        Computed as a single product of the mass-weighted features with the
        coefficient table.

        Parameters
        ----------
        params : dict
            Physical parameters, including ``"mass"``, shape ``(ncomp,)``, in
            Msun.

        Returns
        -------
        jax.Array, shape ``shape``
            Expected counts per bin (without background).
        """
        phi = self.features(params)
        w = (phi[:, None] * jnp.asarray(params["mass"], phi.dtype)[None]).ravel()
        out = jnp.zeros(self.nbins, w.dtype).at[self.active].set(w @ self.C2)
        return out.reshape(self.shape)


def check_surrogate(post, post_s, theta, ncheck=100, seed=0, npull=5):
    """Check a surrogate posterior against the exact one at posterior draws.

    At ``ncheck`` draws picked at random (without replacement) from
    ``theta``, both log-densities are evaluated.  The importance weights
    ``w = p_exact / p_surrogate`` give the effective sample fraction
    ``(sum w)**2 / (n sum w**2)``: 1 means the surrogate draws are as good
    as exact ones, and small values mean the surrogate posterior is off.
    At the first ``npull`` of those draws the Hess diagrams are also
    compared bin by bin through the pulls
    ``abs(hess_exact - hess_surrogate) / sqrt(model)``, with ``model`` the
    exact expected counts plus background (floored at 1e-3).

    Parameters
    ----------
    post : Posterior
        Posterior with the exact model.
    post_s : Posterior
        The surrogate posterior, with the same ``theta`` layout (e.g.
        ``post.with_model(BasisExpansion(...))``).
    theta : array_like, shape ``(..., ndim)``
        Draws, e.g. ``NUTSResult.theta`` with shape ``(nchains, ndraws,
        ndim)``.
    ncheck : int, optional
        Number of draws at which to compare the log-densities (capped at the
        number of draws).  Default 100.
    seed : int, optional
        Seed for picking the draws.  Default 0.
    npull : int, optional
        Number of those draws at which to compute the pulls.  Default 5.

    Returns
    -------
    dict
        ``n`` (draws used), ``ess_frac`` (importance effective sample
        fraction), ``dlnp_mean``, ``dlnp_sd`` and ``dlnp_range`` (mean,
        standard deviation and ``[min, max]`` of ln p_exact - ln
        p_surrogate), ``max_pull`` and ``rms_pull`` (over all bins of the
        pull draws), and ``seconds`` (wall time).

    Examples
    --------
    >>> chk = check_surrogate(post, post_s, result.theta)
    >>> chk["ess_frac"], chk["max_pull"]
    """
    t0 = time.time()
    flat = np.asarray(theta).reshape(-1, post.ndim)
    rng = np.random.default_rng(seed)
    T = jnp.asarray(flat[rng.choice(len(flat), min(ncheck, len(flat)), replace=False)], post.data.dtype)
    fe, fs = jax.jit(post.logdensity), jax.jit(post_s.logdensity)
    le = np.array([float(fe(t)) for t in T])
    ls = np.array([float(fs(t)) for t in T])
    d = le - ls
    w = np.exp(d - d.max())
    he, hs = jax.jit(lambda t: post.model.hess(post.unpack(t)[0])), jax.jit(lambda t: post_s.model.hess(post.unpack(t)[0]))
    pulls = []
    for t in T[:npull]:
        e, s_ = np.asarray(he(t)), np.asarray(hs(t))
        pulls.append(np.abs(e - s_) / np.sqrt(np.maximum(e + np.asarray(post.bkg), 1e-3)))
    pulls = np.array(pulls)
    return dict(n=len(T), ess_frac=float(w.sum() ** 2 / (len(w) * (w ** 2).sum())),
                dlnp_mean=float(d.mean()), dlnp_sd=float(d.std()), dlnp_range=[float(d.min()), float(d.max())],
                max_pull=float(pulls.max()), rms_pull=float(np.sqrt((pulls ** 2).mean())),
                seconds=time.time() - t0)


def fast_fit(post, nrefresh=8, conv=0.2, linear_until=3.0, trust=2.0, h=None, second_order=NONLIN, nchains=4, nwarmup=300, ndraws=500,
             seed=0, ncheck=100, min_ess_frac=0.5, chain_method="vmap", map_kw=None, verbose=True, **nuts_kw):
    """Fit a posterior quickly: MAP and NUTS on a :class:`BasisExpansion` surrogate.

    Every evaluation of the exact CMD model re-deposits millions of points,
    which makes :func:`map_fit` plus :func:`nuts` on it slow.  ``fast_fit``
    instead works on a quadratic surrogate of ``post.model`` that is
    re-expanded as the fit moves, and checks the final draws against the
    exact model:

    1. EM masses at the start (one exact basis evaluation).
    2. Repeat: expand the basis at the current point, MAP on the surrogate
       (cheap), until the non-linear parameters move by less than ``conv``
       Laplace sigmas (a Gauss-Newton-like outer loop; 3-5 rounds).  Rounds
       use a first-order expansion (11 basis evaluations instead of 31 for
       5 parameters) until the move drops below ``linear_until`` sigmas;
       once a round is quadratic, all later rounds are.  First-order rounds
       difference over wider steps (``h`` times ``clip(move / 4, 1, 8)``):
       far from the optimum this is a secant over the range still to move
       (the default ``h`` is ~4 posterior sigmas in ``dmod``).  A trust
       region limits each move (see ``trust``); a clipped move re-solves the
       masses with EM on the exact basis.  The last allowed round is always
       quadratic.
    3. NUTS on the surrogate posterior (Laplace-preconditioned, vmapped
       chains by default).
    4. Check against the exact model at ``ncheck`` draws
       (:func:`check_surrogate`); if the importance effective sample fraction
       is below ``min_ess_frac``, re-expand at the posterior mean and sample
       again (once, from the same MAP point, with ``seed + 1``).

    Parameters
    ----------
    post : Posterior
        Posterior with the exact model.  At least one non-linear parameter
        must be free.
    nrefresh : int, optional
        Maximum number of expansion + MAP rounds.  Default 8.
    conv : float, optional
        Convergence threshold: the largest move of a non-mass parameter in a
        quadratic, unclipped round, in units of its Laplace sigma.  Default
        0.2.
    linear_until : float, optional
        Use first-order expansions until the largest move drops below this
        many sigmas.  Default 3.0.
    trust : float, optional
        Trust-region size.  The expansion is only good to about ``trust``
        steps ``h`` from its center; if the surrogate's optimum moves a
        parameter further than that and also further than ``trust``
        posterior sigmas (weakly constrained parameters such as alpha_0 may
        move freely), the whole move is scaled down uniformly until no
        parameter exceeds both limits.  The sigma limit is halved after a
        round with a non-finite result.  Default 2.0.
    h : dict, optional
        Finite-difference steps overriding ``BasisExpansion.H_DEFAULT``
        (physical units: mag for ``dmod``, ``av``, ``zp``).
    second_order : iterable of str, optional
        Parameters with second-order terms in the quadratic rounds (see
        :class:`BasisExpansion`).  Default ``NONLIN`` (all).
    nchains, nwarmup, ndraws : int, optional
        NUTS chains, warmup steps and draws per chain.  Defaults 4, 300, 500.
    seed : int, optional
        Seed for NUTS and for picking the check draws.  Default 0.
    ncheck : int, optional
        Number of draws for the exact-model check; 0 or None skips it (then
        ``info["ok"]`` is False).  Default 100.
    min_ess_frac : float, optional
        Minimum importance effective sample fraction for the check to pass.
        Default 0.5.
    chain_method : {"vmap", "sequential"}, optional
        How :func:`nuts` runs the chains.  Default ``"vmap"`` (fast for a
        surrogate).
    map_kw : dict, optional
        Extra keyword arguments of :func:`map_fit` for the surrogate MAP
        rounds, updating the defaults ``dict(maxiter=30, newton_iter=30)``
        (the surrogate's exact Hessian is cheap: a few L-BFGS steps, then
        Newton).
    verbose : bool, optional
        Print the progress of each round, the sampling and the check.
        Default True.
    **nuts_kw
        Further keyword arguments passed to :func:`nuts` (e.g.
        ``precondition``, ``target_accept``).

    Returns
    -------
    result : NUTSResult
        The draws from the (final) surrogate posterior.
        ``result.diagnostics["surrogate"]`` holds the exact-model check (or
        None) and ``result.diagnostics["fast"]`` a copy of ``info`` without
        ``"post"``.
    info : dict
        ``rounds`` (one dict per completed round: ``quadratic``, ``hscale``,
        ``clipped``, ``build_seconds``, ``map_seconds``, ``map_iter``,
        ``dz_max``, ``neg_logpost``), ``map_seconds`` (time to the end of the
        outer loop), ``total_seconds``, ``refreshed`` (whether the
        re-expansion at the posterior mean was needed), ``converged``,
        ``ok``, ``nfeat`` (features of the final surrogate), ``theta_map``
        (the final MAP point, list) and ``post`` (the final surrogate
        posterior).  ``ok`` is False when the outer loop did not converge or
        the check still fails after the refresh: then use :func:`map_fit` and
        :func:`nuts` on the exact model.

    See Also
    --------
    BasisExpansion : The surrogate.
    check_surrogate : The exact-model check.
    map_fit, nuts : The exact-model alternative.

    Notes
    -----
    The draws come from the surrogate posterior; the check measures how
    close it is to the exact one.  The methods and their validation on mock
    data are described in docs/fitting.md.

    Examples
    --------
    >>> result, info = fast_fit(post)
    >>> if not info["ok"]:
    ...     theta, _ = map_fit(post)
    ...     result = nuts(post, theta)
    >>> result.diagnostics["surrogate"]["ess_frac"]
    """
    t0 = time.time()
    p = dict(post.start)
    p["mass"] = em_masses(post, p)
    theta = jnp.asarray(post.to_theta(p), post.data.dtype)
    nl = slice(post.ncomp, post.ndim)                  # all non-mass parameters (incl. SFH hyperparameters)
    nlm = slice(post.ncomp, post.ncomp + sum(post.slices[f].stop - post.slices[f].start for f in post.fit))   # model ones
    rounds = []

    h0 = dict(BasisExpansion.H_DEFAULT, **(h or {}))

    def expand(th, so=second_order, hscale=1.0):
        """Build a surrogate at theta th (steps scaled by hscale); return it and its posterior."""
        pn, _ = post.unpack(th)
        sur = BasisExpansion(post.model, pn, post.fit, h={k: v * hscale for k, v in h0.items()}, second_order=so,
                             zp_free=post.zp_free)
        return sur, post.with_model(sur)

    last, sticky, tr = np.inf, False, trust
    converged = False
    for r in range(nrefresh):
        quad = sticky or last < linear_until or r == nrefresh - 1
        sticky = sticky or quad                       # once quadratic, stay quadratic
        # far from the optimum, difference over wider steps (secant over the range still to move;
        # the default h is ~4 posterior sigmas in dmod)
        hs = 1.0 if quad else float(np.clip(last / 4.0, 1.0, 8.0))
        sur, ps = expand(theta, second_order if quad else (), hs)
        # the surrogate's exact Hessian is cheap: a few L-BFGS steps, then Newton
        th_new, minfo = map_fit(ps, theta, **dict(dict(maxiter=30, newton_iter=30), **(map_kw or {})))
        # trust region: the expansion is only good to ~2 steps h from its center; if the
        # surrogate's optimum is further (and further than 2 posterior sigmas: weakly
        # constrained parameters such as alpha_0 may move freely), go part of the way
        # and re-solve the masses (EM)
        x_old, x_new = sur._x(post.unpack(theta)[0]), sur._x(post.unpack(th_new)[0])
        hvec = np.array([h0[f] * hs for f, _ in sur.keys])
        _, cov, _ = laplace(ps, th_new)
        dz0 = np.abs(np.asarray(th_new - theta))[nlm] / np.sqrt(np.diag(cov))[nlm]
        rx = np.abs(np.asarray(x_new - x_old)) / (trust * hvec)
        ratio = float(np.max(np.minimum(rx, dz0 / tr)))
        clipped = ratio > 1.0
        if clipped:
            pn, _ = post.unpack(th_new)
            for i, (f, j) in enumerate(sur.keys):
                xi = float(x_old[i] + (x_new[i] - x_old[i]) / ratio)
                pn[f] = pn[f].at[j].set(xi) if j is not None else jnp.asarray(xi, pn[f].dtype)
            pn["mass"] = em_masses(post, pn, 100)          # exact basis: non-negative
            th_new = jnp.asarray(post.to_theta({k: np.asarray(v) for k, v in pn.items() if k != "lnmass"}),
                                 post.data.dtype)
        if not np.all(np.isfinite(np.asarray(th_new))):
            # a failed round: keep the previous point and shrink the trust region
            if verbose:
                print(f"  fast round {r}: non-finite result, keeping the previous point", flush=True)
            tr *= 0.5
            last = 2.0 * linear_until
            continue
        _, cov, _ = laplace(ps, th_new)
        sd = np.sqrt(np.diag(cov))
        dz = np.abs(np.asarray(th_new - theta))[nl] / sd[nl]
        rounds.append(dict(quadratic=bool(quad), hscale=hs, clipped=bool(clipped), build_seconds=sur.build_seconds, map_seconds=minfo["seconds"],
                           map_iter=minfo["niter"], dz_max=float(dz.max()), neg_logpost=minfo["neg_logpost"]))
        if verbose:
            print(f"  fast round {r} ({'quad' if quad else 'lin'}, h x{hs:.1f}): build {sur.build_seconds:.1f}s  map {minfo['seconds']:.1f}s "
                  f"({minfo['niter']} it)  max move {dz.max():.2f} sd" + ("  (trust-clipped)" if clipped else ""), flush=True)
        theta = th_new
        last = float(dz.max())
        if quad and last < conv and not clipped:
            converged = True
            break
    t_map = time.time() - t0
    res = nuts(ps, theta, nchains=nchains, nwarmup=nwarmup, ndraws=ndraws, seed=seed,
               chain_method=chain_method, verbose=verbose, **nuts_kw)
    chk = check_surrogate(post, ps, res.theta, ncheck, seed) if ncheck else None
    refreshed = False
    if chk is not None and chk["ess_frac"] < min_ess_frac:
        if verbose:
            print(f"  surrogate check: ess_frac {chk['ess_frac']:.2f} < {min_ess_frac}; re-expanding at the posterior mean", flush=True)
        mean = jnp.asarray(res.theta.reshape(-1, post.ndim).mean(0), post.data.dtype)   # canonical draws
        sur, ps = expand(mean)
        res = nuts(ps, theta, nchains=nchains, nwarmup=nwarmup, ndraws=ndraws, seed=seed + 1,
                   chain_method=chain_method, verbose=verbose, **nuts_kw)
        chk = check_surrogate(post, ps, res.theta, ncheck, seed)
        refreshed = True
    ok = bool(converged and chk is not None and np.isfinite(chk["ess_frac"]) and chk["ess_frac"] >= min_ess_frac)
    info = dict(rounds=rounds, map_seconds=t_map, total_seconds=time.time() - t0, refreshed=refreshed,
                converged=converged, ok=ok,
                nfeat=sur.nfeat, theta_map=np.asarray(theta).tolist())
    res.diagnostics["surrogate"] = chk
    res.diagnostics["fast"] = dict(info)
    info["post"] = ps                                   # the surrogate posterior (not in diagnostics)
    if verbose and chk:
        print(f"  surrogate check: ess_frac {chk['ess_frac']:.3f}  dlnP sd {chk['dlnp_sd']:.3f}  "
              f"max pull {chk['max_pull']:.3f}  ({chk['seconds']:.1f}s)   total {info['total_seconds']:.1f}s", flush=True)
    return res, info


def _nuts_vmap(logd, z0, keys, nwarmup, ndraws, jitter, dense_mass, target_accept, max_tree_depth,
               chunk, verbose):
    """Run all NUTS chains at once, vmapped (backend of ``nuts(chain_method="vmap")``).

    Window adaptation and NUTS steps are vmapped over chains (each chain
    keeps its own step size and mass matrix).  A vmapped NUTS step lasts as
    long as the deepest tree among the chains.  Returns ``(res, steps,
    warmup_seconds, sample_seconds)``: per-chain output lists (positions,
    log-densities, divergences, integration steps, acceptance), step sizes,
    and one-element timing lists.
    """
    import blackjax
    from blackjax.mcmc import nuts as _nuts
    nch = keys.shape[0]
    kk = jax.vmap(lambda k: jax.random.split(k, 3))(keys)
    starts = z0[None] + jitter * jax.vmap(lambda k: jax.random.normal(k, z0.shape, z0.dtype))(kk[:, 0])
    warm = blackjax.window_adaptation(blackjax.nuts, logd, is_mass_matrix_diagonal=not dense_mass,
                                      target_acceptance_rate=target_accept, max_num_doublings=max_tree_depth)
    t0 = time.time()
    (states, params), _ = jax.jit(jax.vmap(lambda k, x: warm.run(k, x, num_steps=nwarmup)))(kk[:, 1], starts)
    jax.block_until_ready(states.position)
    t1 = time.time()
    kernel = _nuts.build_kernel()
    step_size, imm = params["step_size"], params["inverse_mass_matrix"]

    def one(states, k):
        """One vmapped NUTS step of all chains; returns the states and per-draw outputs."""
        ks = jax.random.split(k, nch)
        states, info = jax.vmap(lambda k_, s_, e_, m_: kernel(k_, s_, logd, e_, m_, max_num_doublings=max_tree_depth))(
            ks, states, step_size, imm)
        return states, (states.position, states.logdensity, info.is_divergent,
                        info.num_integration_steps, info.acceptance_rate)

    scan = jax.jit(lambda s, k: jax.lax.scan(one, s, k))
    keys_s = jax.random.split(kk[0, 2], ndraws)
    outs = []
    for i0 in range(0, ndraws, chunk):
        states, o = scan(states, keys_s[i0:i0 + chunk])
        outs.append(jax.tree_util.tree_map(np.asarray, o))
    t2 = time.time()
    cat = [np.concatenate([o[j] for o in outs]) for j in range(5)]       # (ndraws, nch, ...)
    res = [[c_[:, c] for c_ in cat] for c in range(nch)]
    steps = [float(x) for x in np.asarray(step_size)]
    if verbose:
        for c in range(nch):
            r = res[c]
            print(f"  chain {c} (vmap): step {steps[c]:.3g}  mean leapfrogs {r[3].mean():.1f}  "
                  f"div {int(r[2].sum())}  accept {r[4].mean():.2f}", flush=True)
        print(f"  vmap chains: warmup {t1 - t0:.1f}s  sample {t2 - t1:.1f}s", flush=True)
    return res, steps, [t1 - t0], [t2 - t1]


# ---------------------------------------------------------------- diagnostics
def _rhat(x):
    """Split-chain R-hat per dimension; x (nchains, ndraws, ndim)."""
    c, n, d = x.shape
    h = n // 2
    s = np.concatenate([x[:, :h], x[:, h:2 * h]], 0)
    m, n2 = s.shape[0], s.shape[1]
    means = s.mean(1)
    W = s.var(1, ddof=1).mean(0)
    B = n2 * means.var(0, ddof=1)
    var = (n2 - 1) / n2 * W + B / n2
    return np.sqrt(var / np.maximum(W, 1e-300))


def _ess(x):
    """Bulk effective sample size per dimension (Geyer initial monotone sequence)."""
    c, n, d = x.shape
    xc = x - x.mean(1, keepdims=True)
    f = np.fft.rfft(xc, n=2 * n, axis=1)
    acov = np.fft.irfft(f * np.conj(f), axis=1)[:, :n] / n
    W = x.var(1, ddof=1).mean(0)
    var = (n - 1) / n * W + x.mean(1).var(0, ddof=1) if c > 1 else W
    rho = 1 - (W - acov.mean(0)) / np.maximum(var, 1e-300)
    rho[0] = 1.0
    ess = np.empty(d)
    for j in range(d):
        r = rho[:, j]
        s, prev = 0.0, np.inf
        for t in range(0, n - 1, 2):
            p = r[t] + r[t + 1]
            if p < 0:
                break
            p = min(p, prev)
            s += p
            prev = p
        ess[j] = c * n / max(2 * s - 1, 1e-12)
    return ess
