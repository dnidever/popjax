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
prior centres it biased alpha_1 and the total mass high by ~10% in the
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
    y = np.asarray(y, float)
    return np.where(y > 20, y, np.log(np.expm1(np.clip(y, 1e-12, 20.0))))


def _logit(p):
    p = np.asarray(p, float)
    return np.log(p) - np.log1p(-p)


class Posterior:
    """Log-posterior of a CMD model given an observed Hess diagram.

    model   anything with ``hess(params)`` and ``basis(params)`` (CMDModel)
    data    observed Hess counts, same shape as ``model.hess``
    start   dict of starting / fixed values for dmod, av, alpha, fb and
            optionally mass (ncomp,).  Parameters not in ``fit`` are held
            fixed at these values.
    fit     which non-linear parameters are free (masses always are); add
            "zp" to fit photometric zero points (needs start["zp"], one per
            band in the model's band order, (blue, red) for CMDModel)
    zp_free indices of the bands whose zero point is free (default all);
            e.g. (0,) frees the blue band only, since dmod already shifts
            both.  Default prior N(0, 0.05 mag) per free band.
    priors  dict name -> (mu, sigma) Gaussian priors; for alpha, arrays.
            None = flat (on the physical value).
    sfh_prior  optional extra prior on the SFH (opt-in; default None keeps the
            ln-fraction prior alone).  A dict with any of
              order       1 or 2: random walk of that order on ln SFR
                          (ln mass - ln linear age width) along log age,
                          separately for each [Fe/H]
              sigma       its step width, fixed (default 1.0); or
              sigma_scale sample sigma instead, half-normal prior of this
                          scale (theta gains "sfh_lnsigma")
              nu          Student-t steps with nu degrees of freedom instead
                          of Gaussian (heavy tails let bursts through)
              feh_sigma   also a Gaussian step of this width in ln SFR
                          between neighbouring [Fe/H] at the same age
              dirichlet_a replace the Gaussian ln-fraction prior with
                          Dirichlet(a) on the fractions: ln p = a sum ln f.
                          a < 1 lets boxes be effectively empty.
    components  list of (log age lo, log age hi, [Fe/H]) per SFH mass, needed
            for the random walk (CMDModel's ``components``).  Masses past the
            end of the list, or whose entry is None / non-numeric, are
            templates (e.g. a foreground): no random-walk terms, only the
            fraction (or Dirichlet) prior shared by all masses.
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
        """The same posterior (data, priors, prior centres, layout) with another
        model, e.g. a BasisExpansion surrogate of this one."""
        import copy
        new = copy.copy(self)
        new.model = model
        return new

    # ------------------------------------------------------------ transforms
    def _equal_share_mass(self):
        """Mass per component giving each an equal share of the observed counts."""
        p = dict(self.start, mass=jnp.ones(1))
        B = jax.jit(self.model.basis)(p)
        per = jnp.maximum(B.reshape(B.shape[0], -1).sum(1), 1e-30)
        return jnp.sum(self.data) / B.shape[0] / per

    def to_theta(self, params):
        """Physical params dict -> theta (numpy)."""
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
        """theta -> (physical params dict, log|Jacobian|)."""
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
        """theta (..., ndim) -> dict of physical arrays (numpy), batched."""
        th = jnp.asarray(theta)
        f = jax.vmap(lambda t: self.unpack(t)[0])
        flat = th.reshape(-1, self.ndim)
        out = f(flat)
        return {k: np.asarray(v).reshape(th.shape[:-1] + np.shape(v)[1:]) for k, v in out.items()
                if k == "mass" or k in self.fit or (k == "sfh_sigma" and self.sfh_free_sigma)}

    # ------------------------------------------------------------ densities
    def lnlike(self, params):
        """Poisson ln L relative to the saturated model (= -PLR/2), so its size is
        ~ the number of bins rather than ~ sum(n ln m): float32 then resolves
        it to ~1e-3, which NUTS energy checks need."""
        m = jnp.maximum(self.model.hess(params) + self.bkg, 1e-12)
        d = self.data
        nlog = jnp.where(d > 0, d * jnp.log(jnp.where(d > 0, d, 1.0) / m), 0.0)
        return -jnp.sum((m - d) + nlog)

    def lnprior(self, params, theta):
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
        """Random-walk smoothness prior on ln SFR (see ``sfh_prior``); 0 if none."""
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
            lp = lp - d.shape[0] * jnp.log(sig)                           # normalisation (matters if sigma is free)
        if self._feh_D is not None:
            d = self._feh_D @ (lnm - self.ln_dt)
            lp = lp - 0.5 * jnp.sum((d / self.sfh_prior["feh_sigma"]) ** 2)
        return lp

    def canonical(self, theta):
        """Hook to map draws to one representative per physical point (identity
        for the current parametrizations)."""
        return theta

    def default_floor(self):
        """Curvature floor for Laplace / Newton: 0.1 in ln mass (about the width
        of the default ln prior); 1e-4 in softplus units, whose widths are
        ~sqrt(stars) for well-measured boxes."""
        return 0.1 if self.mass_param == "log" else 1e-4

    def logdensity(self, theta, jacobian=True):
        p, logj = self.unpack(theta)
        lp = self.lnlike(p) + self.lnprior(p, theta)
        lp = lp + logj if jacobian else lp
        return jnp.asarray(lp, theta.dtype)


# ---------------------------------------------------------------- MAP
def em_masses(post, params, niter=300):
    """Multiplicative (Richardson-Lucy / EM) updates of the masses at fixed
    non-linear parameters: the Poisson-ML masses, always positive."""
    B = jax.jit(post.model.basis)(params).reshape(post.ncomp, -1)
    d = post.data.ravel()
    bk = jnp.broadcast_to(post.bkg, post.data.shape).ravel()
    norm = jnp.maximum(B.sum(1), 1e-30)

    def step(m, _):
        mu = m @ B + bk
        return m * (B @ (d / jnp.maximum(mu, 1e-12))) / norm, None

    m, _ = jax.lax.scan(step, jnp.asarray(params["mass"]), None, length=niter)
    return jnp.maximum(m, 1e-6 * jnp.max(m))


def map_fit(post, theta0=None, maxiter=500, tol=1e-2, em_iter=300, jacobian=False, newton_iter=15,
            curv_floor=None, verbose=False):
    """Maximum a-posteriori point: EM masses, L-BFGS (optax), then damped
    Fisher-scoring Newton steps (eigenvalues floored at curv_floor),
    which converge in a few iterations where L-BFGS crawls (the problem has
    curvatures from ~0.1 to ~1e6).

    jacobian=False gives the MAP of the physical parameters (the usual
    meaning); NUTS starts from it either way.  Returns (theta, info).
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
    """Dense Hessian of logd at theta, one Hessian-vector product at a time
    (memory of one gradient, unlike jax.hessian's vmapped tangents)."""
    g = jax.grad(logd)
    hvp = lambda v: jax.jvp(g, (theta,), (v,))[1]
    H = jax.lax.map(hvp, jnp.eye(theta.shape[0], dtype=theta.dtype))
    return 0.5 * (H + H.T)


def fisher(post, theta, jacobian=True):
    """Curvature of -log posterior from the Poisson Fisher information:
    J diag(1/m) J^T (J = d model / d theta, one JVP per parameter), plus the
    exact Hessian of the prior (and transform Jacobian).  Unlike the
    autodiff Hessian it needs only first derivatives of the model (the CIC
    deposition is piecewise linear, so its second derivatives are zero almost
    everywhere) and it is always positive semi-definite."""
    theta = jnp.asarray(theta)

    def model_m(t):
        p, _ = post.unpack(t)
        return (post.model.hess(p) + post.bkg).ravel()

    m = jnp.maximum(model_m(theta), 1e-12)
    J = jax.lax.map(lambda v: jax.jvp(model_m, (theta,), (v,))[1], jnp.eye(theta.shape[0], dtype=theta.dtype))
    F = np.asarray((J / m[None]) @ J.T, np.float64)

    def prior_fn(t):
        p, logj = post.unpack(t)
        lp = post.lnprior(p, t)
        return lp + logj if jacobian else lp

    Hp = np.asarray(jax.hessian(prior_fn)(theta), np.float64)
    C = F - Hp

    return 0.5 * (C + C.T)


def curvature(post, theta, jacobian=True):
    """Curvature matrix of -log posterior: the exact autodiff Hessian for a
    smooth model (a BasisExpansion surrogate), otherwise the Fisher form
    (the CIC model's second derivatives vanish almost everywhere)."""
    if getattr(post.model, "smooth", False):
        th = jnp.asarray(theta)
        H = np.asarray(hessian(lambda t: post.logdensity(t, jacobian), th), np.float64)
        return -H
    return fisher(post, theta, jacobian)


def laplace(post, theta, floor=None, jacobian=True):
    """Gaussian (Laplace) approximation at theta: returns (L, cov, eigenvalues)
    with cov = L L^T = (-H)^-1.  Curvatures below ``floor`` (absolute) are
    raised to it.  Weakly constrained SFH boxes have flat or even convex ln
    mass posteriors (upper limits), and the default floor 0.1 gives them about
    the width of the default ln-mass prior (sigma 3)."""
    floor = post.default_floor() if floor is None else floor
    w, V = np.linalg.eigh(curvature(post, theta, jacobian))
    wc = np.maximum(w, floor)
    L = V / np.sqrt(wc)[None, :]
    return L, L @ L.T, w


# ---------------------------------------------------------------- NUTS
@dataclass
class NUTSResult:
    theta: np.ndarray                     # (nchains, ndraws, ndim)
    names: list
    samples: dict                         # physical, (nchains, ndraws, ...)
    diagnostics: dict = field(default_factory=dict)

    def summary(self, q=(0.16, 0.5, 0.84)):
        out = {}
        for k, v in self.samples.items():
            flat = v.reshape(-1, *v.shape[2:])
            out[k] = np.quantile(flat, q, axis=0)
        return out


def nuts(post, theta0, nchains=4, nwarmup=500, ndraws=1000, seed=0, jitter=0.3,
         dense_mass=False, target_accept=0.9, max_tree_depth=10, precondition="laplace",
         chain_method="sequential", chunk=100, pilot=200, verbose=True):
    """blackjax NUTS with window adaptation, independently per chain.

    precondition="laplace" (default): sample z with theta = theta0 + L z,
    where L L^T is the inverse Hessian of the log-posterior at theta0 (run
    from the MAP).  The posterior in z is then close to a unit Gaussian, so a
    short warmup suffices and trees stay shallow; the window adaptation still
    tunes a (diagonal by default) mass matrix in z for what Laplace misses.
    precondition="pilot": as "laplace", then a short pilot run (``pilot``
    warmup steps + ``pilot`` draws per chain); the final run whitens with the
    pilot draws' dense covariance, centred on their mean.  Use it when the
    Laplace curvature is poor (boundary MAPs, skewed mass posteriors).
    precondition=None samples theta directly.

    Chains start from z = jitter * N(0, 1) (i.e. theta0 plus a fraction of the
    Laplace widths).  chain_method "sequential" runs chains one after another
    (one model in memory); "vmap" runs them together, which is much faster
    when one log-density evaluation does not fill the device (surrogates).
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
        kj, kw, ks = jax.random.split(key, 3)
        start = z0 + jitter * jax.random.normal(kj, z0.shape)
        warm = blackjax.window_adaptation(blackjax.nuts, logd, is_mass_matrix_diagonal=not dense_mass,
                                          target_acceptance_rate=target_accept, max_num_doublings=max_tree_depth)
        (state, params), winfo = warm.run(kw, start, num_steps=nwarmup)
        params = dict(params, max_num_doublings=max_tree_depth)
        kernel = jax.jit(blackjax.nuts(logd, **params).step)

        def one(state, k):
            state, info = kernel(k, state)
            return state, (state.position, state.logdensity, info.is_divergent,
                           info.num_integration_steps, info.acceptance_rate)

        return state, params, winfo, one, ks

    def sample(state, one, ks):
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
    """Second-order expansion of a model's basis around a point in the
    non-linear parameters x = (dmod, av, alpha..., fb), in physical units:

        B_k(x) ~ B_k(x0) + sum_i J_ki dx_i + 1/2 sum_ij H_kij dx_i dx_j

    hess = sum_k mass_k B_k is then one matrix-vector product over the
    (features x components, bins) table, microseconds to a millisecond
    instead of re-depositing millions of points.  The CIC deposition is
    piecewise linear, so autodiff second derivatives are zero almost
    everywhere; method="fd" (default) takes J and H from finite differences
    of the basis over steps h (default 0.01 mag in dmod and av): the slope
    and curvature of the model on the scale the posterior explores, from
    1 + 2n + n(n-1) basis evaluations.  method="jac" uses the exact tangent
    (jacfwd) and differences of it (slower).  Second-order terms are kept for
    the parameters in ``second_order`` (all pairs that involve one of them).

    Drop-in for CMDModel in Posterior (``post.with_model(BasisExpansion(...))``).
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
        return jnp.stack([jnp.asarray(params[f])[j] if j is not None else jnp.asarray(params[f]).reshape(())
                          for f, j in self.keys])

    def _params(self, x):
        p = dict(self.p0)
        for i, (f, j) in enumerate(self.keys):
            p[f] = p[f].at[j].set(x[i]) if j is not None else x[i]
        return p

    def features(self, params):
        d = self._x(params).astype(self.C2.dtype) - self.x0
        return jnp.concatenate([jnp.ones(1, d.dtype), d, self._pc * d[self._pi] * d[self._pj]])

    def basis(self, params):
        phi = self.features(params)
        b = (phi @ self.C2.reshape(self.nfeat, -1)).reshape(self.ncomp, -1)
        out = jnp.zeros((self.ncomp, self.nbins), b.dtype).at[:, self.active].set(b)
        return out.reshape((self.ncomp,) + tuple(self.shape))

    def hess(self, params):
        phi = self.features(params)
        w = (phi[:, None] * jnp.asarray(params["mass"], phi.dtype)[None]).ravel()
        out = jnp.zeros(self.nbins, w.dtype).at[self.active].set(w @ self.C2)
        return out.reshape(self.shape)


def check_surrogate(post, post_s, theta, ncheck=100, seed=0, npull=5):
    """Compare the surrogate posterior post_s with the exact one at ncheck draws
    (theta: (..., ndim)).  Importance weights w = p_exact / p_surrogate give
    the effective sample fraction (1 = perfect); pulls are
    |hess_exact - hess_surrogate| / sqrt(model) per bin at a few draws."""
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
    """MAP and NUTS on a BasisExpansion surrogate of post.model.

    1. EM masses at the start (one exact basis evaluation).
    2. Repeat: expand the basis at the current point, MAP on the surrogate
       (cheap), until the non-linear parameters move by < ``conv`` Laplace
       sigmas (a Gauss-Newton-like outer loop; 3-5 rounds).  Rounds use a
       first-order expansion (11 basis evaluations instead of 31) until the
       move drops below ``linear_until`` sigmas.
    3. NUTS on the surrogate posterior (Laplace-preconditioned, vmapped
       chains).
    4. Check against the exact model at ``ncheck`` draws; if the importance
       effective sample fraction is below ``min_ess_frac``, re-expand at the
       posterior mean and sample again (once).

    Returns (NUTSResult, info); info["post"] is the final surrogate posterior,
    and the exact-model check is in result.diagnostics["surrogate"].
    info["ok"] is False when the outer loop did not converge or the check
    still fails after the refresh: then use map_fit + nuts on the exact model.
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
        # trust region: the expansion is only good to ~2 steps h from its centre; if the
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
    """All chains at once: window adaptation and NUTS steps vmapped over chains
    (each chain keeps its own step size and mass matrix).  A vmapped NUTS step
    lasts as long as the deepest tree among the chains."""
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
