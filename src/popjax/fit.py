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
vmapped.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import jax
import jax.numpy as jnp

NONLIN = ("dmod", "av", "alpha", "fb")


def _softplus_inv(y):
    y = np.asarray(y, float)
    return np.where(y > 20, y, np.log(np.expm1(np.maximum(y, 1e-12))))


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
    fit     which non-linear parameters are free (masses always are)
    priors  dict name -> (mu, sigma) Gaussian priors; for alpha, arrays.
            None = flat (on the physical value).
    """

    def __init__(self, model, data, start, fit=NONLIN, bkg=0.0, priors=None,
                 lnmass_sigma=3.0, mass_prior="fraction", dtype=jnp.float32):
        self.model = model
        self.data = jnp.asarray(data, dtype)
        self.bkg = jnp.asarray(bkg, dtype)
        self.fit = tuple(f for f in NONLIN if f in fit)
        self.start = {k: jnp.asarray(v, dtype) for k, v in start.items()}
        self.nalpha = int(np.size(start["alpha"]))
        pri = dict(alpha=(np.array([1.3, 2.3, 2.3][: self.nalpha]), np.array([0.3, 0.5, 0.5][: self.nalpha])))
        pri.update(priors or {})
        self.priors = pri
        self.lnmass_sigma = lnmass_sigma
        if mass_prior not in ("fraction", "absolute"):
            raise ValueError("mass_prior must be 'fraction' or 'absolute'")
        self.mass_prior = mass_prior
        if "mass" not in self.start:
            self.start["mass"] = self._equal_share_mass()
        self.ncomp = int(self.start["mass"].shape[0])
        self.lnm0 = jnp.log(self._equal_share_mass())
        self.lnf0 = self.lnm0 - jax.scipy.special.logsumexp(self.lnm0)
        # layout of theta
        sizes = dict(dmod=1, av=1, alpha=self.nalpha, fb=1)
        self.names = [f"lnmass[{k}]" for k in range(self.ncomp)]
        self.slices, i = {}, self.ncomp
        for f in self.fit:
            self.slices[f] = slice(i, i + sizes[f])
            self.names += [f] if sizes[f] == 1 else [f"{f}[{j}]" for j in range(sizes[f])]
            i += sizes[f]
        self.ndim = i

    # ------------------------------------------------------------ transforms
    def _equal_share_mass(self):
        """Mass per component giving each an equal share of the observed counts."""
        p = dict(self.start, mass=jnp.ones(1))
        B = jax.jit(self.model.basis)(p)
        per = jnp.maximum(B.reshape(B.shape[0], -1).sum(1), 1e-30)
        return jnp.sum(self.data) / B.shape[0] / per

    def to_theta(self, params):
        """Physical params dict -> theta (numpy)."""
        th = [np.log(np.asarray(params["mass"], float))]
        for f in self.fit:
            v = np.atleast_1d(np.asarray(params[f], float))
            th.append(v if f in ("dmod", "alpha") else _softplus_inv(v) if f == "av" else _logit(v))
        return np.concatenate(th)

    def unpack(self, theta):
        """theta -> (physical params dict, log|Jacobian|)."""
        p = dict(self.start)
        p["mass"] = jnp.exp(theta[: self.ncomp])
        logj = 0.0
        for f, s in self.slices.items():
            u = theta[s]
            if f == "dmod":
                p[f] = u[0]
            elif f == "alpha":
                p[f] = u
            elif f == "av":
                p[f] = jax.nn.softplus(u[0])
                logj = logj + jax.nn.log_sigmoid(u[0])          # d softplus / du = sigmoid
            elif f == "fb":
                p[f] = jax.nn.sigmoid(u[0])
                logj = logj + jax.nn.log_sigmoid(u[0]) + jax.nn.log_sigmoid(-u[0])
        return p, logj

    def physical(self, theta):
        """theta (..., ndim) -> dict of physical arrays (numpy), batched."""
        th = jnp.asarray(theta)
        f = jax.vmap(lambda t: self.unpack(t)[0])
        flat = th.reshape(-1, self.ndim)
        out = f(flat)
        return {k: np.asarray(v).reshape(th.shape[:-1] + np.shape(v)[1:]) for k, v in out.items()
                if k == "mass" or k in self.fit}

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
        u = theta[: self.ncomp]
        if self.mass_prior == "fraction":
            lnf = u - jax.scipy.special.logsumexp(u)
            lp = -0.5 * jnp.sum(((lnf - self.lnf0) / self.lnmass_sigma) ** 2)
        else:
            lp = -0.5 * jnp.sum(((u - self.lnm0) / self.lnmass_sigma) ** 2)
        for f in self.fit:
            pr = self.priors.get(f)
            if pr is not None:
                mu, sig = (jnp.asarray(x, theta.dtype) for x in pr)
                lp = lp - 0.5 * jnp.sum(((jnp.atleast_1d(params[f]) - mu) / sig) ** 2)
        return lp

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
            curv_floor=0.1, verbose=False):
    """Maximum a-posteriori point: EM masses, L-BFGS (optax), then damped
    Fisher-scoring Newton steps (eigenvalues floored at curv_floor),
    which converge in a few iterations where L-BFGS crawls (the problem has
    curvatures from ~0.1 to ~1e6).

    jacobian=False gives the MAP of the physical parameters (the usual
    meaning); NUTS starts from it either way.  Returns (theta, info).
    """
    import optax
    t0 = time.time()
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
        w, V = np.linalg.eigh(fisher(post, x, jacobian))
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


def laplace(post, theta, floor=0.1, jacobian=True):
    """Gaussian (Laplace) approximation at theta: returns (L, cov, eigenvalues)
    with cov = L L^T = (-H)^-1.  Curvatures below ``floor`` (absolute) are
    raised to it.  Weakly constrained SFH boxes have flat or even convex ln
    mass posteriors (upper limits), and the default floor 0.1 gives them about
    the width of the default ln-mass prior (sigma 3)."""
    w, V = np.linalg.eigh(fisher(post, theta, jacobian))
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
         chain_method="sequential", chunk=100, verbose=True):
    """blackjax NUTS with window adaptation, independently per chain.

    precondition="laplace" (default): sample z with theta = theta0 + L z,
    where L L^T is the inverse Hessian of the log-posterior at theta0 (run
    from the MAP).  The posterior in z is then close to a unit Gaussian, so a
    short warmup suffices and trees stay shallow; the window adaptation still
    tunes a (diagonal by default) mass matrix in z for what Laplace misses.
    precondition=None samples theta directly.

    Chains start from z = jitter * N(0, 1) (i.e. theta0 plus a fraction of the
    Laplace widths).  chain_method "sequential" runs chains one after another
    (one model in memory).
    """
    import blackjax
    logd_theta = jax.jit(post.logdensity)
    key = jax.random.PRNGKey(seed)
    dt = post.data.dtype
    th0 = jnp.asarray(theta0, dt)
    t_lap = time.time()
    if precondition == "laplace":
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
        raise NotImplementedError("vmap chains: use sequential for now")
    for c in range(nchains):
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
    theta = np.stack([to_theta(r[0]) for r in res])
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
