"""Tests for popjax.fit on a cheap toy model (no isochrones needed)."""

import numpy as np
import jax
import jax.numpy as jnp
import pytest

from popjax.fit import Posterior, map_fit, nuts, em_masses, _rhat, _ess, BasisExpansion, fast_fit, check_surrogate


class ToyModel:
    """Gaussian blobs on a 30x40 grid whose positions shift with dmod (+ av)
    and colours with av; alpha and fb scale the blobs' amplitudes smoothly."""

    def __init__(self, ncomp=3):
        self.x = jnp.arange(30.0)[:, None]
        self.y = jnp.arange(40.0)[None, :]
        self.cx = jnp.array([8.0, 15.0, 22.0])[:ncomp]
        self.cy = jnp.array([10.0, 20.0, 26.0])[:ncomp]
        self.ncomp = ncomp

    def basis(self, p):
        dm, av = p["dmod"], p["av"]
        amp = jnp.exp(0.3 * (p["alpha"][1] - 2.3) + 0.5 * (p["fb"] - 0.3))

        def one(cx, cy):
            g = jnp.exp(-0.5 * (((self.x - cx - 4 * av) / 2.0) ** 2 + ((self.y - cy - 5 * (dm - 18.5) - 3 * av) / 2.5) ** 2))
            # a second, fainter blob whose relative weight depends on fb (binary sequence-like)
            g2 = jnp.exp(-0.5 * (((self.x - cx - 4 * av - 3) / 2.0) ** 2 + ((self.y - cy - 5 * (dm - 18.5) - 3 * av - 2) / 2.5) ** 2))
            return amp * (g + p["fb"] * g2) / 100.0

        return jax.vmap(one)(self.cx, self.cy)

    def hess(self, p):
        return jnp.tensordot(p["mass"], self.basis(p), 1)


TRUE = dict(mass=jnp.array([4e4, 2e4, 3e4]), dmod=18.6, av=0.2, alpha=jnp.array([1.3, 2.3]), fb=0.4)
START = dict(dmod=18.5, av=0.1, alpha=jnp.array([1.3, 2.3]), fb=0.3)


def _data(seed=1):
    m = ToyModel()
    return m, np.random.default_rng(seed).poisson(np.asarray(m.hess(TRUE)) + 0.05)


def test_transforms_round_trip():
    m, d = _data()
    post = Posterior(m, d, START, bkg=0.05)
    th = post.to_theta(TRUE)
    p, _ = post.unpack(jnp.asarray(th))
    for k in ("dmod", "av", "fb"):
        assert float(p[k]) == pytest.approx(float(TRUE[k]), rel=1e-5)
    np.testing.assert_allclose(np.asarray(p["mass"]), np.asarray(TRUE["mass"]), rtol=1e-5)
    np.testing.assert_allclose(np.asarray(p["alpha"]), np.asarray(TRUE["alpha"]), rtol=1e-6)


def test_jacobian_matches_autodiff():
    m, d = _data()
    post = Posterior(m, d, START, fit=("av", "fb"), bkg=0.05)
    th = jnp.asarray(post.to_theta(TRUE))
    _, logj = post.unpack(th)

    def phys(t):
        p, _ = post.unpack(t)
        return jnp.concatenate([jnp.log(p["mass"]), jnp.atleast_1d(p["av"]), jnp.atleast_1d(p["fb"])])

    J = jax.jacfwd(phys)(th)
    # the ln-mass part is the identity in theta, so log|det J| of the physical (mass) map adds sum(ln m)
    ref = np.linalg.slogdet(np.asarray(J))[1]
    assert float(logj) == pytest.approx(ref, abs=1e-4)


def test_fraction_prior_is_scale_invariant():
    m, d = _data()
    post = Posterior(m, d, START, bkg=0.05)
    th = jnp.asarray(post.to_theta(TRUE))
    p, _ = post.unpack(th)
    shifted = th.at[:3].add(1.7)
    p2, _ = post.unpack(shifted)
    assert float(post.lnprior(p2, shifted)) == pytest.approx(float(post.lnprior(p, th)), abs=1e-4)
    post_abs = Posterior(m, d, START, bkg=0.05, mass_prior="absolute")
    assert abs(float(post_abs.lnprior(p2, shifted)) - float(post_abs.lnprior(p, th))) > 0.1


def test_em_masses_recover_linear_solution():
    m, d = _data()
    post = Posterior(m, d, dict(TRUE), fit=(), bkg=0.05)
    mm = em_masses(post, dict(TRUE, mass=jnp.ones(3) * 1e4), niter=2000)
    np.testing.assert_allclose(np.asarray(mm), np.asarray(TRUE["mass"]), rtol=0.05)


def test_map_and_nuts_recover_truth():
    m, d = _data()
    post = Posterior(m, d, START, bkg=0.05, priors=dict(alpha=(np.array([1.3, 2.3]), np.array([0.3, 0.5]))))
    th, info = map_fit(post)
    pm, _ = post.unpack(th)
    assert float(pm["dmod"]) == pytest.approx(18.6, abs=0.05)
    res = nuts(post, th, nchains=4, nwarmup=300, ndraws=500, verbose=False)
    dg = res.diagnostics
    assert dg["rhat_max"] < 1.1
    assert dg["divergences"] <= 0.01 * 2000
    s = res.samples
    for k in ("dmod", "av", "fb"):
        v = s[k].ravel()
        z = (v.mean() - float(TRUE[k])) / v.std()
        assert abs(z) < 4, (k, v.mean(), v.std())
    lm = np.log(s["mass"].reshape(-1, 3))
    z = (lm.mean(0) - np.log(np.asarray(TRUE["mass"]))) / lm.std(0)
    assert np.all(np.abs(z) < 4)


def test_rhat_ess_on_iid_draws():
    x = np.random.default_rng(0).normal(size=(4, 1000, 3))
    assert np.all(np.abs(_rhat(x) - 1) < 0.02)
    e = _ess(x)
    assert np.all((e > 2500) & (e < 6000))


def test_basis_expansion_is_second_order():
    m = ToyModel()
    p0 = dict(START, dmod=18.6, av=0.2, fb=0.4)
    sur = BasisExpansion(m, p0)
    lin = BasisExpansion(m, p0, second_order=())
    np.testing.assert_allclose(np.asarray(sur.basis(p0)), np.asarray(m.basis(p0)), rtol=1e-5,
                               atol=1e-6 * float(np.abs(m.basis(p0)).max()))      # trimmed bins are 0
    errs = []
    for d in (0.04, 0.02):
        p = dict(p0, dmod=p0["dmod"] + d, av=p0["av"] - d, alpha=jnp.array([1.3, 2.3 + d]), fb=p0["fb"] + d)
        ex = np.asarray(m.basis(p))
        e2 = np.abs(np.asarray(sur.basis(p)) - ex).max()
        e1 = np.abs(np.asarray(lin.basis(p)) - ex).max()
        assert e2 < 0.1 * e1
        errs.append(e2)
    assert errs[1] < errs[0] / 4            # third-order residual: x8 smaller for half the step
    jac = BasisExpansion(m, p0, method="jac")
    p = dict(p0, dmod=p0["dmod"] + 0.02, av=p0["av"] - 0.02)
    np.testing.assert_allclose(np.asarray(jac.basis(p)), np.asarray(sur.basis(p)), atol=3e-3 * float(np.abs(m.basis(p)).max()))
    hm = dict(p0, mass=TRUE["mass"])
    np.testing.assert_allclose(np.asarray(sur.hess(hm)), np.asarray(m.hess(hm)), rtol=1e-4, atol=1e-6)


def test_vmap_chains_run():
    m, d = _data()
    post = Posterior(m, d, START, bkg=0.05)
    th, _ = map_fit(post)
    res = nuts(post, th, nchains=3, nwarmup=200, ndraws=200, chain_method="vmap", verbose=False)
    assert res.theta.shape == (3, 200, post.ndim)
    assert np.max(res.diagnostics["rhat"]) < 1.1
    assert len(res.diagnostics["step_size"]) == 3


def test_fast_fit_recovers_truth():
    m, d = _data()
    post = Posterior(m, d, START, bkg=0.05)
    res, info = fast_fit(post, nchains=4, nwarmup=300, ndraws=400, ncheck=50, verbose=False)
    chk = res.diagnostics["surrogate"]
    assert chk["ess_frac"] > 0.7
    assert info["rounds"][-1]["dz_max"] < 0.2
    flat = res.theta.reshape(-1, post.ndim)
    tt = post.to_theta(TRUE)
    z = (flat.mean(0) - tt) / flat.std(0)
    assert np.all(np.abs(z) < 4), z
    assert np.max(res.diagnostics["rhat"]) < 1.1


def test_softplus_mass_param_is_a_reparametrization():
    m, d = _data()
    plog = Posterior(m, d, START, bkg=0.05)
    psp = Posterior(m, d, START, bkg=0.05, mass_param="softplus")
    assert psp.names[0] == "spmass[0]"
    th_l, th_s = jnp.asarray(plog.to_theta(TRUE)), jnp.asarray(psp.to_theta(TRUE))
    p, logj = psp.unpack(th_s)
    np.testing.assert_allclose(np.asarray(p["mass"]), np.asarray(TRUE["mass"]), rtol=1e-4)
    # density in v = density in ln m + log|d ln m / d v|
    J = jax.jacfwd(lambda t: psp.unpack(t)[0]["lnmass"])(th_s)[:, :3]
    ref = float(plog.logdensity(th_l)) + np.linalg.slogdet(np.asarray(J))[1]
    assert float(psp.logdensity(th_s)) == pytest.approx(ref, abs=2e-3)
    res, info = fast_fit(psp, nchains=4, nwarmup=300, ndraws=400, ncheck=50, verbose=False)
    flat = res.theta.reshape(-1, psp.ndim)
    z = (flat.mean(0) - np.asarray(th_s)) / flat.std(0)
    assert np.all(np.abs(z) < 4), z
    assert res.diagnostics["surrogate"]["ess_frac"] > 0.5
