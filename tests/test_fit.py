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
        zp = jnp.asarray(p.get("zp", jnp.zeros(2)))
        cs = 6.0 * (zp[0] - zp[1])               # zero points: colour shift (x only) ...
        dm = dm + zp[1]                          # ... and the red band moves like distance
        amp = jnp.exp(0.3 * (p["alpha"][1] - 2.3) + 0.5 * (p["fb"] - 0.3))

        def one(cx, cy):
            g = jnp.exp(-0.5 * (((self.x - cx - 4 * av - cs) / 2.0) ** 2 + ((self.y - cy - 5 * (dm - 18.5) - 3 * av) / 2.5) ** 2))
            # a second, fainter blob whose relative weight depends on fb (binary sequence-like)
            g2 = jnp.exp(-0.5 * (((self.x - cx - 4 * av - cs - 3) / 2.0) ** 2 + ((self.y - cy - 5 * (dm - 18.5) - 3 * av - 2) / 2.5) ** 2))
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
    res, info = fast_fit(post, nchains=4, nwarmup=300, ndraws=600, ncheck=50, verbose=False)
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


TOY_COMPS = [(8.0, 8.1, -1.0), (8.1, 8.2, -1.0), (8.2, 8.3, -1.0)]


def _lnsfr(post, th):
    lnm = np.asarray(th[:3], float)
    return lnm - np.log([10 ** hi - 10 ** lo for lo, hi, _ in TOY_COMPS])


def test_random_walk_prior_values():
    m, d = _data()
    base = Posterior(m, d, START, bkg=0.05)
    th = jnp.asarray(base.to_theta(TRUE))
    p0, _ = base.unpack(th)
    s = _lnsfr(base, th)
    for sp, ref in [
            (dict(order=1, sigma=0.7), -0.5 * np.sum((np.diff(s) / 0.7) ** 2) - 2 * np.log(0.7)),
            (dict(order=2, sigma=0.5), -0.5 * ((s[0] - 2 * s[1] + s[2]) / 0.5) ** 2 - np.log(0.5)),
            (dict(order=1, sigma=0.3, nu=2.0), -1.5 * np.sum(np.log1p((np.diff(s) / 0.3) ** 2 / 2.0)) - 2 * np.log(0.3))]:
        post = Posterior(m, d, START, bkg=0.05, sfh_prior=sp, components=TOY_COMPS)
        p, _ = post.unpack(th)
        assert float(post.lnprior(p, th) - base.lnprior(p0, th)) == pytest.approx(ref, rel=1e-4, abs=1e-3)
    # [Fe/H] coupling: one box per metallicity at the same age
    comps = [(8.0, 8.1, -1.5), (8.0, 8.1, -1.0), (8.0, 8.1, -0.5)]
    post = Posterior(m, d, START, bkg=0.05, sfh_prior=dict(feh_sigma=0.5), components=comps)
    p, _ = post.unpack(th)
    ref = -0.5 * np.sum((np.diff(np.asarray(th[:3], float)) / 0.5) ** 2)
    assert float(post.lnprior(p, th) - base.lnprior(p0, th)) == pytest.approx(ref, rel=1e-4, abs=1e-3)
    with pytest.raises(ValueError):
        Posterior(m, d, START, bkg=0.05, sfh_prior=dict(order=1))           # needs components


def test_dirichlet_prior():
    m, d = _data()
    post = Posterior(m, d, START, bkg=0.05, sfh_prior=dict(dirichlet_a=0.3))
    th = jnp.asarray(post.to_theta(TRUE))
    p, _ = post.unpack(th)
    lnm = np.asarray(th[:3], float)
    lnf = lnm - np.log(np.exp(lnm).sum())
    ref = 0.3 * lnf.sum() - 0.5 * np.sum(((np.asarray(TRUE["alpha"]) - [1.3, 2.3]) / [0.3, 0.5]) ** 2)
    assert float(post.lnprior(p, th)) == pytest.approx(ref, rel=1e-5)
    p2, _ = post.unpack(th.at[:3].add(2.0))
    assert float(post.lnprior(p2, th.at[:3].add(2.0))) == pytest.approx(float(post.lnprior(p, th)), abs=1e-4)


def test_free_sigma_random_walk_fast_fit():
    m, d = _data()
    post = Posterior(m, d, START, bkg=0.05, sfh_prior=dict(order=1, sigma_scale=1.0), components=TOY_COMPS)
    assert post.names[-1] == "sfh_lnsigma" and post.ndim == 3 + 5 + 1
    th = jnp.asarray(post.to_theta(dict(TRUE, sfh_sigma=0.8)))
    p, logj = post.unpack(th)
    assert float(p["sfh_sigma"]) == pytest.approx(0.8, rel=1e-5)
    # half-normal hyperprior + Jacobian: the density of ln sigma
    ref = float(post.logdensity(th.at[-1].set(np.log(0.4)))) - float(post.logdensity(th))
    s = _lnsfr(post, th)
    lp = lambda sg: -0.5 * sg ** 2 - 0.5 * np.sum((np.diff(s) / sg) ** 2) - 2 * np.log(sg) + np.log(sg)
    assert ref == pytest.approx(lp(0.4) - lp(0.8), abs=2e-3)
    res, info = fast_fit(post, nchains=4, nwarmup=300, ndraws=400, ncheck=50, verbose=False)
    assert res.diagnostics["surrogate"]["ess_frac"] > 0.5
    flat = res.theta.reshape(-1, post.ndim)
    tt = post.to_theta(TRUE)
    z = (flat.mean(0) - tt) / flat.std(0)
    assert np.all(np.abs(z[:-1]) < 4), z
    assert "sfh_sigma" in post.physical(flat[:5])


def test_random_walk_skips_templates():
    m, d = _data()
    th = None
    ref = None
    for comps in (TOY_COMPS[:2], TOY_COMPS[:2] + [None], TOY_COMPS[:2] + [("field", "field", "field")]):
        post = Posterior(m, d, START, bkg=0.05, sfh_prior=dict(order=1, sigma=0.7), components=comps)
        assert post._rw_D.shape == (1, 3)
        th = jnp.asarray(post.to_theta(TRUE)) if th is None else th
        p, _ = post.unpack(th)
        v = float(post.lnprior_sfh(p, th[:3]))
        ref = v if ref is None else ref
        assert v == pytest.approx(ref)
    s = _lnsfr(post, th)
    assert ref == pytest.approx(-0.5 * ((s[1] - s[0]) / 0.7) ** 2 - np.log(0.7), rel=1e-4)


def test_zero_point_fit():
    m = ToyModel()
    truth = dict(TRUE, zp=jnp.array([0.03, 0.0]))
    d = np.random.default_rng(3).poisson(np.asarray(m.hess(truth)) + 0.05)
    start = dict(START, zp=jnp.zeros(2))
    post = Posterior(m, d, start, bkg=0.05, fit=("dmod", "av", "alpha", "fb", "zp"), zp_free=(0,))
    assert post.names[-1] == "zp[0]" and post.ndim == 3 + 6
    th = jnp.asarray(post.to_theta(truth))
    p, _ = post.unpack(th)
    np.testing.assert_allclose(np.asarray(p["zp"]), [0.03, 0.0], atol=1e-7)
    # default prior N(0, 0.05) on the free band only
    pz = post.lnprior(p, th) - post.lnprior(dict(p, zp=jnp.zeros(2)), th)
    assert float(pz) == pytest.approx(-0.5 * (0.03 / 0.05) ** 2, rel=1e-4)
    with pytest.raises(ValueError):
        Posterior(m, d, START, fit=("dmod", "zp"))                    # no start["zp"]
    res, info = fast_fit(post, nchains=4, nwarmup=300, ndraws=500, ncheck=50, verbose=False)
    assert res.diagnostics["surrogate"]["ess_frac"] > 0.5
    flat = res.theta.reshape(-1, post.ndim)
    z = (flat.mean(0) - np.asarray(th)) / flat.std(0)
    assert np.all(np.abs(z) < 4), z
    assert res.samples["zp"].shape[-1] == 2


def test_fixed_zero_point_passes_to_surrogate():
    m = ToyModel()
    truth = dict(TRUE, zp=jnp.array([0.05, 0.0]))
    d = np.random.default_rng(4).poisson(np.asarray(m.hess(truth)) + 0.05)
    post = Posterior(m, d, dict(START, zp=jnp.array([0.05, 0.0])), bkg=0.05)     # zp fixed, not fitted
    assert "zp" not in post.fit
    p, _ = post.unpack(jnp.asarray(post.to_theta(truth)))
    np.testing.assert_allclose(np.asarray(p["zp"]), [0.05, 0.0])
    sur = BasisExpansion(m, p, post.fit)
    np.testing.assert_allclose(np.asarray(sur.hess(p)), np.asarray(m.hess(p)), rtol=1e-4, atol=1e-5)
    res, info = fast_fit(post, nchains=4, nwarmup=300, ndraws=500, ncheck=50, verbose=False)
    flat = res.theta.reshape(-1, post.ndim)
    z = (flat.mean(0) - post.to_theta(truth)) / flat.std(0)
    assert np.all(np.abs(z) < 4), z
