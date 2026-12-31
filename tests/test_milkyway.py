"""Milky Way foreground model: geometry, line-of-sight integral vs a brute-force Monte Carlo, gradients."""

import numpy as np
import jax
import jax.numpy as jnp

from popjax.hess import HessGrid, Response
from popjax.milkyway import (JURIC08, MilkyWayModel, density, galaxy_template, line_of_sight,
                             radec_to_lb)

from test_model import _toy_bc, _toy_grid


def _response():
    """Toy response: Gaussian errors of 0.03 mag, completeness falling at 25 mag."""
    hg = HessGrid(color_range=(-1.0, 2.0), dcolor=0.1, mag_range=(12.0, 26.0), dmag=0.2,
                  blue="b1", red="b2", step=0.05, pad=1.0)
    comp = lambda m: 1.0 / (1.0 + np.exp(2.5 * (np.asarray(m) - 25.0)))
    return Response.gaussian(hg, lambda m: 0.03 + 0 * m, lambda m: 0.03 + 0 * m, comp_blue=comp, comp_red=comp)


def _galaxy():
    """JURIC08 with ages and [Fe/H] inside the toy grid (log age 9-10, [Fe/H] -1 to -0.5)."""
    g = {"R0": JURIC08["R0"], "Z0": JURIC08["Z0"], "components": {}}
    for name, c in JURIC08["components"].items():
        c = dict(c)
        c["logage"] = {"thin": (9.0, 9.8), "thick": (9.8, 10.0), "halo": (9.9, 10.0)}[name]
        c["feh0"] = {"thin": -0.6, "thick": -0.9, "halo": -1.0}[name]
        c["dfeh"] = {"thin": 0.0, "thick": 0.3, "halo": 0.0}[name]
        c["feh_sigma"] = 0.15
        g["components"][name] = c
    return g


_MW = {}


def _mw():
    """One shared model (the build takes a few seconds)."""
    if not _MW:
        R = _response()
        _MW["mw"] = MilkyWayModel(_toy_grid(), _toy_bc(), R, l=280.0, b=-30.0, area=3.0, galaxy=_galaxy(),
                                  av=0.3, nfeh=4, nsub=2, nq=3, dmod_range=(4.0, 20.0))
        _MW["R"] = R
    return _MW["mw"], _MW["R"]


def test_radec_to_lb_and_geometry():
    l, b = radec_to_lb(80.894, -69.756)                   # LMC center
    assert abs(l - 280.47) < 0.05 and abs(b + 32.89) < 0.05
    l, b = radec_to_lb(266.405, -28.936)                  # Sgr A*
    assert abs(((l + 180) % 360) - 180) < 0.1 and abs(b) < 0.1
    R, Z = line_of_sight(np.array([0.0, 1000.0]), 0.0, 90.0)
    np.testing.assert_allclose(np.asarray(R), [8000.0, 8000.0], rtol=1e-6)
    np.testing.assert_allclose(np.asarray(Z), [25.0, 1025.0], rtol=1e-6)
    thin = JURIC08["components"]["thin"]
    rho = float(density(thin, 8000.0, 25.0))
    np.testing.assert_allclose(rho, thin["rho0"] * np.exp(-25.0 / 300.0), rtol=1e-5)
    halo = JURIC08["components"]["halo"]
    assert float(density(halo, 8000.0, 0.0)) == np.float32(halo["rho0"])


def test_default_hess_is_templates():
    mw, _ = _mw()
    T = mw.templates()
    assert T.shape == (3,) + mw.response.grid.shape and np.all(T.sum((1, 2)) > 1)
    np.testing.assert_allclose(np.asarray(mw.hess()), T.sum(0), rtol=1e-5)
    # amplitude is linear in rho0
    p = mw.default_params()
    p["halo"]["rho0"] = 2 * p["halo"]["rho0"]
    np.testing.assert_allclose(np.asarray(mw.components(p))[2], 2 * T[2], rtol=1e-5)


def _mc_hess(mw, R, ic, nstar, seed):
    """Brute-force Monte Carlo of one Galactic component along the line of sight.

    Distances are drawn from Omega rho(d) d**2 on a fine continuous grid
    (independent of the model's shells), each star's [Fe/H] node from the
    Gaussian MDF at its own height, and its point (isochrone, mass bin,
    single or binary) from the population weights; magnitudes use the
    star's exact distance and extinction.
    """
    rng = np.random.default_rng(seed)
    c = mw.default_params()[mw.names[ic]]
    d = np.logspace(np.log10(10 ** (0.2 * 4.0 + 1)), np.log10(10 ** (0.2 * 20.0 + 1)), 200001)
    Rd, Zd = line_of_sight(d, mw.l, mw.b, mw.R0, mw.Z0, xp=np)
    pdf = density(c, Rd, Zd, mw.R0, xp=np) * d ** 2 * mw.omega
    cdf = np.concatenate([[0], np.cumsum(0.5 * (pdf[1:] + pdf[:-1]) * np.diff(d))])
    mass = cdf[-1]                                                        # Msun formed in the cone
    di = np.interp(rng.random(nstar) * mass, cdf, d)
    # [Fe/H] node at each star's own height
    from scipy.special import ndtr
    _, Zi = line_of_sight(di, mw.l, mw.b, mw.R0, mw.Z0, xp=np)
    mu = c["feh0"] + c["dfeh"] * np.exp(-np.abs(Zi) / c["hfeh"])
    nodes = mw.feh_nodes[ic]
    mid = 0.5 * (nodes[1:] + nodes[:-1])
    cum = ndtr((mid[None, :] - mu[:, None]) / c["feh_sigma"])
    node = (rng.random(nstar)[:, None] > cum).sum(1)
    # population points of each node: singles and binaries, weights per Msun formed
    _, _, ws, wb = mw.cmd._points(dict(dmod=0.0, av=0.0, alpha=jnp.asarray(mw.alpha), fb=mw.fb))
    p = mw.cmd.points
    A = np.zeros(nstar)
    B = np.zeros(nstar)
    wsum = np.zeros(nstar)
    av = mw.extinction(di)
    dm = 5 * np.log10(di) - 5
    for j in range(mw.nfeh):
        ci = ic * mw.nfeh + j
        sel = np.nonzero(node == j)[0]
        w = np.concatenate([np.asarray(ws[ci]).ravel(), np.asarray(wb[ci]).ravel()]).astype(float)
        ntot = w.sum()                                                    # stars per Msun formed
        pick = rng.choice(len(w), size=len(sel), p=w / ntot)
        nsing = np.asarray(ws[ci]).size
        M0 = np.asarray(p.M0[ci]).reshape(-1, 2)
        k = np.asarray(p.k[ci]).reshape(-1, 2)
        nq = len(p.q)
        M0b = np.asarray(p.M0b[ci]).reshape(-1, nq, 2)
        kb = np.asarray(p.kb[ci]).reshape(-1, nq, 2)
        for band, out in ((0, A), (1, B)):
            m = np.empty(len(sel))
            s1 = pick < nsing
            i1 = pick[s1]
            m[s1] = M0[i1, band] + k[i1, band] * av[sel[s1]] + dm[sel[s1]]
            ib = pick[~s1] - nsing
            prim, iq = ib // nq, ib % nq
            a_, d_ = av[sel[~s1]], dm[sel[~s1]]
            m1 = M0[prim, band] + k[prim, band] * a_ + d_
            m2 = M0b[prim, iq, band] + kb[prim, iq, band] * a_ + d_
            m[~s1] = -2.5 * np.log10(10 ** (-0.4 * m1) + 10 ** (-0.4 * m2))
            out[sel] = m
        wsum[sel] = ntot
    wt = mass * wsum / nstar                                              # expected stars per draw
    return np.asarray(R.hess(jnp.asarray(A, jnp.float32), jnp.asarray(B, jnp.float32), jnp.asarray(wt, jnp.float32)))


def test_line_of_sight_vs_monte_carlo():
    mw, R = _mw()
    T = mw.templates()
    for ic in range(3):
        h = _mc_hess(mw, R, ic, 1_500_000, seed=ic)
        tot_mod, tot_mc = T[ic].sum(), h.sum()
        assert abs(tot_mod / tot_mc - 1) < 0.01, (mw.names[ic], tot_mod, tot_mc)
        # bin by bin: the MC is the model up to Poisson noise of the draws (scaled)
        scale = tot_mc / 1_500_000
        ok = h > 50 * scale
        z = (T[ic][ok] - h[ok]) / np.sqrt(h[ok] * scale)
        assert np.sqrt(np.mean(z ** 2)) < 1.6, (mw.names[ic], np.sqrt(np.mean(z ** 2)))
        l1 = np.abs(T[ic] - h).sum() / h.sum()
        assert l1 < 0.05, (mw.names[ic], l1)


def test_gradient_structural_parameters():
    mw, _ = _mw()
    p0 = mw.default_params()

    def f(H, n):
        p = mw.default_params()
        p["thick"]["H"] = H
        p["halo"]["n"] = n
        return mw.hess(p).sum()

    g = jax.grad(f, argnums=(0, 1))(jnp.float32(p0["thick"]["H"]), jnp.float32(p0["halo"]["n"]))
    eps_h, eps_n = 10.0, 0.01
    fd_h = (f(p0["thick"]["H"] + eps_h, p0["halo"]["n"]) - f(p0["thick"]["H"] - eps_h, p0["halo"]["n"])) / (2 * eps_h)
    fd_n = (f(p0["thick"]["H"], p0["halo"]["n"] + eps_n) - f(p0["thick"]["H"], p0["halo"]["n"] - eps_n)) / (2 * eps_n)
    np.testing.assert_allclose(float(g[0]), float(fd_h), rtol=2e-2)
    np.testing.assert_allclose(float(g[1]), float(fd_n), rtol=2e-2)
    assert float(g[0]) > 0 and float(g[1]) < 0      # thicker disk -> more stars; steeper halo -> fewer


def test_shell_approximation_off_default():
    """Changing a scale height by 20%: shell-center rescaling vs rebuilding at the new value."""
    mw, R = _mw()
    gal = _galaxy()
    gal["components"]["thick"]["H"] = 1.2 * gal["components"]["thick"]["H"]
    p = mw.default_params()
    p["thick"]["H"] = gal["components"]["thick"]["H"]
    approx = np.asarray(mw.components(p))[1]
    exact = MilkyWayModel(_toy_grid(), _toy_bc(), R, l=280.0, b=-30.0, area=3.0, galaxy=gal, av=0.3, nfeh=4,
                          nsub=2, nq=3, dmod_range=(4.0, 20.0)).templates()[1]
    assert abs(approx.sum() / exact.sum() - 1) < 0.01
    assert np.abs(approx - exact).sum() / exact.sum() < 0.03


def test_galaxy_template():
    R = _response()
    G = galaxy_template(R, mag_ref=22.0, mag_on=18.0, color_mean=0.5, color_sigma=0.3)
    assert G.shape == R.grid.shape and np.all(G >= -1e-6)
    gc = 0.5 * (R.grid.color_edges[1:] + R.grid.color_edges[:-1])
    mc = 0.5 * (R.grid.mag_edges[1:] + R.grid.mag_edges[:-1])
    # counts rise with magnitude (before completeness) and center on the requested color
    lf = G.sum(0)
    assert lf[np.searchsorted(mc, 22.0)] > 3 * lf[np.searchsorted(mc, 20.0)]
    assert abs((G.sum(1) * gc).sum() / G.sum() - 0.5) < 0.05
