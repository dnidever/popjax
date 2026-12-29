"""CMDModel on a toy isochrone grid: basis/hess consistency and fixed templates."""

import numpy as np
import jax
import jax.numpy as jnp

from popjax.bc import BCTable
from popjax.hess import HessGrid, Response
from popjax.isogrid import EEPGrid
from popjax.model import CMDModel


def _toy_bc():
    lt = np.log10(np.array([3000., 3500, 4000, 5000, 6000, 8000, 10000]))
    lg = np.array([0., 1, 2, 3, 4, 5])
    fe = np.array([-2., -1, -0.5, 0, 0.5])
    av = np.array([0., 0.5, 1, 2])
    F, A, T, G = np.meshgrid(fe, av, lt, lg, indexing="ij")
    bc = np.stack([-1.2 * A + 3 * (T - 3.7) - 0.5, -0.8 * A], -1)
    return BCTable(lt, lg, fe, av, bc, ["b1", "b2"])


def _toy_grid():
    la = np.array([9.0, 9.5, 10.0])
    mh = np.array([-1.0, -0.5])
    ne = 30
    v = np.zeros((3, 2, ne, 7))
    for i, a in enumerate(la):
        for j, m in enumerate(mh):
            e = np.linspace(0, 1, ne)
            mini = 0.1 + (1.2 - 0.3 * (a - 9)) * e                  # 0.1 .. ~1.2 Msun
            v[i, j, :, 0] = 3.5 + 0.3 * e - 0.02 * m                # logTe
            v[i, j, :, 1] = -2.0 + 2.5 * e                          # logL
            v[i, j, :, 2] = 5.0 - 1.0 * e                           # logg
            v[i, j, :, 3] = np.log10(mini)                          # logMcur
            v[i, j, :, 4] = np.log10(mini)                          # logMini
            v[i, j, :, 5] = np.log10(np.gradient(mini))             # logdMini
            v[i, j, :, 6] = 0.0                                     # dFeH
    return EEPGrid(la, mh, v, segments=(10, 10, 9))


def _model(templates=None):
    hg = HessGrid(color_range=(-1.0, 2.0), dcolor=0.1, mag_range=(14.0, 26.0), dmag=0.2,
                  blue="b1", red="b2", step=0.05, pad=1.0)
    R = Response.gaussian(hg, lambda m: 0.05 + 0 * m, lambda m: 0.05 + 0 * m)
    comps = [(9.0, 9.5, -1.0), (9.5, 10.0, -0.5)]
    return CMDModel(_toy_grid(), _toy_bc(), R, comps, nsub=2, nq=3, templates=templates), R


def _params(mass):
    return dict(mass=jnp.asarray(mass, jnp.float32), dmod=18.5, av=0.1, alpha=jnp.array([1.3, 2.3]), fb=0.3)


def test_hess_is_mass_weighted_basis():
    model, _ = _model()
    p = _params([1e4, 3e4])
    h = np.asarray(model.hess(p))
    b = np.asarray(model.basis(p))
    assert b.shape[0] == 2 and h.sum() > 10
    np.testing.assert_allclose(h, np.tensordot(np.asarray(p["mass"]), b, 1), rtol=2e-4, atol=1e-6)


def test_template_amplitudes_append_to_mass():
    base, R = _model()
    rng = np.random.default_rng(0)
    A = rng.uniform(17, 24, 500)
    B = A - rng.uniform(0.0, 1.5, 500)
    T = CMDModel.template_from_points(R, A, B)
    assert 0 < T.sum() <= 500 * (1 + 1e-5)       # float32 sum
    model, _ = _model(templates=T)
    assert model.ncomp == 2 and model.ntemp == 1 and model.nmass == 3
    p0 = _params([1e4, 3e4])
    p1 = _params([1e4, 3e4, 2.5])
    np.testing.assert_allclose(np.asarray(model.hess(p1)), np.asarray(base.hess(p0)) + 2.5 * T, rtol=2e-4, atol=1e-5)
    b = np.asarray(model.basis(p1))
    assert b.shape[0] == 3
    np.testing.assert_allclose(b[2], T, rtol=1e-6)
    g = jax.grad(lambda m: jnp.sum(model.hess(_params(m))))(jnp.array([1e4, 3e4, 2.5]))
    np.testing.assert_allclose(float(g[2]), T.sum(), rtol=1e-4)


def test_zero_point_shift():
    """A zero point on band 0 only equals shifting the input mags of that band."""
    model, _ = _model()
    p = _params([1e4, 3e4])
    p0 = dict(p, zp=jnp.zeros(2))
    np.testing.assert_allclose(np.asarray(model.hess(p0)), np.asarray(model.hess(p)), rtol=1e-6)
    p1 = dict(p, zp=jnp.array([0.05, 0.0]))
    h1 = np.asarray(model.hess(p1))
    assert np.abs(h1 - np.asarray(model.hess(p))).max() > 0
    g = jax.grad(lambda z: model.hess(dict(p, zp=z)).sum())(jnp.array([0.05, 0.0]))
    assert np.all(np.isfinite(np.asarray(g)))


def _toy_grid_hb():
    """Like _toy_grid, with post-tip segments (3, 5, 4) after the 30 pre-tip rows."""
    la = np.array([9.0, 9.5, 10.0])
    mh = np.array([-1.0, -0.5])
    seg = (10, 10, 9, 3, 5, 4)
    ne = sum(seg) + 1
    v = np.zeros((3, 2, ne, 7))
    for i, a in enumerate(la):
        for j, m in enumerate(mh):
            e = np.linspace(0, 1, ne)
            mini = 0.1 + (1.2 - 0.3 * (a - 9)) * e
            hb = np.arange(ne) > 29
            # post-tip: hot HB whose temperature rises as the initial (and so HB) mass drops
            logte = np.where(hb, 3.75 + 0.6 * (1.0 - mini), 3.5 + 0.3 * e - 0.02 * m)
            v[i, j, :, 0] = logte
            v[i, j, :, 1] = np.where(hb, 1.7, -2.0 + 2.5 * e)
            v[i, j, :, 2] = np.where(hb, 2.5, 5.0 - 1.0 * e)
            v[i, j, :, 3] = np.log10(mini)
            v[i, j, :, 4] = np.log10(mini)
            v[i, j, :, 5] = np.log10(np.gradient(mini))
    return EEPGrid(la, mh, v, segments=seg)


def test_hb_spread_conserves_numbers_and_smears():
    hg = HessGrid(color_range=(-1.0, 2.0), dcolor=0.05, mag_range=(14.0, 26.0), dmag=0.2,
                  blue="b1", red="b2", step=0.02, pad=1.0)
    R = Response.gaussian(hg, lambda m: 0.01 + 0 * m, lambda m: 0.01 + 0 * m)
    comps = [(9.4, 9.8, -1.0)]
    g = _toy_grid_hb()
    p = _params([1e5])
    m0 = CMDModel(g, _toy_bc(), R, comps, nsub=2, nq=3)
    m1 = CMDModel(g, _toy_bc(), R, comps, nsub=2, nq=3, hb_spread=0.05, hb_nodes=4)
    h0, h1 = np.asarray(m0.hess(p)), np.asarray(m1.hess(p))
    assert abs(h1.sum() / h0.sum() - 1) < 0.02
    assert np.abs(h1 - h0).max() > 0
    assert np.all(np.abs(m1.hb_dlogage) > 0)
    # the HB occupies more colour bins with the spread
    assert (h1 > 1e-3 * h1.max()).sum() > (h0 > 1e-3 * h0.max()).sum()
    gr = jax.grad(lambda d: m1.hess(dict(p, dmod=d)).sum())(18.5)
    assert np.isfinite(float(gr))


def test_grid_photometry_matches_bc_when_mags_agree():
    """photometry='grid' with tabulated mags equal to the BC-table mags gives the same Hess diagram."""
    g = _toy_grid()
    bct = _toy_bc()
    v = np.asarray(g.values)
    q = {k: v[..., i] for i, k in enumerate(g.quantities)}
    mags = np.zeros(v.shape[:3] + (2,))
    for j, m in enumerate(np.asarray(g.mh)):
        mags[:, j] = np.asarray(bct.mags(jnp.asarray(q["logTe"][:, j]), jnp.asarray(q["logL"][:, j]),
                                         jnp.asarray(q["logg"][:, j]), jnp.float32(m), 0.0))
    gm = EEPGrid(g.logage, g.mh, v, mags=mags, magnames=["DECAM_B1MAG", "DECAM_B2MAG"], segments=g.segments)
    hg = HessGrid(color_range=(-1.0, 2.0), dcolor=0.1, mag_range=(14.0, 26.0), dmag=0.2,
                  blue="b1", red="b2", step=0.05, pad=1.0)
    R = Response.gaussian(hg, lambda m: 0.05 + 0 * m, lambda m: 0.05 + 0 * m)
    comps = [(9.0, 9.5, -1.0), (9.5, 10.0, -0.5)]
    p = _params([1e4, 3e4])
    h_bc = np.asarray(CMDModel(gm, bct, R, comps, nsub=2, nq=3).hess(p))
    h_grid = np.asarray(CMDModel(gm, bct, R, comps, nsub=2, nq=3, photometry="grid").hess(p))
    assert h_bc.sum() > 10
    np.testing.assert_allclose(h_grid, h_bc, rtol=2e-3, atol=1e-3 * h_bc.max())
