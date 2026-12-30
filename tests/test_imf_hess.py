import numpy as np
import jax
import jax.numpy as jnp
from scipy.integrate import quad

from popjax.imf import PowerLawIMF, kroupa
from popjax.hess import HessGrid, Response, deposit_cic, poisson_lr


def test_imf_normalisation_and_integrals():
    imf = kroupa()
    lo, hi = imf.mnorm
    assert abs(float(imf.mass(lo, hi - lo)) - 1.0) < 1e-5
    f = lambda m: float(imf.dndm(m))
    for a, b in [(0.1, 0.4), (0.3, 0.9), (0.9, 1.2), (5.0, 40.0)]:
        exp = quad(f, a, b, points=[0.5] if a < 0.5 < b else None)[0]
        np.testing.assert_allclose(float(imf.number(a, b - a)), exp, rtol=2e-5)


def test_imf_tiny_interval_and_alpha_one():
    imf = PowerLawIMF((1.0,), (0.1, 100.0), (0.1, 100.0))
    m, dm = 0.87, 1e-5                      # an RGB-like interval in float32
    np.testing.assert_allclose(float(imf.number(m, dm)), float(imf.dndm(m)) * dm, rtol=1e-4)
    g = jax.grad(lambda a: PowerLawIMF((a,), (0.1, 100.0), (0.1, 100.0)).number(0.5, 0.2))(1.0)
    gp = (float(PowerLawIMF((1.001,), (0.1, 100.0), (0.1, 100.0)).number(0.5, 0.2))
          - float(PowerLawIMF((0.999,), (0.1, 100.0), (0.1, 100.0)).number(0.5, 0.2))) / 0.002
    assert np.isfinite(float(g)) and abs(float(g) - gp) < 1e-3 * max(1.0, abs(gp))


def test_deposit_conserves_weight():
    a = jnp.array([1.03, 2.51, 3.977])
    b = jnp.array([0.51, 1.234, 2.0])
    w = jnp.array([1.0, 2.0, 0.5])
    H = deposit_cic(a, b, w, 0.0, 0.0, 0.1, 50, 40)
    np.testing.assert_allclose(float(H.sum()), 3.5, rtol=1e-6)
    # centroid is preserved by bilinear assignment
    ac = (np.arange(50) + 0.5) * 0.1
    np.testing.assert_allclose(float((H.sum(1) * ac).sum()), float((w * a).sum()), rtol=1e-5)


def _grid():
    return HessGrid(color_range=(-0.5, 2.0), dcolor=0.1, mag_range=(16.0, 24.0), dmag=0.2, step=0.02, pad=1.0)


def test_response_counts_and_shift_gradient():
    g = _grid()
    R = Response.gaussian(g, lambda m: 0.02 + 0 * m, lambda m: 0.02 + 0 * m)
    A = jnp.array([20.6, 21.31])
    B = jnp.array([20.0, 20.5])
    w = jnp.array([10.0, 5.0])
    h = R.hess(A, B, w)
    np.testing.assert_allclose(float(h.sum()), 15.0, rtol=2e-3)
    # the first star (color 0.6, mag 20.0) lands at the right bin
    ic, im = np.unravel_index(int(jnp.argmax(h)), h.shape)
    assert abs(g.color_edges[ic] + 0.05 - 0.6) <= 0.1 and abs(g.mag_edges[im] + 0.1 - 20.0) <= 0.2
    # d(model)/d(distance) is finite and matches finite differences
    # data: the same stars 0.03 mag fainter, plus a flat background in every bin
    data = R.hess(A + 0.03, B + 0.03, w) + 0.05
    f = lambda d: poisson_lr(R.hess(A + d, B + d, w) + 0.05, data)
    gr = float(jax.grad(f)(0.0))
    fd = (float(f(0.005)) - float(f(-0.005))) / 0.01
    assert np.isfinite(gr) and abs(gr - fd) < 0.02 * max(1.0, abs(fd))
    assert gr < 0      # moving the model towards the data lowers the statistic


def test_completeness_scales_counts():
    g = _grid()
    R = Response.gaussian(g, lambda m: 0.03 + 0 * m, lambda m: 0.03 + 0 * m,
                          comp_red=lambda m: np.where(m < 22.0, 1.0, 0.25))
    h1 = R.hess(jnp.array([21.0]), jnp.array([20.0]), jnp.array([1.0]))
    h2 = R.hess(jnp.array([24.0]), jnp.array([23.0]), jnp.array([1.0]))
    np.testing.assert_allclose(float(h1.sum()), 1.0, rtol=2e-3)
    np.testing.assert_allclose(float(h2.sum()), 0.25, rtol=2e-3)


def test_gaussian_response_wings():
    from popjax.hess import gaussian_response
    x = np.arange(-5, 5, 0.01)
    sig = lambda m: 0.05 + 0 * m
    p0 = gaussian_response(x, 0.01, sig)
    p1 = gaussian_response(x, 0.01, sig, wing_frac=0.2, wing_scale=4.0)
    j = len(x) // 2
    assert np.isclose(p1[:, j].sum(), 1.0, atol=1e-6) and np.isclose(p0[:, j].sum(), 1.0, atol=1e-6)
    far = np.abs(x - x[j]) > 0.3          # > 6 core sigma: only the wings reach
    assert np.isclose(p1[far, j].sum(), 0.2 * 0.1336, rtol=0.05) and p0[far, j].sum() < 1e-6   # 0.2 * P(|z| > 1.5)


def test_response_is_a_jit_argument():
    """A Response can be passed to a jitted function (its HessGrid is hashable static data)."""
    import jax
    from popjax.hess import HessGrid, Response
    hg = HessGrid(color_range=(-0.5, 1.5), dcolor=0.1, mag_range=(18.0, 22.0), dmag=0.1, step=0.05, pad=0.3)
    hg2 = HessGrid(color_range=(-0.5, 1.5), dcolor=0.1, mag_range=(18.0, 22.0), dmag=0.1, step=0.05, pad=0.3)
    assert hg == hg2 and hash(hg) == hash(hg2)
    R = Response.gaussian(hg, lambda m: 0.02 + 0 * m, lambda m: 0.02 + 0 * m)
    H = jax.numpy.ones((hg.na, hg.nb), jax.numpy.float32)
    tot = jax.jit(lambda r, h: r.apply(h).sum())(R, H)
    assert float(tot) > 0
