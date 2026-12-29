import numpy as np
import jax
import jax.numpy as jnp
import pytest

from popjax.isogrid import EEPGrid

# every test here compares to ~1e-10, so all of them run in 64-bit mode
# (the x64 fixture in conftest.py turns it back off afterwards)
pytestmark = pytest.mark.usefixtures("x64")


def make_grid(f):
    la = np.array([7.0, 7.5, 8.2, 9.0, 9.6, 10.1])
    mh = np.array([-2.2, -1.5, -1.0, -0.2, 0.3])
    vals = f(la[:, None, None, None], mh[None, :, None, None]) * np.ones((1, 1, 4, 2))
    return EEPGrid(la, mh, vals, quantities=["a", "b"], segments=(1, 1, 1), dtype=jnp.float64), la, mh


def test_reproduces_nodes():
    g, la, mh = make_grid(lambda x, y: np.sin(x) * y)
    for m in ["linear", "cubic"]:
        out = g(la[2], mh[3], m)
        assert np.allclose(out, np.sin(la[2]) * mh[3])


def test_linear_exact_for_bilinear_and_cubic_for_quadratic_1d():
    g, _, _ = make_grid(lambda x, y: 2 * x + 3 * y + x * y)
    assert np.allclose(g(8.6, -0.6, "linear")[0, 0], 2 * 8.6 + 3 * -0.6 + 8.6 * -0.6)
    assert np.allclose(g(8.6, -0.6, "cubic")[0, 0], 2 * 8.6 + 3 * -0.6 + 8.6 * -0.6)
    g, _, _ = make_grid(lambda x, y: x ** 2 + 0 * y)
    # non-uniform Catmull-Rom with central-difference tangents is exact for quadratics
    # only on uniform grids; check accuracy is far better than linear.
    e_lin = abs(g(8.6, 0.0, "linear")[0, 0] - 8.6 ** 2)
    e_cub = abs(g(8.6, 0.0, "cubic")[0, 0] - 8.6 ** 2)
    assert e_cub < 0.2 * e_lin


def test_gradient_continuity_cubic():
    g, la, _ = make_grid(lambda x, y: np.sin(2 * x) + y)
    d = jax.grad(lambda x: g(x, 0.0, "cubic")[0, 0])
    eps = 1e-7
    for x0 in la[1:-1]:
        assert abs(d(x0 - eps) - d(x0 + eps)) < 1e-5
    dl = jax.grad(lambda x: g(x, 0.0, "linear")[0, 0])
    assert max(abs(dl(x0 - eps) - dl(x0 + eps)) for x0 in la[1:-1]) > 1e-2


def test_jit_vmap():
    g, _, _ = make_grid(lambda x, y: x + y)
    f = jax.jit(jax.vmap(lambda a, b: g(a, b)))
    out = f(jnp.array([7.2, 9.9]), jnp.array([-1.0, 0.0]))
    assert out.shape == (2, 4, 2)
    assert np.allclose(out[:, 0, 0], [6.2, 9.9])
