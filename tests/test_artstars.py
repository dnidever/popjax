"""Tests of popjax.artstars: completeness and error kernels from artificial stars.

The artificial stars are drawn from a known model (magnitude-dependent
Gaussian errors with a faint-end bias, logistic completeness in each band),
so the AST-based response can be compared with the exact analytic one from
:meth:`popjax.hess.Response.gaussian`.
"""

import numpy as np
import pytest

from popjax.artstars import DEFAULT_SPLIT, ArtificialStars, empirical_response
from popjax.hess import HessGrid, Response


def sig(m):
    """Photometric 1-sigma error [mag] vs true magnitude."""
    return 0.01 + 0.12 * np.exp(np.asarray(m) - 24.0)


def bias(m):
    """Mean output - input [mag] vs true magnitude (faint stars measured too bright)."""
    return -0.04 * np.exp(np.asarray(m) - 24.0)


def logistic(m50, alpha=2.63):
    """Logistic completeness with 50% point ``m50``."""
    return lambda m: 1.0 / (1.0 + np.exp(alpha * (np.asarray(m) - m50)))


COMP_A, COMP_B = logistic(24.8), logistic(24.3)


@pytest.fixture(scope="module")
def grid():
    """Small Hess grid (g-i, i) for the tests."""
    return HessGrid(color_range=(-0.5, 1.5), dcolor=0.1, mag_range=(20.0, 24.0), dmag=0.1,
                    step=0.02, pad=0.5)


def correlated_normals(rng, n, rho):
    """Two standard-normal arrays with correlation ``rho``."""
    zb = rng.standard_normal(n)
    za = rho * zb + np.sqrt(1 - rho ** 2) * rng.standard_normal(n)
    return za, zb


def make_ast(n=300_000, seed=1, blend_frac=0.0, blend_dm=0.75, rho=0.0):
    """Draw artificial stars from the analytic model; optionally add blends.

    A fraction ``blend_frac`` of the stars is measured ``blend_dm`` mag too
    bright in both bands (a crowding blend).  ``rho`` is the correlation of
    the two bands' Gaussian errors.
    """
    rng = np.random.default_rng(seed)
    b = rng.uniform(19.0, 25.5, n)
    a = b + rng.uniform(-1.0, 2.0, n)
    za, zb = correlated_normals(rng, n, rho)
    ao = a + bias(a) + sig(a) * za
    bo = b + bias(b) + sig(b) * zb
    if blend_frac > 0:
        bl = rng.random(n) < blend_frac
        ao = np.where(bl, ao - blend_dm, ao)
        bo = np.where(bl, bo - blend_dm, bo)
    rec = (rng.random(n) < COMP_A(a)) & (rng.random(n) < COMP_B(b))
    ao = np.where(rec, ao, 99.999)
    bo = np.where(rec, bo, 99.999)
    return ArtificialStars(a, b, ao, bo)


@pytest.fixture(scope="module")
def ast():
    """Artificial stars from the analytic model, without blends."""
    return make_ast()


def test_recovery_flag_from_sentinel(ast):
    """Output mags of 99.999 mark unrecovered stars."""
    assert 0.3 < ast.recovered.mean() < 0.95
    assert np.all(ast.a_out[ast.recovered] < 50)


def test_completeness_matches_truth(grid, ast):
    """The smoothed recovered fraction reproduces comp_a(A) * comp_b(B)."""
    comp = ast.completeness(grid)
    A, B = np.meshgrid(grid.a_centers, grid.b_centers, indexing="ij")
    truth = COMP_A(A) * COMP_B(B)
    c, m = grid.color_mag(A, B)
    inside = (c > -0.4) & (c < 1.4) & (m > 20.0) & (m < 24.0)     # well covered by the ASTs
    err = np.abs(comp - truth)[inside]
    assert err.mean() < 0.01
    assert err.max() < 0.05


def test_kernel_columns_normalized(grid, ast):
    """Columns of the kernels sum to 1 away from the grid edges, with and without classes."""
    RA, RB = ast.kernels(grid, split_edges=None)
    assert RA.shape == (grid.na, grid.na) and RB.shape == (grid.nb, grid.nb)
    assert np.allclose(RB.sum(0)[50:-50], 1.0, atol=1e-6)
    RAs, RBs = ast.kernels(grid)
    ncls = len(DEFAULT_SPLIT) + 1
    assert RAs.shape == (ncls, grid.na, grid.na) and RBs.shape == (ncls, grid.nb, grid.nb)
    mid = (grid.a_centers > 20.5) & (grid.a_centers < 23.5)     # far from the grid edges
    assert np.allclose(RAs.sum(1)[:, mid], 1.0, atol=1e-5)          # each class's blue kernel is normalized
    col = np.abs(RBs.sum(0) - RB).sum(0)                           # the red classes add up to the full kernel
    mid_b = (grid.b_centers > 20.5) & (grid.b_centers < 23.5)
    assert np.max(col[mid_b]) < 0.05


def test_kernel_bias_and_width(grid, ast):
    """The kernel mean and spread at a faint magnitude match the input model."""
    _, RB = ast.kernels(grid, split_edges=None)
    x = grid.b_centers
    k = np.argmin(np.abs(x - 24.0))
    p = RB[:, k]
    mean = np.sum(p * x) - x[k]
    sd = np.sqrt(np.sum(p * (x - x[k] - mean) ** 2))
    assert abs(mean - bias(24.0)) < 0.01
    assert abs(sd - sig(24.0)) / sig(24.0) < 0.15


def test_hess_matches_gaussian_response(grid, ast):
    """Through a toy population, the AST response agrees with the exact analytic one."""
    Rg = Response.gaussian(grid, sig, sig, comp_blue=COMP_A, comp_red=COMP_B, bias_blue=bias, bias_red=bias)
    Ra = Response.from_artificial_stars(grid, ast)
    rng = np.random.default_rng(3)
    B = rng.uniform(19.6, 24.4, 20_000)
    A = B + 0.4 + 0.15 * (B - 22.0) + 0.05 * rng.standard_normal(B.size)
    A, B = A.astype(np.float32), B.astype(np.float32)
    w = np.ones_like(A)
    hg = np.asarray(Rg.hess(A, B, w))
    ha = np.asarray(Ra.hess(A, B, w))
    assert abs(ha.sum() / hg.sum() - 1) < 0.01
    assert np.abs(ha - hg).sum() / hg.sum() < 0.04


def test_blend_tail_is_captured(grid):
    """A 10% population of blends shows up as a bright tail in the kernel and in the summary."""
    ast = make_ast(blend_frac=0.10, seed=2)
    _, RB = ast.kernels(grid, split_edges=None)
    x = grid.b_centers
    k = np.argmin(np.abs(x - 22.0))
    tail = RB[x < x[k] - 0.5, k].sum()
    assert abs(tail - 0.10) < 0.02
    rows = [r for r in ast.summary() if abs(r["mag"] - 22.25) < 0.01]
    assert rows and rows[0]["tail_bright"] == pytest.approx(0.10, abs=0.02)
    assert rows[0]["corr"] > 0.5            # blends correlate the two bands' errors


def test_correlated_blends_need_classes(grid):
    """With blends (both bands brighter together), the class-split response matches a direct
    Monte Carlo of the observations much better than independent per-band kernels."""
    ast = make_ast(blend_frac=0.10, seed=4)
    rng = np.random.default_rng(5)
    B = rng.uniform(19.6, 24.4, 2_000)
    A = B + 0.4 + 0.15 * (B - 22.0)
    nrep = 200                                   # Monte Carlo truth with the same error model
    At, Bt = np.repeat(A, nrep), np.repeat(B, nrep)
    Ao = At + bias(At) + sig(At) * rng.standard_normal(At.size)
    Bo = Bt + bias(Bt) + sig(Bt) * rng.standard_normal(Bt.size)
    bl = rng.random(At.size) < 0.10
    Ao, Bo = np.where(bl, Ao - 0.75, Ao), np.where(bl, Bo - 0.75, Bo)
    det = (rng.random(At.size) < COMP_A(At)) & (rng.random(At.size) < COMP_B(Bt))
    truth = grid.bin_data(Ao[det], Bo[det]) / nrep
    A32, B32 = A.astype(np.float32), B.astype(np.float32)
    w = np.ones_like(A32)
    l1 = {}
    for name, edges in (("indep", None), ("classes", DEFAULT_SPLIT)):
        h = np.asarray(ast.response(grid, split_edges=edges).hess(A32, B32, w))
        l1[name] = np.abs(h - truth).sum() / truth.sum()
    assert l1["classes"] < 0.08
    assert l1["indep"] > 2 * l1["classes"]


def test_correlated_core_errors(grid):
    """Correlated Gaussian errors (rho = 0.6, no blends) are kept by the scatter-scaled classes."""
    rho = 0.6
    ast = make_ast(rho=rho, seed=6)
    rng = np.random.default_rng(7)
    B = rng.uniform(19.6, 24.4, 2_000)
    A = B + 0.4 + 0.15 * (B - 22.0)
    nrep = 200
    At, Bt = np.repeat(A, nrep), np.repeat(B, nrep)
    za, zb = correlated_normals(rng, At.size, rho)
    Ao, Bo = At + bias(At) + sig(At) * za, Bt + bias(Bt) + sig(Bt) * zb
    det = (rng.random(At.size) < COMP_A(At)) & (rng.random(At.size) < COMP_B(Bt))
    truth = grid.bin_data(Ao[det], Bo[det]) / nrep
    A32, B32 = A.astype(np.float32), B.astype(np.float32)
    w = np.ones_like(A32)
    l1 = {}
    for name, edges in (("indep", None), ("classes", DEFAULT_SPLIT)):
        h = np.asarray(ast.response(grid, split_edges=edges).hess(A32, B32, w))
        l1[name] = np.abs(h - truth).sum() / truth.sum()
    assert l1["classes"] < 0.7 * l1["indep"]     # (the 2,000-point Monte Carlo has a noise floor of ~0.1)


def test_split_units_validated(grid, ast):
    """An unknown split_units raises ValueError."""
    with pytest.raises(ValueError):
        ast.kernels(grid, split_units="furlongs")


def test_from_match(tmp_path):
    """MATCH fake files: differences of 99.99 mean not recovered."""
    f = tmp_path / "test.fake"
    f.write_text("# in1 in2 d1 d2\n22.0 21.5 0.01 -0.02\n25.0 24.0 99.99 99.99\n23.0 22.1 -0.05 0.03\n")
    ast = ArtificialStars.from_match(f)
    assert len(ast) == 3
    assert ast.recovered.tolist() == [True, False, True]
    assert ast.b_out[2] == pytest.approx(22.13)


def test_empirical_response_needs_stars():
    """Too few stars for any node raises a clear error."""
    x = np.arange(100) * 0.02
    with pytest.raises(ValueError):
        empirical_response(x, 0.02, np.array([1.0, 1.1]), np.array([0.0, 0.01]), min_stars=50)


def test_extra_sigma_adds_in_quadrature(grid, ast):
    """extra_sigma convolves the kernels with a Gaussian: the variance grows by extra_sigma**2."""
    x = grid.b_centers
    k = np.argmin(np.abs(x - 22.0))

    def sd(R):
        """Standard deviation [mag] of the summed red-band kernel column at i = 22."""
        p = np.asarray(R.RB).sum(0)[:, k] if np.asarray(R.RB).ndim == 3 else np.asarray(R.RB)[:, k]
        p = p / p.sum()
        mu = np.sum(p * x)
        return np.sqrt(np.sum(p * (x - mu) ** 2))

    s0 = sd(ast.response(grid))
    s1 = sd(ast.response(grid, extra_sigma=0.05))
    assert abs(s1 ** 2 - s0 ** 2 - 0.05 ** 2) < 0.15 * 0.05 ** 2
