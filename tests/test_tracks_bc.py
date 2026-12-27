import numpy as np
import jax
import jax.numpy as jnp

from popjax.bc import BCTable
from popjax.tracks import TrackSet, make_isochrones


def _toy_tracks():
    """Tracks with log t = a(e) - 2.5 log M: the isochrone mass at each EEP is known exactly."""
    mass = np.geomspace(0.1, 10.0, 40)
    ne = 50
    e = np.arange(ne)
    a = 9.0 + 0.02 * e
    lm = np.log10(mass)[:, None]
    lt = a[None, :] - 2.5 * lm
    data = dict(star_age=10 ** lt, star_mass=mass[:, None] * (1 - 0.001 * e[None, :]),
                log_L=0.3 * e[None, :] / ne + 4 * lm, log_Teff=3.7 + 0.5 * lm - 0.001 * e[None, :],
                log_g=4.4 - lm + 0 * e[None, :], log_surf_z=np.full((40, ne), np.log10(0.014)),
                surface_h1=np.full((40, ne), 0.7))
    nrow = np.full(40, ne)
    nrow[-5:] = 30  # massive tracks end early
    for k in range(35, 40):
        for v in data.values():
            v[k, 30:] = np.nan
    return TrackSet(mass, data, nrow, feh=0.0, Yinit=0.27, Zinit=0.014 * 0.716 / 0.7), a


def test_make_isochrones_exact_power_law():
    ts, a = _toy_tracks()
    T = np.array([9.5, 9.9])
    iso = make_isochrones(ts, T)
    for i, t in enumerate(T):
        m_exp = 10 ** ((a - t) / 2.5)
        ok = np.isfinite(iso["initial_mass"][i])
        inside = (m_exp > 0.1) & (m_exp < 10.0)
        inside[30:] &= m_exp[30:] < ts.mass[-6]  # EEPs >= 30 only exist in lower-mass tracks
        assert np.array_equal(ok, inside)
        np.testing.assert_allclose(iso["initial_mass"][i][ok], m_exp[ok], rtol=1e-6)
        np.testing.assert_allclose(iso["log_g"][i][ok], 4.4 - np.log10(m_exp[ok]), atol=1e-6)
    # surface [Fe/H] equals the initial one when Z/X is unchanged
    np.testing.assert_allclose(iso["feh_surf"][np.isfinite(iso["feh_surf"])], 0.0, atol=1e-3)


def _toy_bc():
    lt = np.log10(np.array([3000., 3500, 4000, 5000, 6000, 8000, 10000]))
    lg = np.array([0., 1, 2, 3, 4, 5])
    fe = np.array([-2., -1, -0.5, 0, 0.5])
    av = np.array([0., 0.5, 1, 2])
    F, A, T, G = np.meshgrid(fe, av, lt, lg, indexing="ij")
    bc = np.stack([0.1 * F - 1.2 * A + 3 * (T - 3.7) + 0.05 * G, -0.8 * A + 0.02 * G + F], -1)
    return BCTable(lt, lg, fe, av, bc, ["b1", "b2"], dtype=jnp.float64)


def test_bc_reproduces_linear_functions():
    jax.config.update("jax_enable_x64", True)
    t = _toy_bc()
    x = (np.array([3.6, 3.75, 3.9]), np.array([1.3, 2.7, 4.5]), np.array([-1.7, -0.2, 0.3]), np.array([0.0, 0.7, 1.9]))
    exp = np.stack([0.1 * x[2] - 1.2 * x[3] + 3 * (x[0] - 3.7) + 0.05 * x[1], -0.8 * x[3] + 0.02 * x[1] + x[2]], -1)
    for cubic in (True, False):
        np.testing.assert_allclose(np.asarray(t(*x, cubic_tg=cubic)), exp, atol=1e-10)


def test_bc_grad_and_jit():
    jax.config.update("jax_enable_x64", True)
    t = _toy_bc()
    f = jax.jit(lambda lte: t(lte, 3.0, -0.5, 0.2)[..., 0].sum())
    g = jax.grad(f)(jnp.array([3.65, 3.8]))
    np.testing.assert_allclose(np.asarray(g), 3.0, atol=1e-8)


def test_isochrone_low_end_is_lowest_track():
    from popjax.tracks import iso_columns
    ts, a = _toy_tracks()
    # the 0.1 Msun toy track spans log age 11.5-12.48; 11.737 falls between EEPs
    iso = make_isochrones(ts, np.array([11.7, 11.737]))
    for i in range(2):
        c = iso_columns(iso, i)
        np.testing.assert_allclose(c["initial_mass"][0], ts.mass[0], rtol=1e-6)
        assert np.all(np.diff(c["initial_mass"]) > 0)


def test_interpolate_tracksets_linear_in_feh():
    from popjax.tracks import interpolate_tracksets
    ts0, _ = _toy_tracks()
    sets = []
    for fe in (-1.0, -0.5, 0.0, 0.5):
        data = {k: v.copy() for k, v in ts0.data.items()}
        data["log_Teff"] = data["log_Teff"] + 0.1 * fe
        sets.append(TrackSet(ts0.mass, data, ts0.nrow, fe, 0.25, 0.014 * 10 ** fe))
    for meth in ("linear", "cubic"):
        t = interpolate_tracksets(sets, -0.2, meth)
        np.testing.assert_allclose(t.data["log_Teff"][:, :30], ts0.data["log_Teff"][:, :30] - 0.02, atol=1e-10)
        np.testing.assert_allclose(t.Zinit, 0.014 * 10 ** -0.2, rtol=1e-10)
        assert t.feh == -0.2


def test_bad_track_is_repaired():
    ts, _ = _toy_tracks()
    data = {k: v.copy() for k, v in ts.data.items()}
    data["star_age"][10] /= 3.0                     # a track that evolves too fast for its mass
    bad = TrackSet(ts.mass, data, ts.nrow, 0.0, 0.27, 0.0143)
    rows = (0, 30)                                  # the toy tracks have 50 EEPs
    assert bad.bad_tracks(rows=rows) == [10]
    fixed = bad.repaired(rows=rows)
    assert fixed.repaired_masses == [float(ts.mass[10])]
    np.testing.assert_allclose(fixed.data["star_age"][10, :30], ts.data["star_age"][10, :30], rtol=1e-6)
    assert ts.bad_tracks(rows=rows) == []
