"""popjax quickstart on a toy isochrone grid (runs in a few seconds on a CPU).

The toy grid and bolometric corrections stand in for a real EEP grid
(``EEPGrid.load``) and the MIST BC tables (``BCTable.load``).
"""
import numpy as np
import jax
import jax.numpy as jnp

from popjax import BCTable, CMDModel, EEPGrid, HessGrid, Posterior, Response, map_fit


def toy_bc():
    """BC table on (logTe, logg, [Fe/H], A_V) for two bands b1, b2."""
    lt = np.log10(np.array([3000., 3500, 4000, 5000, 6000, 8000, 10000]))
    lg = np.array([0., 1, 2, 3, 4, 5])
    fe = np.array([-2., -1, -0.5, 0, 0.5])
    av = np.array([0., 0.5, 1, 2])
    F, A, T, G = np.meshgrid(fe, av, lt, lg, indexing="ij")
    bc = np.stack([-1.2 * A + 3 * (T - 3.7) - 0.5, -0.8 * A], -1)
    return BCTable(lt, lg, fe, av, bc, ["b1", "b2"])


def toy_grid():
    """3 ages x 2 [M/H] x 30 EEPs of a fake main sequence."""
    la, mh, ne = np.array([9.0, 9.5, 10.0]), np.array([-1.0, -0.5]), 30
    v = np.zeros((3, 2, ne, 7))           # quantities: popjax.eep.QUANTITIES
    e = np.linspace(0, 1, ne)
    for i, a in enumerate(la):
        for j, m in enumerate(mh):
            mini = 0.1 + (1.2 - 0.3 * (a - 9)) * e
            v[i, j, :, 0] = 3.5 + (0.35 - 0.1 * (a - 9)) * e - 0.05 * m   # logTe: cooler turnoff when older
            v[i, j, :, 1] = -2.0 + (2.8 - 0.8 * (a - 9)) * e              # logL: fainter turnoff when older
            v[i, j, :, 2] = 5.0 - 1.0 * e                 # logg
            v[i, j, :, 3] = np.log10(mini)                # logMcur
            v[i, j, :, 4] = np.log10(mini)                # logMini
            v[i, j, :, 5] = np.log10(np.gradient(mini))   # logdMini
    return EEPGrid(la, mh, v, segments=(10, 10, 9))


# 1. Hess diagram binning and the observational response
hg = HessGrid(color_range=(-1.0, 2.0), dcolor=0.1, mag_range=(14.0, 26.0), dmag=0.2,
              blue="b1", red="b2", step=0.05, pad=1.0)
sigma = lambda m: 0.02 + 0.1 * np.exp(np.asarray(m) - 24.0)           # error vs true mag
comp = lambda m: 1.0 / (1.0 + np.exp(2.6 * (np.asarray(m) - 25.0)))   # 50% at 25 mag
R = Response.gaussian(hg, sigma, sigma, comp_blue=comp, comp_red=comp)

# 2. SFH components: boxes in (log age, [Fe/H]) whose amplitude is the mass formed
comps = [(9.0, 9.5, -1.0), (9.5, 10.0, -0.5)]
model = CMDModel(toy_grid(), toy_bc(), R, comps, nsub=2, nq=3)

# 3. Expected Hess diagram, and its gradient
truth = dict(mass=jnp.array([2e5, 5e5]), dmod=18.5, av=0.1, alpha=jnp.array([1.3, 2.3]), fb=0.3)
hess = jax.jit(model.hess)
expected = hess(truth)
print("expected stars:", float(expected.sum()))
dN_ddmod = jax.grad(lambda d: hess({**truth, "dmod": d}).sum())(18.5)
print("d(total)/d(dmod):", float(dN_ddmod))

# 4. A Poisson mock, and a MAP fit of masses, distance and extinction
data = np.random.default_rng(1).poisson(np.asarray(expected)).astype(float)
start = dict(dmod=18.3, av=0.2, alpha=np.array([1.3, 2.3]), fb=0.3)
post = Posterior(model, data, start, fit=("dmod", "av"), priors=dict(dmod=(18.5, 0.5)))
theta, info = map_fit(post)
best, _ = post.unpack(theta)
print("MAP mass:", np.asarray(best["mass"]), "(true", np.asarray(truth["mass"]), ")")
print("MAP dmod: %.3f  av: %.3f (true 18.5, 0.1)" % (float(best["dmod"]), float(best["av"])))
