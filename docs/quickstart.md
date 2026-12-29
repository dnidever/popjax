# Quickstart

This example builds a model on a toy isochrone grid, computes an expected
Hess diagram and its gradient, draws a Poisson mock and fits it. It runs in
seconds on a laptop. The full script is
[`docs/examples/quickstart_toy.py`](https://github.com/dnidever/popjax/blob/main/docs/examples/quickstart_toy.py);
it needs the `fit` extra for `map_fit`.

## The pieces

A popjax model is put together from four objects:

1. an {class}`~popjax.isogrid.EEPGrid`: isochrones on EEPs over a grid of
   log age and [M/H];
2. a {class}`~popjax.bc.BCTable`: bolometric corrections in
   (log Teff, log g, [Fe/H], A_V);
3. a {class}`~popjax.hess.HessGrid` and a {class}`~popjax.hess.Response`:
   the Hess-diagram bins, and the completeness and photometric errors;
4. a list of SFH **components**, boxes in (log age, [Fe/H]) whose amplitudes
   are the stellar mass formed in each.

{class}`~popjax.model.CMDModel` combines them. Everything that does not
change during a fit is precomputed when it is built; `model.hess(params)` then
returns the expected counts for the parameters `mass`, `dmod`, `av`, `alpha`
and `fb` (and optionally `zp`).

## Response and components

```python
import numpy as np, jax, jax.numpy as jnp
from popjax import CMDModel, HessGrid, Posterior, Response, map_fit

hg = HessGrid(color_range=(-1.0, 2.0), dcolor=0.1, mag_range=(14.0, 26.0), dmag=0.2,
              blue="b1", red="b2", step=0.05, pad=1.0)
sigma = lambda m: 0.02 + 0.1 * np.exp(np.asarray(m) - 24.0)           # error vs true mag
comp = lambda m: 1.0 / (1.0 + np.exp(2.6 * (np.asarray(m) - 25.0)))   # 50% at 25 mag
R = Response.gaussian(hg, sigma, sigma, comp_blue=comp, comp_red=comp)

comps = [(9.0, 9.5, -1.0), (9.5, 10.0, -0.5)]       # (log age lo, hi, [Fe/H])
model = CMDModel(grid, bct, R, comps, nsub=2, nq=3)  # toy grid and BCs from the script
```

With real data, `grid = EEPGrid.load("mist_v12_eepgrid_hb_d002.npz")`,
`bct = BCTable.load("bc_decam.npz")`, the bands are e.g. `"DECam_g"` and
`"DECam_i"`, and the components are usually a grid in age and metallicity
from {func}`~popjax.model.components_grid`.

## Model, gradients and a fit

```python
truth = dict(mass=jnp.array([2e5, 5e5]), dmod=18.5, av=0.1, alpha=jnp.array([1.3, 2.3]), fb=0.3)
hess = jax.jit(model.hess)
expected = hess(truth)                                    # (ncolour, nmag) expected counts
dN_ddmod = jax.grad(lambda d: hess({**truth, "dmod": d}).sum())(18.5)

data = np.random.default_rng(1).poisson(np.asarray(expected)).astype(float)
start = dict(dmod=18.3, av=0.2, alpha=np.array([1.3, 2.3]), fb=0.3)
post = Posterior(model, data, start, fit=("dmod", "av"), priors=dict(dmod=(18.5, 0.5)))
theta, info = map_fit(post)
best, _ = post.unpack(theta)
```

On the toy grid this recovers the input masses (2 × 10⁵ and 5 × 10⁵ M☉) to
a few per cent, with μ = 18.500 and A_V = 0.098 (input 18.5 and 0.1).

The masses are always free. `fit` lists the non-linear parameters to fit as
well; the others stay at their `start` values. For posteriors, use
{func}`~popjax.fit.nuts` on the exact model or {func}`~popjax.fit.fast_fit`
(see [](fitting_guide.md)).

## A real field

`benchmarks/smash_field55.py` is a complete real-data example: it reads a
SMASH catalogue, fits the photometric errors, sets up a logistic
completeness, splits a foreground model into templates, builds the model with
208 components and runs `fast_fit`. The results are described in
[](smash_field55.md).
