# Fitting

{class}`~popjax.fit.Posterior` defines the log-posterior of a model given an
observed Hess diagram; {func}`~popjax.fit.map_fit`, {func}`~popjax.fit.nuts`
and {func}`~popjax.fit.fast_fit` find its maximum and sample it. The
technical note [](fitting.md) describes the methods and their validation on
mock data.

## The posterior

```python
from popjax import Posterior
start = dict(dmod=18.5, av=0.26, alpha=np.array([1.3, 2.3]), fb=0.5)
post = Posterior(model, data, start,
                 fit=("dmod", "av", "fb"),                 # free non-linear parameters
                 priors=dict(dmod=(18.5, 0.3), av=(0.26, 0.3)),
                 bkg=0.05)
```

- The component masses are always free, sampled in a log-like
  parametrization with a weak prior on each component's fraction of the
  total mass.
- `fit` chooses the free non-linear parameters among `dmod`, `av`,
  `alpha`, `fb` and `zp`; the rest stay at their `start` values.
- `priors` gives Gaussian priors `(mu, sigma)` on the physical values;
  without one a parameter has a flat prior (on `av ≥ 0`, `fb` in [0, 1]).
- `sfh_prior` adds an optional smoothness prior on the SFH: a random walk
  on ln SFR along log age at each [Fe/H], for example
  `dict(order=1, sigma_scale=1.0)`. Pass `components=model.components` (plus
  one entry per template) with it.

## MAP and NUTS on the exact model

```python
from popjax import map_fit, nuts
theta, info = map_fit(post)                       # EM masses, L-BFGS, Fisher scoring
result = nuts(post, theta, nchains=4, nwarmup=500, ndraws=1000)
print(result.summary())
```

`nuts` uses blackjax with a mass matrix from the Laplace approximation at
the MAP point. Each step evaluates the full model, so a SMASH-size problem
takes tens of minutes on a CPU node.

## fast_fit

```python
from popjax import fast_fit
result, info = fast_fit(post)
assert info["ok"]
```

`fast_fit` expands the model's basis diagrams to second order in the
non-linear parameters around the current point, finds the MAP and samples
with NUTS on that quadratic surrogate, re-expanding until the point stops
moving, and finally checks the surrogate against the exact model at a set
of posterior draws. A full fit with ~200 components takes about 2.5 minutes
on a 32-core CPU node. When `info["ok"]` is False (the outer loop did not
converge or the check failed), use `map_fit` and `nuts` on the exact model.
The surrogate needs at least one free non-linear parameter.

## Results

`result.samples` holds the posterior draws of the physical parameters
(`mass`, and each free non-linear parameter), with shape
(chains, draws, ...); `post.physical(theta)` converts any unconstrained
vector the same way. The masses are the stellar mass formed per component; summing
over [Fe/H] at fixed age gives the SFH, and the mass-weighted mean of the
component [Fe/H] at each age gives the age–metallicity relation.
