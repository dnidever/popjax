# Fitting CMDs: MAP and NUTS (first version, 2026-12-27)

`popjax.fit` fits a Hess diagram with the deposition-engine model
(`popjax.model.CMDModel`, see `deposition_engine.md`). The free parameters
are the SFH masses, distance, extinction, IMF slopes and binary fraction. It
finds the maximum a posteriori (MAP) point, then samples the posterior with
NUTS (blackjax). Validation: `benchmarks/fit_validate.py`, run on Tempest A40
GPUs by `benchmarks/tempest/fit.sbatch`.

```python
from popjax.fit import Posterior, map_fit, nuts
post = Posterior(model, data, start=dict(dmod=18.5, av=0.1, alpha=[1.3, 2.3], fb=0.3), bkg=0.02)
theta_map, info = map_fit(post)
res = nuts(post, theta_map, nchains=4, nwarmup=400, ndraws=600)
print(res.summary())          # medians, 16/84%, R-hat, ESS
```

## The posterior

**Parameters.** All are unbounded in the sampled vector θ:

| θ | physical | transform |
|---|---|---|
| `lnmass[k]` (one per SFH box) | mass formed in box k (M☉) | exp |
| `dmod` | distance modulus | none |
| `av` | A_V | softplus |
| `alpha[0]`, `alpha[1]` | IMF slopes below / above 0.5 M☉ | none |
| `fb` | binary fraction | logistic |

Any of `dmod, av, alpha, fb` can be held fixed (`fit=`). An optional flat
background (`bkg`, counts per Hess bin, fixed) is added to the model; it
also keeps empty-model bins from giving log(0).

**Likelihood.** Poisson, written relative to the saturated model (model =
data): −Σ[(m − d) + d ln(d/m)], i.e. −PLR/2. It has the same gradient as
Σ(d ln m − m), but its value is O(Nbins) instead of ~10⁶. In float32 the
absolute form resolves only to ~0.05, which made the optimizer's stopping
test and the sampler's energy errors noisy.

**Priors.**
* IMF slopes: Normal(1.3, 0.3) and Normal(2.3, 0.5) by default (Kroupa).
  alpha₀ is degenerate with the total mass when the data stop above
  ~0.5 M☉ (true for the LMC-depth mocks below), so it needs a proper prior.
* dmod, A_V, fb: flat in the physical parameter unless `priors=` gives a
  Normal (mu, sigma); the transform Jacobians are included.
* **SFH masses (`mass_prior="fraction"`, default).** Each box's *fraction*
  of the total, ln f_k = lnmass_k − logsumexp(lnmass), gets a weak
  Normal(ln f0_k, 3), where f0 is the equal-share mass (each box gives the
  same number of stars in the Hess grid). ln(total) is flat. So the prior
  only sets the shape of the SFH loosely; it gives the many nearly empty
  boxes (upper limits) a proper posterior; and a global rescaling of all
  masses costs nothing.
* The first version put Normal(ln m0_k, 3) on each absolute mass
  (`mass_prior="absolute"`, still available). It biased the total mass by
  +9% in the mocks. Most boxes have true masses far below the equal-share
  value, so their priors together pulled the total mass up. Through the
  mass–alpha₁ degeneracy (more mass and a steeper upper IMF give the same
  upper-MS counts), alpha₁ was pulled from ~1.3 to 1.5–1.8.

## Methods

**MAP (`map_fit`).**
1. **EM masses.** Richardson–Lucy updates of the masses at the start values
   of the nonlinear parameters (the model is linear in the masses). 300
   iterations, about 1 s.
2. **L-BFGS** (optax) on everything. It stops when −lnP changes by
   < 0.01 (absolute) for 5 iterations, or after 500. It keeps the best finite
   iterate: once in 20 mocks a line search threw it to −lnP ≈ 10¹⁷.
3. **Fisher scoring.** Up to 15 damped Newton steps with the Poisson Fisher
   matrix J diag(1/m) Jᵀ (J = ∂model/∂θ by JVPs) plus the exact prior
   Hessian. Eigenvalues are floored at 0.1, and the backtracking line search
   accepts only finite decreases. The autodiff Hessian is useless here: the
   CIC deposition is piecewise linear in the nonlinear parameters, so its
   second derivatives are zero almost everywhere, and Newton steps with it
   went to NaN. The Fisher matrix needs only first derivatives and is
   positive semi-definite. L-BFGS alone stalled at |g| ~ 25 after 2000
   iterations, because the curvatures span 0.1–10⁶. The Newton steps finish
   the job in a few iterations.

**NUTS (`nuts`).**
* **Laplace preconditioning.** At the MAP, eigendecompose the Fisher
  curvature (floor 0.1). Then sample z with θ = θ_MAP + L z,
  L = V/√w. In z the posterior is close to a unit Gaussian, apart from the
  weakly constrained boxes. Without it, NUTS hit 1023 leapfrogs every step,
  with R-hat 1.85 after 400 draws.
* blackjax `window_adaptation` per chain (step size and diagonal mass
  matrix in z); target acceptance 0.9; max tree depth 8 in the mocks.
* Chains start at the MAP + 0.3·N(0,1) in z. They run sequentially:
  `chain_method="vmap"` is not implemented yet.
* Diagnostics: split R-hat, Geyer ESS (both numpy), divergences, step
  size, mean leapfrogs, acceptance, timings.
* A dense mass matrix on top of the Laplace transform was tried on 4 mocks.
  It needed ~250 leapfrogs per step (diagonal: ~70) and was not better, so
  it is off by default (`dense_mass=True` to use it).

## Mock recovery test

`fit_validate.py run` uses the same Hess grid as `deposit_validate.py`:
g−i −0.5–2.0 by 0.05, i 16–26.5 by 0.1. Errors and completeness are the
same as there too, with fine deposition (step 0.02, nsub 4, nq 10). The mock
setup:
* 21 log-age boxes (8.0–10.1 by 0.1) × 3 [Fe/H] (−1.5, −1.0, −0.5): 63
  boxes. Total 10⁶ M☉.
* SFH: bursts at log age 9.9 and 9.3 on a constant level, with an
  age–metallicity relation [Fe/H] = −0.4 − 0.12 t(Gyr) (Gaussian width 0.35
  dex across the three [Fe/H] columns), and a ×0.8–1.25 jitter per box.
* Nonlinear truths drawn per mock (`--random-nonlin`): dmod 18.5 + U(−0.1, 0.1),
  A_V 0.15 × U(0.5, 1.5), alpha₀ 1.3 + 0.3N, alpha₁ U(2.0, 2.6),
  fb U(0.2, 0.5). Background 0.02 counts/bin.
* Data = Poisson(model + bkg): ~1.2×10⁵ stars in 5250 bins. The fit starts
  0.05 off in dmod and A_V.
* `run` writes `fit_seedNNN.json` (MAP, quantiles, the posterior quantile of
  the truth, derived quantities, diagnostics) and `samples_seedNNN.npz`.
  `collect` writes `coverage.json`.

The test is well specified (the mock comes from the fitted model), so any
miscalibration comes from the priors or the sampler. Results are in
`results/fit/` (`coverage_*.json` per run, one full fit record, the failed mock-17 record).

### Coverage, 20 mocks

Fraction of mocks whose truth lies inside the central 68% / 95% posterior
interval. With 20 mocks the binomial error on a 68% coverage is ±0.10.

| parameter | absolute mass prior | **fraction prior** (default) |
|---|---|---|
| dmod | 0.65 / 0.95 | 0.65 / 0.95 |
| A_V | 0.65 / 0.90 | 0.65 / 0.90 |
| alpha₀ | 0.50 / 0.90 | 0.80 / 0.95 |
| alpha₁ | 0.45 / 0.85 | 0.45 / 0.90 |
| fb | 0.80 / 0.95 | 0.80 / 0.95 |
| lnmass (all 63 boxes) | 0.78 / 0.96 | 0.79 / 0.97 |
| total mass | **0.35** / 0.90 | 0.80 / 1.00 |
| mass, log age < 9.0 | 0.30 / 0.80 | 0.70 / 1.00 |
| mass, 9.0–9.5 | 0.70 / 0.75 | 0.55 / 1.00 |
| mass, 9.5–9.8 | 0.50 / 1.00 | 0.85 / 1.00 |
| mass, > 9.8 | 0.35 / 0.90 | 0.80 / 1.00 |
| mass-weighted [Fe/H] | 0.50 / 0.90 | 0.55 / 0.95 |
| total mass, median error | +9.3% (rms 8.5%) | +0.9% (rms 4.6%) |
| age-group masses, median error | +5 to +15% | −1.4 to +4.6% (rms 5–7%) |

In the first pass of the fraction-prior run, mock 17's L-BFGS blew up (−lnP 8×10¹⁶) and the whole fit came out NaN. `map_fit` now keeps the best finite iterate, and mock 17 was rerun with it (the failed record is kept as `failed_fit_seed017_lbfgs_blowup.json`). `collect` lists failed fits in `failed_seeds` and leaves them out of the scores.

What the numbers say:
* **The fraction prior removes the mass bias.** Total-mass coverage goes
  from 0.35 to 0.75, and the median error from +9.3% to +0.9%.
* **alpha₀ is its prior.** Its posterior sd is 0.30 in every mock, the
  prior's width, and its median is ~1.3: the Hess grid stops at
  M_i ≈ 8 (~0.6 M☉), so the data say almost nothing about it. Its coverage is
  right only because the truths were drawn from the same distribution as
  the prior.
* **alpha₁ intervals are about 1.3× too narrow.** The sampling is fine:
  R-hat 1.000, ESS ~3000, and the posterior sd (~0.02) equals the Laplace
  sd. But the scatter of (median − truth)/sd has rms 1.27 (mean −0.34, 19
  mocks), so 68% coverage is ~0.45. The z-score correlates with the posterior excess
  mass in the young (log age < 9) boxes (r = +0.53) and in the minor boxes
  (<1% of the total each, r = −0.44). That points to the mass prior: it
  pulls near-empty boxes up, and alpha₁ shifts to compensate. Not fixed
  yet; see Limitations.
* The mass-weighted [Fe/H] is also under-covered (0.55), probably from the
  same leakage into the minor boxes.
* The per-box masses are slightly over-covered (0.79 / 0.97). The weak prior
  makes the upper limits of empty boxes a little conservative. The other
  nonlinear parameters are within ~1σ of nominal coverage.

### Sampler behaviour and timing

Fraction-prior run, 4 chains × (400 warmup + 600 draws), max tree depth 8,
one A40 per mock (min / median / max over mocks):

| | min | median | max |
|---|---|---|---|
| max R-hat (over 68 params) | 1.012 | 1.035 | 1.098 |
| min ESS | 52 | 125 | 312 |
| divergences (of 2400) | 1 | 13 | 67 |
| mean leapfrogs per step | 55 | 68 | 96 |
| NUTS wall time (s) | 1834 | 2271 | 3041 |
| min-ESS per second | 0.023 | 0.055 | 0.142 |

* One gradient of the 68-parameter log posterior takes 0.008 s on an A40,
  vs ~0.27 s on a Tempest CPU node (~35×). At ~70 leapfrogs per step, that
  is ~0.6 s per NUTS step, ~35–50 min for a full 4 × 1000-step fit. MAP takes
  ~40–50 s.
* Divergences are a few to ~70 out of 2400 draws (median ~13). They come
  from the near-empty boxes, where the posterior in ln mass has a flat tail
  towards 0 and a sharp edge where the box would put visible stars.
* The slowest-mixing parameters are always minor boxes (ESS ~100–300).
  The nonlinear parameters have ESS of ~1000–4000.

## Compute used (Tempest, `unsafe` partition, A40 GPUs)

| run | GPU-hours |
|---|---|
| 5 smoke tests | 2.3 |
| 20 mocks, absolute prior (job 1783293) + 4 dense-mass mocks (1783294) | 24.1 |
| 20 mocks, fraction prior (1783942 + rerun of mock 17, 1784153) | 13.3 |
| **total** | **39.7** |

Each job used 1 A40 and 8 CPU cores, so the core-hours are 8 × these: ~320 core-hours in all.

## Limitations and next steps

* **alpha₁ miscalibration (~1.3× too narrow).** Next test: mocks whose SFH
  is drawn from the prior, or a wider ln-fraction prior (σ = 5), to see
  whether it is the mass prior. A hierarchical / smoothness prior on the
  SFH (e.g. a Gaussian process in log age) is the more physical fix.
* Chains run one after another on one GPU. Vectorising them (`vmap`) should
  give ~4× throughput, since a single gradient is far from filling an A40.
* The Laplace step needs the 68×68 Fisher matrix, ~2–5 s. That is fine
  here, but it grows as Nparam² for finer SFH grids.
* Only the fitted model's own mocks so far: no model mismatch (isochrone
  set, binaries, errors), no real data.
