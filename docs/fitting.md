# Fitting CMDs: MAP and NUTS (2026-12-27)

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

# fast: the same posterior sampled on a quadratic surrogate of the model (~1-3 min instead of ~40)
from popjax.fit import fast_fit
res, info = fast_fit(post, nchains=8, nwarmup=150, ndraws=250, max_tree_depth=8)
assert info["ok"]             # converged and passed the exact-model check; else use the two lines above
```

![Fast fit of a mock](figures/fit_example.png)

*Fast fit of mock 0 (`benchmarks/fit_plot.py`): data, posterior-mean model
and residuals; recovered SFH (posterior median and 16–84%, solid/bands)
against the truth (dashed); nonlinear posteriors with the truth (dashed).
The isolated dark-red residual pixels are background stars (0.02 per bin)
in bins with no model.*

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
  (<1% of the total each, r = −0.44). The follow-up checks
  (*alpha₁ calibration checks* below) show that the prior's width is not
  the cause: the many truly empty boxes, which can only be pushed up off
  zero, are.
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

## Fast fitting: basis surrogate (`fast_fit`)

The exact fit spends ~280,000 gradients re-depositing all 6.7M points
(8 ms each on an A40). But 63 of the 68 parameters are linear amplitudes:
hess = Σ_k mass_k B_k(x), and only the five nonlinear parameters
x = (dmod, A_V, alpha₀, alpha₁, fb) change the basis B. `fast_fit` samples the
same posterior with a surrogate of B:

1. **`BasisExpansion`**: a quadratic expansion of B_k in x around a point,
   B_k(x) ≈ B_k(x₀) + J_k·Δx + ½ Δxᵀ H_k Δx, from finite differences of the
   exact basis over steps h (default 0.01 mag in dmod and A_V, 0.03 in alpha
   and fb). That is 31 basis evaluations: 3.0 s on a 32-core CPU node,
   0.6–1.6 s on a GPU. Autodiff second derivatives are useless (the CIC
   deposition is piecewise linear), and the secant over h is the slope of
   the model on the scale the posterior explores. Bins no component reaches
   are dropped (3459 of 5250 bins kept). hess is then one matrix-vector
   product over a (21 features × 63 boxes, 3459 bins) table, 18 MB.
2. **Outer MAP loop**: expand, find the surrogate's MAP (a few L-BFGS steps,
   then Newton with the surrogate's exact Hessian), re-expand there, until
   the nonlinear parameters move by < 0.2σ. Early rounds use a linear
   expansion over wider steps; a trust region (2 h and 2σ) stops a round
   from jumping beyond where its expansion holds. Masses at a clipped point
   are re-solved by EM on the exact basis. 5–6 rounds.
3. **NUTS on the surrogate**, Laplace-preconditioned (now with the exact
   Hessian of the smooth surrogate), with all chains vmapped together.
4. **Exact-model check**: the exact log posterior at 40 draws gives
   importance weights p_exact/p_surrogate. If their effective sample
   fraction is below 0.5, the fit is re-expanded at the posterior mean and
   sampled again (once). `info["ok"]` is False if the outer loop did not
   converge or the check still fails: use the exact `map_fit` + `nuts` then.

### Accuracy: fast against exact, same 20 mocks

Same mocks as the fraction-prior exact run above, fast fitter with 8
chains × (150 warmup + 250 draws). All 20 fits converged and passed the check
(ESS fraction 0.73–0.98, median 0.91; one needed the refresh). Largest
per-bin model difference at posterior draws: 0.03–0.22 σ_Poisson.

| parameter | median shift (exact σ), mean / rms | width ratio fast/exact, median [5–95%] |
|---|---|---|
| dmod | −0.08 / 0.32 | 1.00 [0.93, 1.11] |
| A_V | −0.14 / 0.43 | 1.03 [0.95, 1.07] |
| alpha₀ | +0.03 / 0.06 | 0.96 [0.88, 1.04] |
| alpha₁ | −0.00 / 0.16 | 0.99 [0.94, 1.04] |
| fb | −0.12 / 0.31 | 0.99 [0.94, 1.05] |
| ln mass (all boxes) | +0.00 / 0.20 | 1.00 [0.91, 1.10] |
| total mass | +0.02 / 0.10 | 0.97 [0.91, 1.04] |
| age-group masses | −0.03 to +0.04 / 0.09–0.22 | 0.96–0.99 |

Coverage (68%) is the same within the mock-to-mock noise: dmod 0.70
(exact 0.65), A_V 0.60 (0.65), alpha₀ 0.80 (0.80), alpha₁ 0.50 (0.45), fb 0.80
(0.80), ln mass 0.79 (0.79), total 0.85 (0.80). Results are in
`results/fit/coverage_fast.json`.

### Timing

| | exact (`map_fit` + `nuts`) | fast (`fast_fit`) |
|---|---|---|
| device | A40 | 32-core CPU node (EPYC 7H12) / RTX PRO 6000 (b6000) |
| one gradient | 8 ms | 2.4 ms single chain, 0.14 ms per chain with 16 vmapped (CPU); 0.1 ms (GPU) |
| MAP | 40–50 s | 35–60 s (CPU), 39 s (GPU) |
| NUTS | 34–51 min (4 × 1000 steps) | 80–110 s (CPU), 14 s (GPU) (8 × 400 steps) |
| **whole fit** | **~38 min** (median 2271 s) | **157 s median (124–315 s) CPU; 56 s GPU** |
| min ESS / s | 0.055 | 0.97 (CPU), 5.8 (GPU) |
| max R-hat, median (max) | 1.035 (1.098) | 1.082 (1.30) |

* The fast fit takes 33 core-hours for 20 mocks. The A40 timing run did not
  get a node in time; the b6000 run is mock 0 with the same settings.
* On the GPU the MAP loop is now the bottleneck: its Python-level L-BFGS and
  Newton iterations barely use the device.
* The shorter runs give somewhat larger R-hat for the slow small boxes.
  The nonlinear parameters converge fully (alpha₁ R-hat ≤ 1.002).

### Why NUTS still needs ~70 leapfrogs per step

For a 68-dimensional Gaussian, NUTS would take ~5–10 leapfrogs. The
leapfrogs come from the posterior's geometry, not from the preconditioner
(`benchmarks/fit_geometry.py`):

* The nonlinear parameters are Gaussian: skew ≈ 0, and posterior sd equals
  the Laplace sd to within 4%.
* The ln masses of small boxes (0.1–2% of the total) are strongly left-skewed
  (skew down to −2.9, kurtosis up to 11), 1.5–2.3× wider than Laplace. A box
  can trade its stars with a neighbour down to zero mass.
* In coordinates whitened by the posterior covariance, the Hessian at
  typical draws has median eigenvalue ≈ 1 but largest ≈ 120–200. Its
  stiffest directions are always small boxes, often neighbour contrasts (one
  box against the two next to it in age). That limits the step size to
  ~0.06–0.09.

Tried and rejected:
* sampling √mass: s = 0 is a saddle for every box with stars, and the
  posteriors are bimodal in ±s;
* m = a·softplus(v) (linear above ~10 stars): better mixing per draw, but
  more leapfrogs, and the boundary MAPs give a poor Laplace;
* re-whitening with a pilot run's dense covariance: no change (64 → 83
  leapfrogs);
* target acceptance 0.8: 20% fewer leapfrogs, but divergences.

The remaining fix is in the model, not the sampler: a prior that couples
neighbouring boxes (or lets empty boxes be exactly empty).

## alpha₁ calibration checks

Fast fitter, 20 mocks each, realistic nonlinear truths:

| run | alpha₁ cov68 | alpha₁ z mean / rms | A_V z mean | fits OK |
|---|---|---|---|---|
| realistic SFH, σ = 3 (baseline) | 0.50 | −0.31 / 1.23 | +0.53 | 20/20 |
| realistic SFH, prior widened to σ = 10 | 0.60 | −0.16 / **1.22** | **+0.11** | 20/20 |
| SFH drawn from the prior (σ = 3) | 0.67 | −0.16 / **0.87** | −0.05 | 12/20 |

* **Widening the prior does not help alpha₁.** Its z rms stays at 1.22.
  It does remove most of the A_V bias (+0.53 → +0.11).
* **When the truth is drawn from the prior, alpha₁ is calibrated** (12
  converged fits; z rms 1.03 over all 20).
* So alpha₁'s excess scatter comes from realistic SFHs. They have many truly
  empty boxes (true fraction < 10⁻³), and a box's posterior can only be
  pushed up off zero, so together they soak up a few young stars, which
  shifts alpha₁. The posterior excess in young and minor boxes correlates
  with alpha₁'s error (|r| ≈ 0.5). Any prior without probability at exactly
  zero mass will do this.
* Options:
  * a sparsity prior that lets boxes be empty (e.g. Gamma(a < 1) masses, or
    a spike at zero);
  * a smoothness prior across neighbouring ages and [Fe/H];
  * or, for now, inflate alpha₁ errors by ~1.25.
* The prior-drawn SFHs are extreme (up to 80% of the mass in one box, 15–28
  boxes below 10⁻⁴ of the total). The fast fitter's outer loop fails to
  converge on 8 of 20 of them and flags them `ok = False`. Even there,
  alpha₁ agrees with the exact fit: z within 0.2 for the 7 mocks fitted
  both ways on GPUs before those runs were moved to the fast fitter.
* Results: `results/fit/coverage_sigma10.json`, `coverage_sfhprior.json`.

## Compute used (Tempest, `unsafe` partition)

| run | GPU-hours | CPU core-hours |
|---|---|---|
| 5 smoke tests | 2.3 | |
| 20 mocks, absolute prior (job 1783293) + 4 dense-mass mocks (1783294) | 24.1 | |
| 20 mocks, fraction prior (1783942 + rerun of mock 17, 1784153) | 13.3 | |
| alpha₁ checks on GPUs (b6000; cancelled after 7 fits, moved to the fast fitter) | 11.6 | |
| fast-fitter development (dev fits, geometry, speed benchmarks, tests) | 0.1 | ~45 |
| fast fits: 3 × 20 mocks, twice (before and after the robustness fixes) | | ~270 |
| **total** | **51.4** | **~316** |

GPU jobs used 8 CPU cores each as well (8 × the GPU-hours in core-hours).

## Limitations and next steps

* **alpha₁ intervals ~1.25× too narrow for realistic SFHs** (see the checks
  above): needs a sparsity or smoothness prior on the SFH. Such a prior would
  probably also cut the leapfrog count.
* **Fast fitter on extreme SFHs**: the outer MAP loop may not converge
  (flagged `ok = False`); fall back to the exact fit. It is fine on all
  realistic mocks so far.
* **GPU MAP loop**: ~40 s of the 56 s GPU fit. Moving the outer loop's
  L-BFGS/Newton into one jitted loop should bring the GPU fit to ~20 s.
* The Laplace step needs the 68×68 curvature matrix. That is cheap here,
  but it grows as Nparam² for finer SFH grids.
* Only the fitted model's own mocks so far: no model mismatch (isochrone
  set, binaries, errors), no real data. The SMASH-field regression belongs
  to the main thread.
