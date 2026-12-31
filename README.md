<p align="center"><img src="https://raw.githubusercontent.com/dnidever/popjax/main/docs/logo/popjax_logo.png" alt="popjax logo" width="220"></p>

# popjax

Documentation: build it locally with `pip install -e ".[docs]"` and
`sphinx-build -b html docs docs/_build/html`, then open
`docs/_build/html/index.html`.

Fast, differentiable synthetic stellar populations in JAX (SFH, IMF, binaries, isochrone corrections) for fitting CMDs.

popjax is a new, standalone code. It replaces the precomputed Monte Carlo
"mother file" approach of `thestorm` with analytic deposition of isochrone
points into Hess diagrams, so that the SFH, IMF slopes, binary fraction,
distance, reddening and (later) empirical isochrone corrections can all be
fit together with gradient-based samplers (HMC/NUTS).

## Status

Stage 1: isochrone representation; stage 2 (started): deposition engine.

* `popjax.eep`: resample PARSEC (chronos) isochrones onto EEPs
  (MS / SGB / RGB up to the tip; HB and later masked for now).
* `popjax.mist` / `popjax.tracks`: MIST isochrones, and isochrones built at
  any age from the MIST EEP tracks (the production grid is 0.02 dex in
  log age, 7.0–10.2, 15 [Fe/H]).
* `popjax.bc.BCTable`: MIST bolometric-correction tables, interpolated in JAX
  in (logTe, logg, [Fe/H], A_V).
* Deposition engine (`popjax.imf`, `popjax.population`, `popjax.hess`,
  `popjax.model.CMDModel`): SFH components + IMF + binaries + distance +
  extinction + errors/completeness -> expected Hess diagram, differentiable
  end to end. See `docs/deposition_engine.md`.
* Artificial-star tests (`popjax.artstars.ArtificialStars`): completeness and
  non-Gaussian error kernels from ASTs or MATCH-style crowding files, with
  the correlated errors of blends. See `docs/observations.md`.
* Fitting (`popjax.fit`): Poisson posterior over SFH masses, distance, A_V,
  IMF slopes and binary fraction; MAP (EM + L-BFGS + Fisher scoring) and
  blackjax NUTS with Laplace preconditioning. `fast_fit` samples the same
  posterior on a quadratic surrogate of the model basis: ~2.5 min on a
  32-core CPU node or ~1 min on a GPU, vs ~40 min exact. See
  `docs/fitting.md`.
* `popjax.isogrid.EEPGrid`: dense EEP grid with jit/grad/vmap-able
  bilinear or C1 cubic-Hermite interpolation in (log age, [M/H]).
* `popjax.emulator`: small pure-JAX MLP (used for the grid-vs-emulator study
  and the bolometric-correction prototype).
* `docs/isochrone_representation.md`: grid vs neural emulator comparison and
  recommendation.
* `benchmarks/iso_compare.py`, `benchmarks/tracks_validate.py`: reproduce the numbers in that document
  (run on Tempest, see `benchmarks/tempest/`).

## Install

```bash
pip install popjax            # core engine
pip install "popjax[fit]"     # plus the fitters (optax, blackjax)
```

For development, from a clone of the repository:

```bash
pip install -e ".[dev]"
pytest
```
