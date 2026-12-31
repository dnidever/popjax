```{image} logo/popjax_logo.png
:alt: popjax logo
:width: 220px
:align: center
```

# popjax

**Fast, differentiable synthetic stellar populations in JAX for fitting
color–magnitude diagrams.**

popjax computes the *expected* Hess diagram of a composite stellar
population directly from isochrones. Instead of drawing a large Monte Carlo
"mother" population once and re-weighting it, it integrates the initial mass
function over each point of a densely resampled isochrone, adds unresolved
binaries analytically, and deposits the expected counts into a fine grid in
the two observed magnitudes, where completeness and photometric errors act as
separable linear operators. Because everything is written in JAX, the model
is differentiable with respect to every parameter: the star formation history
(SFH), distance, extinction, IMF slopes, binary fraction and photometric zero
points can all be fitted together, with gradient-based optimizers and
Hamiltonian Monte Carlo (NUTS).

- **Isochrones** on a grid of equivalent evolutionary points (EEPs) from the
  pre-main sequence through core helium burning to the early AGB, built from
  the MIST tracks or resampled from PARSEC and BaSTI-IAC, with C¹ cubic
  interpolation in log age and metallicity.
- **Deposition engine**: IMF weights, unresolved binaries with a mass-ratio
  distribution, HB mass-loss spread, extinction, magnitude-dependent errors
  with optional bias and non-Gaussian wings, completeness, and fixed
  templates such as a Galactic foreground. Completeness and errors can also
  come straight from artificial-star tests or crowding files, including the
  correlated errors of blends.
- **Fitting**: a Poisson posterior with priors on the SFH, MAP and NUTS on
  the exact model, and `fast_fit`, which samples the same posterior on a
  quadratic surrogate in minutes.

```{toctree}
:maxdepth: 2
:caption: Getting started

install
quickstart
```

```{toctree}
:maxdepth: 2
:caption: User guide

concepts
grids
observations
milkyway
fitting_guide
```

```{toctree}
:maxdepth: 1
:caption: Technical notes

isochrone_representation
deposition_engine
fitting
smash_field55
```

```{toctree}
:maxdepth: 2
:caption: Reference

api
```
