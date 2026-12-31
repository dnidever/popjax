# Changelog

## 0.1.0 (2026-12-31)

This is the first release.

- **Isochrones:**
  - EEP grids built from MIST and PARSEC isochrones, or from evolutionary
    tracks. A BaSTI-IAC builder is in `benchmarks/basti_grid.py`.
  - Cubic interpolation in age and metallicity.
  - Bolometric-correction tables.
- **Deposition engine:** analytic deposition of isochrone points into Hess
  diagrams. It handles sub-ages, IMF weights, binaries (flat in q above
  `qmin`), and horizontal-branch mass-loss spread.
- **Observation model (`Response`):**
  - Completeness, then separable per-band error kernels, then exact
    rebinning to the Hess bins.
  - Gaussian errors with optional broad wings.
- **Artificial-star tests (`popjax.artstars`):**
  - Completeness and empirical error kernels measured from artificial-star
    tests or crowding files.
  - Per-star error classes in units of the local scatter, which keep blends
    and correlated errors between bands.
- **Milky Way foreground (`popjax.milkyway`):** a thin disk, thick disk and
  halo summed along the line of sight, with a dust layer. An optional
  background-galaxy template is included.
- **Fitting (`popjax.fit`):**
  - Poisson likelihood.
  - Random-walk SFH prior.
  - MAP fitting, Laplace approximations and NUTS sampling (BlackJAX).
  - `fast_fit`, a quadratic-surrogate fitter.
- **Documentation:** Sphinx/MyST docs. They include a worked fit of SMASH
  Field 55, compared with thestorm.
