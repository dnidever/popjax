# API reference

The most used names are importable from the top-level package
(`from popjax import CMDModel, fast_fit, ...`).

## Model

```{eval-rst}
.. automodule:: popjax.model
   :members: CMDModel, components_grid
```

## Milky Way foreground

```{eval-rst}
.. automodule:: popjax.milkyway
   :members: MilkyWayModel, galaxy_template, density, feh_mean, line_of_sight, radec_to_lb, JURIC08
```

## Hess diagrams and the observational response

```{eval-rst}
.. automodule:: popjax.hess
   :members: HessGrid, Response, gaussian_response, deposit_cic, poisson_lnlike, poisson_lr
```

## Artificial-star tests

```{eval-rst}
.. automodule:: popjax.artstars
   :members: ArtificialStars, empirical_response, DEFAULT_SPLIT
```

## Fitting

```{eval-rst}
.. automodule:: popjax.fit
   :members: Posterior, map_fit, nuts, NUTSResult, laplace, fisher, curvature, em_masses, BasisExpansion, fast_fit, check_surrogate
```

## Isochrone grids

```{eval-rst}
.. automodule:: popjax.isogrid
   :members: EEPGrid, interp_grid
```

```{eval-rst}
.. automodule:: popjax.eep
   :members: iso_to_eep, build_eep_grid_parsec, parsec_hb_labels, neep, segment_bounds
```

```{eval-rst}
.. automodule:: popjax.tracks
```

```{eval-rst}
.. automodule:: popjax.mist
   :members: read_iso_cmd, mist_labels, build_eep_grid_mist
```

## Stellar populations

```{eval-rst}
.. automodule:: popjax.imf
   :members: PowerLawIMF, kroupa, salpeter
```

```{eval-rst}
.. automodule:: popjax.population
   :members: SSPPoints, upsample_isochrone, upsample_columns
```

## Bolometric corrections

```{eval-rst}
.. automodule:: popjax.bc
   :members: BCTable, read_bc_tables
```

## Emulator

```{eval-rst}
.. automodule:: popjax.emulator
   :members: MLPEmulator, train_mlp, init_mlp, mlp_apply
```
