# Observations: binning, errors and completeness

The observational side of the model is a {class}`~popjax.hess.HessGrid` (the
bins) and a {class}`~popjax.hess.Response` (completeness, photometric errors
and re-binning).

## Hess grid

```python
from popjax import HessGrid
hg = HessGrid(color_range=(-0.6, 2.6), dcolor=0.05, mag_range=(15.5, 23.5), dmag=0.1,
              blue="DECam_g", red="DECam_i", step=0.01, pad=1.0)
data = hg.bin_data(g, i)          # observed counts, shape hg.shape = (ncolour, nmag)
```

Internally the model works on a fine grid (spacing `step`) in the two true
magnitudes (A, B) = (blue, red), padded by `pad` mag beyond the Hess limits
so that stars scattered in from outside are counted. Working in (A, B)
rather than (colour, magnitude) makes the errors in the two axes
independent.

## Photometric errors

{meth}`Response.gaussian <popjax.hess.Response.gaussian>` builds one error
kernel per band from functions of the *true* magnitude:

```python
from popjax import Response
R = Response.gaussian(hg, sigma_g, sigma_i,             # sigma(m) per band
                      comp_blue=comp_g, comp_red=comp_i, # completeness(m) per band
                      bias_blue=None, bias_red=None,     # mean offset observed - true, per band
                      wing_frac=0.1, wing_scale=5.0)     # broad error component
```

- `sigma_band(m)`: the Gaussian width as a function of true magnitude, for
  example a polynomial fit of the catalogue errors plus a floor.
- `bias_band(m)`: an optional systematic offset of the observed magnitude,
  for instance the brightening of faint stars by blends and noise.
- `wing_frac`, `wing_scale`: a fraction of stars has errors `wing_scale`
  times larger, which reproduces the non-Gaussian wings of real photometry.
  In SMASH Field 55, fitting 10% at 5σ removed most of the misfit off the
  main sequence.

The kernels are applied as `R_A @ H @ R_B.T`, so the cost is two small
matrix products per model evaluation.

## Completeness

Completeness multiplies the fine grid of true magnitudes *before* the errors
are applied, either as one function per band (`comp_blue`, `comp_red`,
multiplied together) or as a 2-D map `comp2d(A, B)` when the completeness in
one band depends on the other. A logistic in each band,

```python
comp_g = lambda m: 1.0 / (1.0 + np.exp(2.63 * (np.asarray(m) - g50)))
```

with the 50% point where the catalogue error reaches ~0.2 mag, works well
for uncrowded fields.

## Artificial-star tests

The response is a set of plain arrays (`RA`, `RB`, `comp` and the re-binning
matrix), so completeness and error kernels measured from artificial-star
tests can replace the analytic ones: the recovered fraction as a function of
input (g, i) gives `comp`, and the distribution of recovered − input
magnitudes in bins of input magnitude gives the columns of `RA` and `RB`.
A loader for artificial-star and crowding files is planned.

## Templates

Fixed Hess diagrams, such as a Milky Way foreground from a Galactic model or
an off-field, enter as templates with free amplitudes:

```python
T = CMDModel.template_from_points(R, g_fg, i_fg)        # through the same response
model = CMDModel(grid, bct, R, comps, templates=[T])
```

The template amplitudes are appended to `mass`. Splitting a foreground into
pieces in magnitude and colour, each with its own amplitude, absorbs errors
in its shape.
