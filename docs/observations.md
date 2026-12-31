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
rather than (color, magnitude) makes the errors in the two axes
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
  example a polynomial fit of the catalog errors plus a floor.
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

with the 50% point where the catalog error reaches ~0.2 mag, works well
for uncrowded fields.

## Artificial-star tests

Completeness and errors measured from artificial-star tests (ASTs) or a
crowding file replace the analytic ones through
{class}`~popjax.artstars.ArtificialStars`:

```python
from popjax import ArtificialStars, Response

ast = ArtificialStars.from_match("field.fake")          # in1 in2 out1-in1 out2-in2 (99.99 = lost)
# or: ArtificialStars.read("asts.fits", a_in="g_in", b_in="i_in", a_out="g_out", b_out="i_out")
# or: ArtificialStars(g_in, i_in, g_out, i_out, recovered=flag)
R = Response.from_artificial_stars(hg, ast)              # drop-in for Response.gaussian
model = CMDModel(grid, bct, R, comps)
```

The input magnitudes must be apparent magnitudes in the same system as the
data. The recovered stars must pass the same quality cuts as the catalog.
The inputs should cover the whole fine grid, and in particular reach fainter
than the faint Hess limit by at least the grid's `pad`.

What is measured:

* **Completeness**: the recovered fraction as a function of the input
  (color, magnitude). It is smoothed with a Gaussian (0.15 mag in color,
  0.05 mag in magnitude by default), interpolated to the fine (A, B) grid,
  and set to zero fainter than the faintest input star.
* **Error kernels**: for each band, the histogram of `output - input` of
  the recovered stars, at nodes every 0.2 mag of input magnitude, lightly
  smoothed and interpolated between nodes. The kernels are not Gaussian:
  they carry the faint-end bias, the bright tail from blends and any other
  shape the ASTs show.
* **Correlated errors**: the errors of the two bands are correlated. Part
  of the ordinary scatter is shared: in the SMASH Field 55 ASTs the g and i
  errors correlate at 0.5-0.6 per star at i = 19-23. Blends make a star
  brighter in both bands at once. Independent per-band kernels cannot
  describe either, and they turn a blend into a color error. The stars are
  therefore split into classes by their red-band error, measured in units
  of its local robust scatter about the local median (edges
  `DEFAULT_SPLIT = (-3, -1.5, -0.5, 0.5, 1.5, 3)`). The classes follow the
  errors from mmag at the bright end to tenths of a mag at the faint end,
  and blends fall in the outer classes. The response becomes a short sum of
  separable terms, `sum_s RA[s] @ (H * comp) @ RB[s].T`, in which `RB[s]`
  carries the fraction of stars in class s and `RA[s]` the blue-band errors
  of those stars. `split_edges=None` gives independent bands, and
  `split_units="mag"` takes the edges in magnitudes instead.

`ast.summary()` lists, per magnitude bin:

* the completeness;
* the bias and robust scatter of each band;
* the fraction of stars more than 0.3 mag too bright;
* the correlation of the two bands' errors.

**Validation** (`benchmarks/ast_validate.py`, results in
`docs/results/ast/`):

* 300,000 artificial stars are drawn from known magnitude-dependent
  Gaussian errors, with a faint-end bias and logistic completeness.
* The variants are: with or without 10% blends (0.75 mag too bright in both
  bands), and with or without a correlation of 0.6 between the two bands'
  Gaussian errors.
* A toy population is passed through each response and compared with a
  direct Monte Carlo of the same error model.
* The table gives the L1 difference of the Hess diagrams, relative to the
  total:

| ASTs | independent bands | classes in mag (7) | classes in sigma (7, default) |
|---|---|---|---|
| plain | 0.043 | 0.043 | 0.043 |
| 10% blends | 0.294 | 0.043 | 0.042 |
| correlation 0.6 | 0.173 | 0.094 | 0.061 |
| both | 0.366 | 0.088 | 0.060 |

* 0.04 is the floor set by the deposition on the fine grid: the exact
  analytic response reaches the same value.
* More classes in sigma bring the correlated cases to 0.056 (9 classes) and
  0.054 (11). Six classes give 0.063.
* The completeness map is good to 0.003 on average (0.008 with 50,000
  stars).
* With blends, independent kernels are worse than ignoring the blends
  altogether.

```{figure} figures/ast_kernels.png
:width: 90%

Red-band error kernels from 300,000 artificial stars with 10% blends
(solid) and the Gaussian part of the input errors (dotted). The kernels
keep the faint-end bias and the blend peak near -0.75 mag.
```

**Cost**: on the SMASH Field 55 fine grid (1320 x 1000 cells, 32 CPU
cores), one response evaluation takes 13 ms with a single kernel pair and
about 60 ms with the 7 default classes (gradients are similar). For large
fits, use `split_edges=None` when `summary()` shows little correlation.

`benchmarks/smash_field55.py` takes `--ast FILE` (and `--ast-cols`,
`--ast-split`) to use ASTs in the Field 55 fit.
`benchmarks/smash_ast_prep.py` converts SMASH FAKERED tables
(`FieldNN_complete.fits.gz`) to that input, with the catalog's quality cuts.

**Check that the ASTs match the catalog.** An AST response is only as good
as the match between the artificial and real stars. For SMASH Field 55 the
real ASTs fit worse than the analytic response tuned to the catalog (PLR
49k vs 34k). The ASTs predict more faint stars than the catalog has, and
their bright-end scatter (0.003 mag) is below the catalog's. See
[the Field 55 notes](smash_field55.md). The fit script's `--ast-use
kernels|comp` options (hybrids with the analytic response) help find which
part disagrees.

## Templates

Fixed Hess diagrams, such as a Milky Way foreground from a Galactic model or
an off-field, enter as templates with free amplitudes:

```python
T = CMDModel.template_from_points(R, g_fg, i_fg)        # through the same response
model = CMDModel(grid, bct, R, comps, templates=[T])
```

The template amplitudes are appended to `mass`. Splitting a foreground into
pieces in magnitude and color, each with its own amplitude, absorbs errors
in its shape. For a physical Galactic foreground (thin disk, thick disk and
halo integrated along the line of sight through the same response), see
[the Milky Way foreground](milkyway.md).
