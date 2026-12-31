# Milky Way foreground

Every CMD of a nearby galaxy contains Milky Way stars: thin- and thick-disk
dwarfs within a few kpc, and halo main-sequence stars out to and beyond the
target. `popjax.milkyway` models them physically and differentiably, with the
same machinery as the target population. The model uses isochrones, the IMF
and unresolved binaries, and it goes through the *same*
{class}`~popjax.hess.Response` as the target (completeness, error kernels or
artificial-star kernels, rebinning). So a change of response changes the
foreground consistently. An empirical field CMD cannot do that.

```python
from popjax import CMDModel, MilkyWayModel, galaxy_template, radec_to_lb

l, b = radec_to_lb(97.40, -70.34)                    # field center (deg)
mw = MilkyWayModel(grid, bct, R, l, b, area=3.07, av=0.24, photometry="grid")
T = mw.templates()                                    # (3, ncolor, nmag): thin, thick, halo
G = galaxy_template(R)                                # optional background galaxies
model = CMDModel(grid, bct, R, comps, templates=np.concatenate([T, G[None]]))
```

The template amplitudes in `params["mass"]` are densities relative to the
model's defaults. An amplitude of 0.5 on the thick disk means half the
default local thick-disk density.

## Model

**Components.** Each Galactic component is a population with constant star
formation over a log-age range and a Gaussian [Fe/H] distribution. Its
density law gives the stellar mass *formed* per pc³:

| component | density law | default parameters | ages | [Fe/H] |
|---|---|---|---|---|
| thin disk | ρ₀ exp(−(R−R☉)/L − \|Z\|/H) | ρ₀ = 0.05 M☉ pc⁻³, H = 300 pc, L = 2600 pc | 0.1–10 Gyr | −0.10 ± 0.20 |
| thick disk | same | ρ₀ = 0.12 × thin, H = 900 pc, L = 3600 pc | 10–12 Gyr | −0.78 + 0.35 e^(−\|Z\|/1 kpc), σ 0.20 |
| halo | ρ₀ [(R☉² + r_c²)/(R² + (Z/q)² + r_c²)]^(n/2) | ρ₀ = 0.0051 × thin, n = 2.77, q = 0.64, r_c = 0.5 kpc | 11–13 Gyr | −1.46 ± 0.30 |

R☉ = 8 kpc and the Sun is Z☉ = 25 pc above the plane. The structure is the
bias-corrected fit of Jurić et al. (2008, ApJ 673, 864, Table 10), and the
metallicities follow Ivezić et al. (2008, ApJ 684, 287).

The local thin-disk density of mass formed, 0.05 M☉ pc⁻³, comes from the
local density of stars plus remnants, about 0.033 M☉ pc⁻³ (McKee et al.
2015, ApJ 814, 13), divided by a surviving fraction of about 0.65. These
defaults live in `popjax.milkyway.JURIC08`; pass a modified copy as
`galaxy=` to change them.

**Line-of-sight integral.** The number of stars in a Hess bin from one
component is

$$
N = \Omega \int \rho(d)\, d^2\, n\big(M \mid \mu(d), A(d)\big)\, \mathrm{d}d ,
\qquad \mathrm{d}d = \frac{\ln 10}{5}\, d\, \mathrm{d}\mu ,
$$

where Ω is the field's solid angle and n is the expected Hess counts per M☉
formed at distance modulus μ and extinction A. The integral runs over μ from
2 to 21 (25 pc to 160 kpc).

**Shells.** The integral is cut into *shells* 0.25 mag wide in μ, each with
five sub-slices (0.05 mag apart, well below the Hess bins). Each sub-slice is
weighted by the default density, relative to the density at the shell
center. The points of every (component, [Fe/H] node) are deposited at all
the sub-slices of a shell and sent through the response once. That gives a
basis `B[component, node, shell]` of Hess diagrams.

{meth}`~popjax.milkyway.MilkyWayModel.components` then multiplies each shell
by the density at its center and each node by its Gaussian weight at the
shell's height. This is exact at the default parameters. For other
structural parameters it is first order inside a shell, and it stays
differentiable. In the unit tests, a 20% change of a scale height gives
totals within 1% of a model rebuilt at the new value.

**Dust.** A(d) = A_V [1 − exp(−\|d sin b\| / h_dust)], with h_dust = 125 pc
by default (Marshall et al. 2006; Drimmel & Spergel 2001). At high latitude
the extinction reaches its full value within a few hundred pc. The total A_V
is fixed when the model is built; for an external galaxy, use the
foreground part of the fitted A_V.

**Fixed when the model is built:** extinction, IMF (Kroupa by default),
binary fraction (0.3) and q range, and the ages.

**Free in :meth:`hess` / :meth:`components`:** every density, the scale
lengths and heights, the halo slope, flattening and core, and the mean,
gradient and width of each [Fe/H] distribution. `jax.grad` works through all
of them.

**Background galaxies.** {func}`~popjax.milkyway.galaxy_template` is a
smooth nuisance template for compact galaxies that pass the star selection.
Counts rise as 10^(0.35 i), with a logistic turn-on at i = 20 and a Gaussian
g−i distribution (mean 1.4, σ 0.5 by default). It goes through the same
response.

## Using it in a fit

The fitter ({func}`popjax.fit.fast_fit`) treats the components as fixed
templates with free amplitudes, so the three density normalizations are fit
together with the SFH, distance, extinction and binary fraction. The other
structural parameters can be fit with the LMC (target) model held fixed at
its MAP, because the Milky Way model is cheap and differentiable once built.
`benchmarks/mw_structure.py` does this with L-BFGS-B and writes the result
in the form that `smash_field55.py --mw-params` reads. The next full fit
then rebuilds the templates exactly at the new structure. Fitting the
structure inside `fast_fit` would need the fitter to accept parametric
templates. That means adding the structural parameters to the surrogate's
nonlinear parameters, which fit.py does not support yet.

Cost: the build for Field 55 (BaSTI, 64×80 Hess bins, 1320×1000 fine grid,
3 components × 5 [Fe/H] nodes × 76 shells) takes about 45 s on 32 CPU cores
with the analytic response and about 85 s with the seven-class AST response.
After that, an evaluation of {meth}`~popjax.milkyway.MilkyWayModel.hess` is a
tensor contraction (milliseconds).

## Validation

`tests/test_milkyway.py` checks:

- the coordinate transform and the density laws;
- that the default model equals the sum of the templates, and is linear in
  the densities;
- a **brute-force Monte Carlo** draw along the line of sight. Distances are
  drawn continuously from Ω ρ(d) d². Each star's [Fe/H] node is drawn from
  the Gaussian at its own height, and its point (isochrone, mass bin, single
  or binary) from the population weights. Magnitudes use the star's exact
  distance and extinction. For all three components the model totals match
  to better than 1%, the bin-by-bin rms deviation is below 1.6σ of the
  Monte Carlo noise, and L1 < 5%;
- gradients with respect to the thick-disk scale height and the halo slope
  against finite differences;
- the shell approximation off the defaults (a 20% change of H against a
  rebuilt model).

## SMASH Field 55

See [the Field 55 notes](smash_field55.md#milky-way-foreground-model-2026-12-30).
Compared with thestorm's six-piece empirical field CMD, the Milky Way model
(three amplitudes, plus one for galaxies) lowers the PLR by about 5,000 with
the analytic response and by 15,000 with the artificial-star response.
