# How the model works

This page summarizes the model. The technical notes
([](isochrone_representation.md), [](deposition_engine.md), [](fitting.md))
give the details and validation.

## From isochrones to expected counts

For a set of parameters, the expected count in Hess bin $j$ is

$$
m_j = \sum_k M_k \, B_{kj}(\mathrm{dmod}, A_V, \alpha, f_b) + \sum_t a_t T_{tj} + b ,
$$

where $M_k$ is the stellar mass formed in SFH component $k$, $B_{kj}$ is that
component's Hess diagram per unit mass (its *basis* diagram), $T_{tj}$ are
fixed templates (for example a Galactic foreground) with amplitudes $a_t$,
and $b$ is a small constant background. The basis diagrams are built in
five steps:

1. **Isochrones.** Each component is a box of constant star formation in
   log age at one [Fe/H]. It is represented by the grid's isochrones at every
   node age inside the box, weighted by the linear time each covers, and
   interpolated from the {class}`~popjax.isogrid.EEPGrid` with C¹ cubic
   Hermite polynomials.
2. **Points and IMF weights.** Each EEP stands for an interval of initial
   mass. It is split into `nsub` sub-intervals; each sub-interval's weight is
   the IMF integrated over it ({class}`~popjax.imf.PowerLawIMF`, normalized
   to unit mass formed), so the weights are analytic and differentiable in
   the IMF slopes.
3. **Binaries.** A fraction $f_b$ of systems are unresolved binaries with a
   flat mass-ratio distribution on $[q_\mathrm{min}, 1]$, represented by `nq`
   bins. The secondary lies on the same isochrone and its flux is added to
   the primary's.
4. **Photometry.** Magnitudes come from the bolometric-correction tables (or
   the grid's own magnitudes), plus a per-point extinction coefficient, so
   that at fit time $M = M_0 + k A_V + \mu$.
5. **Deposition and response.** Each point's weight is deposited by
   cloud-in-cell assignment on a fine grid in the two *true* magnitudes. The
   completeness multiplies that grid, the photometric errors blur it with one
   1-D kernel per band (or a short sum of such pairs, for the correlated
   errors measured by artificial-star tests), and the result is re-binned
   exactly to the Hess bins. See [](observations.md).

All five steps are linear in the masses and smooth in the non-linear
parameters, so `model.hess` and `model.basis` can be differentiated with
`jax.grad` and compiled with `jax.jit`.

## The likelihood

The data are Poisson counts in Hess bins, and popjax uses the Poisson
likelihood ratio

$$
\mathrm{PLR} = 2 \sum_j \left[ m_j - n_j + n_j \ln (n_j / m_j) \right],
$$

which is $-2\ln$ of the likelihood up to a constant
({func}`~popjax.hess.poisson_lr`). Priors on the parameters and an optional
smoothness prior on the SFH are described in [](fitting_guide.md).

## Units and conventions

- Component amplitudes `mass` are the stellar mass formed, in M☉, for the
  IMF normalized over `imf_mnorm` (default 0.08–100 M☉).
- `dmod` is the distance modulus; `av` the V-band extinction ($R_V = 3.1$).
- `alpha` holds the IMF slopes between `imf_breaks` (default Kroupa,
  1.3 and 2.3 with a break at 0.5 M☉).
- Color is `blue − red`, and the Hess magnitude axis is the red band by
  default (`HessGrid(mag_band="red")`).
