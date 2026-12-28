# The popjax deposition engine (first version, 2026-12-27)

The **deposition engine** turns isochrones into an expected Hess diagram (CMD
counts per bin) for a given star-formation history (SFH), IMF, binary fraction,
distance and extinction, including photometric errors and completeness. It
replaces thestorm's precomputed Monte Carlo "mother file". Instead of drawing
millions of random stars once and re-weighting them, it computes the expected
counts directly from the isochrone points. Every step is JAX, so the model is
differentiable in every parameter, ready for gradient-based fitting
(HMC/NUTS).

Code: `popjax.imf`, `popjax.population`, `popjax.hess`, `popjax.model`.
Validation: `benchmarks/deposit_validate.py`, run on Tempest by
`benchmarks/tempest/deposit.sbatch`.

## How it works

1. **SFH components.** A component is a box in (log age, [Fe/H]) with
   constant star formation. Its amplitude is the stellar mass formed in the
   box (M☉). Inside the box it uses isochrones at a set of sub-ages, weighted
   by the linear time each covers. The sub-ages are the EEP-grid ages (0.02 dex)
   or any finer list (`sub_logage`), since the grid interpolation is
   continuous.
2. **Isochrone → points** (`population.SSPPoints`).
   * Each of the 481 EEPs stands for an initial-mass interval (stored as
     ΔMini). It is split into `nsub` sub-intervals (default 4), with the stellar
     parameters interpolated along the isochrone, so the model is a continuous
     band rather than a string of dots.
   * **IMF weights.** Each sub-interval's weight is the IMF integrated over
     it (`imf.PowerLawIMF`: a continuous broken power law, Kroupa by default,
     normalised to 1 M☉ formed over 0.08–100 M☉). The integrals are exact and
     differentiable in the slopes. They stay accurate for the tiny RGB
     intervals (dM/M ~ 1e-5) in float32.
   * **Binaries.** A fraction fb of systems are unresolved binaries with a
     flat mass-ratio distribution on [0.1, 1], represented by `nq` q bins. The
     secondary sits on the same isochrone at q·M1 and its flux is added.
     Secondaries below 0.1 M☉ are dark.
   * **Orphan secondaries.** Secondaries whose primary is already dead (above
     the isochrone's top mass) are added analytically as single stars. Their
     weight uses the IMF's −1 moment over the dead primaries. Weights are per
     M☉ formed, counting the secondaries' mass.
   * **Photometry.** Magnitudes come from the MIST BC tables (`popjax.bc`).
     Extinction is linearised per point and band: M = M0 + k·A_V + μ, with k
     measured from the BC tables at A_V = 0.5. So distance and A_V cost
     nothing at fit time.
3. **Points → Hess diagram** (`hess.Response`). This step works in the two
   magnitudes of the colour, (g, i) here, not in (colour, mag):
   * **Deposit.** Each point's weight goes onto a fine (g, i) grid by
     bilinear (cloud-in-cell) assignment. That keeps the model continuous in
     distance and A_V.
   * **Completeness.** Multiply the fine grid cell by cell (per-band
     functions of the true magnitudes, or any 2-D map).
   * **Photometric errors.** Errors are independent per band, so the error
     blur is two small 1-D matrix products, R_g · H · R_iᵀ. This is exact for
     magnitude-dependent Gaussian errors, with optional bias. Kernels from
     artificial-star tests can be dropped in as the same matrices. Working in
     (g, i) avoids the colour–magnitude error correlation altogether.
   * **Re-bin.** The fine grid goes into the observed (g−i, i) Hess bins by
     exact area overlap, so the model is integrated over the same hard bins
     as the data.
4. **Likelihood.** Poisson (`poisson_lnlike`) or Dolphin's Poisson likelihood
   ratio (`poisson_lr`).
5. **Model** (`model.CMDModel`). `hess(params)` takes params = mass per
   component, dmod, av, IMF slopes (alpha) and fb, and returns the expected
   Hess diagram. `basis(params)` gives one Hess diagram per component, for
   linear SFH solves at fixed distance, extinction, IMF and binaries.
   Everything that doesn't change in a fit (isochrone interpolation, BCs,
   binary secondaries) is precomputed when the model is built (5–7 s).

## Validation against an independent Monte Carlo

For each test, one SFH box was simulated by Monte Carlo and compared with the
engine's expected Hess diagram. The Monte Carlo deliberately differs from
the engine:
* ages drawn continuously across the box;
* isochrones built straight from the MIST tracks at 400 ages, not
  interpolated from the EEP grid;
* exact BC(A_V) extinction instead of the linearised form;
* random binaries, random Gaussian errors and random completeness.

Common setup: ~300,000 systems (2×10⁵ M☉ formed), Kroupa IMF, fb = 0.3,
μ = 18.5, A_V = 0.15. Errors: 0.01 mag, rising to 0.1 mag at 25.5.
Completeness: 50% at 25.8. Hess bins: 0.05 in g−i by 0.1 in i.

**Totals.** Expected and simulated star counts agree to 0.1% (log age
9.6–9.7, [Fe/H] −1.0), 0.6% (10.0–10.1, −1.5) and 0.3% (8.5–8.6, −0.5).
Those differences are 0.1–1σ of the Poisson noise.

**Shape.** The table gives the Poisson likelihood-ratio statistic (PLR)
between the Monte Carlo counts and the model. It is compared with its
expected value for a *perfect* model, from Poisson draws of the model
itself: ratio = 1 means the differences are pure noise.

| box (log age, [Fe/H]) | engine settings | PLR | perfect-model PLR | ratio |
|---|---|---|---|---|
| 9.6–9.7, −1.0 | default (fine step 0.02, nq 10, grid sub-ages) | 1538 | 1052 ± 28 | 1.46 |
| 9.6–9.7, −1.0 | nq 30 | 1500 | 1067 ± 36 | 1.41 |
| 9.6–9.7, −1.0 | nq 30, sub-ages 0.005 dex | 1425 | 1065 ± 37 | 1.34 |
| 9.6–9.7, −1.0 | nq 30, sub-ages 0.005, **fine step 0.01** | **1166** | 1016 ± 40 | **1.15** |
| 8.5–8.6, −0.5 | default | 1917 | 1087 ± 44 | 1.76 |
| 8.5–8.6, −0.5 | nq 30, sub-ages 0.005, **fine step 0.01** | **1176** | 1050 ± 42 | **1.12** |
| 10.0–10.1, −1.5 | default | 1062 | 942 ± 41 | 1.13 |

![Monte Carlo vs model, log age 9.6–9.7, fine settings](figures/deposit/mc_vs_model_logage9.6_fine.png)

* **What the settings fix.** With the default 0.02 mag fine grid, the
  bilinear deposition widens the bright main sequence, where errors are only
  0.01 mag. Discrete sub-ages show up as separate SGB ridges. A 0.01 fine
  step and denser sub-ages remove both. The residual map is then close to
  noise.
* **What remains.** About 0.2 excess PLR per occupied bin (~3σ with ~40,000
  stars). Likely sources: the EEP-grid interpolation (≤ 2 mmag, see the
  isochrone doc), the residual bilinear smoothing, and the linearised
  extinction. Setting A_V = 0 lowers the PLR by 4–12%.
* **Default choices.** Old populations are already at 1.13 with the defaults.
  Bright, young, or very precise photometry needs the finer settings, at
  extra cost (see speed below).

### Gradients

The `jax.grad` derivatives of the log-likelihood with respect to
ln(mass), dmod, A_V, both IMF slopes and fb match central finite differences
taken with a small step (1e-4–2e-4):
* **Mass, IMF slopes, fb:** better than 0.5%.
* **Distance and A_V:** within ~1–5%.

With 10× larger steps, finite differences for distance and A_V differ by up
to 20% (young population, 0.02 fine step). The likelihood surface is slightly
rough on 0.001 mag scales, because the bilinear deposition has kinks at fine
cell boundaries where the photometric errors are smaller than the fine step.
The 0.01 fine step reduces this roughness several-fold. If HMC needs a
smoother surface, a quadratic-spline deposition (C¹) is the upgrade.

## Speed

Realistic SFH basis: 21 age boxes (log age 8.0–10.1, 0.1 dex) × 3 [Fe/H] =
63 components; Hess diagram 50 × 105 bins. One 16-core Tempest node (CPU),
jitted, float32, median of 5 calls:

| settings | points | fine grid | `hess` | value + gradient (all params) | `basis` (63 Hess diagrams) |
|---|---|---|---|---|---|
| fine step 0.02, nq 10, grid sub-ages (0.02 dex) | 6.7 M | 751 × 626 | 0.19 s | 0.26 s | 0.31 s |
| fine step 0.01, nq 10 | 6.7 M | 1501 × 1251 | 0.23 s | 0.32 s | 1.5 s |
| fine step 0.01, nq 20, sub-ages 0.01 dex | 25 M | 1501 × 1251 | 0.31 s | 0.65 s | 1.7 s |

* **Gradients are cheap.** A full gradient (63 masses, distance, A_V, two
  IMF slopes, fb) costs 1.4–2× one model evaluation. So HMC with ~10³–10⁴
  gradient evaluations takes minutes on a CPU node. A GPU should be much
  faster but is untested.
* **Building** the model takes 7–10 s. Peak memory for the largest
  configuration is 15 GB.
* **Cost is dominated by the point count.** The deposition cost scales with
  the number of points (components × sub-ages × 481 × nsub × (1 + nq)). The
  error matrices and re-binning add a fixed ~0.05–0.1 s.

## Core He burning and the early AGB (2026-12-28)

The isochrone grid can now continue past the RGB tip, through core He
burning (horizontal branch, red clump, blue loops) to the first thermal pulse
on the AGB. File: `mist_v12_eepgrid_hb_d002.npz`, 161 ages × 14 [Fe/H] ×
731 EEPs, 41 MB.

* **Segments** (`popjax.eep.MIST_HB_SEGMENTS`). The first 481 EEPs are the
  same as before. Then:

  | segment | MIST EEPs | popjax EEPs |
  |---|---|---|
  | RGB tip → ZACHEB (He flash / ignition) | 605–631 | 20 |
  | core He burning | 631–707 | 150 |
  | early AGB, up to the first thermal pulse | 707–808 | 80 |

  The TP-AGB and later phases stay masked. `mist_labels(..., hb=True)` gives
  the labels, and `build_eep_grid_tracks(..., segments=MIST_HB_SEGMENTS)`
  builds the grid. The isochrone construction from the tracks is the same as
  for the earlier phases.
* **[Fe/H] = −4 is dropped.** All MIST v1.2 −4.0 tracks below 0.95 M☉ stop
  at the ZACHEB (the HB models were not computed), so −4.0 isochrones older
  than log age 9.82 have no HB. The HB grid covers −3.5 to +0.5.
* **Against MIST's published isochrones** (core He burning; worst point per
  isochrone in the CMD, median over ages; `docs/results/hb/`):
  * **[Fe/H] −2.0 to +0.5:** 2–9 mmag (p90 6–130 mmag; the p90 is largest at
    log age < 8.9, among the blue loops).
  * **[Fe/H] −3.0 and −2.5, log age ≥ 8.9:** 0.4–0.7 mag off, and the
    published isochrones are the inconsistent ones. At −2.5 and 10 Gyr,
    the published HB sits at initial masses 0.893–0.898 M☉. The −2.5
    tracks themselves say a 0.90 M☉ star reaches the ZACHEB at log age
    9.90 (7.9 Gyr), and the star arriving there at 10 Gyr is 0.84 M☉,
    which is what popjax uses (ZAHB log Teff 3.88 vs the published 4.01).
    At −2.0 both agree (0.843 M☉). Our MS/RGB at −2.5 match the published
    isochrones, so only the published HB at the lowest metallicities uses
    masses that don't follow the track lifetimes. Popjax follows the tracks
    here as everywhere else.
  * **Early AGB:** 2–15 mmag at [Fe/H] ≥ −2.
* **Age interpolation** (held out at 0.02 dex training spacing):
  * core He burning: 4–14 mmag median (p90 14–65);
  * early AGB: 1–6 mmag.
* **Against the independent Monte Carlo** (same tests as above, with the
  Monte Carlo isochrones also run to EEP 808):
  * Totals agree to 0.1–0.9%.
  * Likelihood-ratio statistic per occupied bin, default settings → fine
    settings (fine step 0.01, nq 30, sub-ages 0.005 dex): 1.64 → 1.42 at
    log age 10.0; 1.99 → 1.51 at 9.6; 2.06 → 1.53 at 9.0; 2.34 → 1.56 at
    8.5.
  * The red clump's position and its strength in the luminosity function
    match. The remaining excess over the noise is a little larger than for
    the RGB-tip-only engine (1.12–1.15 at fine settings).

![Monte Carlo vs model with the red clump, log age 9.6–9.7](figures/hb/mc_vs_model_logage9.6_fine.png)

### HB mass-loss spread

MIST uses a single Reimers η, so all stars of one age and [Fe/H] land at the
same HB point, and the model HB is a thin line. Real HBs have a spread in
envelope mass (σ ≈ 0.02–0.03 M☉ in globular clusters). Set it with
`CMDModel(..., hb_spread=σ_M, hb_nodes=4)`.

* **How it works.** For a star with a degenerate helium core, the core
  mass at the tip hardly depends on initial mass. So an HB star that lost
  ΔM more mass looks like the HB star of a slightly older isochrone at the
  same [Fe/H], whose initial mass is lower by ΔM.
  * The points after the tip (core He burning, early AGB) are taken from
    `hb_nodes` isochrones at log-age offsets Δ = −ΔM / (dM_ZAHB/d log age),
    with ΔM Gaussian.
  * The Gaussian quantiles are staggered across each component's sub-ages,
    so a box gets `hb_nodes` × (number of sub-ages) HB masses instead of a
    few discrete lines.
  * The spread is tapered to zero for ZAHB initial masses 1.8–2.2 M☉
    (non-degenerate cores, where the trick is wrong and mass loss is
    negligible).
  * Shifted ages are clipped to the grid, so the oldest box gets slightly
    less spread on the old side.
* **Cost:** the post-tip points are repeated `hb_nodes` times, about 2× the
  points for 4 nodes.
* **Check** (`benchmarks/hb_spread_check.py`, σ = 0, 0.02, 0.04 M☉):
  * star counts are conserved to 0.3–0.6%;
  * the pre-tip diagram is unchanged;
  * at 10 Gyr the metal-poor HB stretches blueward, by about 0.2 mag in g−i
    at σ = 0.04 M☉ for [Fe/H] = −1.5;
  * the metal-rich red clump hardly changes.

![HB mass-loss spread](figures/hb/hb_spread.png)

## Fixed templates (foreground / background)

`CMDModel(..., templates=T)` adds fixed Hess diagrams with free amplitudes,
appended to `mass` (`model.ncomp` SFH boxes, `model.ntemp` templates,
`model.nmass` in total). `CMDModel.template_from_points(response, A, B)`
turns a list of stars into a template (e.g. a Besançon/TRILEGAL foreground
model, or an empirical control field). It passes them through the same
completeness and errors as the model. The fitter sees the template
amplitudes as extra linear parameters.

## Known limitations / next steps

* **Model physics.**
  * Phases after the RGB tip: core He burning and the early AGB are in the
    HB grid (above). The TP-AGB is still masked. Below [Fe/H] = −2 the
    published MIST HB disagrees with the tracks (popjax follows the tracks).
  * Post-MS star counts for log age < 8.9 inherit 3–8% steps from the MIST
    track mass spacing (see the isochrone doc). Weights from track lifetimes
    would fix that.
* **Photometric model.**
  * Extinction is a single A_V, linearised. Differential reddening would be
    a convolution in the A_V direction.
  * Completeness and errors are analytic per band. Artificial-star-test
    kernels plug in as the R matrices.
* **Not built yet:** the thestorm `hmods` exporter. (The NUTS driver is in
  `docs/fitting.md`, foreground templates are above, and the SMASH Field 55
  comparison is in `docs/smash_field55.md`.)
