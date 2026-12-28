# SMASH Field 55: popjax vs thestorm (first real-data fit, 2026-12-28)

Script `benchmarks/smash_field55.py` (`fit`, `compare`), run on Tempest with
`benchmarks/tempest/smash.sbatch` (32 cores, `unsafe`). Data and thestorm's
reference solution (`thestorm_sol_vs_time.out`, BaSTI-IAC mother file) are in
`/home/group/davidnidever/popjax/data/smash`; outputs in `work_smash/<run>`.

## Setup

* 690,669 stars (g, i). 503,730 of them fall in the Hess diagram: g−i
  −0.6 to 2.6 in 0.05 steps, i 15.5 to 23.5 in 0.1 steps.
* **Errors:** a cubic in log σ against magnitude fitted to the catalogue
  errors, plus a 0.01 mag floor.
* **Completeness:** a logistic in each band, 50% where the catalogue error
  is 0.2 mag (g50 = 25.17, i50 = 24.27).
  * thestorm's own LF-peak method gives a similar g50 (25.13) but puts i50
    1.2 mag too bright (23.05), because the i LF peak is intrinsic.
    `--comp-method lf` keeps thestorm's method as an option.
* **SFH boxes:** the same 26 age bins as thestorm × 8 MIST [Fe/H]
  (−2 to 0) = 208 boxes. The model uses MIST v1.2 with the HB grid, binaries
  (fraction 0.5, q ≥ 0.1) and a Kroupa IMF.
* **Foreground:** thestorm's field CMD (76k stars) is added as a template
  with a free amplitude.
* **Free parameters:** distance modulus (prior 18.5 ± 0.3), A_V
  (0.26 ± 0.3, from SFD), and the 209 amplitudes. The default mass prior was
  used unless noted.

## Results

| run | prior | dmod | A_V | PLR(MAP) / 4211 bins | R̂ max | ESS min | steps/draw | wall time |
|---|---|---|---|---|---|---|---|---|
| base | default | 18.278 ± 0.001 | 0.260 ± 0.001 | 70,234 | 1.15 | 31 | 66 | 22 min |
| rw1free (NUTS session) | random walk, fitted strength | same | same | 70,372 | 1.007 | 580 | 34 | — |
| freeimf | default + free IMF and binary fraction | 18.364 | 0.266 | 71,363 | 2.9 | 3 | 1017 | 60 min |

**Comparison with thestorm (base run):**

* **Cumulative SFH:** agrees to within ~0.05 everywhere.
  * t50 is 6.30 (6.19–6.42) Gyr vs 5.63 Gyr for thestorm.
  * t90 is 12.31 Gyr vs 12.87 Gyr.
* **Per age bin:** both have the bursts near 1, 2–3 and ~5 Gyr. Popjax
  puts more mass at 7–10 Gyr and less at 12–14 Gyr.
* **Mean [Fe/H]:** follows the same age–metallicity trend as thestorm's
  log(Z/0.0152), but 0.3–0.5 dex lower at all ages.
  * Part of this is just definitions: thestorm's Z is total metals in
    BaSTI's α-enhanced mixture, while popjax uses solar-scaled MIST [Fe/H].
  * The rest is the colour offset described below.

![SFH vs thestorm](figures/smash/sfh_vs_thestorm_base.png)

## The fit is not good yet

PLR/bin ≈ 17 (the mocks give ~1). The residuals have three clear structures:

![data, model, residuals](figures/smash/hess_data_model_base.png)

1. **The faint main sequence (i > 22).** Big positive/negative lobes either
   side of the MS. The completeness or error model at the faint end is wrong
   (crowding? the error-based i50?). Cutting the fit at i < 22.5
   (`work_smash/bright225`) halves the misfit (PLR/bin 16.7 → 9.1 over 3,671
   bins) but leaves the lobes at the new faint edge. So it is not only the
   completeness level; the MS width/colour at the faint end is also off
   (error scale too small, or unmodelled crowding scatter). With the cut
   the old turnoffs are less well constrained and the SFH moves older
   (t50 7.9 Gyr), so the cut is a diagnostic, not a fix. dmod 18.31,
   A_V 0.31.
2. **The RGB and red clump colour.** The data RGB is bluer than the model
   RGB (a red/blue dipole along the RGB). The fit offsets it with low [Fe/H]
   and a short distance (18.28 instead of ~18.5 for the LMC). This is the
   familiar MIST RGB colour / DECam bolometric correction systematic. It
   probably needs a colour shift (a free zero point in g−i), or tests
   against a cluster with a known metallicity.
3. **The HB is too sharp.** The model has a thin blue-HB line at i ≈ 19,
   g−i 0–0.6, and horizontal wings beside the red clump that the data don't
   show. MIST uses one Reimers η, so every star of a given age and [Fe/H]
   lands at the same HB position. An HB mass-loss spread (a smear in
   ZAHB mass) is needed before the HB adds information rather than misfit.
   ![bright-cut residuals](figures/smash/hess_data_model_bright225.png)
4. **The foreground template** overpredicts the red (g−i ≈ 2.3,
   i ≈ 21–22) part. thestorm's field CMD isn't a pure match to the Milky
   Way foreground in this field. Two possible fixes: split it into bright
   and red parts with separate amplitudes, or use a Galactic model.

At this level of model mismatch the error bars mean little: they are
statistical only, ±0.001 in dmod, and the SFH bins are 2–10%.

**Free IMF:** not usable. α₁ runs to 4.4 and the binary fraction to 0.88 to
soak up the mismatch. The sampler did not converge (R̂ 2.9), and the
surrogate failed the full-model check (ess_frac 0.01). Don't fit the IMF
before fixing points 1–2.

**Fitter:** the fast fitter's MAP loop did not converge on this data in any
run (`ok = False`), but the draws of the default and random-walk runs pass
the full-model check (ess_frac 0.86–0.87). The random-walk prior samples
~40× more efficiently. See `docs/fitting.md`.

## HB mass-loss spread and where the misfit is (2026-12-28)

I refit with `--hb-spread 0.02` and `0.04` (M☉), with everything else as in
the base run. The table gives the misfit (Poisson likelihood-ratio
statistic at the MAP) summed over regions of the CMD:

| region | base | σ = 0.02 | σ = 0.04 |
|---|---|---|---|
| main sequence, i > 21.5 | 40,843 | 40,736 | 40,672 |
| red clump, g−i 0.85–1.15, i 18–19 | 5,190 | 5,073 | 5,257 |
| RGB, g−i 0.85–1.4, i < 21.5 | 4,675 | 4,723 | 4,896 |
| HB, g−i < 0.85, i 17.8–19.6 | 3,611 | 3,622 | 3,564 |
| all 4,213 bins | 70,234 | 70,041 | 70,201 |

* **The spread barely matters for this field.** It improves the total by
  only ~190 at σ = 0.02 M☉. Distance (18.28), A_V (0.26) and the SFH don't
  change (t50 6.3 Gyr).
* **The HB is not a big part of the misfit.** The thin blue-HB line in the
  residual image looks striking, but it is only ~5% of the total.
* **58% of the misfit is the faint main sequence.** That is the thing to
  fix next: the errors and completeness, and probably crowding scatter
  that a Gaussian error model doesn't have.

Outputs: `work_smash/hb0.02`, `work_smash/hb0.04`.

## Next steps

* Find the faint-MS problem (bright-cut fit; artificial-star completeness if
  SMASH has it for this field).
* Fit the colour zero point: `params["zp"]` is in CMDModel (718396c); the
  NUTS session is adding it to the fitter.
* HB mass-loss spread: done (`hb_spread`), and it is a small effect here.
* A foreground model split into parts, or a TRILEGAL/Besançon template.
* Then refit, with the random-walk prior, and repeat the comparison with
  thestorm.
