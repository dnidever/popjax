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

## Faint main sequence: errors, completeness and zero points (2026-12-28)

`benchmarks/smash_residuals.py` splits the misfit by region and, on the
main sequence (g−i −0.3..1.3), compares the luminosity function and the
16–84% colour width of data and model in 0.5-mag bins of i.

**The photometric errors are right.** The MS colour width ratio
(data/model) is 0.96–1.05 at every magnitude in the base fit (1.1 only in
the last bin, i 23–23.5). So the Gaussian error model is not what is wrong;
the misfit is in the *numbers* of stars.

**The luminosity function is off.** Data/model by i in the base fit:

| i | 20.25 | 20.75 | 21.25 | 21.75 | 22.25 | 22.75 | 23.25 |
|---|---|---|---|---|---|---|---|
| base | 0.94 | 1.05 | 1.07 | 1.15 | 1.15 | 1.01 | 0.81 |
| comp −0.4 | 0.91 | 1.03 | 1.04 | 1.11 | 1.10 | 0.99 | 0.90 |
| comp −0.6 | 0.89 | 1.02 | 1.02 | 1.08 | 1.06 | 0.97 | 0.99 |
| comp −0.8 | 0.86 | 0.98 | 0.98 | 1.03 | 1.01 | 0.96 | 1.15 |

The model has too many stars in the faintest bin (the error-based
completeness is too optimistic), and there is a 5–15% hump at i 21.5–22.5,
just below the old turnoff.

**Completeness scan.** `--comp-shift` moves both 50% magnitudes
(g50 25.17, i50 24.27) by the same amount:

| shift | PLR total | MS | RGB | RC | HB | dmod | A_V | t50 (Gyr) |
|---|---|---|---|---|---|---|---|---|
| 0 (base) | 70,234 | 40,843 | 4,675 | 5,190 | 3,611 | 18.28 | 0.26 | 6.3 |
| **−0.4** | **68,523** | 38,948 | 3,996 | 5,448 | 3,892 | 18.26 | 0.27 | 7.1 |
| −0.6 | 71,926 | 41,973 | 3,502 | 5,839 | 4,233 | 18.26 | 0.28 | 7.7 |
| −0.8 | 84,602 | 53,746 | 5,676 | 3,935 | 3,929 | 18.31 | 0.31 | 8.2 |
| −1.2 | 158,812 | 121,534 | 8,890 | 4,133 | 5,275 | 18.31 | 0.32 | 8.9 |

(thestorm: t50 5.6 Gyr.) The faintest bin wants a shift of about −0.6, but
the total is best at −0.4: shifting further makes the model too few stars
at i 22–23 and the misfit grows fast. The MAP loop does not converge on
this field (`ok=False`), so differences of ~1–2k between runs are near the
noise. **The hump at i 21.5–22.5 stays for every shift**, so completeness
can't remove it. t50 also moves older as completeness drops (the old
turnoff gets more weight), which takes it further from thestorm.

**Fixed g zero point** (comp −0.6; zp_g is added to the model g mags):

| zp_g | PLR total | MS | RGB | RC | HB | dmod | A_V | t50 |
|---|---|---|---|---|---|---|---|---|
| 0 | 71,926 | 41,973 | 3,502 | 5,839 | 4,233 | 18.26 | 0.28 | 7.7 |
| −0.04 | 73,302 | 42,862 | 5,574 | 4,165 | 3,603 | 18.19 | 0.35 | 8.0 |
| −0.08 | 74,801 | 44,027 | 5,318 | 5,181 | 3,655 | 18.17 | 0.42 | 7.6 |

A bluer model g makes things worse. The fit puts the colour shift back
into A_V (0.28 → 0.42) and pulls the distance in; the hump does not change.
So the RGB colour offset is not a plain zero-point error, which matches the
NUTS session's finding that a free zp is degenerate with dmod/A_V.

**What is left.** The hump just below the old MSTO, together with a
distance (18.26–18.28) shorter than the usual 18.5 for this part of the
SMC, points to the model's turnoff/subgiant region and the RGB/RC not
agreeing on one distance and age. Candidates: the isochrone set (MIST vs
PARSEC turnoff shapes, the [Fe/H] offset of 0.3–0.5 dex against thestorm),
the binary model (fb fixed), and crowding, which moves stars brighter by
blending rather than adding Gaussian scatter. Artificial-star tests for
this field would settle the completeness question directly.

Outputs: `work_smash/comp-{0.4,0.8,1.2}`, `work_smash/c06_zp{0.0,-0.04,-0.08}`;
JSON in `docs/results/smash/` (`residuals_comp.json`, `residuals_zp.json`,
`fit_*.json`, `compare_*.json`); `docs/figures/smash/hess_comp-0.4.png`.

## Next steps

* Use `--comp-shift -0.4` as the default for this field until there are
  artificial-star tests.
* Find the cause of the MS hump at i 21.5–22.5: refit with PARSEC isochrones,
  and with free binary fraction / a crowding (blend) term.
* A foreground model split into parts, or a TRILEGAL/Besançon template.
* Then refit, with the random-walk prior, and repeat the comparison with
  thestorm.
