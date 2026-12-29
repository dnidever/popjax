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

## Isochrone set: PARSEC vs MIST (2026-12-29)

To test whether the MS hump and the short distance come from the stellar
models, I fit with PARSEC. The only PARSEC set at hand is the chronos table
(`parsec_grid.fits.gz`: 0.12 dex in log age, 11 [M/H] from −2.19 to +0.3,
all phases). `benchmarks/parsec_grid.py` resamples it onto the same
731-EEP layout as the MIST HB grid (`PARSEC_HB_SEGMENTS` in eep.py: the
PARSEC isochrones jump from the RGB tip to the ZAHB, so segment 3 is a
straight bridge with negligible mass). To separate model physics from node
spacing, the MIST HB grid was also cut to the same 24 log ages
(`mist_hb_coarse.npz`). Both use the MIST BC tables, so only the interiors
differ. All fits use `--comp-shift -0.4`.

![PARSEC vs MIST isochrones](figures/parsec/parsec_vs_mist.png)

Through the same BCs, the old PARSEC RGB is 0.02–0.04 bluer in g−i than
MIST at i = 20 (the direction the data want), and the old PARSEC turnoff is
0.03–0.04 redder (`docs/results/parsec/parsec_vs_mist.json`).

| fit | PLR total | MS | RGB | RC | HB | dmod | A_V | t50 | t90 (Gyr) |
|---|---|---|---|---|---|---|---|---|---|
| MIST, 0.02 dex | 68,523 | 38,948 | 3,996 | 5,448 | 3,892 | 18.26 | 0.27 | 7.1 | 12.6 |
| MIST, PARSEC ages | 71,866 | 39,510 | 4,150 | 6,278 | 3,887 | 18.26 | 0.31 | 7.0 | 12.7 |
| **PARSEC** | **68,075** | 40,709 | 3,388 | 2,302 | 2,875 | 18.37 | 0.33 | 5.5 | 10.4 |
| thestorm (BaSTI) | | | | | | | | 5.6 | 12.9 |

MS luminosity function, data/model by i:

| i | 20.25 | 20.75 | 21.25 | 21.75 | 22.25 | 22.75 | 23.25 |
|---|---|---|---|---|---|---|---|
| MIST 0.02 | 0.91 | 1.03 | 1.04 | 1.11 | 1.10 | 0.99 | 0.90 |
| MIST, PARSEC ages | 0.92 | 1.06 | 1.05 | 1.12 | 1.10 | 0.98 | 0.89 |
| PARSEC | 1.04 | 1.08 | 1.03 | 1.05 | 1.08 | 0.99 | 0.91 |

* **At the same node spacing PARSEC fits much better** (−3,800). The
  coarse spacing itself costs MIST ~3,300, so a PARSEC grid at 0.02 dex
  should beat the fine MIST fit by about that much too.
* **The evolved stars are where PARSEC wins.** The red clump misfit drops
  from 5,448 to 2,302, the HB from 3,892 to 2,875 and the RGB from 3,996 to
  3,388. The distance moves from 18.26 to 18.37, toward the usual 18.5.
  So the RGB-colour / distance problem was mostly MIST.
* **t50 now agrees with thestorm** (5.5 vs 5.6 Gyr), but PARSEC puts almost
  nothing older than 11 Gyr (t90 10.4 vs 12.9), and [Fe/H] stays 0.3–0.5 dex
  below thestorm.
* **The MS hump is smaller but not gone.** At i 21.5–22 it drops from 1.11
  to 1.05, but 22.25 stays at 1.08, and the bright MS (i 20–21) now has too
  few model stars. The MS misfit is 1,800 worse than MIST's, so it is not
  only the isochrones; crowding and binaries remain the candidates.

Outputs: Tempest `work_parsec/` (grids, comparison plot),
`work_smash/{parsec_c04,mistcoarse_c04}`; `docs/results/smash/residuals_parsec.json`,
`fit_/compare_{parsec_c04,mistcoarse_c04}.json`,
`docs/figures/smash/{hess,sfh_vs_thestorm}_parsec_c04.png`.

![PARSEC SFH vs thestorm](figures/smash/sfh_vs_thestorm_parsec_c04.png)

## Next steps

* A PARSEC grid at 0.02 dex in log age and ~0.1 dex in [M/H] (a new
  download from the CMD web service), so PARSEC can be compared with the
  fine MIST grid on equal terms.
* Use `--comp-shift -0.4` for this field until there are artificial-star tests.
* The MS hump at i 21.5–22.5: free binary fraction and a crowding (blend) term.
* A foreground model split into parts, or a TRILEGAL/Besançon template.
* Then refit, with the random-walk prior, and repeat the comparison with
  thestorm.
