# SMASH Field 55: popjax vs thestorm (first real-data fit, 2026-12-28)

Script `benchmarks/smash_field55.py` (`fit`, `compare`), run on Tempest with
`benchmarks/tempest/smash.sbatch` (32 cores, `unsafe`). Data and thestorm's
reference solution (`thestorm_sol_vs_time.out`, BaSTI-IAC mother file) are in
`/home/group/davidnidever/popjax/data/smash`; outputs in `work_smash/<run>`.

## Setup

* 690,669 stars (g, i). 503,730 of them fall in the Hess diagram: g−i
  −0.6 to 2.6 in 0.05 steps, i 15.5 to 23.5 in 0.1 steps.
* **Errors:** a cubic in log σ against magnitude fitted to the catalog
  errors, plus a 0.01 mag floor.
* **Completeness:** a logistic in each band, 50% where the catalog error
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
  * It is not a matter of definitions: thestorm uses the solar-scaled
    BaSTI-IAC set (P00O1D1E1Y247), where [Fe/H] = 0 is Z ≈ 0.0150, so its
    log(Z/0.0152) is BaSTI's [Fe/H] to ~0.01 dex. (An earlier version of
    this note blamed an α-enhanced mixture; the mother file is solar-scaled.)
  * Most of it is the color offset described below (MIST RGB color).

![SFH vs thestorm](figures/smash/sfh_vs_thestorm_base.png)

## The fit is not good yet

PLR/bin ≈ 17 (the mocks give ~1). The residuals have three clear structures:

![data, model, residuals](figures/smash/hess_data_model_base.png)

1. **The faint main sequence (i > 22).** Big positive/negative lobes either
   side of the MS. The completeness or error model at the faint end is wrong
   (crowding? the error-based i50?). Cutting the fit at i < 22.5
   (`work_smash/bright225`) halves the misfit (PLR/bin 16.7 → 9.1 over 3,671
   bins) but leaves the lobes at the new faint edge. So it is not only the
   completeness level; the MS width/color at the faint end is also off
   (error scale too small, or unmodelled crowding scatter). With the cut
   the old turnoffs are less well constrained and the SFH moves older
   (t50 7.9 Gyr), so the cut is a diagnostic, not a fix. dmod 18.31,
   A_V 0.31.
2. **The RGB and red clump color.** The data RGB is bluer than the model
   RGB (a red/blue dipole along the RGB). The fit offsets it with low [Fe/H]
   and a short distance (18.28 instead of ~18.5 for the LMC). This is the
   familiar MIST RGB color / DECam bolometric correction systematic. It
   probably needs a color shift (a free zero point in g−i), or tests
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
16–84% color width of data and model in 0.5-mag bins of i.

**The photometric errors are right.** The MS color width ratio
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

A bluer model g makes things worse. The fit puts the color shift back
into A_V (0.28 → 0.42) and pulls the distance in; the hump does not change.
So the RGB color offset is not a plain zero-point error, which matches the
NUTS session's finding that a free zp is degenerate with dmod/A_V.

**What is left.** The hump just below the old MSTO, together with a
distance (18.26–18.28) shorter than the usual 18.5 for this part of the
LMC (the field is 5.6° east of the LMC center), points to the model's turnoff/subgiant region and the RGB/RC not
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
  So the RGB-color / distance problem was mostly MIST.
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

## Overnight 2026-12-29: fine PARSEC, binaries, error wings, field pieces

All fits use `--comp-shift -0.4`; PLR is the Poisson likelihood ratio at the
MAP over ~4,250 bins (lower is better). The changes were added one at a time:

| step | PLR | HB | RC | RGB | MS | dmod | A_V | fb | t50 / t90 (Gyr) |
|---|---|---|---|---|---|---|---|---|---|
| MIST 0.02 dex (start) | 68,523 | 3,892 | 5,448 | 3,996 | 38,948 | 18.26 | 0.27 | 0.5 | 7.1 / 12.6 |
| PARSEC fine grid | 64,744 | 2,638 | 1,967 | 3,297 | 40,598 | 18.37 | 0.33 | 0.5 | 5.7 / 10.4 |
| + binaries q ≥ 0.7, fb free | 59,719 | 2,672 | 783 | 2,492 | 38,946 | 18.45 | 0.37 | 0.35 | |
| + error wings 10% at 5σ | 39,448 | 2,401 | 953 | 2,049 | 21,185 | 18.42 | 0.37 | 0.31 | 5.7 / 10.3 |
| + field template in 6 pieces | 35,003 | 2,433 | 953 | 2,024 | 18,456 | 18.42 | 0.37 | 0.31 | 5.7 / 10.0 |
| **+ random-walk SFH prior** | **35,163** | 2,475 | 970 | 2,046 | 18,497 | 18.42 | 0.37 | 0.31 | **5.7 / 10.1** |
| thestorm (BaSTI) | | | | | | | | | 5.6 / 12.9 |

PLR per bin went from 16.7 (first fit, 70,234) to 8.2, and the importance
check passes (`ok=True`) for the first time on this field.

**Fine PARSEC grid.** `benchmarks/parsec_download.py` fetched PARSEC v1.2S
+ COLIBRI (CMD 3.8, DECam, Kroupa, η_Reimers 0.2) at log age 7.37–10.13 by
0.02 and [M/H] −2.1..+0.3 by 0.1 (25 requests of ~45 s; ~430 MB). The CMD
server omits its intermediate certificate, so the download uses a CA bundle
with ZeroSSL RSA DV SSL CA 2 added (fetched from the CA's AIA address;
verification on). 3 isochrones (log age 9.13–9.15, [M/H] ≤ −1.7) have no
early-AGB label; their EAGB segment ends on the first 2 TP-AGB points. As
predicted from the coarse test, the fine grid gains ~3,300 over the
0.12-dex PARSEC grid, and t50 matches thestorm.

**Binaries.** With the default flat q on [0.1, 1], a free fb runs to the
bound (1.0). With companions restricted to q ≥ 0.5 / 0.7 / 0.85 the fit
settles at fb = 0.58 / 0.37 / 0.26 and is better (coarse grid: 62,481 /
62,134 vs 63,448 at q ≥ 0.1). The data want near-equal-mass binaries (a
visible binary sequence above the MS, and the red clump sharpened), not
many low-q companions. qmin 0.7 is used from here; fb ≈ 0.31 with wings.

**Error wings (the biggest fix).** The residual image showed data excesses
on both sides of the faint MS (i > 22) and a deficit on its ridge: the
catalog errors have non-Gaussian wings that the 16–84% width statistic
did not see. `Response.gaussian(wing_frac, wing_scale)` now allows a
two-Gaussian kernel (a fraction of stars at k × σ). Scan (fine PARSEC,
q ≥ 0.7, fb free):

| wings | 3σ | 5σ | 8σ |
|---|---|---|---|
| 5% | 48,808 | 41,762 | 40,144 |
| 10% | 44,180 | **39,448** | 44,372 |
| 20% | 42,491 | 50,507 | |

(none: 59,719.) The MS misfit halves (38.9k → 21.2k).

**Field template pieces.** `--field-split-i 20 22 --field-split-gi 1.0`
cuts thestorm's field CMD into 6 pieces with free amplitudes. Fitted
amplitudes (i < 20 blue/red; 20–22 blue/red; > 22 blue/red): 0.95, 1.04,
1.28, 0.50, 0.01, 1.38. The faint red excess (i > 22, g−i 1.1–2) needs 38%
more "field" (probably unresolved background galaxies the template lacks),
and the template's i 20–22 red stars are 2× too many. PLR −4,400.

**Random-walk prior.** `dict(order=1, sigma_scale=1.0)` costs only 160 in
PLR and gives a smooth SFH (fitted σ = 1.27). The age–metallicity relation
is now nearly monotonic, from [Fe/H] ≈ −1.3 at 10–12 Gyr to −0.2 at the
youngest ages.

![final residuals](figures/smash/hess_final_rw.png)
![final SFH vs thestorm](figures/smash/sfh_vs_thestorm_final_rw.png)

**Comparison with thestorm (BaSTI).** The cumulative SFH agrees to ~0.02
back to 6 Gyr (t50 5.7 vs 5.6 Gyr). Older than 8 Gyr popjax forms less:
t90 10.1 vs 12.9 Gyr, and ~2% vs ~9% of the mass in the oldest bin (13–13.9 Gyr). [Fe/H]
is still 0.4–0.6 dex below thestorm's log(Z/0.0152) at all ages. That is
not a definitions effect (log(Z/0.0152) is BaSTI-IAC's [Fe/H] to ~0.01 dex),
so it comes from the isochrones and photometry; see the BaSTI refit below.

**What is left** (PLR 35k): the faint red residuals at i > 22 (field /
galaxies), the HB (2.4k; PARSEC has one η), and the MS just below the old
turnoff (data/model 1.04–1.07 at i 21.5–22.5).

Outputs: Tempest `work_parsec/fine/` (download, grid), `work_smash/{parsecfine_c04,
pf_*,pc_*,pfw_*,final_rw}`; JSON in `docs/results/smash/` (`residuals_{fb,night,wings,wings2,fs,final}.json`,
`fit_*.json`, `compare_*.json`); `docs/results/parsec/parsec_fine_grid.json`.

Reference fit:
```
smash_field55.py fit --grid work_parsec/fine/parsec_hb.npz --comp-shift -0.4 --qmin 0.7 --free-fb \
    --wing-frac 0.1 --wing-scale 5 --field-split-i 20 22 --field-split-gi 1.0 --sfh-prior rw.json
```

## Next steps

* A background-galaxy / faint-field model in place of the template pieces
  (TRILEGAL or Besançon for the MW, plus a galaxy count model).
* Error wings from the data (repeat measurements or artificial stars)
  instead of a 2-parameter fit; a magnitude-dependent wing fraction.
* thestorm's Field 55 [Fe/H] is biased high by its zero reddening (below);
  rerun thestorm with a color shift (or dereddened input) before using its
  metallicities.
* HB: a mass-loss spread for PARSEC (`hb_spread` should work, since the
  PARSEC HB grid has the same layout; untested).
* Free IMF: still not usable (below). Keep Kroupa fixed.

### Free IMF with the improved model

Two fits freed both IMF slopes (α₁ below 0.5 M☉, α₂ above):

| run | model | PLR (MAP) | fixed-IMF PLR | α MAP | posterior α₁ (16/50/84) | ok |
|---|---|---|---|---|---|---|
| pf_q0.7_imf | fine PARSEC, q≥0.7, no wings | 60,487 | 59,719 | 1.86, 2.13 | 4.38 / 4.42 / 4.46 | False |
| best_imf | + 10% wings at 5σ | 41,171 | 39,448 | 2.08, 2.37 | 1.16 / 1.46 / 1.84 | False |

Freeing the IMF made the MAP *worse* in both cases, which a nested model
cannot do if the optimizer converges. The surrogate posterior also
disagrees with the MAP (α₁ 4.4 vs 1.9 in pf_q0.7_imf), and the stellar
mass goes to 8.8e7 M☉ (11× the fixed-IMF value). The data constrain the
mass function only over ~0.75–1.0 M☉ (the MS reaches i ≈ 23.5), so α₁ is
degenerate with the SFH normalization and the fast_fit surrogate does not
handle that ridge. The fixed-Kroupa fits stay the reference. Each free-IMF
fit took 3.3–3.6 h on 32 cores, versus ~0.4 h fixed.

## BaSTI-IAC refit (2026-12-29)

thestorm's mother file uses BaSTI-IAC, the solar-scaled set with
overshooting, diffusion and η = 0.3 (`P00O1D1E1Y247`; mother-file header,
indset 5). The BaSTI-IAC site has moved to
http://basti-iac.oa-abruzzo.inaf.it; its pre-computed DECam isochrones for
that set (`PREISOCS/P00O1D1E1Y247/P00O1D1E1Y247_decam.tar`, 336 MB, 20
metallicities, ages 20 Myr–20 Gyr at 10–100 Myr steps) are on Tempest in
`work_basti/raw`.

**Grid.** The BaSTI files have 2100 points per isochrone and no phase
labels, but the point index is itself an EEP: the key points sit at the
same indices for every age and [M/H] (RGB tip 1289, ZAHB 1299, base of the
RGB 489, MS end 419, core-He-burning sub-points 1449–1809, early AGB to
2099). `benchmarks/basti_grid.py` labels them and writes a PARSEC-format
table, and `parsec_grid.py build` resamples it onto the 731-EEP layout
(120 ages, log age 7.48–10.15, kept at ≥ 0.008 dex spacing; 20 [M/H]
from −3.2 to +0.3; no failed nodes). log g is computed from M, L and Teff.

**Photometry.** `CMDModel(photometry="grid")` / `--photometry grid` now
uses the grid's own magnitudes (here BaSTI's DECam mags); the extinction
coefficients still come from the MIST BC tables. Default stays "bc".

All fits use the reference setup (comp −0.4, 10% wings at 5σ, 6 field
pieces, random-walk prior) with the same 208 components:

| fit | PLR | HB | RC | RGB | MS | dmod | A_V | fb | t50 / t90 (Gyr) | Δ[Fe/H] |
|---|---|---|---|---|---|---|---|---|---|---|
| PARSEC (reference, `final_rw`) | 35,163 | 2,475 | 970 | 2,046 | 18,497 | 18.42 | 0.37 | 0.31 | 5.7 / 10.1 | −0.59 |
| BaSTI, MIST BCs, q ≥ 0.7, fb free (`basti_rw`) | **33,325** | 2,088 | 485 | 2,115 | 17,598 | 18.35 | 0.28 | 0.23 | 6.0 / 11.8 | −0.41 |
| BaSTI, MIST BCs, fb 0.5, q ≥ 0.1 (`basti_storm`) | 33,474 | 1,979 | 531 | 2,205 | 17,737 | 18.34 | 0.27 | 0.5 | 5.9 / 11.9 | −0.41 |
| BaSTI, BaSTI mags (`basti_rw_nat`) | 34,205 | 2,431 | 663 | 2,205 | 17,888 | 18.34 | 0.24 | 0.25 | 6.5 / 12.3 | −0.39 |
| BaSTI mags, dmod 18.5 and A_V 0.263 fixed (`basti_nat_d185`) | 45,193 | 2,094 | 4,136 | 2,202 | 24,943 | 18.5 | 0.263 | 0.56 | 6.5 / 11.9 | −0.46 |
| thestorm (BaSTI) | | | | | | 18.5 | | 0.5 | 5.6 / 12.9 | 0 |

The fast fitter's check passed (`ok=True`) for `basti_storm` and
`basti_nat_d185`, not for `basti_rw` and `basti_rw_nat` (outer MAP loop not
settled), so PLR differences of ~1–2k between these runs are near the noise.

Δ[Fe/H] is popjax's mean [Fe/H] minus thestorm's log(Z/0.0152), averaged
over age bins weighted by mass (thestorm's 51 finer age bins matched to
popjax's 26). By age it is −0.30 to −0.32 below 3 Gyr, −0.47 to −0.54 at
3–8 Gyr and −0.31 to −0.49 above 8 Gyr for the BaSTI fits (PARSEC: −0.39,
−0.69, −0.63).

![BaSTI SFH vs thestorm](figures/smash/sfh_vs_thestorm_basti_rw_nat.png)

* **BaSTI fits this field better than PARSEC** (−1,800 in PLR with the
  same BCs), mostly in the red clump (970 → 485) and HB.
* **The old-population deficit was the isochrones.** With BaSTI, t90 is
  11.8–12.3 Gyr (PARSEC 10.1, thestorm 12.9), and the cumulative SFH
  follows thestorm's to ~0.03 at all ages. t50 moves a little older
  (6.0–6.5 vs 5.6 Gyr).
* **The [Fe/H] offset is not the isochrones, and not the definitions.**
  With BaSTI isochrones and BaSTI photometry it shrinks from −0.6 to −0.4
  dex but stays, at all ages. thestorm's log(Z/0.0152) is the BaSTI [Fe/H]
  to ~0.01 dex (its z_to_mh; [Fe/H] = 0 is Z ≈ 0.0150 in this set), and
  its per-bin value is the median Z, so there is no mean-of-Z bias either.
* **The fixed distance is not the cause.** thestorm holds μ = 18.5
  (`default.in`). Fixing μ = 18.5 and A_V = 0.263 (3.1 × the median
  catalog E(B−V)) makes the fit much worse (PLR +11,000, mostly the red
  clump and the MS) and the offset slightly larger (−0.46).
* **The mock test (next section) shows the offset is thestorm's zero
  reddening**, not a popjax bias.
* A run with thestorm's binaries at fixed distance (`basti_nat_d185_storm`)
  was not usable: with no free nonlinear parameter the fast fitter cannot
  run, and with fb free under a N(0.5, 0.01) prior the data still pushed
  fb to 1.0.
* BaSTI with BaSTI's own magnitudes fits slightly worse than BaSTI
  interiors with MIST BCs (+880), mostly in the HB and red clump.

Outputs: Tempest `work_basti/` (raw downloads, `basti_table.fits`,
`parsec_hb.npz` = the BaSTI EEP grid), `work_smash/basti_*`; JSON in
`docs/results/smash/` (`residuals_basti.json`, `fit_/compare_basti_*.json`),
`docs/results/basti/`; `docs/figures/smash/{hess,sfh_vs_thestorm}_basti_*.png`.
About 10 core-hours (5 fits of 4–11 min on 32 cores, the grid build, tests).

## Mock from thestorm's solution: the [Fe/H] offset is reddening (2026-12-29)

`smash_field55.py mock` puts thestorm's solution (its 51 age bins; each
bin's mass spread over the popjax [Fe/H] components as a Gaussian centered
on log(Z/0.0152) with width σ_Z/(Z ln 10), ≥ 0.05) through popjax's BaSTI
model (BaSTI mags, fb 0.5, q ≥ 0.1, the `basti_storm` field amplitudes),
scales it to the data's star count, scores it on the real data, and draws
a Poisson mock (`mock_hess.npz`); `fit --mock-hess` fits that instead of
the catalog.

**How thestorm treated the photometry.** `default.in` reads the apparent
catalog, subtracts distmod = 18.5 and uses `dist_redd = 'O'` at
[0, 0], i.e. no color or magnitude shift. `SMASH_Field55_stars_absmag`
is exactly apparent − 18.5 for every star, with no dependence on EBV. So
thestorm fitted reddened stars (median E(B−V) = 0.085, A_V ≈ 0.26,
E(g−i) ≈ 0.1) with unreddened models.

**thestorm's solution against the data** (through popjax):

| μ, A_V | PLR | note |
|---|---|---|
| 18.5, 0.263 | 247,366 | model 0.07–0.1 mag redder than the data at every i |
| 18.338, 0.274 | 370,511 | |
| 18.5, 0 (thestorm's assumption) | 137,075 | |
| popjax fit `basti_rw_nat` | 34,205 | |

**Recovery.** Fitting the μ = 18.5, A_V = 0 mock with popjax (same
setup, μ and A_V free; `fitmock_av0`): μ = 18.499, A_V = 0.0004,
t50 / t90 = 5.76 / 12.84 Gyr (input 5.63 / 12.87), and the mean [Fe/H]
equals the input to 0.00 ± 0.01 dex in every age range. Holding μ, A_V
and fb at the input (`fitmock_av0_fix`) gives the same. **popjax has no
metallicity bias.**

**The real data at thestorm's assumptions.** popjax on the data with
μ = 18.5 and A_V = 0 fixed (`basti_nat_av0`) gives a mean [Fe/H] that
matches thestorm (mass-weighted −0.03 dex; −0.31 below 3 Gyr, −0.16 at
3–8 Gyr, +0.09 above 8 Gyr), against −0.39 with A_V free. That fit is far
worse (PLR 55,424 vs 34,205) and pushes the SFH old (t50 8.1, t90 at the
13 Gyr edge).

| fit | PLR | Δ[Fe/H] vs thestorm (mass-wtd; <3 / 3–8 / >8 Gyr) |
|---|---|---|
| `basti_rw_nat` (μ, A_V free) | 34,205 | −0.39; −0.30 / −0.48 / −0.31 |
| `basti_nat_d185` (μ 18.5, A_V 0.263) | 45,193 | −0.46 |
| `basti_nat_av0` (μ 18.5, A_V 0) | 55,424 | −0.03; −0.31 / −0.16 / +0.09 |
| `fitmock_av0` (mock, vs its input) | 5,150 | −0.00; −0.00 / −0.01 / −0.00 |

**Conclusion.** The 0.4 dex offset is the reddening: with A_V = 0 a
redder RGB and MS need more metals, and thestorm's higher Z absorbs
E(g−i) ≈ 0.1. The popjax metallicities (with A_V fitted, 0.24–0.28,
consistent with the catalog's 3.1 × E(B−V) = 0.26) are the ones to use.
thestorm's cumulative SFH is nonetheless close to popjax's, because the
age information comes mostly from the turnoff luminosities.

Outputs: `docs/results/smash/mock_*.json`, `fit_/compare_{basti_nat_av0,
fitmock_av0,fitmock_av0_fix}.json`, `docs/figures/smash/sfh_vs_thestorm_*`.
About 4 core-hours (3 fits, 3 mocks).


## Real artificial-star tests (overnight 2026-12-30)

SMASH has artificial-star tests for this field: Tempest
`/home/group/davidnidever/smash_asts/GOOD_2/Field55-*/Field55_complete.fits.gz`,
about 2.3M stars per run. Six runs (synth-M3-EBV and M3B–F) were merged with
`benchmarks/smash_ast_prep.py`, using the catalog's cuts (|SHARP| < 1,
CHI < 2, GERR ≤ 0.41, IERR ≤ 0.45) and |Δm| < 0.75. That gives 13.95M input
stars, 63% recovered. The fits use `--ast FILE` (seven per-star error
classes by default).

**What the ASTs say:**
- Completeness is about 0.95 at the bright end, 0.85 at i = 23.25 and 0.77
  at i = 23.75.
- Outputs are 0.008–0.010 mag fainter than the inputs in both bands, at all
  magnitudes.
- The g and i errors of a star are correlated (r = 0.5–0.7 in the core).
  This is not chip zero points, whose scatter is 0.002.
- At the bright end (i < 19) the AST scatter is 0.003–0.004 mag, *below*
  the catalog formal errors and well below the analytic model's 0.01 floor.
- At the faint end the scatter is 1.4× (g) to 1.7× (i) the formal errors,
  plus a blend tail: 3% of stars at i 23.25 are more than 0.3 mag too
  bright.

**Fits** (BaSTI, same setup as `basti_rw_nat`; all start at μ 18.335,
A_V 0.24, fb 0.25; PLR by region):

| fit | response | PLR | HB | RC | RGB | MS | μ | fb |
|---|---|---|---|---|---|---|---|---|
| `basti_rw_nat` | analytic (wings 0.1×5, comp −0.4) | 34,205 | 2,431 | 663 | 2,205 | 17,888 | 18.335 | 0.25 |
| `basti_rw_nat_imf` | analytic, free IMF | 34,125 | 2,424 | 669 | 2,229 | 17,756 | 18.333 | 0.25 |
| `basti_ast7c` | AST | 49,392 | 2,788 | 1,786 | 3,013 | 28,751 | 18.276 | 0.16 |
| `basti_ast7c_imf` | AST, free IMF | 47,813 | 2,883 | 1,915 | 3,171 | 26,606 | 18.264 | 0.13 |
| `basti_hyb_k` | AST kernels, analytic completeness | 43,935 | 3,058 | 1,784 | 2,865 | 23,089 | 18.262 | 0.14 |
| `basti_hyb_c` | analytic kernels, AST completeness | 39,012 | 2,371 | 628 | 2,327 | 22,520 | 18.344 | 0.25 |
| `basti_ast7c_x01_db` | AST, debiased, +0.01 extra σ | 48,567 | 2,942 | 1,639 | 2,947 | 28,277 | 18.268 | 0.12 |
| `basti_ast_s0.75` | AST, debiased, deviations × 0.75 | 51,472 | 2,493 | 879 | 2,437 | 33,231 | 18.328 | 0.25 |
| `basti_ast_s0.6` | AST, debiased, deviations × 0.6 | 58,924 | 2,512 | 835 | 2,379 | 40,738 | 18.353 | 0.30 |

Shifting the AST completeness by −0.2 or −0.4 mag (`--ast-comp-shift`)
gives 51.1k and 47.8k, and dereddening the catalog star by star
(`--deredden`) helps neither response (34.3k analytic, 50.0k AST).

**What this means:**
1. **The analytic response, tuned to this catalog, still fits best.** The
   AST response is worse by about 14k in PLR, most of it on the faint MS.
2. **Both halves of the AST response hurt:** the kernels cost about 10k and
   the completeness about 5k.
3. **The AST kernels pull μ to 18.26 and halve fb.** Shrinking the
   deviations by 0.75 brings μ, fb and the RC back to the analytic values,
   but the MS gets worse. The faint AST kernels are not simply too broad.
4. **The faint-MS luminosity-function residual is the same in every AST
   fit:** data/model 1.11 at i 22.25 and 0.86 at 23.25, against 1.06 and
   0.94 for the analytic fit. Neither a free IMF (α₂ = 1.76) nor a
   completeness shift removes it. The ASTs predict more faint stars than the
   catalog has.
5. **The likely cause is that these ASTs do not represent the catalog
   stars.** For example, the injected stars may add crowding, the star
   list may have been selected differently, or the input magnitudes may be
   on a slightly different system: the uniform 0.01 mag offset points the
   same way. This needs the SMASH AST setup (injection density, which
   catalog the matching was against) to settle.
6. **The popjax AST machinery itself is validated:** synthetic ASTs
   reproduce a Monte Carlo truth to L1 0.04–0.06, and 1M synthetic ASTs
   from the analytic model reproduce the analytic response to L1 0.001.

New options in `benchmarks/smash_field55.py`: `--ast-use
{both,kernels,comp}` (hybrids), `--ast-comp-shift`, `--ast-debias`,
`--ast-scale`, `--ast-extra-sigma`, `--deredden`. fast_fit is
start-dependent with AST responses: from μ = 18.5 it sticks at μ 18.52,
fb 1.0 (PLR 50k). Start near the analytic solution. Outputs:
`docs/results/smash/{fit,compare}_basti_{ast*,hyb*,rw_nat_imf}.json`,
`docs/results/ast/field55_resid_{hybrid,scale}.json`. About 350
core-hours since midnight, mostly the 7-class fits.

## Milky Way foreground model (2026-12-30)

thestorm's field CMD is an empirical template. It goes through the response
like a population, but its shape is fixed, so it cannot follow a change in
the completeness or error model. With the AST response it fits much worse.
`popjax.milkyway` replaces it with a physical model of thin-disk,
thick-disk and halo stars along the line of sight, built from the same
BaSTI isochrones, IMF and response (see [the Milky Way page](milkyway.md)).

**Setup.** Line of sight (l, b) = (280.80°, −27.25°), from the catalog's
median position. Footprint 3.07 deg² (occupied 0.02° cells). Dust
A_V = 0.24 in a 125 pc layer. Galactic binary fraction 0.3 (q ≥ 0.7, as for
the LMC). Shells 0.25 mag, sub-slices 0.05 mag, 5 [Fe/H] nodes per
component. Options: `--foreground mw [--galaxies] [--mw-params JSON]`.

The template build takes 43 s (analytic) or 80 s (AST) on 32 cores. At the
Jurić et al. (2008) defaults the model predicts 87.7k foreground stars in the
Hess region: thin disk 15.8k, thick disk 35.2k, halo 36.7k. thestorm's field
CMD fits at 35k.

The fits use the same setup as `basti_rw_nat` (BaSTI, random-walk SFH prior,
free fb, q ≥ 0.7; the analytic response with wings 0.1 × 5 and completeness
shift −0.4). All start at μ 18.335, A_V 0.24, fb 0.25. The regions are those
of `benchmarks/smash_residuals.py`, plus three foreground regions from
`benchmarks/mw_compare.py`: FR is faint red (1.1 ≤ g−i < 1.9, 22 ≤ i < 23.5),
BE is the faint blue edge (g−i < 0.25, i ≥ 21), and BR is bright red
(g−i ≥ 1.4, i < 22). FR and BE overlap MS, so the regions don't add up to the
total.

| fit | response | foreground (amplitudes) | PLR | HB | RC | RGB | MS | FR | BE | BR | FR d/m | μ | fb | t50 / t90 (Gyr) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `basti_rw_nat` | analytic | thestorm field, 6 pieces (6) | 34,205 | 2,431 | 663 | 2,205 | 17,888 | 4,405 | 6,035 | 7,195 | 1.76 | 18.335 | 0.25 | 6.5 / 12.3 |
| `mw_nat` | analytic | MW, Jurić (3) | 29,447 | 2,590 | 756 | 2,022 | 16,542 | 2,380 | 5,997 | 4,113 | 1.36 | 18.335 | 0.25 | 6.4 / 12.0 |
| `mwgal_nat` | analytic | MW + galaxies (4) | 29,102 | 2,582 | 741 | 2,046 | 16,094 | 1,876 | 6,064 | 4,296 | 1.26 | 18.336 | 0.25 | 6.4 / 12.3 |
| `mwopt_nat` | analytic | MW fitted structure + galaxies (4) | **28,771** | 2,614 | 721 | 2,033 | 15,661 | 1,835 | 6,068 | 4,437 | 1.25 | 18.337 | 0.25 | 6.5 / 12.4 |
| `basti_ast7c` | AST | thestorm field, 6 pieces (6) | 49,392 | 2,788 | 1,786 | 3,013 | 28,751 | 10,506 | 1,921 | 8,513 | 2.04 | 18.276 | 0.16 | 5.7 / 11.7 |
| `mw_ast` | AST | MW, Jurić (3) | 34,362 | 3,652 | 1,614 | 2,940 | 17,517 | 1,546 | 1,987 | 3,172 | 1.15 | 18.270 | 0.13 | 5.6 / 11.8 |
| `mwgal_ast` | AST | MW + galaxies (4) | 34,363 | 3,655 | 1,614 | 2,940 | 17,513 | 1,534 | 1,988 | 3,174 | 1.14 | 18.270 | 0.13 | 5.6 / 11.8 |
| `mwopt_ast` | AST | MW fitted structure + galaxies (4) | **34,199** | 3,708 | 1,613 | 2,979 | 17,310 | 1,579 | 1,966 | 3,200 | 1.13 | 18.270 | 0.13 | 5.7 / 11.8 |

(thestorm: t50 5.6, t90 12.9 Gyr.) All the analytic Milky Way fits converge
(`ok` True); the AST ones do not, as before with AST responses.

![Field 55 foreground comparison](figures/smash/mw/mw_compare.png)

*Top: the fitted foreground (templates × MAP amplitudes). Middle: residuals
(data − model)/√model. Bottom: g−i distributions of data (dots), model
(lines) and foreground alone (dotted) in three faint i ranges. The columns
are the six-piece field template and the Milky Way model with fitted
structure plus galaxies, for the analytic and the AST response.*

**Structure fit.** `benchmarks/mw_structure.py` holds the LMC part at the
`mwgal_*` MAP and fits the three densities, the two disk scale heights, the
halo slope and flattening, and the galaxy amplitude with L-BFGS-B. The
[Fe/H] distributions are held at the Ivezić values. The fitted parameters
then go back into a full fit (`mwopt_*`, amplitudes ≈ 1.00).

| response | thin ρ₀ (M☉ pc⁻³), H (pc) | thick ρ₀, H; f = thick/thin | halo ρ₀, n, q; halo/thin | ΔPLR (LMC fixed) |
|---|---|---|---|---|
| analytic | 0.0202 ± 0.0007, 404 ± 8 | 0.00127 ± 0.0001, 914 ± 38; 6.3% | 1.05e−4, 3.58 ± 0.12, 1.0 (bound); 0.52% | −330 |
| AST | 0.0366 ± 0.0014, 300 ± 7 | 0.00137 ± 0.0003, 900 ± 99; 3.8% | 1.43e−4, 3.34 ± 0.07, 1.0 (bound); 0.39% | −150 |

Jurić et al. (2008): thin H 300 pc, thick H 900 pc with f = 12%, halo n 2.77,
q 0.64, halo/thin 0.51%.

**What this shows:**
1. **The physical model fits better than the empirical template, with fewer
   amplitudes.** Analytic response: −5,400 in PLR, of which −2,800 is bright
   red (BR) and −2,600 faint red (FR); the MS improves by 2,200. AST
   response: −15,200, which removes two-thirds of the AST deficit found
   above. Much of the earlier "AST response is worse" result was the field
   template, which cannot follow the AST completeness and kernels. The AST
   fit is still 5,400 worse than the analytic one; the difference is now in
   the HB, RC, RGB and MS, not in the foreground.
2. **The faint-red excess is mostly Milky Way stars.** The FR data/model
   ratio goes from 1.76 to 1.36 with the Milky Way model alone. The
   background-galaxy template takes it to 1.25 with the analytic response,
   where it fits about 6,500 galaxies in the Hess region. With the AST
   response the galaxy amplitude goes to ~0: the AST kernels' faint tail
   already supplies those objects, and FR d/m is 1.13.
3. **The faint blue edge is not foreground.** BE is about 6,000 with every
   analytic fit and about 2,000 with every AST fit, whatever the foreground.
   It is the response: the AST kernels' blend tail scatters stars blueward of
   the MS.
4. **The Galactic structure is mostly sensible.** The two responses agree on
   the thick-disk scale height (900 pc, Jurić's value), on a thick-disk
   fraction of 4–6% (below Jurić's 12%, but within the 4–12% range of the
   literature; Bland-Hawthorn & Gerhard 2016), and on a halo/thin-disk
   density ratio of 0.4–0.5% (Jurić: 0.51%). Both want a steeper halo,
   n ≈ 3.3–3.6, which matches the outer-halo slopes beyond ~25 kpc that
   dominate this faint, high-latitude field (e.g., Deason et al. 2011). Both
   push the flattening to spherical. The thin disk is poorly constrained:
   only its column at a few hundred pc matters, and ρ₀ and H trade off.
5. **The SFH hardly changes:** t50 and t90 move by ≤ 0.1 Gyr for a given
   response, and μ, A_V and fb are unchanged. The foreground was not driving
   the SFH.
6. **Free metallicities** (thick-disk and halo means also free) lower the
   PLR by another 2,200 with the analytic response (LMC fixed). They make the
   thick disk metal-rich (−0.08 + 0.35 e^(−|Z|/1 kpc)) and the halo −0.95.
   The AST response gives −0.36 and −2.0 instead, and q goes to the 1.2
   bound. Most of that gain is in the HB region (g−i < 0.85, i 17.8–19.6).
   There, a stripe of data excess at g−i ≈ 0.8, i 16–18.5 appears in every
   fit. It is probably Milky Way turnoff and subgiant stars at 2–6 kpc,
   which a redder (more metal-rich) thick disk would cover. A full fit with
   the analytic free-metallicity structure (`mwfree_nat`) gets PLR **26,407**
   (`ok` True; HB 2,072, RC 673, RGB 1,907, MS 14,978, FR 2,039, BR 4,089).
   That is 2,400 below `mwopt_nat`, with the same μ (18.336), fb (0.25) and
   t50 / t90 (6.4 / 12.1 Gyr). But a thick disk at about solar [Fe/H] is not
   physical, and the AST response wants different metallicities, so these
   values are not adopted. They may be standing in for an old, metal-rich,
   thicker thin disk, or for color systematics of the isochrones. A thin disk
   with an age–scale-height relation would be the physical test.

**Remaining foreground residuals (analytic):** the model is too high at
g−i 1.3–2, i 20.5–22.5 and too low at i > 22.8 for all red colors. The faint
luminosity function of the red objects is steeper than thin-disk M dwarfs
plus the halo give. That points to more galaxies, unresolved binaries or
blends at the faint end, or completeness for red objects. A free galaxy color
and slope, or a free Milky Way IMF slope (it sets the M-dwarf luminosity
function), are the next things to try.

Outputs: Tempest `work_smash/{mw,mwgal,mwopt}_{nat,ast}`, `work_smash/mwfree_nat` and
`work_smash/mwgal_{nat,ast}_struct{,fx}`. Here:
`docs/results/smash/{fit,compare}_{mw,mwgal,mwopt}_{nat,ast}.json`, `{fit,compare}_mwfree_nat.json`,
`docs/results/smash/mw_structure_mwgal_{nat,ast}{,_free}.json` and
`docs/results/smash/mw_compare.json`. About 50 core-hours (mostly the
AST fits).
