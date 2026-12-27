# Isochrone representation for popjax: EEP grid vs. neural emulator

*Stage-1 design study, 2026-12-26 (section 4, isochrones built from MIST EEP
tracks, added 2026-12-27). Numbers from `benchmarks/iso_compare.py` and
`benchmarks/tracks_validate.py`, run on Tempest. Raw results: `docs/results/{parsec,mist}_results.json`. Full tables:
`docs/results/tables.md`.*

## Answer

**Use a compact EEP grid with cubic-Hermite interpolation in JAX. Do not train
a neural emulator for the isochrones.**

* **Size is not a problem.** The large files in today's workflow are thestorm's
  Monte Carlo mother files (0.5–2.3 GB each). The isochrones are small. A full
  MIST grid on 481 EEPs (65 ages × 15 [Fe/H], log age 7.0–10.2) is
  **11 MB in memory and 10 MB on disk** (float32, compressed npz). The
  chronos PARSEC grid on EEPs is 3.4 MB.
* **On held-out isochrones the grid is 5–20× more accurate than the best MLP.**
  At MIST's native resolution it meets the 0.005–0.01 mag target everywhere except
  the RGB phase transition (log age ≈ 8.9–9.35). The MLPs miss the target
  everywhere. The best MLP has 1.07 M parameters and trained for 77 minutes on
  16 cores.
* **The grid has the better gradients.** Cubic interpolation is C¹ and follows
  the true age dependence. The MLP's d(colour)/d(log age) oscillates and spikes
  to 2–3× the true value near the RGB phase transition.
* **The grid is faster:** 0.2 ms vs 4 ms for one isochrone, and 8 ms vs 250 ms
  for 100 isochrones (CPU).
* **Accuracy is set by how finely the source models are sampled, not by the
  representation.** At the coarser PARSEC spacing (0.12 dex in log age, 0.25 dex
  in [M/H]) neither method reaches 0.01 mag. Both fail in the same places. A
  network cannot recover information the training grid does not contain.

**Update (section 4):** popjax now builds its own isochrones from the MIST EEP
tracks, at 0.02 dex in age. With that density, the grid interpolates held-out
ages to ≤ 2 mmag median (p90 ≤ 13 mmag) in every phase, including the RGB
transition. Photometry uses MIST's own BC tables.

The empirical-correction argument for an emulator does not hold (see
[below](#does-the-planned-empirical-correction-favour-an-emulator)): a residual
δ(EEP, [M/H]; φ) is a separate small function and can be added on top of
either representation in exactly the same way.

## 1. What the grid costs today

| item | size |
|---|---|
| thestorm mother files (`~/projects/thestorm/data/`) | 0.46–2.3 GB each (e.g. the DECam/BaSTI 40 M-star file used for SMASH: 900 MB gz) |
| chronos PARSEC grid (`parsec_grid.fits.gz`, 36 ages × 11 [M/H], 60 columns float64, no EEPs) | 20.5 MB gz / 64 MB in memory |
| MIST v1.2 DECam isochrones (15 `.iso.cmd` files, have an EEP column) | 87 MB txz / 584 MB text / 191 MB in memory |
| **popjax EEP grid, PARSEC** (27 × 11 × 481 EEPs × 6 quantities, f32) | **3.4 MB** in memory, 2.9 MB npz (+2.3 MB if 4 DECam bands are stored) |
| **popjax EEP grid, MIST** (65 × 15 × 481 × 6) | **11.3 MB** in memory, 9.8 MB npz (+7.5 MB with 4 bands) |
| MLP emulators tested (c0 / c1 / c2) | 0.2 / 0.8 / 4.3 MB of parameters |
| BC network (logTe, logg, [M/H]) → 4 DECam BCs | 0.2 MB |

An MLP would save ~10 MB, which is irrelevant next to the mother files that
analytic deposition removes. A MIST grid twice as dense in both age and [Fe/H]
would still be ~45 MB.

## 2. Method

### EEP grid (`popjax.eep`, `popjax.mist`, `popjax.isogrid`)

* Each isochrone is split into three segments, which are resampled to
  200 / 80 / 201 points (481 EEPs). Within a segment the points are equally
  spaced in a CMD-like path length, √((8 ΔlogTe)² + (2.5 ΔlogL)² + (Δlog Mini)²),
  i.e. roughly magnitudes, using PCHIP:
  * seg 0: lowest mass (0.09–0.1 M☉, PMS included at young ages) to end of MS
  * seg 1: SGB / Hertzsprung gap
  * seg 2: RGB, ending at the **RGB tip**
* **Segment boundaries.** PARSEC: its `LABEL` column (labels 0+1 / 2 / 3).
  MIST: its own primary EEPs (TAMS = 454, RGB tip = 605) plus an RGB-base point
  defined in `popjax.mist.mist_labels`: the first point after the post-TAMS
  luminosity minimum that has risen 8% of the way to the tip. MIST's EEP
  numbers can't be used directly for the lower MS, because the 0.1 M☉ end of an
  isochrone sits at an age-dependent EEP.
* **HB, CHeB, AGB and the He flash are masked**, so every isochrone ends at the
  RGB tip. They can be added later as further segments: ZAHB → TAHB →
  TP-AGB, which MIST already marks as primary EEPs.
* **Stored per EEP:** logTe, logL, logg, log current mass, log initial mass,
  and **log ΔMini**. ΔMini is the initial-mass interval [M(e−½), M(e+½)] that
  the EEP represents, and the IMF weight is the IMF integrated over it. The
  intervals sum exactly to the isochrone's mass range (unit-tested). They are
  stored directly because the whole RGB spans only ~10⁻³ M☉ in Mini: weights
  computed as differences of interpolated Mini would be useless there. The
  phase label is implied by the EEP index, so nothing has to be interpolated
  for it.
* **Resampling fidelity.** Distance from the original model points to the EEP
  polyline in (g−i, i): MIST median 0.00002 mag, p99 0.003, max 0.04;
  PARSEC median 0.0001 mag, p99 0.004, max 0.06. The tail is where the original
  tabulation is sparse.
* **Interpolation** (`EEPGrid.__call__`): a tensor product in (log age, [M/H])
  at fixed EEP. It is either bilinear, or non-uniform Catmull-Rom (cubic Hermite
  with finite-difference tangents, C¹). Both are fixed linear combinations of
  4×4 tabulated isochrones and work under `jit`, `grad` and `vmap`.

### Emulator (`popjax.emulator`)

* Pure-JAX MLP with SiLU activations (smooth). It maps (EEP, log age, [M/H]) to
  the same 6 quantities, with inputs scaled to [−1, 1] and outputs standardised.
  The c1 and c2 configurations add Fourier features of the EEP.
* Configs: c0 4×128 (51 k parameters), c1 4×256 + 8 Fourier (204 k), c2 5×512 +
  16 Fourier (1.07 M).
* Training: Adam with warmup + cosine decay, 60 k steps, batch 4096. Wall times
  on 16 CPU cores: c0 11 min, c1 25 min, c2 77 min.

### Photometry: a separate BC step

Magnitudes are computed as M_bol(logL) − BC(logTe, logg, [M/H]). The BC comes
from a small network trained on the grid's own DECam magnitudes. On held-out
isochrones its p95 error is 0.004–0.013 mag in colour and ≤0.011 mag in
magnitude (MIST; PARSEC ≤0.015). Each representation's error is measured by passing both
truth and prediction through the **same** BC function, so BC errors cancel. In
production the BC step should use real BC tables (MIST provides them; they are
downloaded to Tempest) or a better-trained network.

### Tests

The question asked is: what is the error at an (age, [M/H]) the representation
was not built from? To answer it, both methods see the same training nodes and
are scored on held-out nodes inside the training range.

* **Split A:** every other age held out. Training spacing is 0.10 dex for MIST
  and 0.24 dex for PARSEC.
* **Split B:** every other [M/H] held out. Training spacing is 0.5–1.0 dex for
  MIST and 0.5 dex for PARSEC.
* **A3:** every third age, grid only, to check how the error scales with spacing.

**Metrics.** For each held-out isochrone I take the worst error within each
phase. The tables report the **median / 90th percentile of that worst-case
error across isochrones**, in mmag, by phase and log-age range. "Colour" is
Δ(g−i) at fixed EEP. "Perp" is the distance from each predicted point to the
true isochrone curve in (g−i, M_i), i.e. the shape error that matters for a Hess
diagram. Phases: lowMS = first 60% of the MS segment, upMS, TO = ±20 EEPs around
the end of the MS, SGB, lowRGB = first 70% of the RGB segment, upRGB, tip.

## 3. Results

### MIST, split A (training spacing 0.10 dex in log age, i.e. 2× the native spacing)

Δ(g−i) at fixed EEP, median / 90th percentile over held-out isochrones of the
per-isochrone worst (mmag):

| method | log age | lowMS | upMS | TO | SGB | lowRGB | upRGB | tip |
|---|---|---|---|---|---|---|---|---|
| **grid, cubic** | 8.0–8.9 | 3 / 7 | 2 / 4 | 1 / 5 | 6 / 20 | 4 / 35 | 2 / 44 | 1 / 44 |
| | 8.9–9.35 (RGB transition) | 2 / 6 | 2 / 4 | 3 / 11 | 6 / 25 | 16 / 85 | 11 / 82 | 6 / 83 |
| | 9.35–10.2 (old) | 2 / 8 | 2 / 6 | 3 / 13 | 6 / 16 | 6 / 25 | 2 / 11 | 0 / 3 |
| MLP c2 (1.07 M parameters) | 8.0–8.9 | 45 / 81 | 11 / 19 | 5 / 16 | 15 / 35 | 12 / 39 | 15 / 74 | 9 / 50 |
| | 8.9–9.35 | 46 / 89 | 13 / 18 | 10 / 26 | 13 / 31 | 21 / 68 | 26 / 61 | 14 / 67 |
| | 9.35–10.2 | 46 / 86 | 14 / 23 | 15 / 27 | 12 / 28 | 18 / 37 | 19 / 36 | 16 / 42 |

Perpendicular (shape) error in the CMD (mmag):

| method | log age | lowMS | upMS | TO | SGB | lowRGB | upRGB | tip |
|---|---|---|---|---|---|---|---|---|
| **grid, cubic** | 8.0–8.9 | 2 / 6 | 1 / 4 | 4 / 15 | 8 / 31 | 2 / 14 | 1 / 52 | 2 / 57 |
| | 8.9–9.35 | 2 / 4 | 2 / 4 | 3 / 8 | 7 / 40 | 3 / 43 | 3 / 55 | 3 / 69 |
| | 9.35–10.2 | 2 / 4 | 2 / 4 | 1 / 10 | 2 / 6 | 2 / 12 | 0 / 2 | 0 / 3 |
| MLP c2 | 8.0–8.9 | 34 / 54 | 11 / 20 | 18 / 28 | 23 / 60 | 14 / 28 | 22 / 71 | 27 / 81 |
| | 8.9–9.35 | 36 / 67 | 13 / 22 | 15 / 36 | 17 / 59 | 22 / 58 | 27 / 91 | 39 / 143 |
| | 9.35–10.2 | 34 / 62 | 11 / 19 | 19 / 35 | 16 / 30 | 20 / 40 | 23 / 60 | 28 / 78 |

![error along EEP](figures/mist/error_vs_eep_splitA.png)

* **The grid meets the 5–10 mmag target for old populations (log age > 9.35) in
  every phase, the upper RGB and tip included:** typical worst-case errors
  0–6 mmag in colour and 0–2 mmag in shape, with 90th percentiles of
  2–16 mmag. This is at 2× the native MIST spacing. Native spacing should be
  ~4× better, since cubic error scales as h²–h³ (see A3 below).
* **Intermediate ages (8–8.9):** the MS, TO and SGB are fine. The upper RGB at
  intermediate ages has a 90th percentile of ~50 mmag, from the isochrones whose
  RGB morphology changes fastest.
* **RGB phase transition (8.9–9.35; He ignition switching from non-degenerate to
  degenerate):** the RGB tip luminosity changes by ~1 mag over ~0.15 dex. No
  smooth function of age reproduces it at 0.1 dex spacing. Both methods have
  RGB errors of 0.05–0.3 mag there. The fix is denser age sampling in this
  window, which is cheap for a grid.
* **The MLP is 5–20× worse on the MS and in old populations.** It can't fit
  even its training nodes to the target: on training nodes its p95 error is
  0.0036 dex in logTe and 0.019 dex in logL (MIST, c2). Making it 20× larger
  (c0 → c2) improved accuracy by less than 2×.
* **Star counts per phase** (the sum of ΔMini over the phase, which sets how
  many stars land in that part of the Hess diagram), old populations, grid
  cubic: median relative error 0.05% (lowMS), 0.1% (upMS), 0.5% (TO), 1.1–1.3%
  (SGB, RGB, tip). The MLP is similar on the RGB but 6–9× worse on the MS and 2× worse at the TO.
  Per-EEP ΔMini errors are much larger for both methods (5–60%). That is because
  the EEP-to-mass mapping shifts slightly with age, so that number is not the
  one that matters for Hess diagrams.

### MIST, split B ([Fe/H] training spacing 0.5 dex at [Fe/H] ≥ −2, 1.0 dex below)

Both methods fail here. For the grid, the median worst colour error is
5–30 mmag (up to 80 on the lower RGB at the transition) and the 90th
percentile 0.03–0.6 mag; the MLP is similar or worse.
**[M/H] needs sampling of 0.25 dex or finer.** MIST v1.2 has 0.25 dex only above
[Fe/H] = −2. This is the main gap in the source models, not in the
representation. Next steps 2 and 3 below address it.

### PARSEC (chronos grid), split A (training spacing 0.24 dex, 2× native)

Both methods give typical worst-case errors of 10–35 mmag and miss the target.
The grid is a bit better in shape (perp) on the RGB; the MLP is a bit better on
parts of the MS. The RGB transition near log age 9.0–9.24 gives 0.2–0.7 mag
errors for both. The chronos grid's 0.12 dex age / 0.25 dex [M/H] spacing is too
coarse for 0.01 mag interpolation with either method. It also starts at log age
7.08: younger nodes lack an SGB/RGB.

### A3 (every third age; grid only), MIST

With training spacing 0.15 dex instead of 0.10, old populations get only
slightly worse: colour medians 2–7 mmag. Young and intermediate ages degrade
more. Halving the spacing therefore helps most where the isochrones change fast.

### Speed (Tempest CPU, jitted, float32)

| | grid cubic | grid linear | MLP c0 | MLP c1 | MLP c2 |
|---|---|---|---|---|---|
| 1 isochrone (481 EEPs) | 0.2 ms | 0.2 ms | 1.3 ms | 1.7 ms | 3.6 ms |
| 1 isochrone + Jacobian wrt (age, [M/H]) | 0.2 ms | 0.2 ms | 3.1 ms | 4.0 ms | 8.7 ms |
| 100 isochrones | 5.6 ms | 6.2 ms | 26 ms | 63 ms | 232 ms |
| 100 isochrones + Jacobian | 5.1 ms | 5.3 ms | 77 ms | 187 ms | 719 ms |

(MIST timings; PARSEC is the same within 20%.) Either way this is small next to
depositing points into Hess diagrams. In SFH fits, where the age–metallicity
nodes are fixed, the isochrones are evaluated once and cached. Speed only
matters for cluster fits, where age and [M/H] are free parameters.

### Smoothness of gradients

![age sweep](figures/mist/smoothness_age_sweep.png)

The figure sweeps log age at [Fe/H] = −0.75 and plots colour and d(colour)/d(log
age) at fixed EEPs (TO, lower RGB, upper RGB):

* **Linear grid:** the derivative is piecewise constant and jumps at every node
  (max jump 0.5–2.4 mag/dex). Fine for slice sampling, poor for HMC.
* **Cubic grid:** the derivative is continuous (C¹) and tracks the true shape.
  Max step between sweep samples is 0.08–0.24 mag/dex for MIST and
  0.005–0.03 for PARSEC; the larger MIST values are at the RGB transition,
  where the truth itself is steep.
* **MLP:** smooth (C^∞) but **wrong**. The derivative oscillates between nodes,
  and near the RGB transition it spikes to 2–3× the true slope, with sign
  changes. Total variation of the derivative is 2.5× (TO), 3.0× (lower RGB) and
  2.3× (upper RGB) that of the cubic grid. Infinitely differentiable but
  oscillating gradients are worse for NUTS than C¹ gradients that are correct.
* If C² is ever needed, a natural cubic spline along age at each EEP gives it
  with the same storage.

### Held-out CMDs

![held-out CMDs](figures/mist/heldout_cmds.png)

At log age 10.05 and 9.25 (middle and right) all methods overlay the held-out
truth. At log age 7.15 (left) the massive-star "RGB" segment, the
red-supergiant crossing, is interpolated badly by everything. This is why the
young end needs denser age sampling, or its own segment structure, before
young populations are fit.

### Source-model glitches

One MIST isochrone, log age 9.75 at [Fe/H] = −3.5, is inconsistent with its
neighbours: the tip luminosity is off by 1.26 dex, and it also has an
anomalous lower-MS ΔMini. It produces the 1–3 mag maxima in `results.json`. A
grid makes such points visible and easy to fix (flag the node and interpolate
over it); an emulator silently absorbs them into its weights. A QA pass over the
source grid belongs in the grid builder.

## 4. Isochrones from MIST EEP tracks (stage 1b, 2026-12-27)

The results above show that the remaining errors come from how finely the
published isochrones are sampled in age, mainly through the RGB transition.
MIST also publishes the **EEP tracks** the isochrones are made from, so popjax
now builds its own isochrones at any age (`popjax.tracks`). Numbers are from
`benchmarks/tracks_validate.py` (Tempest job `benchmarks/tempest/tracks.sbatch`).
Raw results: `docs/results/mist_tracks_{vs_published,holdout,build}.json`.

### Method

* **Input.** The 15 MIST v1.2 track sets (v/vcrit = 0.4, [Fe/H] −4.0 to +0.5;
  196 masses from 0.1 to 300 M☉, 1710 EEPs). They are 1.6 GB compressed and
  8.2 GB unpacked on Tempest, in `/home/group/davidnidever/popjax/mist/v1.2/tracks/`.
  The cache that popjax reads is one npz per [Fe/H].
* **Building an isochrone** (`make_isochrones`):
  1. At each EEP, take the tracks that reach it.
  2. Find the initial mass at which log age equals the target age, between
     the two bracketing tracks.
  3. Interpolate logTe, logL, logg, current mass and surface [Fe/H] at that
     mass.

  This is the same procedure as MIST's own `iso` code. The low-mass end is
  anchored on the 0.1 M☉ track itself, at a fractional EEP (see the jitter
  problem below).
* **Interpolation in mass is linear in log M by default.** That reproduces the
  published MIST isochrones, as the comparison below shows. PCHIP overshoots
  at the ZAMS kink (EEP 202) by up to 0.08 mag. Using PCHIP only for the
  age–mass relation ("hybrid") made the CMD and the counts slightly worse.
* **The grid.** The isochrones go through the same `mist_labels` →
  `iso_to_eep` resampling as before (481 popjax EEPs). One extra stored
  quantity, `dFeH` (surface minus initial [Fe/H]), feeds the BCs.
* **Speed.** A grid at 0.01 dex in log age (7.0–10.2: 321 ages × 15 [Fe/H] =
  4815 isochrones) builds in **11 s** on 15 cores. No node failed resampling.
* **Production grid** (`mist_v12_eepgrid_d002.npz`, 0.02 dex in age:
  161 × 15 × 481 × 7): 32.5 MB in memory, 28.9 MB on disk.

### Photometry: MIST BC tables (`popjax.bc`)

The prototype BC network is replaced by MIST's v1 BC tables, interpolated in
JAX (`BCTable`).

* **Grid.** The tables are a full rectangular grid: 70 Teff (2500 K–1e6 K) ×
  26 logg × 13 A_V (0–6, R_V = 3.1) × 18 [Fe/H]. In memory that is 6.8 MB
  (float32, 4 DECam bands); the file is 2.3 MB.
* **Interpolation.** Cubic Hermite in log Teff and logg, linear in [Fe/H] and
  A_V, as one combined gather. It is jit-, grad- and vmap-friendly.
  Magnitudes are M = 4.74 − 2.5 log L − BC.
* **Accuracy.** Applied to the published isochrones' own Teff, logg and
  surface [Fe/H], the BCs reproduce MIST's DECam magnitudes:

  | | g−i | i |
  |---|---|---|
  | median over isochrones | 0.3–1.4 mmag | ≤ 1 mmag |
  | worst point per isochrone, typically | 5–21 mmag | 4–17 mmag |

  The worst points are the coolest M dwarfs (Teff ≈ 3400 K, where the
  table steps from 3200 to 3500 K). There MIST evidently interpolates a
  little differently. Linear-in-Teff and initial-[Fe/H] variants are no closer
  overall.
* **Reddening.** It now enters as BC(A_V), with no fixed extinction law.

### Check: track-built vs. published isochrones (same ages)

* **HR diagram.** Perpendicular distance in a (8 logTe, 2.5 logL) ≈ mag metric,
  EEP 202–605, built with linear interpolation, at log age 8.5–10 and [Fe/H] −1
  and 0: **median 0.0 mmag, p95 1–8 mmag, max 11–23 mmag.**
* **Full chain** (tracks → isochrone → BC table) vs. the published DECam
  photometry, per isochrone: median perpendicular distance 0.5–2 mmag. The
  worst point per isochrone is typically 15–30 mmag (coolest M dwarfs and
  the ZAMS kink).
* **The glitched published node is fine here.** Log age 9.75, [Fe/H] −3.5
  (section 3) is the single worst case in the comparison: the published
  isochrone stops at EEP 526, while the track-built one runs to EEP 808. So
  the glitch is in the published isochrone, not in the tracks.
* **What fixed-EEP comparisons mean.** At fixed EEP the published and rebuilt
  points can differ by up to 0.05–0.1 dex in L on the upper MS. That is a
  shift *along* the sequence, not off it. Rebuilding from every other track
  moves points by the same amount.
* **Floor from the track spacing.** The track mass spacing itself limits the
  shape to ~5 mmag (p95) and 10–30 mmag (max). This is a property of the
  model set.

### Held-out test on the dense grid

The test holds out every k-th age of the 0.01 dex grid and interpolates it,
cubic, from the rest. Photometry comes from the BC table, and the metric is
the perpendicular (g−i, i) distance.

Each cell is the median / p90, over isochrones, of the per-isochrone worst
error in that phase (mmag):

| training Δlog age | log age | TO | SGB | lower RGB | upper RGB | tip |
|---|---|---|---|---|---|---|
| 0.02 | 7.0–8.0 | 0.8 / 5 | 0.5 / 7 | 0.3 / 2 | 0.2 / 5 | 0.4 / 8 |
| 0.02 | 8.0–8.9 | 0.8 / 8 | 2.0 / 13 | 0.4 / 5 | 0.2 / 11 | 0.4 / 13 |
| 0.02 | **8.9–9.35** | 1.2 / 4 | 1.5 / 7 | **1.3 / 8** | **0.2 / 5** | **0.4 / 12** |
| 0.02 | 9.35–10.2 | 0.2 / 2 | 0.3 / 2 | 0.8 / 4 | 0.1 / 0 | 0.0 / 0 |
| 0.05 | 8.9–9.35 | 1.9 / 6 | 1.7 / 12 | 2.3 / 22 | 0.5 / 19 | 1.3 / 24 |
| 0.05 | 9.35–10.2 | 0.3 / 4 | 0.6 / 2 | 1.1 / 7 | 0.2 / 1 | 0.1 / 1 |
| 0.10 | 7.0–8.0 | 5.5 / 17 | 3.8 / 33 | 2.4 / 33 | 3.6 / 130 | 4.7 / 106 |
| 0.10 | 8.9–9.35 | 2.8 / 8 | 3.5 / 19 | 3.9 / 52 | 1.6 / 49 | 3.1 / 56 |
| 0.10 | 9.35–10.2 | 0.8 / 8 | 1.1 / 4 | 1.6 / 12 | 0.3 / 1 | 0.3 / 1 |

* **The RGB transition is solved by density.** The 0.10 dex row matches the
  published-isochrone split A from section 3 (lower RGB 3 / 43, tip 3 / 69),
  which validates the comparison. At 0.02 dex every phase is ≤ 2 mmag median
  and ≤ 13 mmag p90, at all ages 7.0–10.2.
* **Lower MS.** 1.2–1.7 / 2–5 mmag. The first build gave 10–20 mmag here, and
  the error got *worse* as the spacing got finer. The isochrone's first point
  is the first integer EEP with a solution, so its mass jumped between 0.100
  and 0.103 M☉ from one age to the next. Anchoring the low end on the 0.1 M☉
  track fixed it.
* **[Fe/H] is now the limiting axis.** Holding out every other [Fe/H] (0.5 dex
  training spacing) at full age density gives 3–65 mmag median and 100–400
  mmag p90. The tracks exist only at the 15 MIST [Fe/H] values, 0.25 dex apart
  at best.

### Star counts (phase-summed ΔMini)

The per-EEP ΔMini on the lower RGB is noisy: 30–60% median error, as for the
published grid. That doesn't matter for fitting: what enters the model is the
summed weight per phase. Phase-summed ΔMini, interpolated vs. truth,
median / p90 relative error:

| training Δlog age | log age | TO | SGB | lower RGB | upper RGB |
|---|---|---|---|---|---|
| 0.02 | 9.35–10.2 | 0.1 / 0.3% | 0.5 / 1.5% | 0.8 / 2.0% | 0.6 / 1.6% |
| 0.10 | 9.35–10.2 | 0.2 / 1.3% | 0.7 / 2.0% | 1.0 / 2.3% | 0.7 / 2.6% |
| 0.02 | 8.9–9.35 | 0.2 / 0.9% | 1.6 / 7.6% | 1.3 / 5.6% | 1.6 / 9.1% |
| 0.02 | 8.0–8.9 | 0.1 / 1.5% | 2.8 / 27% | 2.1 / 26% | 2.3 / 30% |

* **Old populations.** Counts are good to ~1%.
* **Below log age 8.9.** Post-MS counts scatter by a few percent, with tails of
  20–30%, and a finer age grid barely helps. The cause is in the source:
  each post-MS phase's mass interval is piecewise constant in age and jumps
  by 3–8% whenever the turnoff mass crosses a track mass. Linear
  interpolation in mass makes dt/dM piecewise constant. The published MIST
  isochrones have the same steps.
* **Fix (deposition-engine stage).** Compute post-MS weights from track
  lifetimes (N ∝ IMF × Δt / (dt/dM), with dt/dM taken smooth across tracks)
  rather than from isochrone ΔMini.

### [Fe/H]: interpolating tracks vs. interpolating isochrones (2026-12-27)

Building isochrones from the tracks fixed the age axis, and [Fe/H] is now the
limiting axis. The obvious next idea was to interpolate the *tracks* in [Fe/H]
(at fixed initial mass and EEP row) and build isochrones from those, rather
than interpolating finished isochrones at fixed popjax EEP
(`popjax.tracks.interpolate_tracksets`; benchmark `tracks_validate.py fehinterp`).

* **Test.** Train on [Fe/H] = −4, −3, −2, −1.5, −1, −0.5, 0, +0.5 and predict
  the held-out −3.5, −2.5, −1.75, −1.25, −0.75, −0.25 and +0.25. The training
  spacing is 0.5 dex (1.0 dex below −2), twice the real MIST spacing. Ages
  run 7.0–10.2 at 0.02 dex. Results: `docs/results/mist_tracks_fehinterp.json`.
* **A broken MIST track turned up.** The 0.35 M☉ track at [Fe/H] = +0.25
  evolves faster than the 0.36 M☉ one (by 0.375 dex in age at fixed EEP) and
  stops at EEP 353. That folds the low-mass end of every +0.25 isochrone back
  on itself, and the published MIST +0.25 isochrones very likely have it too.
  `TrackSet.bad_tracks` flags tracks out of age order by > 0.1 dex on the MS.
  Physical near-ties are < 0.05 dex, and this is the only one in the 15 v1.2
  sets. `TrackSet.repaired` replaces it by interpolating between its mass
  neighbours, and grid builds do this by default. The production grid was
  rebuilt with the repair.
* **Result: neither method wins overall.** Per-isochrone worst perpendicular
  error, median over ages (mmag):

  | held-out [Fe/H], log age 9.35–10.2 | method | TO | SGB | lower RGB | upper RGB | tip |
  |---|---|---|---|---|---|---|
  | −1.75 | isochrones | 2 | 5 | 4 (p90 109) | 6 | 7 |
  | −1.75 | tracks | 2 | 4 | 4 (p90 8) | 7 | 7 |
  | −1.25 | isochrones | 2 | 9 | 3 | 7 | 7 |
  | −1.25 | tracks | 2 | 10 | 3 | 7 | 8 |
  | −0.25 | isochrones | 12 | 8 | 4 | 3 | 4 |
  | −0.25 | tracks | 5 | 11 | 5 | 6 | 7 |

  * **Old populations.** Both give 2–12 mmag medians at the turnoff, SGB and
    RGB. That is at 0.5 dex training spacing, so the real 0.25 dex spacing
    should do better.
  * **Where tracks win.** The lower RGB in a few places (above: p90 109 → 8),
    and at log age 8.9–9.35 the RGB at −1.75 and −1.25.
  * **Where tracks lose.** The young SGB (log age 8–9.35): 59–94 mmag vs
    13–26 mmag for isochrones. At fixed mass, the Hertzsprung-gap phase of
    intermediate-mass stars shifts in EEP timing with metallicity.
  * **Coolest dwarfs.** Both methods miss the faintest dwarfs (0.1–0.2 M☉,
    M_i ≈ 11–14), e.g. by 90 K in Teff at +0.25. That is a real non-linearity
    in [Fe/H], too faint to matter in most observed CMDs.
  * **Star counts.** Phase-summed counts for old ages: ≤ 1.5% median, ≤ 6%
    p90, for both methods.
#### Native-spacing accuracy, estimated from the grid's curvature

The held-out test above uses 2× the real spacing. To estimate the error at
the native MIST spacing without holding anything out,
`benchmarks/feh_curvature.py` measures, at the midpoint of each native
[Fe/H] interval, the difference between cubic and linear interpolation
(|C − L|, the leading-order curvature term). It calibrates that against the
true error on the 2× subset, where the held-out MIST nodes are the truth.
Results: `docs/results/mist_feh_curvature.json`.

* **Calibration.** Where isochrones change smoothly with [Fe/H] (old ages,
  the MS at all ages), the true cubic error is 0.5–1.9× |C − L|, so the
  estimate is good. Where the morphology of the young/intermediate SGB and
  RGB changes with [Fe/H] (log age 8–9.35, [Fe/H] −2 to −1.25), the true
  error can be up to ~10× the estimate. There the native-spacing numbers
  below are lower limits.
* **Predicted cubic error at native spacing** (worst point per phase, median
  over ages):
  * **Old (log age ≥ 9.35):** TO 0–3, SGB 1–5, RGB 1–3 mmag at all [Fe/H].
    For comparison, neighbouring nodes differ by 50–900 mmag.
  * **Faint lower MS (0.1–0.15 M☉, M_i ≳ 11):** 2–30 mmag, worst at
    [Fe/H] ≥ 0. This is mostly a shift along the sequence at its faint end.
  * **Log age 8–9.35, [Fe/H] −2 to −1.25:** SGB/lower RGB 20–190 mmag, and
    likely more. Same ages at −4 to −2 (0.5 dex spacing): RGB 25–56 mmag.
  * **Elsewhere:** ≲ 10 mmag.
* MIST v2.5 has the same 15 [Fe/H] values, so it doesn't help.

* **Conclusion.** Interpolating the tracks in [Fe/H] does not fix the
  metallicity axis. Keep isochrone interpolation (simpler, and the same
  accuracy). For an SFH fit, put the metallicity bins on MIST's own [Fe/H]
  values, where no interpolation is needed. If continuous [Fe/H] at better
  than ~10 mmag is needed (cluster fits), the remaining option is more MESA
  track sets.

### Compute

About 22 core-hours on `unsafe`: five 16-core jobs (one crashed in 4 min, one
cancelled at 49 min, three of ~10 min), plus a few minutes of diagnostics on
the login node.

## Does the planned empirical correction favour an emulator?

The planned corrections are δcolour and δmag as smooth functions of
(EEP, [M/H]; φ), calibrated jointly on clusters. In popjax they enter as

    colour(EEP, age, [M/H]) = colour_model(EEP, age, [M/H]) + δ_colour(EEP, [M/H]; φ)

and the same for magnitude. δ is a separate small function: a tensor-product
spline or a small residual MLP over (EEP, [M/H]), possibly with an age term.
The cluster fits learn its parameters φ. It is added to the base model's output
after interpolation, so it is **independent of how the base model is
represented**. Autodiff through "interpolated grid + spline" works exactly as
it would through "emulator + spline".

Factoring it this way is also better science:

* φ stays small and interpretable, with a prior that shrinks it towards zero
  (δ = 0 recovers the base model).
* The base model stays exactly MIST or PARSEC, so results remain comparable to
  published isochrones.
* The correction can be switched between model sets.

Fine-tuning an emulator's weights on cluster data would mix model errors and
calibration into ~10⁶ parameters with no clear prior.

The one place an emulator could help is a **high-dimensional base-model
space**, e.g. 5+ continuous parameters (age, [M/H], [α/M], Y, mixing length,
overshoot, …), where a dense grid becomes very large. With 3–4 dimensions
(age, [M/H], [α/M]) a grid is still small: MIST v2.5 with 5 [α/Fe] values
would be ~60 MB at 481 EEPs. Reconsider an emulator if model parameters such as
Y or mixing length are ever fit, and only together with the grid comparison
above.

## Recommendation and next steps

1. **Adopt `EEPGrid` with cubic interpolation as the popjax isochrone
   representation, and MIST as the primary model set.** MIST has native EEPs,
   0.05 dex age spacing, [Fe/H] from −4 to +0.5, published BC tables, and
   v2.5 has [α/Fe] from −0.2 to +0.6. Keep PARSEC as a second model set, built
   by the same code. BaSTI-IAC, which thestorm's mother file uses, can be added
   the same way (its tracks have key points) for the regression test against
   thestorm.
2. **Densify where needed — age done (section 4).** Isochrones are now built
   from the MIST EEP tracks at 0.02 dex in log age. That fixes the RGB
   transition: ≤ 2 mmag median at every phase. **[Fe/H] is now the limiting
   axis:** the tracks exist only at the 15 MIST values. Interpolating the
   tracks in [Fe/H] was tested and is no better than interpolating the
   isochrones. Put SFH metallicity bins on the MIST values. Denser MESA track
   sets are the only real fix if continuous [Fe/H] is needed. Separately,
   post-MS star counts below log age 8.9 inherit 3–8% steps from the track
   mass spacing; take the weights from track lifetimes in the deposition
   engine.
3. **[α/M]:** add it as a fourth grid axis from MIST v2.5. The DECam isochrones
   (852 MB) are already on Tempest in `/home/group/davidnidever/popjax/mist/v2.5/`.
4. **BC step — done (section 4).** `popjax.bc.BCTable` interpolates MIST's v1
   BC tables in (logTe, logg, [Fe/H], A_V). The v2 tables (`mist/bc_v2/`, with
   an [α/Fe] axis) go with the v2.5 isochrones.
5. **HB / AGB:** add ZAHB → TAHB → AGB segments from MIST's primary EEPs when
   the red clump and HB are needed. They are masked for now.
6. **Next stage, after the plan is confirmed:** analytic Gaussian deposition +
   completeness, piecewise power-law IMF weights from ΔMini, a binary q grid,
   distance and reddening as parameters, numpyro/blackjax NUTS, and a
   thestorm-`hmods` exporter for the SMASH Field 55 regression test.

## Reproducing

On Tempest, from `/home/group/davidnidever/popjax/repo` (an rsync of this
repo):

    # SRC=parsec (default) or SRC=mist
    S="sbatch --parsable -A group-davidnidever -p unsafe --requeue --export=ALL,SRC=mist"
    j1=$($S benchmarks/tempest/iso_compare.sbatch prep)
    j2=$($S --dependency=afterok:$j1 --array=0-5 benchmarks/tempest/iso_compare.sbatch train)
    $S --dependency=afterok:$j2 benchmarks/tempest/iso_compare.sbatch eval
    python benchmarks/report_tables.py mist parsec > docs/results/tables.md   # locally

For section 4 (track-built isochrones):

    sbatch benchmarks/tempest/tracks.sbatch    # cache bc compare build holdout
    sbatch --export=ALL,STEPS=export benchmarks/tempest/tracks.sbatch

Compute used for sections 1–3: ~130 core-hours on `unsafe`. The 12 MLP trainings
took 7.3 h × 16 cores; builds, BC training and evaluation took ~12 core-hours.
