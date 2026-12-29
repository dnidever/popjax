# Isochrone grids and bolometric corrections

A model needs an EEP grid, saved as an `.npz` and read with
{meth}`EEPGrid.load <popjax.isogrid.EEPGrid.load>`, and a bolometric-correction
table read with {meth}`BCTable.load <popjax.bc.BCTable.load>`. They are built
once with the scripts in `benchmarks/`. Every subcommand skips outputs that
already exist, so the steps can be re-run or requeued on a cluster;
`benchmarks/tempest/*.sbatch` are the Slurm scripts used for the published
grids.

## EEP layout

All grids share one layout of 731 EEPs (`popjax.eep.PARSEC_HB_SEGMENTS`):

| segment | phase | EEPs |
|---|---|---|
| 0 | pre-main sequence and main sequence, to the end of the MS | 200 |
| 1 | subgiant branch | 80 |
| 2 | red giant branch, to the RGB tip | 200 |
| 3 | RGB tip to the zero-age horizontal branch | 20 |
| 4 | core helium burning | 150 |
| 5 | early AGB, to the first thermal pulse | 80 |

The three-segment layout (`PARSEC_SEGMENTS`, 481 EEPs) stops at the RGB tip.
Each grid stores, per EEP, the quantities in `popjax.eep.QUANTITIES`
(log Teff, log L, log g, current and initial mass, the initial-mass interval
and the surface [Fe/H] change) and optionally the tabulated magnitudes.

## MIST (from the EEP tracks)

MIST v1.2 isochrones are built at any age from the EEP tracks
(`*.track.eep`), which gives a dense grid without the published 0.05 dex
age spacing.

```bash
python benchmarks/tracks_validate.py cache  --trackroot MIST_v1.2/tracks --cachedir work/cache
python benchmarks/tracks_validate.py bc     --bcdir BC_tables/v1/DECam --out work/bc_decam.npz
python benchmarks/tracks_validate.py build  --hb --cachedir work/cache --out work/grid_hb_d001.npz --dlogage 0.01
python benchmarks/tracks_validate.py export --grid work/grid_hb_d001.npz --out work/mist_v12_eepgrid_hb_d002.npz \
        --stride 2 --min-feh -3.5
```

`compare` checks the track-built isochrones against the published MIST
isochrones, and `holdout` measures the interpolation error against the node
spacing. The production grid has 0.02 dex in log age (7.0–10.2) and the MIST v1.2
metallicities from −3.5 to +0.5; held-out isochrones are reproduced to
≤ 2 mmag (median) in every phase up to the RGB tip.

## Bolometric corrections

`tracks_validate.py bc` reads the MIST v1 BC tables for one photometric
system into a {class}`~popjax.bc.BCTable` (`BCTable.from_dir`), interpolated
in (log Teff, log g, [Fe/H], A_V). The same table can be used with any
isochrone set; a grid's own tabulated magnitudes can be used instead with
`CMDModel(photometry="grid")`, in which case the table only supplies the
extinction coefficients.

## PARSEC

```bash
python benchmarks/parsec_download.py fetch   --outdir work_parsec      # CMD 3.8 web form, one request per [M/H]
python benchmarks/parsec_download.py combine --outdir work_parsec
python benchmarks/parsec_grid.py build --parsec work_parsec/parsec_fine.fits \
        --mist work/mist_v12_eepgrid_hb_d002.npz --workdir work_parsec
```

`build` resamples the PARSEC labels onto the 731-EEP layout
({func}`~popjax.eep.build_eep_grid_parsec`) and writes `parsec_hb.npz`.
The default download is 0.02 dex in log age (7.37–10.13) and 0.1 dex in
[M/H] (−2.1 to +0.3). Please space requests to the CMD server (the script
pauses between them).

## BaSTI-IAC

Download a pre-computed isochrone set from the BaSTI-IAC site
(<http://basti-iac.oa-abruzzo.inaf.it>); for example the solar-scaled set
with overshooting and diffusion, `P00O1D1E1Y247`, in the DECam system. The
files have no phase labels, but the point index is itself an EEP (the RGB
tip is point 1289 and the ZAHB point 1299 in every isochrone):

```bash
python benchmarks/basti_grid.py table --raw work_basti/raw --out work_basti/basti_table.fits
python benchmarks/parsec_grid.py build --parsec work_basti/basti_table.fits \
        --mist work/mist_v12_eepgrid_hb_d002.npz --workdir work_basti
```

## Using a grid

```python
from popjax import EEPGrid, BCTable
grid = EEPGrid.load("mist_v12_eepgrid_hb_d002.npz")
bct = BCTable.load("bc_decam.npz")
iso = grid(9.8, -1.0)                # (neep, nquantity) at log age 9.8, [M/H] -1.0
mags = grid.interp_mags(9.8, -1.0)   # the grid's own magnitudes, if it has them
```

Interpolation is jit-, grad- and vmap-able in log age and [M/H]. The
metallicity spacing is the model set's own (0.25 dex for MIST); see
[](isochrone_representation.md) for the accuracy of interpolating between
metallicities.
