#!/bin/bash
#SBATCH -J popjax-tracks
#SBATCH -A group-davidnidever
#SBATCH -p unsafe
#SBATCH --requeue
#SBATCH -c 16
#SBATCH --mem=64G
#SBATCH -t 06:00:00
#SBATCH -o /home/group/davidnidever/popjax/logs/%x-%j.out
# Isochrones from MIST EEP tracks: cache -> bc -> compare -> build -> holdout.
# Every step skips outputs that exist, so the job can be requeued.
set -euo pipefail
P=/home/group/davidnidever/popjax
export PYTHONNOUSERSITE=1 PYTHONPATH=$HOME/projects/dlnpyutils OMP_NUM_THREADS=16
PY="$P/env/bin/python -I $P/repo/benchmarks/tracks_validate.py"
W=$P/work_tracks; mkdir -p $W
STEPS=${STEPS:-cache bc compare build holdout}
for s in $STEPS; do
  echo "== $s $(date)"
  case $s in
    cache)   $PY cache --trackroot $P/mist/v1.2/tracks --cachedir $W/cache --nproc 15 ;;
    bc)      $PY bc --bcdir $P/mist/bc_v1/DECam --out $W/bc_decam.npz ;;
    compare) $PY compare --cachedir $W/cache --isodir $P/mist/v1.2/MIST_v1.2_vvcrit0.4_DECam --bc $W/bc_decam.npz --out $W/compare.json ;;
    build)   $PY build --cachedir $W/cache --out $W/grid_d001.npz --dlogage 0.01 --nproc 15 ;;
    holdout) $PY holdout --grid $W/grid_d001.npz --bc $W/bc_decam.npz --out $W/holdout.json ;;
    fehinterp) # hold out every other [Fe/H] at >= -2 (0.5 dex training spacing) and -3.5, -2.5 (1.0 dex)
             $PY fehinterp --grid $W/grid_d001.npz --bc $W/bc_decam.npz --cachedir $W/cache \
               --train -4 -3 -2 -1.5 -1 -0.5 0 0.5 --out $W/fehinterp_x2.json ;;
    compare_hb) $PY compare --hb --cachedir $W/cache --isodir $P/mist/v1.2/MIST_v1.2_vvcrit0.4_DECam --bc $W/bc_decam.npz --out $W/compare_hb.json ;;
    build_hb)   $PY build --hb --cachedir $W/cache --out $W/grid_hb_d001.npz --dlogage 0.01 --nproc 15 ;;
    holdout_hb) $PY holdout --grid $W/grid_hb_d001.npz --bc $W/bc_decam.npz --out $W/holdout_hb.json --strides 2 --min-feh -3.5 ;;
    export_hb)  $PY export --grid $W/grid_hb_d001.npz --out $W/mist_v12_eepgrid_hb_d002.npz --stride 2 --min-feh -3.5 ;;  # MIST -4.0 tracks < 0.95 Msun stop at the ZACHEB
    export)  $PY export --grid $W/grid_d001.npz --out $W/mist_v12_eepgrid_d002.npz --stride 2 ;;
  esac
done
echo "== done $(date)"
