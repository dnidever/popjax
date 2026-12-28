#!/bin/bash
#SBATCH -J popjax-smash
#SBATCH -A group-davidnidever
#SBATCH -p unsafe
#SBATCH --requeue
#SBATCH -c 32
#SBATCH --mem=120G
#SBATCH -t 10:00:00
#SBATCH -o /home/group/davidnidever/popjax/logs/%x-%j.out
# SMASH Field 55 with popjax (fast_fit on CPU) and the comparison with thestorm.
#   STEP=fit      (ARGS: extra smash_field55.py options; OUT: output dir)
#   STEP=compare
# Restartable: fit skips if OUT/fit.json exists.
set -euo pipefail
P=/home/group/davidnidever/popjax
export PYTHONNOUSERSITE=1 PYTHONPATH=$HOME/projects/dlnpyutils:$P/repo/benchmarks
export XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_PLATFORMS=cpu
W=$P/work_tracks; D=$P/data/smash
PY="$P/env/bin/python -I $P/repo/benchmarks/smash_field55.py"
STEP=${STEP:-fit}
OUT=${OUT:-$P/work_smash/base}
ARGS=${ARGS:-}
echo "== $STEP $(date)"
case $STEP in
  fit)     $PY fit --obs $D/SMASH_Field55_stars.fits.gz --field $D/CMD_field55.fits.gz \
             --grid $W/mist_v12_eepgrid_hb_d002.npz --bc $W/bc_decam.npz --outdir $OUT $ARGS ;;
  compare) $PY compare --outdir $OUT --thestorm $D/thestorm_sol_vs_time.out $ARGS ;;
esac
echo "== done $(date)"
