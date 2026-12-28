#!/bin/bash
#SBATCH -J popjax-fitcpu
#SBATCH -A group-davidnidever
#SBATCH -p unsafe
#SBATCH --requeue
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 02:00:00
#SBATCH -o /home/group/davidnidever/popjax/logs/%x-%A_%a.out
# CPU-node version of fit.sbatch (same steps). NUTS mock-recovery fits.  Restartable: a mock whose JSON exists is skipped.
#   STEP=smoke   one short fit (timing, CUDA check)
#   STEP=mocks   one mock per array task: sbatch --array=0-19 ...
#   STEP=fastdev one surrogate (fast_fit) fit, SEED=n (default 0)
#   STEP=collect coverage summary
# Extra fit_validate.py options can be passed in ARGS (no commas).
set -euo pipefail
P=/home/group/davidnidever/popjax
export PYTHONNOUSERSITE=1 PYTHONPATH=$HOME/projects/dlnpyutils:$P/repo/benchmarks
export XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_PLATFORMS=cpu
W=$P/work_tracks
PY="$P/env/bin/python -I $P/repo/benchmarks/fit_validate.py"
G="--grid $W/mist_v12_eepgrid_d002.npz --bc $W/bc_decam.npz"
STEP=${STEP:-smoke}
OUT=${OUT:-$P/work_fit/$STEP}
ARGS=${ARGS:-}
lscpu | grep -E 'Model name|^CPU\(s\)' || true
echo "== $STEP $(date)"
case $STEP in
  smoke)   $PY run $G --outdir $OUT --seed 0 --nchains 2 --nwarmup 200 --ndraws 200 --force $ARGS ;;
  mocks)   $PY run $G --outdir $OUT --seed ${SLURM_ARRAY_TASK_ID:-0} $ARGS ;;
  fastdev) $PY run $G --outdir $OUT --seed ${SEED:-0} --force --fast --random-nonlin $ARGS ;;
  collect) $PY collect --outdir $OUT ;;
esac
echo "== done $(date)"
