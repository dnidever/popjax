#!/bin/bash
# Usage (from the repo dir on Tempest):
#   sbatch -A group-davidnidever -p unsafe --requeue benchmarks/tempest/iso_compare.sbatch STEP [SPLIT CONFIG]
# Each step skips outputs that already exist, so requeues are safe.
#SBATCH -J popjax-iso
#SBATCH -c 16
#SBATCH --mem=48G
#SBATCH -t 08:00:00
#SBATCH -o /home/group/davidnidever/popjax/logs/%x-%j.out
set -e
export PYTHONNOUSERSITE=1
export PYTHONPATH=$HOME/projects/dlnpyutils
BASE=/home/group/davidnidever/popjax
P=$BASE/env/bin/python
# SRC=parsec (default) or SRC=mist (MIST v1.2 DECam isochrones on the group disk)
SRC=${SRC:-parsec}
if [ "$SRC" = mist ]; then W=$BASE/work_mist; SRCARGS="--source mist --isodir $BASE/mist/v1.2/MIST_v1.2_vvcrit0.4_DECam"
else W=$BASE/work; SRCARGS="--source parsec --parsec $BASE/parsec_grid.fits.gz"; fi
STEP=$1
if [ "$STEP" = train ] && [ -n "$SLURM_ARRAY_TASK_ID" ]; then
  combos=(A:c0 A:c1 A:c2 B:c0 B:c1 B:c2)
  c=${combos[$SLURM_ARRAY_TASK_ID]}; SPLIT=${c%%:*}; CONFIG=${c##*:}
else
  SPLIT=${2:-A}; CONFIG=${3:-c1}
fi
cd $BASE/repo
case $STEP in
  prep)  $P -I benchmarks/iso_compare.py build --workdir $W $SRCARGS
         $P -I benchmarks/iso_compare.py trainbc --workdir $W --steps 40000 ;;
  train) $P -I benchmarks/iso_compare.py train --workdir $W --split $SPLIT --config $CONFIG ;;
  eval)  $P -I benchmarks/iso_compare.py evaluate --workdir $W
         $P -I benchmarks/iso_compare.py figures --workdir $W --figdir $W/figures ;;
esac
