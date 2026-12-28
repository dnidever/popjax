#!/bin/bash
#SBATCH -J popjax-deposit
#SBATCH -A group-davidnidever
#SBATCH -p unsafe
#SBATCH --requeue
#SBATCH -c 16
#SBATCH --mem=48G
#SBATCH -t 02:00:00
#SBATCH -o /home/group/davidnidever/popjax/logs/%x-%j.out
# Deposition-engine validation: Monte Carlo vs model, gradients, timing.
set -euo pipefail
P=/home/group/davidnidever/popjax
export PYTHONNOUSERSITE=1 PYTHONPATH=$HOME/projects/dlnpyutils
W=$P/work_tracks
PY="$P/env/bin/python -I $P/repo/benchmarks/deposit_validate.py --grid $W/mist_v12_eepgrid_d002.npz --bc $W/bc_decam.npz --cachedir $W/cache"
O=$P/work_deposit
STEPS=${STEPS:-mc timing}
for s in $STEPS; do
  echo "== $s $(date)"
  case $s in
    mc)      $PY mc --outdir $O ;;
    mc_old)  $PY mc --outdir $O/old --box 10.0 10.1 -1.5 ;;
    mc_young) $PY mc --outdir $O/young --box 8.5 8.6 -0.5 ;;
    mc_hb)   # with core He burning and the early AGB (HB grid), fine settings and default
             PYH="$P/env/bin/python -I $P/repo/benchmarks/deposit_validate.py --grid $W/mist_v12_eepgrid_hb_d002.npz --bc $W/bc_decam.npz --cachedir $W/cache --maxeep 808"
             for box in "10.0 10.1 -1.5" "9.6 9.7 -1.0" "9.0 9.1 -0.5" "8.5 8.6 -0.5"; do
               t=$(echo $box | cut -d" " -f1)
               $PYH mc --box $box --outdir $O/hb/$t/fine --nq 30 --subdl 0.005 --step 0.01
               $PYH mc --box $box --outdir $O/hb/$t/default
             done ;;
    exp)     # isolate discreteness effects on the young and intermediate boxes
             for box in "8.5 8.6 -0.5" "9.6 9.7 -1.0"; do
               t=$(echo $box | cut -d" " -f1)
               $PY mc --box $box --outdir $O/exp/$t/base
               $PY mc --box $box --outdir $O/exp/$t/nq30 --nq 30
               $PY mc --box $box --outdir $O/exp/$t/nq30_sub005 --nq 30 --subdl 0.005
               $PY mc --box $box --outdir $O/exp/$t/nq30_sub005_av0 --nq 30 --subdl 0.005 --av 0
               $PY mc --box $box --outdir $O/exp/$t/nq30_sub005_step01 --nq 30 --subdl 0.005 --step 0.01
             done ;;
    timing)  $PY timing --outdir $O --fehs -1.5 -1.0 -0.5 ;;
    timing_cfg)
             $PY timing --outdir $O/timing/s02_nq10 --fehs -1.5 -1.0 -0.5
             $PY timing --outdir $O/timing/s01_nq10 --fehs -1.5 -1.0 -0.5 --step 0.01
             $PY timing --outdir $O/timing/s01_nq20_sub01 --fehs -1.5 -1.0 -0.5 --step 0.01 --nq 20 --subdl 0.01 ;;
  esac
done
echo "== done $(date)"
