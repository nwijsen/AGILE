#!/bin/bash
# Submit the fourth batch (run on a wICE login node, from any directory), once the third batch's
# GPU test has passed: the jobs run the binary that it ran.
set -euo pipefail
cd $VSC_DATA/AGILE/tests/mhd/shock_wave_pilot/wice4
exe=$VSC_SCRATCH/shock_pilot/wice3_agile
if [ ! -e $exe ] || [ ../../shock_wall/mod_usr.fpp -nt $exe ]; then
  echo "$exe is missing, or older than shock_wall/mod_usr.fpp: run the third batch's GPU test first" >&2
  exit 1
fi
for job in wice_ac_m41_n128 wice_ac_m475_n128 wice_ac_m8_n128 wice_ac_th80_n128 wice4_n64; do
  sbatch $job.slurm
done
