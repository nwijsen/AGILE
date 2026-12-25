#!/bin/bash
# Submit the fifth batch (run on a wICE login node, from any directory): the GPU test, and the
# rest to start only if its front records agree with the CPU's (check_gpu.py). If they do not,
# Slurm cancels the rest.
set -euo pipefail
cd $VSC_DATA/AGILE/tests/mhd/shock_wave_pilot/wice5
exe=../../shock_wall/agile
if [ ! -e $exe ] || [ ../../shock_wall/mod_usr.fpp -nt $exe ]; then
  echo "build shock_wall first: its mod_usr.fpp is newer than the executable" >&2
  exit 1
fi
test=$(sbatch --parsable wice5_test.slurm)
test=${test%%;*}
echo "GPU test: job $test"
for job in wice_pair_a_n128 wice_pair_d_n128 wice_pair_e_n64; do
  sbatch --dependency=afterok:$test --kill-on-invalid-dep=yes $job.slurm
done
