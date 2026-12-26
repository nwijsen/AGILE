#!/bin/bash
# Submit the GPU test and strong3d, which starts only if the test passes (run on a wICE login node, from any directory).
set -euo pipefail
cd $VSC_DATA/AGILE/tests/mhd/shock_turbulence/cluster
exe=../../shock_wall/agile
if [ ! -e $exe ] || [ ../../shock_wall/mod_usr.fpp -nt $exe ]; then
  echo "build shock_wall first: its mod_usr.fpp is newer than the executable" >&2
  exit 1
fi
if [ -e $VSC_SCRATCH/shock_turbulence/strong3d ]; then
  echo "$VSC_SCRATCH/shock_turbulence/strong3d has a run already: move it away first" >&2
  exit 1
fi
test=$(sbatch --parsable wice_test.slurm)
test=${test%%;*}
echo "GPU test: job $test"
sbatch --dependency=afterok:$test --kill-on-invalid-dep=yes wice_strong3d.slurm
