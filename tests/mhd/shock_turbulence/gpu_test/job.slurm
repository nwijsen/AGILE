#!/bin/bash -l
#SBATCH --job-name=turb_test
#SBATCH --clusters=wice
#SBATCH --partition=gpu_a100
#SBATCH --account=lp_cmpa
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --gpus-per-node=1
#SBATCH --time=00:30:00
#SBATCH --output=%x-%j.out

# The turbulence in the inflow of shock_wall on a GPU: turb.par on one A100 (estimate: 2 minutes in all).
# Build shock_wall first (make arch=nvidia OPENACC=1), then sbatch job.slurm in this directory's copy on wICE.
#   500 waves   held against the same run on a CPU: the record of the front, to 1e-6 of the ripple's own signal (turb.ref),
#               and what the run says of its upstream against the exact sum of the waves, digit by digit (turb_cpu.txt).
#               So the waves are the same, and the initial state, the inflow and the front do the same with them.
#   0 and 2000  what the waves cost: the time in the loop and in the ghost cells. These two do not record the front, nor
#               compare the plasma with the exact solution at the end, which sums the waves on the CPU.
module load cluster/wice/gpu_a100
module load OpenMPI/5.0.8-nvidia-compilers-25.9-CUDA-12.9.1

CASES=$VSC_DATA/AGILE/tests/mhd
HERE=$CASES/shock_turbulence/gpu_test
OUT=$VSC_SCRATCH/shock_turbulence
PY=$(command -v python3 || echo /usr/libexec/platform-python)
nvidia-smi -L
status=0
for n in 500 0 2000; do
  mkdir -p $OUT/turb_$n && cd $OUT/turb_$n || exit 1
  rm -f turb_front.dat
  edit="s/turb_nmodes  = 500/turb_nmodes  = $n/"
  [ $n = 500 ] || edit="$edit; /front_length/d; s/front_dt .*/check_rh     = F/"
  sed "$edit" $HERE/turb.par > run.par
  echo "== $n waves"
  mpirun -np 1 $CASES/shock_wall/agile -i run.par > run.out 2>&1 || status=1
  grep -E "timeloop|ghost cells|Finished" run.out
  if [ $n = 500 ]; then
    # to check_gpu.py "the waves" are the lines 1 and 2, and "doubles, sums, differences" all others
    $PY $CASES/shock_wave_pilot/wice5/check_gpu.py turb_front.dat $HERE/turb.ref || status=1
    grep -A11 "turbulence check at" run.out | diff - $HERE/turb_cpu.txt && echo "the same upstream as on a CPU" || status=1
  fi
done
exit $status
