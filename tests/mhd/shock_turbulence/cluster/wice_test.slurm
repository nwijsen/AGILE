#!/bin/bash -l
#SBATCH --job-name=strong3d_test
#SBATCH --clusters=wice
#SBATCH --partition=gpu_a100
#SBATCH --account=lp_cmpa
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=9
#SBATCH --mem=60G
#SBATCH --gpus-per-node=1
#SBATCH --time=01:00:00
#SBATCH --output=%x-%j.out

# The GPU test: does the turbulence do the same on an A100 as on a CPU, and how long will strong3d take (test.sh,
# README.txt)? 10 to 15 minutes.
module load cluster/wice/gpu_a100
module load OpenMPI/5.0.8-nvidia-compilers-25.9-CUDA-12.9.1
export OMPI_FC=nvfortran

CASES=$VSC_DATA/AGILE/tests/mhd
export OUT=$VSC_SCRATCH/shock_turbulence RUN="mpirun -np 1 $VSC_SCRATCH/shock_turbulence/agile_3d"
nvidia-smi -L
rm -f $OUT/tested
# the copy that strong3d runs; mv, so that a run that still uses an older one keeps it
mkdir -p $OUT && cp -L $CASES/shock_wall/agile $OUT/agile_3d.new && mv $OUT/agile_3d.new $OUT/agile_3d || exit 1
$CASES/shock_turbulence/cluster/test.sh gpu
