#!/bin/bash -l
#SBATCH --job-name=strong3d
#SBATCH --clusters=wice
#SBATCH --partition=gpu_a100
#SBATCH --account=lp_cmpa
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=9
#SBATCH --mem=60G
#SBATCH --gpus-per-node=1
#SBATCH --time=04:00:00
#SBATCH --output=%x-%j.out

# strong3d on one A100 (README.txt): about 2 hours; wice_test.slurm says how long.
module load cluster/wice/gpu_a100
module load OpenMPI/5.0.8-nvidia-compilers-25.9-CUDA-12.9.1
export OMPI_FC=nvfortran

HERE=$VSC_DATA/AGILE/tests/mhd/shock_turbulence/cluster
OUT=$VSC_SCRATCH/shock_turbulence
[ $OUT/tested -nt $OUT/agile_3d ] || { echo "wice_test.slurm has not passed with this executable"; exit 1; }
nvidia-smi -L
mkdir $OUT/strong3d || { echo "$OUT/strong3d has a run already: move it away first"; exit 1; }
cd $OUT/strong3d && cp $HERE/strong3d_gpu.par run.par || exit 1
mpirun -np 1 $OUT/agile_3d -i run.par > run.out 2>&1
status=$?
tail -3 run.out
exit $status
