#!/bin/bash -l
#SBATCH --job-name=wice_ac_e00025_t22_n256
#SBATCH --clusters=wice
#SBATCH --partition=gpu_a100
#SBATCH --account=lp_cmpa
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --gpus-per-node=1
#SBATCH --time=08:30:00
#SBATCH --output=%x-%j.out

# wice_ac_e00025_t22_n256: shock_wall, 256 cells per wavelength, one A100 (estimate 5.6 h).
module load cluster/wice/gpu_a100
module load OpenMPI/5.0.8-nvidia-compilers-25.9-CUDA-12.9.1
export OMPI_FC=nvfortran

PAR=$VSC_DATA/AGILE/tests/mhd/shock_wave_pilot/wice2/wice_ac_e00025_t22_n256.par
RUN=$VSC_SCRATCH/shock_pilot/wice_ac_e00025_t22_n256
mkdir -p $RUN && cd $RUN
cp $PAR run.par
cp -L $VSC_DATA/AGILE/tests/mhd/shock_wall/agile ./agile   # own copy: a later rebuild can't change a queued run
nvidia-smi -L
mpirun -np 1 ./agile -i run.par > run.out 2>&1
tail -3 run.out
