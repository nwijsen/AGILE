#!/bin/bash -l
#SBATCH --job-name=wice4_n64
#SBATCH --clusters=wice
#SBATCH --partition=gpu_a100
#SBATCH --account=lp_cmpa
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --gpus-per-node=1
#SBATCH --time=01:15:00
#SBATCH --output=%x-%j.out

# wice4_n64: shock_wall, one A100 (estimate 40 min).
module load cluster/wice/gpu_a100
module load OpenMPI/5.0.8-nvidia-compilers-25.9-CUDA-12.9.1
export OMPI_FC=nvfortran

HERE=$VSC_DATA/AGILE/tests/mhd/shock_wave_pilot/wice4
OUT=$VSC_SCRATCH/shock_pilot
nvidia-smi -L
status=0

mkdir -p $OUT/wice_ac_m41_n64 && cd $OUT/wice_ac_m41_n64 || exit 1
rm -f wice_ac_m41_n64_front.dat
cp $HERE/wice_ac_m41_n64.par run.par && cp $OUT/wice3_agile ./agile || exit 1
mpirun -np 1 ./agile -i run.par > run.out 2>&1 || status=1
tail -3 run.out

mkdir -p $OUT/wice_ac_m475_n64 && cd $OUT/wice_ac_m475_n64 || exit 1
rm -f wice_ac_m475_n64_front.dat
cp $HERE/wice_ac_m475_n64.par run.par && cp $OUT/wice3_agile ./agile || exit 1
mpirun -np 1 ./agile -i run.par > run.out 2>&1 || status=1
tail -3 run.out

mkdir -p $OUT/wice_ac_m8_n64 && cd $OUT/wice_ac_m8_n64 || exit 1
rm -f wice_ac_m8_n64_front.dat
cp $HERE/wice_ac_m8_n64.par run.par && cp $OUT/wice3_agile ./agile || exit 1
mpirun -np 1 ./agile -i run.par > run.out 2>&1 || status=1
tail -3 run.out

mkdir -p $OUT/wice_ac_th80_n64 && cd $OUT/wice_ac_th80_n64 || exit 1
rm -f wice_ac_th80_n64_front.dat
cp $HERE/wice_ac_th80_n64.par run.par && cp $OUT/wice3_agile ./agile || exit 1
mpirun -np 1 ./agile -i run.par > run.out 2>&1 || status=1
tail -3 run.out
exit $status
