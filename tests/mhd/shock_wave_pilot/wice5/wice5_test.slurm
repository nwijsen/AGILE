#!/bin/bash -l
#SBATCH --job-name=wice5_test
#SBATCH --clusters=wice
#SBATCH --partition=gpu_a100
#SBATCH --account=lp_cmpa
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --gpus-per-node=1
#SBATCH --time=00:30:00
#SBATCH --output=%x-%j.out

# wice5_test: shock_wall, one A100 (estimate 1 min).
module load cluster/wice/gpu_a100
module load OpenMPI/5.0.8-nvidia-compilers-25.9-CUDA-12.9.1
export OMPI_FC=nvfortran

HERE=$VSC_DATA/AGILE/tests/mhd/shock_wave_pilot/wice5
OUT=$VSC_SCRATCH/shock_pilot
nvidia-smi -L
status=0
PY=$(command -v python3 || echo /usr/libexec/platform-python)
mkdir -p $OUT
cp -L $VSC_DATA/AGILE/tests/mhd/shock_wall/agile $OUT/wice5_agile || exit 1    # the other jobs run this copy

mkdir -p $OUT/wice_test_pair_a && cd $OUT/wice_test_pair_a || exit 1
rm -f wice_test_pair_a_front.dat
cp $HERE/wice_test_pair_a.par run.par && cp $OUT/wice5_agile ./agile || exit 1
mpirun -np 1 ./agile -i run.par > run.out 2>&1 || status=1
tail -3 run.out
$PY $HERE/check_gpu.py wice_test_pair_a_front.dat $HERE/wice_test_pair_a.ref || status=1

mkdir -p $OUT/wice_test_pair_e && cd $OUT/wice_test_pair_e || exit 1
rm -f wice_test_pair_e_front.dat
cp $HERE/wice_test_pair_e.par run.par && cp $OUT/wice5_agile ./agile || exit 1
mpirun -np 1 ./agile -i run.par > run.out 2>&1 || status=1
tail -3 run.out
$PY $HERE/check_gpu.py wice_test_pair_e_front.dat $HERE/wice_test_pair_e.ref || status=1
exit $status
