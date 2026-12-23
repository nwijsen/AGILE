#!/bin/bash -l
#SBATCH --job-name=wice_test
#SBATCH --clusters=wice
#SBATCH --partition=gpu_a100
#SBATCH --account=lp_cmpa
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --gpus-per-node=1
#SBATCH --time=00:30:00
#SBATCH --output=%x-%j.out

# wice_test: shock_wall, one A100 (estimate 8 min).
module load cluster/wice/gpu_a100
module load OpenMPI/5.0.8-nvidia-compilers-25.9-CUDA-12.9.1
export OMPI_FC=nvfortran

HERE=$VSC_DATA/AGILE/tests/mhd/shock_wave_pilot/wice3
OUT=$VSC_SCRATCH/shock_pilot
nvidia-smi -L
status=0
PY=$(command -v python3 || echo /usr/libexec/platform-python)
mkdir -p $OUT
cp -L $VSC_DATA/AGILE/tests/mhd/shock_wall/agile $OUT/wice3_agile || exit 1    # the other jobs run this copy

mkdir -p $OUT/wice_test_em && cd $OUT/wice_test_em || exit 1
rm -f wice_test_em_front.dat
cp $HERE/wice_test_em.par run.par && cp $OUT/wice3_agile ./agile || exit 1
mpirun -np 1 ./agile -i run.par > run.out 2>&1 || status=1
tail -3 run.out
$PY $HERE/check_gpu.py wice_test_em_front.dat $HERE/wice_test_em.ref || status=1

mkdir -p $OUT/wice_test_free_m26 && cd $OUT/wice_test_free_m26 || exit 1
rm -f wice_test_free_m26_front.dat
cp $HERE/wice_test_free_m26.par run.par && cp $OUT/wice3_agile ./agile || exit 1
mpirun -np 1 ./agile -i run.par > run.out 2>&1 || status=1
tail -3 run.out
$PY $HERE/check_gpu.py wice_test_free_m26_front.dat $HERE/wice_test_free_m26.ref || status=1
exit $status
