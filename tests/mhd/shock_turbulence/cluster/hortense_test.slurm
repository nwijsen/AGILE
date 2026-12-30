#!/bin/bash -l
#SBATCH --job-name=hortense_test
#SBATCH --nodes=5
#SBATCH --ntasks-per-node=128
#SBATCH --time=00:45:00
#SBATCH --output=%x-%j.out

# Builds shock_wall for the Milan nodes of Hortense, tests it, and times 40 steps of crowd, or of the run named after the script
# (test.sh, README.txt). About 10 minutes.
cd "$SLURM_SUBMIT_DIR" && . ./hortense_env.sh || exit 1
lscpu | grep "Model name"
rm -f $OUT/tested
if [ -z "$EXE" ]; then
  EXE=$OUT/build/agile
  mkdir -p $OUT/build && cp ../../shock_wall/{Makefile,agile.par,mod_usr.fpp} $OUT/build || exit 1
  f90_flags=-march=znver3 make -C $OUT/build arch=gnu -j 16 > $OUT/build/make.log 2>&1 || { tail -30 $OUT/build/make.log; exit 1; }
fi
# the copy that the runs take; mv, so that a run that still uses an older one keeps it
cp -L $EXE $OUT/agile_3d.new && mv $OUT/agile_3d.new $OUT/agile_3d || exit 1
[ $SLURM_JOB_NUM_NODES -le 2 ] || export FEW="mympirun --universe 320 $OUT/agile_3d"     # as many processes as test3d has blocks
./test.sh cpu ${1:-crowd}
