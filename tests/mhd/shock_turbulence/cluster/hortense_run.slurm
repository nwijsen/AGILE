#!/bin/bash -l
#SBATCH --nodes=5
#SBATCH --ntasks-per-node=128
#SBATCH --time=02:30:00
#SBATCH --output=%x-%j.out

# The run after which the job is named, on 5 nodes of Hortense (README.txt):  sbatch --job-name=fan hortense_run.slurm
run=$SLURM_JOB_NAME
cd "$SLURM_SUBMIT_DIR" && . ./hortense_env.sh || exit 1
[ -f ${run}_cpu.par ] || { echo "no ${run}_cpu.par: name the job after a run"; exit 1; }
[ $OUT/tested -nt $OUT/agile_3d ] || { echo "hortense_test.slurm has not passed with this executable"; exit 1; }
mkdir -p $OUT/cluster && mkdir $OUT/cluster/$run || { echo "$OUT/cluster/$run has a run already: move it away first"; exit 1; }
cd $OUT/cluster/$run && cp $HERE/${run}_cpu.par run.par || exit 1
list=$(sed -n "s/^ *turb_file *= *'\(.*\)'.*/\1/p" run.par)
[ -z "$list" ] || cp $HERE/../$list . || exit 1
$RUN -i run.par > run.out 2>&1
status=$?
tail -3 run.out
exit $status
