# What the jobs on Hortense share (README.txt): the modules, and where things are. Sourced in this directory.
module load foss/2025a
module load Python/3.13.1-GCCcore-14.2.0        # the one that .venv was made with
module load vsc-mympirun                        # after the others, without a version
export AGILE_DIR=$(cd ../../../.. && pwd)
export OUT=$AGILE_DIR/tests/mhd/output/shock_turbulence
export RUN="mympirun $OUT/agile_3d"             # one process on each core of the job
HERE=$PWD
