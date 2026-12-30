# What the jobs on Hortense share (README.txt): the modules with which wice6 ran there, the tools of the build, and where things
# are. Source it in this directory, on a login node too: sbatch needs the first module, and it says if a tool is missing.
module swap cluster/dodrio/cpu_milan_rhel9
module load OpenMPI/4.1.6-GCC-13.2.0
module load vsc-mympirun                        # after the others, without a version
export AGILE_DIR=$(cd ../../../.. && pwd)
export OUT=$AGILE_DIR/tests/mhd/output/shock_turbulence
export RUN="mympirun $OUT/agile_3d"             # one process on each core of the job
HERE=$PWD
# fypp, fortdepend and f90nml, for the build: from .venv in the clone, which may need the module of its Python
[ -f $AGILE_DIR/.venv/bin/activate ] && . $AGILE_DIR/.venv/bin/activate
tools() { fypp --version && fortdepend --version && python -c 'import f90nml, tomllib'; }
tools > /dev/null 2>&1 || module load Python/3.11.5-GCCcore-13.2.0
if [ -n "$EXE" ]; then
  echo "ready, with the executable $EXE"
elif tools > /dev/null 2>&1; then
  echo "ready: $(mpif90 --version | head -1), $(fypp --version), $(python --version)"
else
  echo "NOT ready: fypp, fortdepend or f90nml does not run, see the end of MANY CRITICAL WAVES in README.txt"
  false
fi
