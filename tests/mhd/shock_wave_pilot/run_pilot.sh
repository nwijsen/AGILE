#!/usr/bin/env bash
# Runs the shock-wave pilot (README.md).
#
# Builds shock_wall and shock_frame (in their own directories), writes the
# par files (make_pars.py) and runs the runs named on the command line, or
# all nine, one after another, each in $OUTDIR/<run>/.
#
# Usage (with AGILE_DIR set and the venv active):
#   ./run_pilot.sh                         # all runs: about 4.5 h on 4 cores
#   ./run_pilot.sh wall_a75_hlld_blend     # one run
# Knobs (environment): NP (MPI ranks, default 4), ARCH (gnu), MPIRUN
# (mpirun --oversubscribe), OUTDIR (../output/shock_wave_pilot), PY (python).
set -euo pipefail

: "${AGILE_DIR:?AGILE_DIR must be set}"
here=$(cd "$(dirname "$0")" && pwd)
NP=${NP:-4}
ARCH=${ARCH:-gnu}
MPIRUN=${MPIRUN:-mpirun --oversubscribe}
OUTDIR=${OUTDIR:-$here/../output/shock_wave_pilot}
PY=${PY:-python}

for case in shock_wall shock_frame; do
  echo "== building $case (arch=$ARCH)"
  make -C "$here/../$case" arch="$ARCH" >/dev/null
done
mkdir -p "$OUTDIR"
runs=$("$PY" "$here/make_pars.py" --out "$OUTDIR" "$@")
for run in $runs; do
  case $run in
    wall_*) exe=$here/../shock_wall/agile ;;
    *) exe=$here/../shock_frame/agile ;;
  esac
  echo "== $run ($(date +%H:%M))"
  (cd "$OUTDIR/$run" && $MPIRUN -np "$NP" "$exe" -i run.par > run.out 2>&1) \
    || echo "   failed: see $OUTDIR/$run/run.out"
done
