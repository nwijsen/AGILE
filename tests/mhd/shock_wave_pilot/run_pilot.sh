#!/usr/bin/env bash
# Runs the shock-wave pilot (README.md).
#
# Builds shock_wall and shock_frame (in their own directories), writes the
# par files (make_pars.py) and runs the runs named on the command line, or
# all nine, each in $OUTDIR/<run>/: one after another, or spread over
# STREAMS streams in the order make_pars.py lists them.
#
# Usage (with AGILE_DIR set and the venv active):
#   ./run_pilot.sh                         # all runs: about 4.5 h on 4 cores
#   ./run_pilot.sh wall_a75_hlld_blend     # one run
#   STREAMS=2 NP=3 ./run_pilot.sh --scan   # the amplitude scan: about 6 h on 6 cores
# Knobs (environment): NP (MPI ranks per run, default 4), STREAMS (1), ARCH
# (gnu), MPIRUN (mpirun --oversubscribe), OUTDIR (../output/shock_wave_pilot),
# PY (python).
set -euo pipefail

: "${AGILE_DIR:?AGILE_DIR must be set}"
here=$(cd "$(dirname "$0")" && pwd)
NP=${NP:-4}
STREAMS=${STREAMS:-1}
ARCH=${ARCH:-gnu}
MPIRUN=${MPIRUN:-mpirun --oversubscribe}
OUTDIR=${OUTDIR:-$here/../output/shock_wave_pilot}
PY=${PY:-python}

for case in shock_wall shock_frame; do
  echo "== building $case (arch=$ARCH)"
  make -C "$here/../$case" arch="$ARCH" >/dev/null
done
mkdir -p "$OUTDIR"
runs=($("$PY" "$here/make_pars.py" --out "$OUTDIR" "$@"))

stream() {   # stream <i>: every STREAMS-th run from the i-th on
  local j run exe
  for ((j = $1; j < ${#runs[@]}; j += STREAMS)); do
    run=${runs[j]}
    case $run in
      wall_*) exe=$here/../shock_wall/agile ;;
      *) exe=$here/../shock_frame/agile ;;
    esac
    echo "== $run ($(date +%H:%M))"
    (cd "$OUTDIR/$run" && $MPIRUN -np "$NP" "$exe" -i run.par > run.out 2>&1) \
      || echo "   failed: see $OUTDIR/$run/run.out"
  done
}
for ((i = 0; i < STREAMS; i++)); do
  stream "$i" &
done
wait
