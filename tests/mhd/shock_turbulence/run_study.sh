#!/usr/bin/env bash
# Runs the study of many waves in front of the shock (README.md).
#
# Builds shock_wall in its own directory, copies the executable to $OUTDIR and
# runs the runs named on the command line (make_runs.py), or all four, each in
# $OUTDIR/<run>/, one after another. A run that has ended is left alone.
#
# Usage (with AGILE_DIR set and the venv active):
#   ./run_study.sh              # seven, strong, weak, alone: 2 to 2.5 h each on 6 cores
#   ./run_study.sh inflow half  # the runs of the checks: 40 and 15 minutes
# Knobs (environment): NP (MPI ranks, 4 or more, default 6), ARCH (gnu), MPIRUN
# (mpirun --oversubscribe), OUTDIR (../output/shock_turbulence), PY (python),
# EXE (an executable of shock_wall: nothing is built then).
set -euo pipefail

: "${AGILE_DIR:?AGILE_DIR must be set}"
here=$(cd "$(dirname "$0")" && pwd)
NP=${NP:-6}
ARCH=${ARCH:-gnu}
MPIRUN=${MPIRUN:-mpirun --oversubscribe}
OUTDIR=${OUTDIR:-$here/../output/shock_turbulence}
PY=${PY:-python}

mkdir -p "$OUTDIR"
if [ -z "${EXE:-}" ]; then
  echo "== building shock_wall (arch=$ARCH)"
  make -C "$here/../shock_wall" arch="$ARCH" >/dev/null
  EXE=$OUTDIR/agile
  cp "$here/../shock_wall/agile" "$EXE"
fi
[ $# -gt 0 ] || set -- seven strong weak alone
for run in "$@"; do
  if grep -qs "Finished AGILE" "$OUTDIR/$run/run.out"; then
    echo "== $run has ended"
    continue
  fi
  "$PY" "$here/make_runs.py" --out "$OUTDIR" "$run" >/dev/null
  echo "== $run ($(date '+%d %b %H:%M'))"
  (cd "$OUTDIR/$run" && $MPIRUN -np "$NP" "$EXE" -i run.par > run.out 2>&1) \
    || echo "   failed: see $OUTDIR/$run/run.out"
done
echo "== done ($(date '+%d %b %H:%M'))"
