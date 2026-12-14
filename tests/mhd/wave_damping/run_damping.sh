#!/usr/bin/env bash
# Runs the wave-damping study (README.md): builds this case once, writes the
# par files (make_pars.py), runs the runs named on the command line, or all
# of them, each in $OUTDIR/<run>/, and analyses them (damping.py). The runs
# go in the order make_pars.py lists them, cheapest first, spread over
# STREAMS streams of NP ranks each.
#
# Usage (with AGILE_DIR set and the venv active):
#   STREAMS=2 NP=3 ./run_damping.sh      # all runs: about 8 h on 6 cores
#   ./run_damping.sh up_n32 down_n32     # some
# Knobs (environment): NP (MPI ranks per run, default 4), STREAMS (1), ARCH
# (gnu), MPIRUN (mpirun --oversubscribe), OUTDIR (../output/wave_damping),
# PY (python).
set -euo pipefail

: "${AGILE_DIR:?AGILE_DIR must be set}"
here=$(cd "$(dirname "$0")" && pwd)
NP=${NP:-4}
STREAMS=${STREAMS:-1}
ARCH=${ARCH:-gnu}
MPIRUN=${MPIRUN:-mpirun --oversubscribe}
OUTDIR=${OUTDIR:-$here/../output/wave_damping}
PY=${PY:-python}

echo "== building (arch=$ARCH)"
make -C "$here" arch="$ARCH" >/dev/null
mkdir -p "$OUTDIR"
runs=($("$PY" "$here/make_pars.py" --out "$OUTDIR" "$@"))

stream() {   # stream <i>: every STREAMS-th run from the i-th on
  local j run
  for ((j = $1; j < ${#runs[@]}; j += STREAMS)); do
    run=${runs[j]}
    echo "== $run ($(date +%H:%M))"
    (cd "$OUTDIR/$run" && $MPIRUN -np "$NP" "$here/agile" -i run.par > run.out 2>&1) \
      || echo "   failed: see $OUTDIR/$run/run.out"
  done
}
for ((i = 0; i < STREAMS; i++)); do
  stream "$i" &
done
wait
"$PY" "$here/damping.py" "$OUTDIR"
