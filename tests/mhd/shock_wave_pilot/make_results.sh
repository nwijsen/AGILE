#!/usr/bin/env bash
# Analyses the runs of the shock-wave pilot (analyse.py), compares the pairs
# (compare.py) and writes $OUTDIR/results.txt and the figures (fig.py).
# Knobs (environment): OUTDIR (../output/shock_wave_pilot), PY (python).
set -uo pipefail

here=$(cd "$(dirname "$0")" && pwd)
OUTDIR=${OUTDIR:-$here/../output/shock_wave_pilot}
PY=${PY:-python}
cd "$OUTDIR" || exit 1
runs=$("$PY" "$here/make_pars.py" --list) || exit 1

compare() {   # compare <run A> <run B>
  "$PY" "$here/compare.py" "$1" "$2"
}
{
  echo "Shock-wave pilot: each run against the linear theory (analyse.py), and run against run (compare.py)"
  echo "generated $(date '+%Y-%m-%d %H:%M')"
  echo
  for r in $runs; do
    [ -d "$r" ] || continue
    if "$PY" "$here/analyse.py" "$r" --quiet > "$r/analyse.out" 2>&1; then
      cat "$r/summary.txt"
    else
      echo "== $r: analyse.py failed, see $r/analyse.out"
    fi
    echo
  done
  for a in a53 a75 ac; do
    [ -d "frame_${a}_hlld_blend" ] && compare "wall_${a}_hlld_blend" "frame_${a}_hlld_blend" \
      | tail -1 | sed "s/^/wall against shock_frame, $a:/"
  done
  [ -d wall_a75_hlld ] && { echo; echo "hlld_blend against hlld, 75 deg, wall:"; compare wall_a75_hlld_blend wall_a75_hlld; }
  [ -d wall_ac_hlld ] && { echo; echo "hlld_blend against hlld, theta_c, wall:"; compare wall_ac_hlld_blend wall_ac_hlld; }
} > results.txt 2>&1
"$PY" "$here/fig.py" "$OUTDIR"
