#!/bin/bash
# The tests before strong3d (README.txt), called by wice_test.slurm and hortense_test.pbs:
#
#   OUT=DIR RUN="mpirun -np 1 /path/agile" ./test.sh gpu|cpu
#
# turb     500 waves in the plane x-y, in 2D (gpu only)
# test3d   2000 waves in space, in 3D, at the resolution of strong3d
#          each against the same run on another CPU: the record of the front to 1e-6 of the ripple's own signal (.ref), and
#          what the run says of its upstream against the exact sum of the waves, digit by digit (_cpu.txt). So the waves are
#          the same, and the initial state, the inflow and the front do the same with them
# time     40 steps of strong3d, and 40 without its waves and the record of its front: how long it will take
#
# If all is well it leaves $OUT/tested, without which the jobs of strong3d do not start.
kind=$1
here=$(cd "$(dirname "$0")" && pwd)
py=$(command -v python3 || echo /usr/libexec/platform-python)
status=0
rm -f "$OUT/tested"

against_cpu() {
  echo "== $1"
  mkdir -p "$OUT/$1" && cd "$OUT/$1" && rm -f "$1_front.dat" && cp "$2" run.par || exit 1
  $RUN -i run.par > run.out 2>&1 || status=1
  grep -E "timeloop took|Finished" run.out
  # to check_gpu.py "the waves" are the lines 1 and 2, and "doubles, sums, differences" all others
  $py "$here/../../shock_wave_pilot/wice5/check_gpu.py" "$1_front.dat" "$here/$1.ref" || status=1
  grep -A11 "turbulence check at" run.out | diff - "$here/$1_cpu.txt" && echo "the same upstream as on another CPU, digit by digit" || status=1
}

steps() {
  mkdir -p "$OUT/time_$1" && cd "$OUT/time_$1" || exit 1
  [ "$1" = 0 ] && front="/front_/d" || front=
  sed -e "s/turb_nmodes .*/turb_nmodes  = $1/" -e "s/time_max .*/it_max           = 40/" -e "/dtsave_snap/d" -e "$front" \
    "$here/strong3d_$kind.par" > run.par
  $RUN -i run.par > run.out 2>&1 || status=1
  awk -v waves="$1" '/timeloop took/ {t = $(NF - 1)} /IO in loop/ {io = $(NF - 1)} END {s = (t - io)/40
    printf "== strong3d with %d waves: %.2f s per step, %.2f hours for its 3170 steps\n", waves, s, s*3170/3600}' run.out
  rm -f strong3d*.dat                       # the state after 40 steps is 4 GB, and nothing reads it
}

[ "$kind" = gpu ] && against_cpu turb "$here/turb.par"
against_cpu test3d "$here/test3d_$kind.par"
steps 2000
steps 0
[ $status = 0 ] && touch "$OUT/tested" && echo "== all tests passed" || echo "== NOT all tests passed"
exit $status
