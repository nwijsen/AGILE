#!/bin/bash
# The tests before a run in space (README.txt), called by wice_test.slurm and hortense_test.slurm:
#
#   OUT=DIR RUN="mpirun -np 1 /path/agile" ./test.sh gpu|cpu [strong3d|crowd]
#
# turb     500 waves in the plane x-y, in 2D (gpu only)
# test3d   2000 waves in space, in 3D, at the resolution of strong3d
#          each against the same run on another CPU: the record of the front to 1e-6 of the ripple's own signal (.ref), and
#          what the run says of its upstream against the exact sum of the waves, digit by digit (_cpu.txt). So the waves are
#          the same, and the initial state, the inflow and the front do the same with them
#          (test3d has 320 blocks: FEW is RUN on no more processes than that)
# time     40 steps of the run that comes next, strong3d if none is named, and of strong3d also without its waves and the
#          record of its front: how long it will take
#
# If all is well it leaves $OUT/tested, without which the jobs of the runs do not start.
kind=$1 next=${2:-strong3d}
here=$(cd "$(dirname "$0")" && pwd)
py=$(command -v python3 || echo /usr/libexec/platform-python)
status=0
rm -f "$OUT/tested"

against_cpu() {
  echo "== $1"
  mkdir -p "$OUT/$1" && cd "$OUT/$1" && rm -f "$1_front.dat" && cp "$2" run.par || exit 1
  ${FEW:-$RUN} -i run.par > run.out 2>&1 || status=1
  grep -E "timeloop took|Finished" run.out
  # to check_gpu.py "the waves" are the lines 1 and 2, and "doubles, sums, differences" all others
  $py "$here/../../shock_wave_pilot/wice5/check_gpu.py" "$1_front.dat" "$here/$1.ref" || status=1
  grep -A11 "turbulence check at" run.out | diff - "$here/$1_cpu.txt" && echo "the same upstream as on another CPU, digit by digit" || status=1
}

steps() {   # RUN, and 0 for none of its waves
  mkdir -p "$OUT/time_$1$2" && cd "$OUT/time_$1$2" || exit 1
  none=
  [ "$2" = 0 ] && none="s/turb_nmodes .*/turb_nmodes  = 0/;/front_/d"
  sed -e "s/time_max .*/it_max           = 40/;/dtsave_snap/d;$none" "$here/$1_$kind.par" > run.par
  list=$(sed -n "s/^ *turb_file *= *'\(.*\)'.*/\1/p" run.par)
  [ -z "$list" ] || cp "$here/../$list" . || exit 1
  $RUN -i run.par > run.out 2>&1 || status=1
  awk -v run="$1${2:+ without waves}" '/timeloop took/ {s = $(NF - 1)} /IO in loop/ {io = $(NF - 1)} $1 == "#" {it = $2; t = $3}
    /updated \/ proc/ {speed = $NF} END {if (it != 40) {print "== " run ": did not get to step 40"; exit 1}
    s = (s - io)/it; n = 1.2/t*it
    printf "== %s: %.3f s per step, %.2f hours for the %d steps to t = 1.2; %s cells per process, second and stage\n", run, s, s*n/3600, n, speed}' run.out || status=1
  rm -f *0000.dat                           # the state after 40 steps is 4 GB, and nothing reads it
}

[ "$kind" = gpu ] && against_cpu turb "$here/turb.par"
against_cpu test3d "$here/test3d_$kind.par"
steps $next
[ $next = strong3d ] && steps $next 0
[ $status = 0 ] && touch "$OUT/tested" && echo "== all tests passed" || echo "== NOT all tests passed"
exit $status
