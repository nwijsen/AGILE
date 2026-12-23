"""The fourth batch of wICE runs (wice4/): does the ceiling rule (ceiling.py)
hold at other shocks? A fast wave of eps = 0.01 at the critical angle and
azimuth 0 into four shocks, theta_Bn = 45 at M_A = 4.1, 4.75 and 8 and theta_Bn
= 80 at M_A = 3, each at 128 cells per wavelength with a twin at 64. Par files
from make_pars.py, with max_blocks for all blocks on one GPU rank, plus 5%, in
multiples of 16; and the jobs.

The jobs run the binary that the third batch's GPU test ran: shock_wall has not
changed since. Each job's --time is 1.5 times an estimate, and at least half an
hour (make_wice3.py), with the steps per unit time of the same shocks without a
wave (make_pars.FLAT).

    python make_wice4.py            # writes wice4/<run>.par, <job>.slurm and submit_all.sh
"""
import functools
import math
import os

import numpy as np

import make_wice3 as mw3
from make_wice import HERE, IO_PER_MB, STAGES, ShockSolution, getkey, mp, num, setkey, shock_par

DEST = os.path.join(HERE, 'wice4')
RUN = mp.Run('wall', 'ac', 'hlld_blend', 1.0e-2, 1.2, 'far', 128, 0.025, 4.1, 0, 0.0025)
SHOCKS = {                      # the 128-cell runs
    'm41': RUN,
    'm475': RUN._replace(mach=4.75),
    'm8': RUN._replace(mach=8.0, tmax=1.1, front_dt=0.00125),       # its period is half as long
    'th80': RUN._replace(mach=3.0, theta=80.0, tmax=1.5),
}
RUNS = {f'wice_ac_{k}_n{cells}': r._replace(cells=cells) for cells in (128, 64) for k, r in SHOCKS.items()}
SMALL = [n for n in RUNS if n.endswith('_n64')]                     # one job
JOBS = {n: [n] for n in RUNS if n not in SMALL} | {'wice4_n64': SMALL}
STEPS_128 = {(45.0, 4.1): 22810, (45.0, 4.75): 25760, (45.0, 8.0): 40730, (80.0, 3.0): 18160}  # per unit time, courantpar 0.5

HEAD = mw3.HEAD.replace('/wice3\n', '/wice4\n')
SUBMIT = """#!/bin/bash
# Submit the fourth batch (run on a wICE login node, from any directory), once the third batch's
# GPU test has passed: the jobs run the binary that it ran.
set -euo pipefail
cd $VSC_DATA/AGILE/tests/mhd/shock_wave_pilot/wice4
exe=$VSC_SCRATCH/shock_pilot/wice3_agile
if [ ! -e $exe ] || [ ../../shock_wall/mod_usr.fpp -nt $exe ]; then
  echo "$exe is missing, or older than shock_wall/mod_usr.fpp: run the third batch's GPU test first" >&2
  exit 1
fi
for job in {jobs}; do
  sbatch $job.slurm
done
"""


@functools.cache
def theta_c(theta, mach):
    return mp.sw.critical_angle(shock_par(mach, theta))


def text_of(name, run):
    text = mp.par_text(run, theta_c(run.theta, run.mach), ShockSolution(shock_par(run.mach, run.theta)))
    text = setkey(text, 'base_filename', f"'{name}'")
    blocks = int(getkey(text, 'domain_nx1')) // 32 * (int(getkey(text, 'domain_nx2')) // 16)
    return setkey(text, 'max_blocks', str(16 * math.ceil(1.05 * blocks / 16)))


def estimate(text, run):
    """(seconds, snapshots, GB of snapshots and of the front's record)"""
    nx, ny = int(getkey(text, 'domain_nx1')), int(getkey(text, 'domain_nx2'))
    cells = nx * ny * mp.NZ
    rate = float(np.interp(cells, [c for c, _ in mw3.RATES], [r for _, r in mw3.RATES]))
    nsnap = math.floor(run.tmax / run.dtsave + 1e-9) + 1
    nrec = round(run.tmax / run.front_dt) + 1
    mb = cells * 9 * 8 / 2**20
    sec = (cells * STEPS_128[run.theta, run.mach] * ny / 128 * run.tmax * STAGES / rate + nsnap * mb * IO_PER_MB
           + nrec * mw3.RECORD * (ny / 128)**2)
    return sec, nsnap, nsnap * mb * 2**20 / 1e9, nrec * (16 + 0.6 * 10 * run.cells) * 40 * 8 / 1e9


def slurm(job, names, sec):
    limit = max(1800, 900 * math.ceil(1.5 * sec / 900))
    text = HEAD.format(job=job, time=f'{limit // 3600:02d}:{limit % 3600 // 60:02d}:00', est=mw3.hours(sec))
    return text + ''.join(mw3.BODY.format(name=n) for n in names) + 'exit $status\n'


def main():
    os.makedirs(DEST, exist_ok=True)
    cost = {}
    for name, run in RUNS.items():
        text = text_of(name, run)
        with open(os.path.join(DEST, f'{name}.par'), 'w') as f:
            f.write(text)
        sec, nsnap, gb, rec = cost[name] = estimate(text, run)
        print(f'{name:<18s} theta_c {theta_c(run.theta, run.mach):.4f}, t {run.tmax:g}, {getkey(text, "domain_nx1")} x '
              f'{getkey(text, "domain_nx2")} x {mp.NZ} cells, L = {num(getkey(text, "xprobmax1")):.3f}, max_blocks '
              f'{getkey(text, "max_blocks"):>4s}: {mw3.hours(sec):>7s}, {nsnap:2d} snapshots {gb:4.1f} GB, record {rec:.2f} GB')
    for job, names in JOBS.items():
        with open(os.path.join(DEST, f'{job}.slurm'), 'w') as f:
            f.write(slurm(job, names, sum(cost[n][0] for n in names)))
    with open(os.path.join(DEST, 'submit_all.sh'), 'w') as f:
        f.write(SUBMIT.format(jobs=' '.join(JOBS)))
    os.chmod(os.path.join(DEST, 'submit_all.sh'), 0o755)
    print(f'all: {sum(c[0] for c in cost.values()) / 3600:.1f} GPU hours, {sum(c[2] + c[3] for c in cost.values()):.0f} GB')


if __name__ == '__main__':
    main()
