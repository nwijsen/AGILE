"""The fifth batch of wICE runs (wice5/): two fast waves at once (README.md,
"Two waves at once"; make_pars.PAIRS). A and D at 128 cells, the resolution
that the pilot's runs with one wave need, and E at 64, in 3D with one
wavelength in y and in z. Par files from make_pars.py, with max_blocks for all
blocks on one GPU rank, plus 5%, in multiples of 16; and the jobs.

shock_wall now takes several waves, so this batch has its own GPU test: A at 64
cells and E at 32, to t = 0.1, whose front records are held against those of
the same runs on a CPU (wice5/check_gpu.py, *.ref: the pilot's run a, and TEST_E
here). The other jobs depend on its success and run the binary that it ran.

Each job's --time is 1.5 times an estimate, and at least half an hour
(make_wice3.py), with the steps per unit time of the M_A = 3 runs of the first
two batches; the records of the front cost more here, with six components.

    python make_wice5.py            # writes wice5/<run>.par, <job>.slurm and submit_all.sh
    python make_wice5.py --refs     # the CPU records of the test, thinned: wice5/<run>.ref
"""
import argparse
import math
import os
import subprocess
import sys

import numpy as np

import make_wice3 as mw3
from make_wice4 import theta_c
from make_wice import HERE, IO_PER_MB, OUTDIR, STAGES, ShockSolution, getkey, mp, num, setkey, shock_par

DEST = os.path.join(HERE, 'wice5')
RUNS = {
    'wice_pair_a_n128': mp.KNOWN._replace(pair='a', cells=128, dtsave=0.05),
    'wice_pair_d_n128': mp.KNOWN._replace(pair='d', cells=128, dtsave=0.05),
    'wice_pair_e_n64': mp.KNOWN._replace(pair='e', dtsave=0.05),
}
TEST_E = mp.KNOWN._replace(pair='e', cells=32, tmax=0.1, dtsave=0.1)
TEST = {'wice_test_pair_a': (mp.KNOWN._replace(pair='a'), 0.1), 'wice_test_pair_e': (TEST_E, None)}    # the CPU's run, up to a time
JOBS = {n: [n] for n in RUNS}
STEPS_128 = 18320                                           # per unit time at 128 cells and courantpar 0.5, M_A = 3
RECORD = 6.0e-7                                             # seconds per record of the front and cell of its window

HEAD = mw3.HEAD.replace('/wice3\n', '/wice5\n')
TESTED = mw3.TESTED.replace('wice3_agile', 'wice5_agile')
BODY = mw3.BODY.replace('wice3_agile', 'wice5_agile')
CHECK = mw3.CHECK
SUBMIT = mw3.SUBMIT.replace('third batch', 'fifth batch').replace('/wice3', '/wice5').replace('wice_test.slurm', 'wice5_test.slurm')


def blocks_of(text):
    return math.prod(int(getkey(text, f'domain_nx{d}')) // int(getkey(text, f'block_nx{d}')) for d in (1, 2, 3))


def text_of(name, run, tmax=None):
    text = mp.par_text(run, theta_c(run.theta, run.mach), ShockSolution(shock_par(run.mach, run.theta)))
    text = setkey(text, 'base_filename', f"'{name}'")
    if tmax:
        text = setkey(text, 'time_max', f'{tmax}d0')
    return setkey(text, 'max_blocks', str(16 * math.ceil(1.05 * blocks_of(text) / 16)))


def estimate(text, run):
    """(seconds, snapshots, GB of snapshots and of the front's record)"""
    nx, ny, nz = (int(getkey(text, f'domain_nx{d}')) for d in (1, 2, 3))
    cells, tmax = nx * ny * nz, num(getkey(text, 'time_max'))
    rate = float(np.interp(cells, [c for c, _ in mw3.RATES], [r for _, r in mw3.RATES]))
    nsnap, nrec = math.floor(tmax / run.dtsave + 1e-9) + 1, round(tmax / run.front_dt) + 1
    mb = cells * 9 * 8 / 2**20
    window = (16 + 0.6 * nx / num(getkey(text, 'xprobmax1'))) * ny * nz
    ncomp = 1 + 2 * 6
    sec = cells * STEPS_128 * run.cells / 128 * tmax * STAGES / rate + nsnap * mb * IO_PER_MB + nrec * window * RECORD
    return sec, nsnap, nsnap * mb * 2**20 / 1e9, nrec * (16 + 0.6 * 10 * run.cells) * ncomp * 8 * 8 / 1e9


def slurm(job, names, sec, test=False):
    limit = max(1800, 900 * math.ceil(1.5 * sec / 900))
    text = HEAD.format(job=job, time=f'{limit // 3600:02d}:{limit % 3600 // 60:02d}:00', est=mw3.hours(sec))
    text += TESTED if test else ''
    return text + ''.join(BODY.format(name=n) + (CHECK.format(name=n) if test else '') for n in names) + 'exit $status\n'


def main():
    os.makedirs(DEST, exist_ok=True)
    cost = {}
    for name, (run, tmax) in {**TEST, **{n: (r, None) for n, r in RUNS.items()}}.items():
        text = text_of(name, run, tmax)
        with open(os.path.join(DEST, f'{name}.par'), 'w') as f:
            f.write(text)
        sec, nsnap, gb, rec = cost[name] = estimate(text, run)
        nx, ny, nz = (int(getkey(text, f'domain_nx{d}')) for d in (1, 2, 3))
        print(f'{name:<17s} t {num(getkey(text, "time_max")):g}, {nx} x {ny} x {nz} cells, L = '
              f'{num(getkey(text, "xprobmax1")):.3f}, max_blocks {getkey(text, "max_blocks"):>4s}: {mw3.hours(sec):>7s}, '
              f'{nsnap:2d} snapshots {gb:4.1f} GB, record {rec:.2f} GB')
    for job, names in {'wice5_test': list(TEST), **JOBS}.items():
        with open(os.path.join(DEST, f'{job}.slurm'), 'w') as f:
            f.write(slurm(job, names, sum(cost[n][0] for n in names), job == 'wice5_test'))
    with open(os.path.join(DEST, 'submit_all.sh'), 'w') as f:
        f.write(SUBMIT.format(jobs=' '.join(JOBS)))
    os.chmod(os.path.join(DEST, 'submit_all.sh'), 0o755)
    print(f'all: {sum(c[0] for c in cost.values()) / 3600:.1f} GPU hours, {sum(c[2] + c[3] for c in cost.values()):.0f} GB')


def refs():
    """the CPU's records, thinned, after checking that the par files are the test's"""
    for name, (run, tmax) in TEST.items():
        cpu = mp.name_of(run)
        with open(os.path.join(OUTDIR, cpu, 'run.par')) as f:
            text = f.read()
        with open(os.path.join(DEST, f'{name}.par')) as f:
            for a, b in zip(text.splitlines(), f.read().splitlines(), strict=True):
                if a != b and a.split()[0] not in ('base_filename', 'max_blocks', 'time_max'):
                    raise SystemExit(f'{name} and {cpu} differ: {a} | {b}')
        subprocess.run([sys.executable, os.path.join(DEST, 'check_gpu.py'), '--write',
                        os.path.join(OUTDIR, cpu, f'{cpu}_front.dat'), os.path.join(DEST, f'{name}.ref')]
                       + ([str(tmax)] if tmax else []), check=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--refs', action='store_true', help='thin the CPU records of the GPU test')
    if ap.parse_args().refs:
        refs()
    else:
        main()
