"""The sixth batch of wICE runs (wice6/): how close in direction must a strong
and a weak critical wave be for the strong one to hold down the ripple of the
weak one (README.md, "All angles at once")? One run holds a strong wave along
y, the long one of make_pars.WAVES at eps = 0.01, and six weak ones at 3e-4,
with the k_y of the short one and k_z = 0 to 5 times 2 pi/L_z: azimuths 0 to
33.7 degrees, each at the critical angle of its own. The strong wave is uniform
along z, so to first order weak waves of different k_z do not meet. The control
has all amplitudes divided by 30.

Two strong wavelengths in y and L_z = 5 of them in z, 64 cells per wavelength
0.1 in x and y, cells twice as long in z.

The GPU test is the same box at 32 cells to t = 0.1, held against the front's
record of a CPU run (wice6/check_gpu.py, wice_test_angles.ref). The other jobs
depend on it and run the executable that it ran.

    python make_wice6.py            # writes wice6/<run>.par, <job>.slurm and submit_all.sh
    python make_wice6.py --test     # the par file of the test for a CPU: OUTDIR/<TEST>/run.par
    python make_wice6.py --refs     # the CPU's record of the test, thinned: wice6/<TEST>.ref
"""
import argparse
import math
import os
import subprocess
import sys

import make_wice3 as mw3
import make_wice5 as mw5
from make_wice4 import theta_c
from make_wice import HERE, IO_PER_MB, OUTDIR, ShockSolution, getkey, mp, num, setkey, shock_par

sw = mp.sw
DEST = os.path.join(HERE, 'wice6')
STRONG, WEAK, NWEAK = 1.0e-2, 3.0e-4, 6
ALONG = mp.WAVES['short'][1]                # k_y of the weak waves over that of the strong one
LZ = 5                                      # in wavelengths of the strong wave along y
RUN = mp.KNOWN
# amplitudes over STRONG and WEAK, cells per 0.1, end
RUNS = {'wice_angles_n64': (1.0, 64, 1.2), 'wice_angles_weak_n64': (1 / 30, 64, 1.2)}
TEST = 'wice_test_angles'
TESTS = {TEST: (1.0, 32, 0.1)}
# wice_pair_e_n64 took 2706 s for 6.55e6 cells and 11010 steps, 60 s of them for 25 snapshots of 0.47 GB
RATE = 1600 * 64**2 * 11010 / 2640.0        # cells a step and second
RUN_DX = 0.1 / 64
STEPS = 8000                                # per unit time at 64 cells: twice those of the test on a CPU
RECORD = 2.5e-7                             # seconds per record of the front and cell of its window, from the first five batches
NFRONT, GHOST = 36, 3                       # components of the front's record, and ghost cells

HEAD, TESTED, BODY = (s.replace('wice5', 'wice6') for s in (mw5.HEAD, mw5.TESTED, mw5.BODY))
SUBMIT = mw5.SUBMIT.replace('fifth batch', 'sixth batch').replace('wice5', 'wice6')


def waves():
    """[(wave_k, eps, azimuth)]: the strong wave and the weak ones, k over 2 pi"""
    angle = math.radians(theta_c(RUN.theta, RUN.mach))
    k = [10.0 * math.cos(angle), 10.0 * math.sin(angle), 0.0]
    out = [(k, STRONG, 0.0), ([ALONG * v for v in k], WEAK, 0.0)]
    for j in range(1, NWEAK):
        ky, kz = ALONG * k[1], j * k[1] / LZ
        azimuth = math.degrees(math.atan2(kz, ky))
        kt = math.hypot(ky, kz)
        out.append(([kt / math.tan(math.radians(sw.critical_angle(shock_par(RUN.mach, RUN.theta), azimuth))), ky, kz], WEAK, azimuth))
    return out


def text_of(name, scale, cells, tmax):
    every = waves()
    ky = every[0][0][1]
    text = mp.par_text(RUN._replace(cells=cells), theta_c(RUN.theta, RUN.mach), ShockSolution(shock_par(RUN.mach, RUN.theta)))
    text = setkey(text, 'base_filename', f"'{name}'")
    vector = [', '.join(f'{v:.16f}d0' for v in k) for k, *_ in every]
    text = setkey(text, 'wave_mode', ', '.join(["'fast'"] * len(every)))
    text = setkey(text, 'wave_amp ', ', '.join(f'{a * scale:.8e}' for _, a, _ in every))
    text = setkey(text, 'wave_k   ', (',\n' + 15 * ' ').join(vector))
    title = f'strong {STRONG * scale:.3g} and {NWEAK} weak {WEAK * scale:.3g} at azimuths ' + ', '.join(f'{a:.1f}' for *_, a in every[1:])
    text = text.replace(text.splitlines()[0], f' ! shock-wave pilot: wall, {title}, {RUN.scheme}')
    for key, v in dict(domain_nx2=2 * cells, domain_nx3=5 * cells // 2, block_nx2=32, block_nx3=32 if cells == 64 else 16,
                       xprobmax2=f'{2 / ky:.16f}d0', xprobmax3=f'{LZ / ky:.16f}d0', time_max=f'{tmax}d0', dtsave_dat=f'{tmax}d0').items():
        text = setkey(text, key, str(v))
    text = ''.join(line for line in text.splitlines(True) if 'itsave(1,2)' not in line)     # the last snapshot only
    return setkey(text, 'max_blocks', str(16 * math.ceil(1.05 * mw5.blocks_of(text) / 16)))


def cost_of(text):
    """dict of the cells, steps, seconds, and GB of the snapshot, of the front's record and on the GPU"""
    n = [int(getkey(text, f'domain_nx{d}')) for d in (1, 2, 3)]
    dx, cells, tmax = num(getkey(text, 'xprobmax1')) / n[0], math.prod(n), num(getkey(text, 'time_max'))
    steps = tmax * STEPS * RUN_DX / dx
    ncomp, nrec = 1 + 2 * NFRONT, round(tmax / RUN.front_dt) + 1
    window = 16 + 0.6 / dx
    sec = cells * steps / RATE + cells * 72 / 2**20 * IO_PER_MB + nrec * window * n[1] * n[2] * RECORD
    block = math.prod(int(getkey(text, f'block_nx{d}')) + 2 * GHOST for d in (1, 2, 3))
    return dict(cells=cells, steps=steps, sec=sec, snap=cells * 72 / 1e9, rec=nrec * window * ncomp * 64 / 1e9,
                gpu=int(getkey(text, 'max_blocks')) * block * (9 * 3 + 13) * 8 / 1e9)


def slurm(job, names, sec, test=False):
    limit = max(1800, 900 * math.ceil(1.5 * sec / 900))
    text = HEAD.format(job=job, time=f'{limit // 3600:02d}:{limit % 3600 // 60:02d}:00', est=mw3.hours(sec)) + (TESTED if test else '')
    return text + ''.join(BODY.format(name=n) + (mw5.CHECK.format(name=n) if test else '') for n in names) + 'exit $status\n'


def main():
    os.makedirs(DEST, exist_ok=True)
    for k, eps, azimuth in waves():
        print(f'  eps {eps:g}, azimuth {azimuth:5.2f}: wave_k {k[0]:.6f} {k[1]:.6f} {k[2]:.6f}, '
              f'theta {math.degrees(math.atan2(math.hypot(*k[1:]), k[0])):.4f}')
    cost = {}
    for name, v in {**TESTS, **RUNS}.items():
        text = text_of(name, *v)
        with open(os.path.join(DEST, f'{name}.par'), 'w') as f:
            f.write(text)
        c = cost[name] = cost_of(text)
        print(f"{name:<21s} {c['cells'] / 1e6:5.1f}e6 cells, {c['steps']:6.0f} steps, {mw3.hours(c['sec']):>7s}, snapshot {c['snap']:.2f} GB, "
              f"record {c['rec']:.2f} GB, GPU {c['gpu']:.0f} GB, max_blocks {getkey(text, 'max_blocks')}")
    for job, names in {'wice6_test': list(TESTS), **{n: [n] for n in RUNS}}.items():
        with open(os.path.join(DEST, f'{job}.slurm'), 'w') as f:
            f.write(slurm(job, names, sum(cost[n]['sec'] for n in names), job == 'wice6_test'))
    with open(os.path.join(DEST, 'submit_all.sh'), 'w') as f:
        f.write(SUBMIT.format(jobs=' '.join(RUNS)))
    os.chmod(os.path.join(DEST, 'submit_all.sh'), 0o755)


def test():
    rundir = os.path.join(OUTDIR, TEST)
    os.makedirs(rundir, exist_ok=True)
    with open(os.path.join(rundir, 'run.par'), 'w') as f:
        f.write(text_of(TEST, *TESTS[TEST]))
    print(rundir)


def refs():
    with open(os.path.join(OUTDIR, TEST, 'run.par')) as f, open(os.path.join(DEST, f'{TEST}.par')) as g:
        if f.read() != g.read():
            raise SystemExit(f'the par file of {TEST} on the CPU is not that in {DEST}')
    subprocess.run([sys.executable, os.path.join(DEST, 'check_gpu.py'), '--write',
                    os.path.join(OUTDIR, TEST, f'{TEST}_front.dat'), os.path.join(DEST, f'{TEST}.ref')], check=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--test', action='store_true', help='the par file of the test for a CPU')
    ap.add_argument('--refs', action='store_true', help="thin the CPU's record of the test")
    args = ap.parse_args()
    test() if args.test else refs() if args.refs else main()
