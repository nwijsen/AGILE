"""Par files of the runs with many waves in front of the shock (README.md).

The theta_Bn = 45, M_A = 3 shock of shock_wall, in 2D (k in the x-y plane),
with a periodic y extent L = 0.85 and 64 cells per 0.1, the shortest wave.
The shock starts at x = 1.9, 0.6 from the wall, and is 0.19 from the inflow
at t = 1.2.

RUNS, in the order in which they run:
  seven    seven fast waves given one by one, all at the critical angle, k_y =
           m/L with m = 2 to 8, amplitudes as |k|**(-1/3), rms 0.01 together.
           Their phases are chosen, not random (PHASES): with random ones
           their sum breaks before the front in 28% of the draws
  strong   turbulence of 500 fast waves, turb_amp = 0.01
  weak     the same waves at turb_amp = 1e-4
  alone    the shortest of the seven by itself, with its amplitude and phase
CHECKS:
  half     weak at half the resolution
  space    a small 3D box to t = 0.4, in which eight weak waves of all four
           kinds come in, each with a (k_y, k_z) of its own (space.py)
  seven_n16, seven_n16_weak   the seven waves at 16 cells per 0.1, at rms 0.003
           and 1e-4: what a ceiling looks like in steep3d_n16, whose trapped
           waves get as steep in the same time
IN 3D (cluster/README.txt), a box of L along y and z:
  strong3d      turbulence as strong, but of 2000 fast waves in space, at 32
                cells per 0.1: a run for a cluster
  strong3d_n16  the same waves at 16 cells per 0.1, for a small computer
  weak3d_n16    and those at turb_amp = 1e-4
  steep3d       the waves and the grid of strong3d at turb_amp = 0.02
  weak3d        and at turb_amp = 1e-4
  steep3d_n16   steep3d at 16 cells per 0.1
  alfven20      Alfven waves of rms delta B/B = 0.2, with the |k|, the directions and the phases of the waves of steep3d, on its grid
  alfven10      and of 0.1
  alfven_weak   and of 1e-4
  alfven20_away      the waves of alfven20, all turned to run away from the front (away.py)
  alfven_away_weak   and those of 1e-4
  alfven20_n16, alfven_weak_n16    two of these at 16 cells per 0.1
  fan           21 critical waves within 16 degrees of +y, rms 0.01, in the box and on the grid of strong3d (critical.py)
  crowd         critical waves in all directions, 216, those of fan among them as strong as there: rms 0.033
  round         the waves of crowd at rms 0.01, together as strong as fan
  fan_weak, round_weak    fan and round at rms 1e-4
  fan_n16, round_n16, fan_weak_n16, round_weak_n16    these at 16 cells per 0.1, without the waves shorter than 16 cells
  test3d        2000 weak waves in a box of L/2 to t = 0.05, at the resolution
                of strong3d: the same on a GPU as on a CPU? (cluster/)

    python make_runs.py [--out DIR] RUN ...     # writes DIR/<run>/run.par and prints the names
    python make_runs.py --cluster               # writes the par files in cluster/: for one GPU, and for CPUs (CPU_ONLY: only these)
"""

import argparse
import math
import os
import shutil
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'shock_wall'))
import shock_waves as sw  # noqa: E402

OUTDIR = os.path.join(HERE, '..', 'output', 'shock_turbulence')
RUNS = ['seven', 'strong', 'weak', 'alone']
CHECKS = ['half', 'space', 'seven_n16', 'seven_n16_weak']
CRITICAL = ['fan', 'crowd', 'round', 'fan_weak', 'round_weak']
CRITICAL_N16 = [run + '_n16' for run in CRITICAL if run != 'crowd']
ALFVEN = dict(alfven10=0.1, alfven20=0.2, alfven_weak=1.0e-4, alfven20_away=0.2, alfven_away_weak=1.0e-4,
              alfven20_n16=0.2, alfven_weak_n16=1.0e-4)     # rms delta B/B
AWAY = 'alfven_away.txt'        # the waves of the two runs with away in their names
IN_3D = ['strong3d', 'strong3d_n16', 'weak3d_n16', 'steep3d', 'weak3d', 'steep3d_n16', 'test3d', *CRITICAL, *CRITICAL_N16, *ALFVEN]
CLUSTER = ['strong3d', 'test3d']
CPU_ONLY = [*CRITICAL, 'steep3d', 'weak3d', *(run for run in ALFVEN if not run.endswith('n16'))]
SHOCK = dict(theta_bn=45.0, mach_a=3.0)
GAMMA = 1.6666666666666667
L = 0.85
DX = 0.1 / 64
# between lines 1.5 and 8.5, so that lines 2 to 8 have their whole strips
TURB = dict(turb_nmodes=500, turb_seed=1, turb_kmin=1.5 / L, turb_kmax=8.5 / L)
RMS = dict(strong=0.01, steep=0.02)     # turb_amp of the runs by the start of their names; the others: 1e-4
# rms delta B/B of the 2000 Alfven waves of this draw over their turb_amp, the rms of |dv|/v_ph: for one wave it is |cos(k, B)|. A run
# prints both (rms dp/p1, |dB|/|B1|)
DB_PER_AMP = 0.5778811145196964
LINES = np.arange(2, 9)
# the phases (degrees) of the seven waves at x = y = 0, t = 0. They are chosen, by the rule of expect.phases
PHASES = [289.8490, 68.4612, 33.4445, 6.4663, 105.4710, 261.7602, 177.5444]
# the waves of space, in a box of LS along y and z: k_x/2 pi and the numbers of wavelengths along y and z
LS = 0.3
SPACE = [('fast', 4.0, 1, 1), ('alfven', 3.0, 1, -1), ('alfven', 1.5, 0, 1), ('alfven', -2.0, 2, 1),
         ('slow', 3.0, 1, 0), ('slow', 2.5, 1, 2), ('entropy', 3.0, 0, 2), ('alfven', 3.0, 2, 0)]


def critical():
    """The critical angle (degrees) of a fast wave along +y"""
    return sw.critical_angle({'usr_list': SHOCK, 'mhd_list': {'mhd_gamma': GAMMA}})


def seven_waves():
    """k/2 pi (7, 3) and the amplitudes of the seven waves"""
    ky = LINES / L
    k = np.stack([ky / math.tan(math.radians(critical())), ky, 0 * ky], axis=1)
    a = LINES**(-1.0 / 3.0)
    return k, a * 0.01 / math.sqrt(0.5 * np.sum(a**2))


def explicit(which, rms=0.01):
    """The &usr_list entries of those of the seven waves; rms: of all seven"""
    k, a = seven_waves()
    return dict(wave_mode=['fast'] * len(which), wave_amp=[float(a[i] * (rms / 0.01)) for i in which],
                wave_phase=[float(PHASES[i]) for i in which],
                wave_k=[float(v) for i in which for v in k[i]])


def critical_waves(run):
    """Of a run with critical waves: the name of its list, the lines of the list that critical.py wrote with the waves of 16 cells
    or more, and turb_amp"""
    name = 'critical_fan' if run.startswith('fan') else 'critical_all'
    with open(os.path.join(HERE, f'{name}.txt')) as f:
        rows = [line for line in f if not line.startswith('#')]
    v = np.array([row.split() for row in rows], dtype=float)
    rms = lambda i: math.sqrt(0.5 * np.sum(v[i, 4]**2))                         # noqa: E731
    keep = np.linalg.norm(v[:, 1:4], axis=1) <= (10 if run.endswith('n16') else 20) * (1 + 1e-12)
    amp = rms(v[:, 0] > 0) if run == 'crowd' else 1.0e-4 if 'weak' in run else 0.01
    return name + ('_n16' if not keep.all() else '') + '.txt', [r for r, k in zip(rows, keep) if k], amp * rms(keep) / rms(v[:, 0] > 0)


def value(v):
    """v as a namelist value"""
    if isinstance(v, (list, tuple)):
        return ', '.join(value(x) for x in v)
    if isinstance(v, bool):
        return 'T' if v else 'F'
    if isinstance(v, str):
        return f"'{v}'"
    return str(v) if isinstance(v, int) else np.format_float_positional(v, trim='0') + 'd0'


def par_text(run, which=range(7), gpu=False):
    """The par file of a run; which: those of the seven waves that it has; gpu: for one GPU"""
    n, block, box, tmax, ranks = (1600, 544, 4), (64, 32, 4), L, 1.2, 3
    if run == 'half':
        n, block = (800, 272, 4), (32, 34, 4)
    if run.startswith('seven_n16'):
        n, block = (400, 136, 4), (16, 34, 4)
    if run == 'space':
        n, block, box, tmax = (208, 64, 64), (16, 16, 16), LS, 0.4
    if run in IN_3D:
        n, block = (400, 136, 136), (32 if gpu else 16, 34, 34)
    if run in ('strong3d', *CPU_ONLY):
        n, ranks = (800, 272, 272), 64          # so that 128 of them do not take the memory that 3 need
    if run == 'test3d':
        n, box, tmax = (320, 136, 136), L / 2, 0.05
    dx = box / n[1]
    rms = next((a for name, a in RMS.items() if run.startswith(name)), 1.0e-4)
    usr = dict(SHOCK, x_shock0=1.9, check_rh=False, front_dt=0.0025, front_length=0.6)
    if run in (*CRITICAL, *CRITICAL_N16):
        name, rows, amp = critical_waves(run)
        usr.update(front_length=0.3125, front_lines=12.0, turb_nmodes=len(rows), turb_file=name, turb_dims=3, turb_amp=amp)
    elif run in IN_3D:
        usr.update(TURB, front_length=0.3125, turb_nmodes=2000, turb_dims=3, turb_amp=rms)
        if run in ALFVEN:                       # the record of the front also has the lines that these waves only fill on their way in
            usr.update(front_lines=12.0, turb_mix=[0.0, 1.0, 0.0, 0.0], turb_amp=ALFVEN[run] / DB_PER_AMP)
        if 'away' in run:
            for key in ('turb_seed', 'turb_kmin', 'turb_kmax', 'turb_mix'):
                del usr[key]
            usr.update(turb_file=AWAY)
    if run == 'test3d':
        usr.update(x_shock0=0.6, check_rh=True, front_dt=0.01, front_length=0.05, turb_kmin=1.5 / box)
    elif run in IN_3D:
        pass
    elif run == 'space':
        usr.update(x_shock0=0.76, front_dt=0.005, front_length=0.1, wave_mode=[w[0] for w in SPACE], wave_amp=[1.0e-4] * len(SPACE),
                   wave_phase=[40.0 * i for i in range(len(SPACE))], wave_k=[float(v) for _, kx, my, mz in SPACE for v in (kx, my / LS, mz / LS)])
    elif run in ('seven', 'alone'):
        usr.update(explicit(which if run == 'seven' else [6]))
    elif run.startswith('seven_n16'):
        usr.update(explicit(range(7), 1.0e-4 if run.endswith('weak') else 0.003))
    else:
        usr.update(TURB, turb_amp=rms)
    blocks = math.prod(n) // math.prod(block)
    title = run + (', phases chosen, not random (README.md)' if run.startswith('seven') else '')
    if run in ALFVEN:
        title += f', Alfven waves of rms delta B/B = {ALFVEN[run]:g}' + (', all running away from the front' if 'away' in run else '')
    usr = ''.join(f'   {k:<12s} = {value(v)}\n' for k, v in usr.items())
    single, save = '', '   itsave(1,2)      = 0\n   dtsave_log       = 0.025d0\n   dtsave_dat       = 0.2d0\n'
    if run in IN_3D:                            # snapshots in single precision, and the state only at the end
        single = '   snap_size_real   = 4\n'
        every = {'test3d': tmax, 'fan': 0.6, 'crowd': 0.6, 'steep3d': 0.6, 'alfven20': 0.6}.get(run, None if run in (*CPU_ONLY, *CRITICAL_N16, *ALFVEN) else 0.2)
        save = '   dtsave_log       = 0.025d0\n' + (f'   dtsave_snap      = {value(every)}\n' if every else '')
    layout = '' if gpu else """\
   ! the same bits as the defaults, twice as fast on a CPU
   fv_face_flux     = 'shared'
   fv_max_batch     = 1
"""
    most = 16 * math.ceil(1.05 * blocks / 16) if gpu else max(blocks // ranks + (blocks // ranks // 10 if ranks > 3 else 0), 64)
    return f"""\
 ! many waves in front of the shock: {title}
 &usr_list
{usr} /

 &filelist
   base_filename    = '{run}'
   autoconvert      = F
{single}\
 /

 &savelist
   itsave(1,1)      = 0
{save}\
 /

 &stoplist
   time_max         = {value(tmax)}
 /

 &methodlist
   time_stepper     = 'threestep'
   flux_scheme      = 20*'hlld_blend'
   limiter          = 20*'vanleer'
   phys             = 'mhd'
{layout}\
 /

 &boundlist
   specialboundary   = T
   typeboundary_min1 = 8*'special'
   typeboundary_max1 = 'symm','asymm','asymm','asymm','symm','symm','symm','symm'
   typeboundary_min2 = 8*'periodic'
   typeboundary_max2 = 8*'periodic'
   typeboundary_min3 = 8*'periodic'
   typeboundary_max3 = 8*'periodic'
 /

 &meshlist
   max_blocks         = {most}
   refine_max_level   = 1
   block_nx1          = {block[0]}
   block_nx2          = {block[1]}
   block_nx3          = {block[2]}
   domain_nx1         = {n[0]}
   domain_nx2         = {n[1]}
   domain_nx3         = {n[2]}
   xprobmin1          = 0.0d0
   xprobmax1          = {value(round(n[0] * dx, 10))}
   xprobmin2          = 0.0d0
   xprobmax2          = {value(box)}
   xprobmin3          = 0.0d0
   xprobmax3          = {value(box) if n[2] > 4 else value(round(32 * dx, 10)) + '    ! cells 8 times as long as in x'}
 /

 &paramlist
   courantpar       = 0.9d0
 /

 &mhd_list
   mhd_gamma = {GAMMA!r}d0
 /
"""


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--out', default=OUTDIR)
    ap.add_argument('--cluster', action='store_true')
    ap.add_argument('run', nargs='*')
    args = ap.parse_args()
    if args.cluster:
        for run, kind in [(run, kind) for run in CLUSTER for kind in ('gpu', 'cpu')] + [(run, 'cpu') for run in CPU_ONLY]:
            with open(os.path.join(HERE, 'cluster', f'{run}_{kind}.par'), 'w') as f:
                f.write(par_text(run, gpu=kind == 'gpu'))
        return
    if not args.run or not set(args.run) <= {*RUNS, *CHECKS, *IN_3D}:
        ap.error('name one or more of the runs ' + ' '.join(RUNS + CHECKS + IN_3D))
    for run in args.run:
        os.makedirs(os.path.join(args.out, run), exist_ok=True)
        with open(os.path.join(args.out, run, 'run.par'), 'w') as f:
            f.write(par_text(run))
        if run in (*CRITICAL, *CRITICAL_N16):
            name, rows, _ = critical_waves(run)
            with open(os.path.join(args.out, run, name), 'w') as f:
                f.writelines(rows)
        elif 'away' in run:
            shutil.copy(os.path.join(HERE, AWAY), os.path.join(args.out, run))
        print(run)


if __name__ == '__main__':
    main()
