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

    python make_runs.py [--out DIR] RUN ...

writes DIR/<run>/run.par and prints the names.
"""

import argparse
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'shock_wall'))
import shock_waves as sw  # noqa: E402

OUTDIR = os.path.join(HERE, '..', 'output', 'shock_turbulence')
RUNS = ['seven', 'strong', 'weak', 'alone']
CHECKS = ['half', 'space']
SHOCK = dict(theta_bn=45.0, mach_a=3.0)
GAMMA = 1.6666666666666667
L = 0.85
DX = 0.1 / 64
# between lines 1.5 and 8.5, so that lines 2 to 8 have their whole strips
TURB = dict(turb_nmodes=500, turb_seed=1, turb_kmin=1.5 / L, turb_kmax=8.5 / L)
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


def explicit(which):
    """The &usr_list entries of those of the seven waves"""
    k, a = seven_waves()
    return dict(wave_mode=['fast'] * len(which), wave_amp=[float(a[i]) for i in which],
                wave_phase=[float(PHASES[i]) for i in which],
                wave_k=[float(v) for i in which for v in k[i]])


def value(v):
    """v as a namelist value"""
    if isinstance(v, (list, tuple)):
        return ', '.join(value(x) for x in v)
    if isinstance(v, bool):
        return 'T' if v else 'F'
    if isinstance(v, str):
        return f"'{v}'"
    return str(v) if isinstance(v, int) else np.format_float_positional(v, trim='0') + 'd0'


def par_text(run, which=range(7)):
    """The par file of a run; which: those of the seven waves that it has"""
    n, block, box, tmax = (1600, 544, 4), (64, 32, 4), L, 1.2
    if run == 'half':
        n, block = (800, 272, 4), (32, 34, 4)
    if run == 'space':
        n, block, box, tmax = (208, 64, 64), (16, 16, 16), LS, 0.4
    dx = box / n[1]
    usr = dict(SHOCK, x_shock0=1.9, check_rh=False, front_dt=0.0025, front_length=0.6)
    if run == 'space':
        usr.update(x_shock0=0.76, front_dt=0.005, front_length=0.1, wave_mode=[w[0] for w in SPACE], wave_amp=[1.0e-4] * len(SPACE),
                   wave_phase=[40.0 * i for i in range(len(SPACE))], wave_k=[float(v) for _, kx, my, mz in SPACE for v in (kx, my / LS, mz / LS)])
    elif run in ('seven', 'alone'):
        usr.update(explicit(which if run == 'seven' else [6]))
    else:
        usr.update(TURB, turb_amp=0.01 if run == 'strong' else 1.0e-4)
    blocks = math.prod(n) // math.prod(block)
    title = run + (', phases chosen, not random (README.md)' if run == 'seven' else '')
    usr = ''.join(f'   {k:<12s} = {value(v)}\n' for k, v in usr.items())
    return f"""\
 ! many waves in front of the shock: {title}
 &usr_list
{usr} /

 &filelist
   base_filename    = '{run}'
   autoconvert      = F
 /

 &savelist
   itsave(1,1)      = 0
   itsave(1,2)      = 0
   dtsave_log       = 0.025d0
   dtsave_dat       = 0.2d0
 /

 &stoplist
   time_max         = {value(tmax)}
 /

 &methodlist
   time_stepper     = 'threestep'
   flux_scheme      = 20*'hlld_blend'
   limiter          = 20*'vanleer'
   phys             = 'mhd'
   ! the same bits as the defaults, twice as fast on a CPU
   fv_face_flux     = 'shared'
   fv_max_batch     = 1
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
   max_blocks         = {max(blocks // 3, 64)}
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
   xprobmax3          = {value(box) if run == 'space' else value(round(32 * dx, 10)) + '    ! cells 8 times as long as in x'}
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
    ap.add_argument('run', nargs='+', choices=RUNS + CHECKS)
    args = ap.parse_args()
    for run in args.run:
        os.makedirs(os.path.join(args.out, run), exist_ok=True)
        with open(os.path.join(args.out, run, 'run.par'), 'w') as f:
            f.write(par_text(run))
        print(run)


if __name__ == '__main__':
    main()
