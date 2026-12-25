"""Par files of the shock-wave pilot (README.md).

A fast wave (eps = 0.01) into the theta_Bn = 45, M_A = 3 shock at three
angles of incidence, 53.13 degrees, 75 degrees and the critical angle
theta_c where the transmitted fast wave turns evanescent, in shock_wall
(reflecting wall) and in shock_frame with shock_speed = -u2; pure HLLD at 75
degrees; and at theta_c pure HLLD and eps = 0.0025. The incident wavelength
is 0.1 at 64 cells per wavelength, and the periodic y extent holds one
wavelength of k_y. The wave fills the upstream at t = 0, so the shock is hit
from the start.

EMIT are the runs on the M_A = 4 shock, which emits fast waves
spontaneously at azimuth 180 (k_y < 0) but not at 0, and on the M_A = 2.6
one, which emits at neither: free ripples (ripple_amp, no wave), and waves
that drive the front at azimuth 180 at the emission speed Omega_e and beside
it. Their fronts are recorded every front_dt (<run>_front.dat).

SCAN is the amplitude scan at theta_c (wall, hlld_blend): eps from 0.02 to
0.001, each to the time it needs, in a box long enough for that
(long_box); CHECKS the eps = 0.01 runs at 128 cells per wavelength, at
theta_c and theta_c + 1.

FLAT are the shocks of the fourth wICE batch (make_wice4.py) without a wave:
they must stay flat and pass shock_wall's check against the exact jump. With
them, KNOWN: the batch's set-up on the M_A = 3 shock, where the answer is known.

PAIR are the runs with two waves at once (PAIRS), each at the critical angle of
its direction along the shock, in KNOWN's box but twice as long in y, where it
holds two long waves or three short ones. LONE is the weak wave of run d alone.

    python make_pars.py [--out DIR] [--scan | --off | --emit | --flat | --pair] [RUN ...]

writes DIR/<run>/run.par for the runs named (default: the pilot's, with
--scan the scan's) and prints their names; --list only prints them.
"""

import argparse
import collections
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'shock_wall'))
import shock_waves as sw  # noqa: E402
from shock_rh import ShockSolution  # noqa: E402

OUTDIR = os.path.join(HERE, '..', 'output', 'shock_wave_pilot')
SHOCK = dict(n_up=5.0, t_up=1.0e5, b_up=5.0, l_unit=1.0e4, theta_bn=45.0, mach_a=3.0)
GAMMA = 1.6666666666666667
DX = 0.1 / 64                    # the boxes are whole blocks of 32 cells at this
NZ = 4
INFLOW_GAP = 0.16                # long_box: the shock ends at least this far from the inflow
WALL_GAP = 0.6                   # box 'far': the wall's echo of a driven ripple is then about 1%
ANGLES = {                       # name: (angle of incidence in degrees, time_max)
    'a53': (math.degrees(math.atan2(8.0, 6.0)), 0.4),
    'a75': (75.0, 0.4),
    'ac': ('critical', 1.0),
    'acm2': ('critical', 1.0, -2.0),    # and an offset from it
    'acm1': ('critical', 1.0, -1.0),
    'acp1': ('critical', 1.0, 1.0),
    'acp2': ('critical', 1.0, 2.0),
    'free': (None, 3.0),                # no wave: a free ripple
    'flat': (None, 0.2),                # nor that: the shock alone, held against the exact jump
    # into the M_A = 4 shock at azimuth 180: the angle at which the wave runs along
    # the front at the emission speed Omega_e (linear_solver), and one on each side
    'em': (87.0897, 2.0), 'emm': (87.0, 2.0), 'emp': (87.2, 2.0),
}
# time_max None is the angle's; box 'pilot' is the pilot's box for the angle,
# 'long' long_box(time_max), 'clear' and 'far' a far_box with the wall clear_gap
# and WALL_GAP behind the shock; cells per incident wavelength; dtsave_dat; M_A;
# azimuth of k along the shock, 0 or 180 degrees; front_dt; courantpar;
# theta_Bn; pair, a name in PAIRS. amp is wave_amp, or for a free ripple its
# slope k_y zeta_0
Run = collections.namedtuple('Run', 'setup angle scheme amp tmax box cells dtsave mach azimuth front_dt courant theta pair',
                             defaults=(None, 'pilot', 64, 0.025, 3.0, 0, 0.0, 0.5, 45.0, None))
RUNS = [
    Run('wall', 'a53', 'hlld_blend', 1.0e-2), Run('frame', 'a53', 'hlld_blend', 1.0e-2),
    Run('wall', 'a75', 'hlld_blend', 1.0e-2), Run('frame', 'a75', 'hlld_blend', 1.0e-2),
    Run('wall', 'a75', 'hlld', 1.0e-2),
    Run('wall', 'ac', 'hlld_blend', 1.0e-2), Run('frame', 'ac', 'hlld_blend', 1.0e-2),
    Run('wall', 'ac', 'hlld', 1.0e-2), Run('wall', 'ac', 'hlld_blend', 2.5e-3),
]
# in pairs for two streams (run_pilot.sh): the longest first
SCAN = [
    Run('wall', 'ac', 'hlld_blend', 1.0e-3, 2.5, 'long', dtsave=0.05),
    Run('wall', 'ac', 'hlld_blend', 2.5e-3, 2.0, 'long'),
    Run('wall', 'ac', 'hlld_blend', 2.0e-2, 0.6),
    Run('wall', 'ac', 'hlld_blend', 5.0e-3, 1.5, 'long'),
]
# off the critical angle, two a side; snapshots often enough to time the breaking
OFF = [Run('wall', a, 'hlld_blend', 1.0e-2, dtsave=0.0125) for a in ('acm1', 'acp1', 'acm2', 'acp2')]
CHECKS = [Run('wall', 'ac', 'hlld_blend', 1.0e-2, cells=128, dtsave=0.05),
          Run('wall', 'acp1', 'hlld_blend', 1.0e-2, cells=128, dtsave=0.0125)]
# the free ripples and the wave at the emission speed, once at an amplitude that keeps the front
# linear and once at one that makes it steepen (second_order.py); EMIT_TREND, for the trend with
# resolution: the linear ones to t = 2 at 32 cells, and the emitting ripple's start at 128.
# courantpar sums over the directions, so 0.9 is 0.3 along each; against 0.5 it changes the ripple by
# 1% (0.1-0.2% of zeta_0)
FREE = Run('wall', 'free', 'hlld_blend', 1.0e-2, None, 'clear', 64, 0.25, 4.0, 0, 0.0025, 0.9)
EMIT = [FREE, FREE._replace(mach=2.6),
        Run('wall', 'em', 'hlld_blend', 1.0e-4, None, 'far', 64, 0.05, 4.0, 180, 0.0025, 0.9),
        Run('wall', 'em', 'hlld_blend', 2.0e-3, 1.4, 'far', 64, 0.05, 4.0, 180, 0.0025, 0.9)]
EMIT_TREND = [r._replace(cells=32, tmax=2.0) for r in (EMIT[0], EMIT[2], EMIT[1])] + [FREE._replace(cells=128, tmax=0.5)]
# the two runs of the third wICE batch's GPU test (make_wice3.py), here on the CPU: front records to hold it
# against, and the scheme's error at 128 cells on the M_A = 2.6 shock and on a driven front
EMIT_REF = [EMIT[2]._replace(amp=5.0e-5, tmax=0.5, box='clear', cells=128, dtsave=0.25),
            FREE._replace(amp=4.0e-3, tmax=0.5, cells=128, mach=2.6)]
FLAT = [Run('wall', 'flat', 'hlld_blend', 0.0, None, 'far', 64, 0.02, mach, 0, 0.0025, theta=theta)
        for theta, mach in ((45.0, 4.1), (45.0, 4.75), (45.0, 8.0), (80.0, 3.0))]
KNOWN = Run('wall', 'ac', 'hlld_blend', 1.0e-2, 1.2, 'far', front_dt=0.0025)
# two waves at once: (azimuth in degrees, k along the shock over that of the wave of KNOWN), and per run the waves
# with their amplitudes. In e, which is 3D, the box holds one wavelength in y and in z
WAVES = {'long': (0, 1.0), 'short': (0, 1.5), 'reversed': (180, 1.5), 'sideways': (90, 1.0)}
PAIRS = {'a': (('long', 1.0e-2), ('short', 1.0e-3)), 'b': (('short', 1.0e-2), ('long', 1.0e-3)),
         'c': (('long', 1.0e-3), ('short', 1.0e-3)), 'd': (('long', 1.0e-2), ('reversed', 1.0e-3)),
         'e': (('long', 1.0e-2), ('sideways', 1.0e-3))}
PAIR = [KNOWN._replace(pair=p) for p in 'abcd']
# the weak wave of d alone, to hold d against: one wavelength of it in y, on nearly the same cells
LONE = KNOWN._replace(pair='reversed', dtsave=0.3)


def shock_par(mach=SHOCK['mach_a'], theta=SHOCK['theta_bn']):
    return {'usr_list': dict(SHOCK, mach_a=mach, theta_bn=theta), 'mhd_list': {'mhd_gamma': GAMMA}}


def name_of(run):
    """e.g. wall_ac_hlld_blend, wall_ac_hlld_blend_e00025_t2 (eps = 0.0025 to
    t = 2), wall_ac_hlld_blend_n128 (128 cells per wavelength)"""
    name = f'{run.setup}_{run.angle}_{run.scheme}' if not run.pair else f'{run.setup}_pair_{run.pair}'
    if run.pair in WAVES:
        name = f'{run.setup}_{run.pair}_alone'
    if run.theta != SHOCK['theta_bn']:
        name += f'_th{run.theta:g}'.replace('.', '')
    if run.mach != SHOCK['mach_a']:
        name += f'_m{run.mach:g}'.replace('.', '')
    if run.amp != 1.0e-2 and run.angle != 'flat':
        name += '_e' + np.format_float_positional(run.amp).replace('.', '')
    if run.tmax is not None and run.tmax != (KNOWN.tmax if run.pair else ANGLES[run.angle][1]):
        name += f'_t{run.tmax:g}'.replace('.', '')
    if run.cells != 64:
        name += f'_n{run.cells}'
    return name


def pilot_box(setup, angle, u2):
    """The pilot's box for the angle, length and shock position: the shock
    0.28 from the inflow at the angle's time_max, room behind it, whole
    blocks"""
    x0 = 0.28 + u2 * ANGLES[angle][1]    # the shock moves u2 t toward the inflow
    if setup == 'wall':
        # room before the wall: the fast wave the wall reflects at 53 degrees
        # must not reach the shock's surroundings by time_max
        lx = x0 + (0.35 if angle == 'a53' else 0.15)
    else:
        lx = x0 + 0.08 + 0.3             # and the sponge layer
    return 32 * math.ceil(lx / DX / 32) * DX, x0


def long_box(angle, tmax, u2):
    """A wall box for a run to tmax, length and shock position: the shock as
    far from the wall as in the pilot's box and at least INFLOW_GAP from the
    inflow at tmax, whole blocks"""
    lx, x0 = pilot_box('wall', angle, u2)
    gap = lx - x0
    lx = 32 * math.ceil((u2 * tmax + gap + INFLOW_GAP) / DX / 32) * DX
    return lx, lx - gap


def far_box(gap, tmax, u2, cells):
    """A wall box for a run to tmax with the wall gap behind the shock at t = 0,
    length and shock position"""
    n = 32 * max(1, 64 // cells)            # whole blocks at the run's resolution
    lx = n * math.ceil((u2 * tmax + gap + INFLOW_GAP) / DX / n) * DX
    return lx, lx - gap


def clear_gap(sol, tmax):
    """How far from the shock the wall must be at t = 0 for none of the fast
    waves the shock sends back from it to return by tmax. A free ripple needs
    that: it sheds most of its amplitude at once, and the wall's echo of that
    rings the shock again."""
    _, cf2, _ = sw.fast_slow_speeds(sol.rho2, sol.p2, np.array([sol.bx, sol.by2, 0.0]),
                                    sol.gamma, np.array([1.0, 0.0, 0.0]))
    return 0.5 * (math.sqrt(cf2) - sol.u2) * tmax


def pair_waves(run, k):
    """The waves of a run with a pair, [(wave_k, wave_amp, title)]: each at the critical angle of its direction, those that run
    as the long one does along its k"""
    out = []
    for name, amp in PAIRS.get(run.pair, ((run.pair, 1.0e-3),)):
        azimuth, size = WAVES[name]
        kv = [size * v for v in k]
        if azimuth:
            t = size * k[1]
            kv = [t / math.tan(math.radians(sw.critical_angle(shock_par(run.mach, run.theta), azimuth))),
                  *(t * v for v in sw.along(azimuth))]
        out.append((kv, amp, f'{name} {amp:g}'))
    return out


def par_text(run, theta_c, sol):
    setup, angle, scheme, amp, u2 = run.setup, run.angle, run.scheme, run.amp, sol.u2
    ang, tmax = ANGLES[angle][:2]
    tmax = tmax if run.tmax is None else run.tmax
    if angle == 'a53':
        kx, ky = 6.0, 8.0            # the wave of the wave_fast tests
    elif ang is None:
        kx, ky = 0.0, 10.0
    else:
        a = math.radians(theta_c + sum(ANGLES[angle][2:]) if ang == 'critical' else ang)
        kx, ky = 10.0 * math.cos(a), 10.0 * math.sin(a)
    ly = 1.0 / ky
    ky = -ky if run.azimuth == 180 else ky
    ny = (80 if angle == 'a53' else 64) * run.cells // 64
    if run.box == 'long':
        if setup != 'wall':
            raise ValueError('long boxes are for the wall setup')
        lx, x0 = long_box(angle, tmax, u2)
    elif run.box in ('clear', 'far'):
        lx, x0 = far_box(clear_gap(sol, tmax) + 0.02 if run.box == 'clear' else WALL_GAP, tmax, u2, run.cells)
    else:
        lx, x0 = pilot_box(setup, angle, u2)
    if setup == 'wall':
        usr_extra = f"   check_rh = {'T' if angle == 'flat' else 'F'}\n"
        bmax = "'symm','asymm','asymm','asymm','symm','symm','symm','symm'"
        mhd_extra = ''
    else:
        sponge = 0.3
        # -u2, rounded toward zero: the downstream at rest along x
        speed = -math.floor(u2 * 1e12) / 1e12
        usr_extra = (f"   shock_speed  = {speed:.12f}d0   ! -u2: the downstream at rest along x\n"
                     f"   sponge_width = {sponge:.4f}d0\n"
                     "   sponge_efolds = 2.0d0\n"
                     "   check_rh = F\n")
        bmax = "8*'cont'"
        mhd_extra = '   mhd_source_usr = T\n'
    nx = round(lx / DX) * run.cells // 64
    nz, lz, block = NZ, f'{NZ * 0.1 / run.cells:.10f}', (16, NZ)
    waves = pair_waves(run, (kx, ky, 0.0)) if run.pair else [((kx, ky, 0.0), amp, None)]
    if any(k[2] for k, *_ in waves):        # one wavelength along z too
        nz, lz, block = ny, f'{ly:.16f}', (min(32, ny // 2),) * 2
    elif run.pair in WAVES:
        ly = 1.0 / abs(waves[0][0][1])
        ny = 6 * round(ly * ky / 6 * ny)                        # three blocks
        block = ny // 3, NZ
    elif run.pair:
        ny, ly = 2 * ny, 2 * ly
    nblocks = nx // 32 * (ny // block[0]) * (nz // block[1])
    shock = ''.join(f'   {k:<8s} = {v!r}d0\n' for k, v in dict(SHOCK, mach_a=run.mach, theta_bn=run.theta).items())
    if ang is None:
        title = f'free ripple, slope {amp:g}' if amp else 'no wave'
        usr_extra += (f'   ripple_amp = {amp / (2 * math.pi * ky):.10e}\n' if amp else '') + f'   ripple_k  = {ky:.16f}d0\n'
    else:
        title = f'angle of incidence {math.degrees(math.atan2(abs(ky), kx)):.6f} deg'
        title += ', azimuth 180' if run.azimuth == 180 else ''
        if run.pair:
            title = ('two waves, ' if len(waves) > 1 else 'alone, ') + ' and '.join(name for *_, name in waves)
        vector = [f'{k[0]:.16f}d0, {k[1]:.16f}d0, ' + (f'{k[2]:.16f}d0' if k[2] else '0.0d0') for k, *_ in waves]
        usr_extra += ('   wave_mode = ' + ', '.join(["'fast'"] * len(waves)) + '\n'
                      '   wave_amp  = ' + ', '.join(f'{a:.4e}' for _, a, _ in waves) + '\n'
                      '   wave_k    = ' + (',\n' + 15 * ' ').join(vector) + '\n')
    if run.front_dt > 0:
        usr_extra += f'   front_dt  = {run.front_dt}d0\n'
    return f"""\
 ! shock-wave pilot: {setup}, {title}, {scheme}
 &usr_list
{shock}   x_shock0 = {x0:.6f}d0
{usr_extra} /

 &filelist
   base_filename    = '{name_of(run)}'
   autoconvert      = F
 /

 &savelist
   itsave(1,1)      = 0
   itsave(1,2)      = 0
   dtsave_log       = 0.025d0
   dtsave_dat       = {run.dtsave}d0
 /

 &stoplist
   time_max         = {tmax}d0
 /

 &methodlist
   time_stepper     = 'threestep'
   flux_scheme      = 20*'{scheme}'
   limiter          = 20*'vanleer'
   phys             = 'mhd'
 /

 &boundlist
   specialboundary   = T
   typeboundary_min1 = 8*'special'
   typeboundary_max1 = {bmax}
   typeboundary_min2 = 8*'periodic'
   typeboundary_max2 = 8*'periodic'
   typeboundary_min3 = 8*'periodic'
   typeboundary_max3 = 8*'periodic'
 /

 &meshlist
   max_blocks         = {max(96, math.ceil(nblocks / 2))}
   refine_max_level   = 1
   block_nx1          = 32
   block_nx2          = {block[0]}
   block_nx3          = {block[1]}
   domain_nx1         = {nx}
   domain_nx2         = {ny}
   domain_nx3         = {nz}
   xprobmin1          = 0.0d0
   xprobmax1          = {lx:.10f}d0
   xprobmin2          = 0.0d0
   xprobmax2          = {ly:.16f}d0
   xprobmin3          = 0.0d0
   xprobmax3          = {lz}d0
 /

 &paramlist
   courantpar       = {run.courant}d0
 /

 &mhd_list
   mhd_gamma = {GAMMA!r}d0
{mhd_extra} /
"""


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('runs', nargs='*', help="runs to write (default: the pilot's)")
    ap.add_argument('--scan', action='store_true', help="the scan's runs by default instead")
    ap.add_argument('--off', action='store_true', help='the runs off the critical angle instead')
    ap.add_argument('--emit', action='store_true', help='the runs on the emitting shock and its control instead')
    ap.add_argument('--flat', action='store_true', help="the local checks of the fourth wICE batch instead")
    ap.add_argument('--pair', action='store_true', help='the runs with two waves instead')
    ap.add_argument('--out', default=OUTDIR, help='where (default: %(default)s)')
    ap.add_argument('--list', action='store_true', help='only print the run names')
    args = ap.parse_args()
    runs = {name_of(r): r for r in RUNS + SCAN + OFF + CHECKS + EMIT + EMIT_TREND + EMIT_REF + FLAT + [KNOWN] + PAIR + [LONE]}
    names = args.runs or [name_of(r) for r in (SCAN if args.scan else OFF if args.off else EMIT + EMIT_TREND
                                               if args.emit else FLAT + [KNOWN] if args.flat else PAIR if args.pair else RUNS)]
    unknown = [n for n in names if n not in runs]
    if unknown:
        raise SystemExit(f'unknown runs {unknown}; the runs are {list(runs)}')
    if args.list:
        print('\n'.join(names))
        return
    theta_c = {}
    for name in names:
        run = runs[name]
        par = shock_par(run.mach, run.theta)
        if ANGLES[run.angle][0] == 'critical' and (run.mach, run.theta) not in theta_c:
            theta_c[run.mach, run.theta] = sw.critical_angle(par)
        os.makedirs(os.path.join(args.out, name), exist_ok=True)
        with open(os.path.join(args.out, name, 'run.par'), 'w') as f:
            f.write(par_text(run, theta_c.get((run.mach, run.theta)), ShockSolution(par)))
        print(name)


if __name__ == '__main__':
    main()
