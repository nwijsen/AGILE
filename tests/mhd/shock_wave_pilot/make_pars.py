"""Par files of the shock-wave pilot (README.md).

A fast wave (eps = 0.01) into the theta_Bn = 45, M_A = 3 shock at three
angles of incidence, 53.13 degrees, 75 degrees and the critical angle
theta_c where the transmitted fast wave turns evanescent, in shock_wall
(reflecting wall) and in shock_frame with shock_speed = -u2; pure HLLD at 75
degrees; and at theta_c pure HLLD and eps = 0.0025. The incident wavelength
is 0.1 at 64 cells per wavelength, and the periodic y extent holds one
wavelength of k_y. The wave fills the upstream at t = 0, so the shock is hit
from the start.

    python make_pars.py [--out DIR] [RUN ...]

writes DIR/<run>/run.par for the runs named (default: all) and prints their
names; --list only prints them.
"""

import argparse
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'shock_wall'))
import shock_waves as sw  # noqa: E402
from shock_rh import ShockSolution  # noqa: E402

OUTDIR = os.path.join(HERE, '..', 'output', 'shock_wave_pilot')
SHOCK = dict(n_up=5.0, t_up=1.0e5, b_up=5.0, l_unit=1.0e4, theta_bn=45.0, mach_a=3.0)
GAMMA = 1.6666666666666667
DX = 0.1 / 64
NZ = 4
ANGLES = {                       # name: (angle of incidence in degrees, time_max)
    'a53': (math.degrees(math.atan2(8.0, 6.0)), 0.4),
    'a75': (75.0, 0.4),
    'ac': ('critical', 1.0),
}
RUNS = [                         # setup, angle, flux scheme, wave_amp
    ('wall', 'a53', 'hlld_blend', 1.0e-2), ('frame', 'a53', 'hlld_blend', 1.0e-2),
    ('wall', 'a75', 'hlld_blend', 1.0e-2), ('frame', 'a75', 'hlld_blend', 1.0e-2),
    ('wall', 'a75', 'hlld', 1.0e-2),
    ('wall', 'ac', 'hlld_blend', 1.0e-2), ('frame', 'ac', 'hlld_blend', 1.0e-2),
    ('wall', 'ac', 'hlld', 1.0e-2), ('wall', 'ac', 'hlld_blend', 2.5e-3),
]


def shock_par():
    return {'usr_list': dict(SHOCK), 'mhd_list': {'mhd_gamma': GAMMA}}


def name_of(setup, angle, scheme, amp):
    return f'{setup}_{angle}_{scheme}' + ('' if amp == 1.0e-2 else
                                          f'_e{amp:g}'.replace('.', ''))


def par_text(setup, angle, scheme, amp, theta_c, u2):
    ang, tmax = ANGLES[angle]
    if angle == 'a53':
        kx, ky = 6.0, 8.0            # the wave of the wave_fast tests
    else:
        a = math.radians(theta_c if ang == 'critical' else ang)
        kx, ky = 10.0 * math.cos(a), 10.0 * math.sin(a)
    ly = 1.0 / ky
    ny = 80 if angle == 'a53' else 64
    x0 = 0.28 + u2 * tmax            # the shock moves u2 tmax toward the inflow
    if setup == 'wall':
        # room before the wall: the fast wave the wall reflects at 53 degrees
        # must not reach the shock's surroundings by tmax
        lx = x0 + (0.35 if angle == 'a53' else 0.15)
        usr_extra = "   check_rh = F\n"
        bmax = "'symm','asymm','asymm','asymm','symm','symm','symm','symm'"
        mhd_extra = ''
    else:
        sponge = 0.3
        lx = x0 + 0.08 + sponge
        # -u2, rounded toward zero: the downstream at rest along x
        speed = -math.floor(u2 * 1e12) / 1e12
        usr_extra = (f"   shock_speed  = {speed:.12f}d0   ! -u2: the downstream at rest along x\n"
                     f"   sponge_width = {sponge:.4f}d0\n"
                     "   sponge_efolds = 2.0d0\n"
                     "   check_rh = F\n")
        bmax = "8*'cont'"
        mhd_extra = '   mhd_source_usr = T\n'
    nx = 32 * math.ceil(lx / DX / 32)
    lx = nx * DX
    shock = ''.join(f'   {k:<8s} = {v!r}d0\n' for k, v in SHOCK.items())
    return f"""\
 ! shock-wave pilot: {setup}, angle of incidence {math.degrees(math.atan2(ky, kx)):.6f} deg, {scheme}
 &usr_list
{shock}   x_shock0 = {x0:.6f}d0
{usr_extra}   wave_mode = 'fast'
   wave_amp  = {amp:.4e}
   wave_k    = {kx:.16f}d0, {ky:.16f}d0, 0.0d0
 /

 &filelist
   base_filename    = '{name_of(setup, angle, scheme, amp)}'
   autoconvert      = F
 /

 &savelist
   itsave(1,1)      = 0
   itsave(1,2)      = 0
   dtsave_log       = 0.025d0
   dtsave_dat       = 0.025d0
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
   max_blocks         = 96
   refine_max_level   = 1
   block_nx1          = 32
   block_nx2          = 16
   block_nx3          = {NZ}
   domain_nx1         = {nx}
   domain_nx2         = {ny}
   domain_nx3         = {NZ}
   xprobmin1          = 0.0d0
   xprobmax1          = {lx:.10f}d0
   xprobmin2          = 0.0d0
   xprobmax2          = {ly:.16f}d0
   xprobmin3          = 0.0d0
   xprobmax3          = {NZ * DX:.10f}d0
 /

 &paramlist
   courantpar       = 0.5d0
 /

 &mhd_list
   mhd_gamma = {GAMMA!r}d0
{mhd_extra} /
"""


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('runs', nargs='*', help='runs to write (default: all)')
    ap.add_argument('--out', default=OUTDIR, help='where (default: %(default)s)')
    ap.add_argument('--list', action='store_true', help='only print the run names')
    args = ap.parse_args()
    runs = {name_of(*r): r for r in RUNS}
    names = args.runs or list(runs)
    unknown = [n for n in names if n not in runs]
    if unknown:
        raise SystemExit(f'unknown runs {unknown}; the runs are {list(runs)}')
    if args.list:
        print('\n'.join(names))
        return
    par = shock_par()
    u2 = ShockSolution(par).u2
    theta_c = sw.critical_angle(par)
    for name in names:
        os.makedirs(os.path.join(args.out, name), exist_ok=True)
        with open(os.path.join(args.out, name, 'run.par'), 'w') as f:
            f.write(par_text(*runs[name], theta_c, u2))
        print(name)


if __name__ == '__main__':
    main()
