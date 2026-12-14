"""Par files of the wave-damping study (README.md): one fast wave in a
uniform plasma in a periodic box, to t = 2, at 32, 64 and 128 cells per
wavelength.

The plasma is the upstream or the downstream state of the theta_Bn = 45,
M_A = 3 shock as shock_frame has them with shock_speed = -u2, moving across
the grid as there. The wave is the one the shock runs use at the critical
angle theta_c: wavelength 0.1, k at theta_c to x in the x-y plane, eps =
wave_amp = 0.01. The grid is theirs: one wavelength of k_y across y in N
cells, dx and dz within 0.5% of lambda/N, and the box one wavelength of k_x
long. courantpar is set so that the time step is the shock run's at that
resolution, which the faster of the two states sets there.

    python make_pars.py [--out DIR] [RUN ...]

writes DIR/<run>/run.par for the runs named (default: all) and prints their
names; --list only prints them. The runs:

  up_nN, down_nN        the upstream / downstream state, N = 32, 64, 128
  up_nN_e00001, ...     the same with eps = 1e-4: the scheme alone
  up_n32_e0001, ...     the same with eps = 1e-3, at N = 32
  up_n32_rest, ...      eps = 0.01 at rest on the grid (what the flow adds)
  trans_nN[_e00001]     the downstream state with the fast wave the shock
                        transmits at theta_c (its k_x from shock_waves.py),
                        N = 32, 64
"""

import argparse
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'shock_wall'))
import shock_waves as sw  # noqa: E402
from shock_rh import ShockSolution  # noqa: E402

OUTDIR = os.path.join(HERE, '..', 'output', 'wave_damping')
SHOCK = dict(n_up=5.0, t_up=1.0e5, b_up=5.0, l_unit=1.0e4, theta_bn=45.0, mach_a=3.0)
GAMMA = 1.6666666666666667
LAMBDA = 0.1                     # incident wavelength
EPS = 1.0e-2
TMAX = 2.0
NZ = 4
COURANT = 0.5                    # the shock runs'
# eps = 0.01 breaks (steepens into a shock) after 0.45-0.8; 1e-4 only after
# 45-80, so to t = 2 it sees the scheme alone; 1e-3 is in between
EPS_MID, EPS_LIN = 1.0e-3, 1.0e-4
LIN, MID = '_e00001', '_e0001'
RUNS = {                         # name: (state, wave, N, eps, at rest), cheapest first
    **{f'{s}_n32{e}': (s, 'theta_c', 32, eps, False)
       for e, eps in (('', EPS), (LIN, EPS_LIN), (MID, EPS_MID)) for s in ('up', 'down')},
    **{f'{s}_n32_rest': (s, 'theta_c', 32, EPS, True) for s in ('up', 'down')},
    **{f'trans_n{n}{e}': ('down', 'transmitted', n, eps, False)
       for n in (32, 64) for e, eps in (('', EPS), (LIN, EPS_LIN))},
    **{f'{s}_n64{e}': (s, 'theta_c', 64, eps, False)
       for e, eps in (('', EPS), (LIN, EPS_LIN)) for s in ('up', 'down')},
    **{f'{s}_n128{e}': (s, 'theta_c', 128, eps, False)
       for e, eps in ((LIN, EPS_LIN), ('', EPS)) for s in ('up', 'down')},
}


def shock():
    """The shock in shock_frame's frame with shock_speed = -u2 (rounded
    toward zero, as the pilot), the critical angle and the wave vectors
    (rad per unit length) of the incident fast wave there and of the fast
    wave the shock transmits"""
    par = {'usr_list': dict(SHOCK), 'mhd_list': {'mhd_gamma': GAMMA}}
    speed = -math.floor(ShockSolution(par).u2 * 1e12) / 1e12
    par['usr_list']['shock_speed'] = speed
    sol = ShockSolution(par, frame='shock')
    theta_c = sw.critical_angle(par)
    a = math.radians(theta_c)
    k_inc = (2 * math.pi / LAMBDA * math.cos(a), 2 * math.pi / LAMBDA * math.sin(a))
    usr = dict(par['usr_list'], wave_mode='fast', wave_dir=1,
               wave_k=[k_inc[0] / (2 * math.pi), k_inc[1] / (2 * math.pi), 0.0])
    inter = sw.Interaction(sol, sw.IncidentWave(sol, dict(par, usr_list=usr)))
    m, _ = sw.families(inter)['fast']
    k_trans = inter.modes[m]['kx'].real, k_inc[1]
    return sol, theta_c, k_inc, k_trans


def fast_speed(q, n):
    """|v.n| + the fast speed along unit vector n: the signal speed the time
    step uses along that axis"""
    _, cf2, _ = sw.fast_slow_speeds(q[0], q[4], q[5:8], GAMMA, n)
    return abs(q[1:4] @ n) + math.sqrt(cf2)


def courant_sum(q, h):
    """sum_d c_d/dx_d, AGILE's time step being courantpar over it"""
    return sum(fast_speed(q, e) / h[d] for d, e in
               enumerate(([1.0, 0, 0], [0, 1.0, 0], [0, 0, 1.0])))


def axis(length, h, bmin=8, bmax=64):
    """(cells, block size) along an axis of the given length for a spacing
    near h: the even number of cells closest to length/h that an even
    block size in [bmin, bmax] divides, and the largest such block"""
    target = length / h
    for n in sorted(range(2, int(2 * target) + 4, 2), key=lambda n: abs(n - target)):
        blocks = [b for b in range(bmax, bmin - 1, -2) if n % b == 0]
        if blocks:
            return n, blocks[0]
    raise ValueError(f'no grid for length {length}, spacing {h}')


def fort(v):
    return f'{v:.17e}'.replace('e', 'd')


def par_text(name, sol, k_inc, k_trans):
    state, wave, n, eps, rest = RUNS[name]
    q0 = np.array(sol.upstream() if state == 'up' else sol.downstream(), dtype=float)
    if rest:
        q0[1:4] = 0.0
    kx, ky = k_inc if wave == 'theta_c' else k_trans
    kvec = np.array([kx, ky, 0.0])
    _, r = sw.eigenmode(q0[0], q0[4], q0[5:8], GAMMA, kvec, 'fast', 1)
    dq = eps * r
    # the grid: N cells over a wavelength of k_y, the box a wavelength of k_x
    lx, ly = 2 * math.pi / abs(kx), 2 * math.pi / ky
    h = LAMBDA / n
    nx, bx = axis(lx, h)
    ny, by = n, min(n, 32)
    hx, hy = lx / nx, ly / ny
    # the shock run's time step at this resolution: dx = dz = lambda/N and
    # dy = (2 pi/k_y)/N (the incident wave's k_y), the faster state's
    hs = (h, 2 * math.pi / k_inc[1] / n, h)
    dt = COURANT / max(courant_sum(sol.upstream(), hs), courant_sum(sol.downstream(), hs))
    courant = dt * courant_sum(q0, (hx, hy, h))
    nblocks = (nx // bx) * (ny // by)
    return f"""\
 ! wave damping: the {'upstream' if state == 'up' else 'downstream'} state{' at rest' if rest else ''}, the fast wave {'at theta_c' if wave == 'theta_c' else 'transmitted at theta_c'}, {n} cells per wavelength
 ! (lambda/dx = {2 * math.pi / math.hypot(kx, ky) / hx:.3f}, lambda_y/dy = {ny}), eps = {eps:g}; dt = {dt:.6e}
 &usr_list
   q0         = {', '.join(fort(v) for v in q0)}
   dq         = {', '.join(fort(v) for v in dq)}
   wave_k     = {fort(kx / (2 * math.pi))}, {fort(ky / (2 * math.pi))}, 0.0d0
   fourier_dt = 0.01d0
 /

 &filelist
   base_filename    = '{name}'
   autoconvert      = F
 /

 &savelist
   itsave(1,1)      = 0
   itsave(1,2)      = 0
   dtsave_log       = 0.1d0
   dtsave_dat       = {TMAX}d0
 /

 &stoplist
   time_max         = {TMAX}d0
 /

 &methodlist
   time_stepper     = 'threestep'
   flux_scheme      = 20*'hlld_blend'
   limiter          = 20*'vanleer'
   phys             = 'mhd'
 /

 &boundlist
   typeboundary_min1 = 8*'periodic'
   typeboundary_max1 = 8*'periodic'
   typeboundary_min2 = 8*'periodic'
   typeboundary_max2 = 8*'periodic'
   typeboundary_min3 = 8*'periodic'
   typeboundary_max3 = 8*'periodic'
 /

 &meshlist
   max_blocks         = {max(16, nblocks)}
   refine_max_level   = 1
   block_nx1          = {bx}
   block_nx2          = {by}
   block_nx3          = {NZ}
   domain_nx1         = {nx}
   domain_nx2         = {ny}
   domain_nx3         = {NZ}
   xprobmin1          = 0.0d0
   xprobmax1          = {fort(lx)}
   xprobmin2          = 0.0d0
   xprobmax2          = {fort(ly)}
   xprobmin3          = 0.0d0
   xprobmax3          = {fort(NZ * h)}
 /

 &paramlist
   courantpar       = {fort(courant)}
 /

 &mhd_list
   mhd_gamma = {GAMMA!r}d0
 /
"""


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('runs', nargs='*', help='runs to write (default: all)')
    ap.add_argument('--out', default=OUTDIR, help='where (default: %(default)s)')
    ap.add_argument('--list', action='store_true', help='only print the run names')
    args = ap.parse_args()
    names = args.runs or list(RUNS)
    unknown = [n for n in names if n not in RUNS]
    if unknown:
        raise SystemExit(f'unknown runs {unknown}; the runs are {list(RUNS)}')
    if args.list:
        print('\n'.join(names))
        return
    sol, theta_c, k_inc, k_trans = shock()
    for name in names:
        os.makedirs(os.path.join(args.out, name), exist_ok=True)
        with open(os.path.join(args.out, name, 'run.par'), 'w') as f:
            f.write(par_text(name, sol, k_inc, k_trans))
        print(name)


if __name__ == '__main__':
    main()
