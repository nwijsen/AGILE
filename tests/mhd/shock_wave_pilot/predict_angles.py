"""The prediction for the sixth batch (wice6/, make_wice6.py), made before its
runs: the share of the weak wave against its azimuth, by the model of
angles.py, for the run and for the control with all amplitudes divided by 30,
and between the azimuths of the run. Beside it the estimate from the mismatch
of the waves, the ripple of the weak wave along the strong one for other
phases, and what the longer cells along z should do to the control.

There is no rule to pass or fail: the runs are held against these numbers.

    python predict_angles.py [--workers N]   # wice6/predictions.txt and .json, read-only
    python predict_angles.py --draft FILE    # the same to FILE.txt, .json

It stops if its files, or the runs, exist.
"""
import argparse
import datetime
import hashlib
import json
import math
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import angles as a
import ceiling as c
import make_wice6 as mw
import pairs
from ceiling import OUTDIR, POWER, sw
from make_wice import shock_par
from predict_pairs import plain

PATH = os.path.join(mw.DEST, 'predictions')
RUN, WEAK = mw.RUNS
BETWEEN = 2.0, 5.0, 10.0, 12.5, 18.0, 25.0, 45.0            # azimuths beside those of the run
PHASES = np.arange(0.0, 180.0, 30.0)             # another 180 degrees is the same: a shift by one wavelength of the strong wave
TIMES = [0.2, 0.4, 0.6, 0.8, 1.0, 1.1]
MADE_BY = ['predict_angles.py', 'angles.py', 'make_wice6.py', 'ceiling.py', 'pairs.py', 'make_pars.py', 'ringing.py',
           'second_order.py', 'harmonics.py', 'emission.py', 'shocklets.py', '../shock_wall/shock_waves.py', '../shock_wall/shock_rh.py']


def par_of(name):
    return os.path.join(mw.DEST, f'{name}.par')


def wave_at(azimuth):
    """The wave vector (radians) of a weak wave at the azimuth, with the k_y of the run's"""
    ky = 2 * math.pi * mw.waves()[1][0][1]
    kz = ky * math.tan(math.radians(azimuth))
    theta = sw.critical_angle(shock_par(mw.RUN.mach, mw.RUN.theta), azimuth)
    return [math.hypot(ky, kz) / math.tan(math.radians(theta)), ky, kz]


def grid(n):
    """The weak wave n in the control: the slope of the linear theory with the damping that cells of these sizes along x, y
    and z give, over that with the damping of cells as long along z as along y, on which the shares are based. The damping
    goes as sum_d k_d^(1 + POWER) dx_d^POWER, one wave speed for all directions"""
    par = par_of(WEAK)
    sol, wave, inter = sw.from_files([par], n=n)
    mesh = sw.read_par([par])['meshlist']
    dx = np.array([mesh[f'xprobmax{d}'] / mesh[f'domain_nx{d}'] for d in (1, 2, 3)])
    k = np.abs(c.h.trapped_mode(inter)[0])
    terms = lambda dx: np.sum(k**(1 + POWER) * dx**POWER)       # noqa: E731
    more = terms(dx) / terms(np.array([dx[0], dx[1], dx[1]]))
    nu, t = c.damping(inter, 64), np.arange(0, 1.2001, 0.0025)
    slope = [pairs.mean(t, c.smooth(t, np.abs(pairs.linear(inter, t, np.ones(len(t)), v)), 4 * math.pi / abs(inter.omega_n)))
             for v in (nu, more * nu)]
    return nu, more, slope[1] / slope[0]


def estimate():
    """per weak wave of the run: the mismatch delta t_1 with the strong wave; and t_1"""
    par = par_of(RUN)
    sol, _, strong = sw.from_files([par], n=0)
    t1 = c.rule(os.path.join(OUTDIR, pairs.ALONE, 'run.par'), 1.2)['t1']
    wc = lambda kt: sw.critical_frequency(sw.Front(sol, kt))    # noqa: E731
    out = []
    for n in range(1, mw.NWEAK + 1):
        kt = sw.from_files([par], n=n)[2].kt
        out.append((wc(strong.kt) + wc(kt) - wc(np.add(strong.kt, kt))) * t1)
    return out, t1, t1 * abs(strong.omega_n) / (2 * math.pi)


def half(azimuth, share):
    """The azimuth at which the share is halfway between that at 0 and 1"""
    level = 0.5 * (share[0] + 1)
    i = next(i for i in range(1, len(share)) if share[i] >= level)
    return azimuth[i - 1] + (level - share[i - 1]) / (share[i] - share[i - 1]) * (azimuth[i] - azimuth[i - 1])


def text_of(workers):
    jobs = {(name, own, n): (par_of(name), 64, own, n, None, None) for name in (RUN, WEAK) for own in (False, True)
            for n in range(1, mw.NWEAK + 1)}
    jobs |= {('between', own, v): (par_of(RUN), 64, own, 1, wave_at(v), None) for own in (False, True) for v in BETWEEN}
    jobs |= {('phase', own, 90): (par_of(RUN), 64, own, 1, None, 90.0) for own in (False, True)}
    with ProcessPoolExecutor(workers) as ex:
        res = dict(zip(jobs, ex.map(a.one, jobs.values())))
        cells = list(ex.map(grid, range(1, mw.NWEAK + 1)))
    delta, t1, periods = estimate()
    out = ['The share of a weak critical wave beside a strong one against the azimuth between them (wice6/,',
           f'shock_wave_pilot/README.md, "All angles at once"), made before the runs: {datetime.datetime.now():%Y-%m-%d %H:%M}', '',
           'theta_Bn = 45, M_A = 3. Strong wave: eps 0.01, along y. Weak waves: eps 3e-4, 1.5 times its k_y. The control has all',
           f'amplitudes divided by 30. Share: the mean slope |k_t| |zeta| over t = {a.SPAN[0]} to {a.SPAN[1]} over that of the linear theory for what',
           'arrives, with the scheme\'s damping. No rule to pass: deviations will be given as numbers.', '', 'SHA-1 of what made this:']
    for q in MADE_BY + [f'wice6/{n}.par' for n in (RUN, WEAK)]:
        with open(os.path.join(mw.HERE, q), 'rb') as g:
            out.append(f'   {hashlib.sha1(g.read()).hexdigest()}  {q}')
    out += ['', 'THE SHARE AGAINST THE AZIMUTH', '',
            'trapped: the strong trapped wave couples the weak one to its partners behind the front; own: and the front\'s quadratic',
            f'terms do. delta t_1: the mismatch of the two waves times t_1 = {t1:.3f} ({periods:.1f} periods), when the strong wave breaks. cells z:',
            'what the longer cells along z should leave of the ripple in both runs, by the size of the damping (not in the shares).', '',
            f'   {"azimuth":<9s} {"delta t_1":<10s} {"arrives":<9s} {"linear":<8s} {"slope, trapped/own":<20s} {"share, trapped/own":<20s} '
            f'{"control, trapped/own":<22s} cells z']
    for n in range(1, mw.NWEAK + 1):
        x, y, u, v = (res[name, own, n] for name in (RUN, WEAK) for own in (False, True))
        out.append(f"   {x['azimuth']:<9.1f} {abs(delta[n - 1]):<10.2f} {x['arrives']:<9.2f} {x['linear']:<8.2f} {x['slope']:.2f} / {y['slope']:<13.2f}"
                   f" {x['share']:.2f} / {y['share']:<13.2f} {u['share']:.2f} / {v['share']:<15.2f} {cells[n - 1][2]:.2f}")
    out += ['', 'Between them, and beyond:', '']
    for v in BETWEEN:
        x, y = (res['between', own, v] for own in (False, True))
        out.append(f"   {v:<9.1f} {'':<10s} {x['arrives']:<9.2f} {x['linear']:<8.2f} {x['slope']:.2f} / {y['slope']:<13.2f} {x['share']:.2f} / {y['share']:.2f}")
    curve, width = {}, {}
    for own in (False, True):
        pts = sorted([(res[RUN, own, n]['azimuth'], res[RUN, own, n]['share']) for n in range(1, mw.NWEAK + 1)]
                     + [(v, res['between', own, v]['share']) for v in BETWEEN])
        curve[own] = pts
        width[own] = half(*zip(*pts)), half(*zip(*[p for p in pts if p[0] == 0 or any(
            abs(p[0] - res[RUN, own, n]['azimuth']) < 1e-9 for n in range(1, mw.NWEAK + 1))]))
    limit = float(np.interp(1, np.abs(delta), [res[RUN, False, n]['azimuth'] for n in range(1, mw.NWEAK + 1)]))
    out += ['', 'THE WIDTH: the azimuth at which the share is halfway between that at 0 and 1', '',
            f'   by the model        {width[False][0]:.1f} degrees (trapped), {width[True][0]:.1f} (own); {width[False][1]:.1f} and {width[True][1]:.1f} from the '
            'six azimuths of the run alone',
            f'   by |delta| t_1 = 1   {limit:.1f} degrees', '']
    out += ['THE PHASES. All waves have phase 0 at x = y = z = 0 and t = 0: a choice. For a weak wave along the strong one its phase',
            'counts, for any other direction it is only a shift along z, and what the azimuth 0 has for one phase the other azimuths',
            'have all together. The shares at azimuth 0 are:', '']
    phases = {}
    for own in (False, True):
        x, y = res[RUN, own, 1], res['phase', own, 90]
        m = (x['t'] >= a.SPAN[0] - 1e-9) & (x['t'] <= a.SPAN[1] + 1e-9)
        phases[own] = [float(blend(x, y, v)[m].mean() / x['linear']) for v in PHASES]
        out.append(f"   {'own' if own else 'trapped':<9s} phase 0 to 150 degrees by 30: " + ' '.join(f'{v:.2f}' for v in phases[own])
                   + f'; mean {np.mean(phases[own]):.2f}')
    out += ['', 'IN TIME, the slope over the own eps (trapped / own):', '', f'   {"t":<34s}' + ''.join(f'{v:>14.1f}' for v in TIMES)]
    for name in (RUN, WEAK):
        for n in range(1, mw.NWEAK + 1):
            x, y = (res[name, own, n] for own in (False, True))
            at = lambda k: np.interp(TIMES, k['t'], k['curve'])         # noqa: E731
            out.append(f"   {name:<21s} {x['azimuth']:4.1f}, run    " + ''.join(f'{p:7.2f} /{q:5.2f}' for p, q in zip(at(x), at(y))))
            out.append(f"   {'':<21s}       linear " + ''.join(f'{p:14.2f}' for p in np.interp(TIMES, x['t'], x['line'])))
    out += ['', 'HOW FAR THE MODEL CAN BE TRUSTED, from the runs with two waves (python angles.py --check): the share of the weak wave',
            'is 0.42 / 0.33 for run a at 64 cells, which has 0.37, and 0.35 / 0.28 at 128, which has 0.34; at 90 degrees 1.00 / 1.01',
            'against 0.96 (64 cells), at 180 degrees 1.00 / 1.00 against 1.02 (128 cells). The reversed wave alone has 1.07 at 64',
            'cells: a captured front answers too strongly to a short wave, and the control should show that too.',
            'The front\'s own terms are those of waves near their cut-off, so partners further from it than half its frequency have',
            'no part in them. Not in the model: terms of second order in the strong wave but for its harmonics, how the limiter damps',
            'a weak wave on top of a strong one, and the longer cells along z.']
    num = dict(azimuth=[res[RUN, False, n]['azimuth'] for n in range(1, mw.NWEAK + 1)], delta_t1=delta, t1=t1, limit=limit,
               width=dict(trapped=width[False], own=width[True]), phases=dict(at=PHASES, trapped=phases[False], own=phases[True]),
               curve=dict(trapped=curve[False], own=curve[True]), cells=[dict(nu=q[0], more=q[1], ripple=q[2]) for q in cells],
               runs={name: [{('own' if own else 'trapped'): {k: res[name, own, n][k][::4] if k in ('t', 'curve', 'line') else res[name, own, n][k]
                                                              for k in ('arrives', 'linear', 'slope', 'share', 't', 'curve', 'line')}
                             for own in (False, True)} for n in range(1, mw.NWEAK + 1)] for name in (RUN, WEAK)})
    return out, num


def blend(x, y, phase):
    """The slope at azimuth 0 for a phase of the weak wave, from those (one) at 0 and 90 degrees: the model is linear over
    the reals in the weak wave"""
    p = math.radians(phase)
    z = math.cos(p) * x['full'] + math.sin(p) * y['full']
    return c.smooth(x['t'], np.abs(z) * x['kt'], 2 * x['period'])


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--workers', type=int, default=2)
    ap.add_argument('--draft', help='write to this instead, and do not insist on being first')
    args = ap.parse_args()
    path = args.draft or PATH
    if not args.draft:
        have = [q for q in (PATH + '.txt', PATH + '.json') if os.path.exists(q)]
        have += [n for n in mw.RUNS if os.path.exists(os.path.join(OUTDIR, n))]
        if have:
            raise SystemExit(f'not a prediction any more: {have} exist')
    out, num = text_of(args.workers)
    num = plain(num)
    print('\n'.join(out), flush=True)
    with open(path + '.json', 'w') as g:
        json.dump(num, g)
        g.write('\n')
    with open(path + '.json', 'rb') as g:
        out += ['', f'The numbers: {os.path.basename(path)}.json, SHA-1 {hashlib.sha1(g.read()).hexdigest()}']
    with open(path + '.txt', 'w') as g:
        g.write('\n'.join(out) + '\n')
    for q in (path + '.txt', path + '.json'):
        if not args.draft:
            os.chmod(q, 0o444)
        with open(q, 'rb') as g:
            print(f'wrote {q}, SHA-1 {hashlib.sha1(g.read()).hexdigest()}')


if __name__ == '__main__':
    main()
