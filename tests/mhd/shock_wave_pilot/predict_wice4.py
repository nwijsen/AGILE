"""Predictions for the fourth batch of wICE runs (wice4/, make_wice4.py), made
before the runs. At each of its four shocks:

  rule      the largest slope k_y |zeta| of the ripple by the ceiling rule,
            what the linear theory has when the trapped wave behind the front
            breaks (RULE: the paper's numbers; ceiling.rule checks them);
  linear    the linear theory in time, with the incident wave's own
            steepening in it: what the slope follows if there is no ceiling;
  model     ceiling.py's, with the breaking of the trapped wave alone and with
            the front's own steepening: what that takes off.

With them the rule by which the runs are read (READING), the four shocks
without a wave (make_pars.FLAT), the errors of the model and of the reading on
runs that exist, and the size of what the model leaves out: the wall's echo and
the scheme's error.

    python predict_wice4.py [--workers N]   # OUTDIR/wice4_predictions.txt and .json, read-only
    python predict_wice4.py --draft FILE    # the same to FILE.txt, .json, with the runs there or not

It stops if its files, or any of the runs, exist.
"""
import argparse
import datetime
import hashlib
import json
import math
import os
import re
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import ceiling as c
import make_wice4 as mw
from ceiling import OUTDIR, sw

PATH = os.path.join(OUTDIR, 'wice4_predictions')
RULE = {'m41': 2.07, 'm475': 1.96, 'm8': 1.37, 'th80': 1.06}       # slope over eps
CONFIRMED, FAILED, FOLLOWS = 0.15, 1.3, 0.1
OTHER = [dict(nq=3), dict(nq=6), dict(near=12.0)]           # harmonics and resonances in the front's own terms (ceiling.Front)
MADE_BY = ['predict_wice4.py', 'make_wice4.py', 'ceiling.py', 'make_pars.py', 'make_wice3.py', 'make_wice.py', 'emission.py',
           'second_order.py', 'ringing.py', 'harmonics.py', 'shocklets.py', '../shock_wall/shock_waves.py',
           '../shock_wall/shock_rh.py']
READING = f"""
HOW THE RUNS ARE READ, fixed before them

The slope is k_y |zeta| over eps, zeta the k_y component of the front's displacement from its record (ceiling.read), as a
running mean over two periods of the wave. Its largest value over the run, but for the last {c.LAST} periods, is held against the
ceiling rule R. The run at 128 cells decides; its twin at 64 shows how much of the answer is resolution.

  confirmed   at a shock if the largest slope is within {100 * CONFIRMED:.0f}% of R;
  failed      if the slope follows the linear curve past {FAILED} R: it passes that value while it is within {100 * FOLLOWS:.0f}% of the curve;
  undecided   if it does neither.

    python ceiling.py RUN ...
"""


def flat(run):
    """A shock without a wave: the line on shock_wall's own check at its end, and on how far its front bends"""
    rundir = os.path.join(OUTDIR, mw.mp.name_of(run))
    with open(os.path.join(rundir, 'run.out')) as f:
        check = f.read().split('Rankine-Hugoniot check at')[1]
    cells = float(re.search(r'\(\s*([\d.]+) cells\)', check).group(1))
    off = max(float(v) for v in re.findall(r'^\s+(?:rho|v_x|v_y|p|B_x|B_y)\s+\S+\s+\S+\s+(\S+)', check, re.M))
    rec = c.Record(rundir)
    bent = max(np.abs(rec.deficit(c.CLEAR * rec.dx, m)).max() for m in (1, 2)) / rec.dx
    return (f'   theta {run.theta:g}, M_A {run.mach:<5g} the check {"passed" if "check passed" in check else "FAILED"}: '
            f'position off by {cells:.2f} cells, plateaus by {off:.0e}; the front bends by {bent:.0e} cells')


def par_of(name):
    return os.path.join(mw.DEST, f'{name}.par')


def echo(par, tmax):
    """The wall's echo: when the first of the fast wave that the switched-on front sends out is back at it, and the most that it
    adds to the slope. The wave that is back at t has run 2 WALL_GAP + u2 t through the fluid, so its group velocity gives
    its wave number, and the frequency at which it meets the front again how far that answers. All of it is taken to come
    back from the wall as a fast wave"""
    lin = c.Linear(par, tmax, steepens=False)
    front, u2, gap, q2 = c.Front(lin), lin.sol.u2, mw.mp.WALL_GAP, lin.inter.q2
    cf2 = math.sqrt(sw.fast_slow_speeds(q2[0], q2[4], q2[5:8], lin.gamma, np.array([1.0, 0, 0]))[1])
    back = 2 * gap / (cf2 - u2)
    t = np.linspace(1.003 * back, tmax, 16)
    k = np.linspace(-6e3, 6e3, 800001)
    om = lin.omega(k, 1) - u2 * k                               # where the fluid is at rest along x
    low = int(np.argmin(om))
    there = np.interp(np.interp(2 * gap / t + u2, np.gradient(om, k)[low:], k[low:]), k, om)
    k = np.interp(there, om[:low][::-1], k[:low][::-1])         # on its way back
    answer = [abs(front.answers(np.array([w * (1 + 1e-5j)]), np.zeros((0, 8)))[2][0, 0]) * lin.ky for w in lin.omega(k, 1)]
    swon = sw.SwitchOn(lin.inter, tmax)
    a = [np.linalg.norm(swon.field([v], 2 * (gap + u2 * v) + np.linspace(-0.05, 0.05, 21), 'fast')[0, :, 1:4], axis=1).max()
         / cf2 / lin.amp for v in t]
    return dict(back=back, most=float(np.max(np.array(a) * answer)))


def shock(key):
    """The numbers of one shock"""
    run = mw.SHOCKS[key]
    out = dict(rule=RULE[key], here=c.rule(par_of(f'wice_ac_{key}_n128'), run.tmax), theta_c=mw.theta_c(run.theta, run.mach))
    for cells in (128, 64):
        name = f'wice_ac_{key}_n{cells}'
        m = out[cells] = c.model(par_of(name), run.tmax, cells)
        for k in ('linear', 'breaking', 'both', 'both_second', 'breaking_second', 'both_a', 'breaking_a'):
            m[f'most_{k}'] = c.largest(m['t'], m[k], m['period'])
    out['echo'] = echo(par_of(f'wice_ac_{key}_n128'), run.tmax)
    lin = c.Linear(par_of(f'wice_ac_{key}_n128'), run.tmax, steepens=False)
    m = out[128]
    out['steepens'] = float(np.max((1 - m['linear'] / np.interp(m['t'], lin.t, lin.slope(lin.z[1])))[m['t'] > 0.1]))
    return out


def linear_error(name, cells):
    """How far the slope of a run too weak to steepen is from the linear theory while t is 0.1 to 1.2: (least, most)"""
    run = c.snapshots(name)
    lin = c.Linear(os.path.join(OUTDIR, name, 'run.par'), float(run['t'][-1]), cells, steepens=False)
    m = (run['t'] > 0.1) & (run['t'] < 1.2)
    r = run['slope'][m] / np.interp(run['t'][m], lin.t, lin.slope(lin.z[1])) - 1
    return float(r.min()), float(r.max())


def reading_error(name):
    """How far the slope read from the front's record of a run is from that of the snapshots (harmonics.py): (least, most)"""
    run, snap = c.read(os.path.join(OUTDIR, name)), c.snapshots(name)
    m = (run['t'] > 0.1) & (run['t'] < run['t'][-1] - 0.1)
    r = run['slope'][m] / np.interp(run['t'][m], snap['t'], snap['slope']) - 1
    return float(r.min()), float(r.max())


def controls(done):
    """(lines, numbers) of the model against the runs of ceiling.CONTROLS"""
    out, num = [], {}
    for name, (run, m) in done.items():
        if '_em_' in name:
            continue
        end = min(run['t'][-1], m['t'][-1])
        r, b, f = (c.largest(t[t <= end], v[t <= end], m['period'])[0] for t, v in (
            (run['t'], run['slope']), (m['t'], m['breaking']), (m['t'], m['both'])))
        num[name] = dict(run=r, breaking=b, both=f)
        out.append(f'   {name:<34s} run {r:.3f}   the trapped wave alone {b:.3f} ({100 * (b / r - 1):+.1f}%)   '
                   f"with the front's own {f:.3f} ({100 * (f / r - 1):+.1f}%)")
    # the M_A = 4 front driven at azimuth 180: what eps = 0.002 loses against 0.0001, where the scheme's error cancels
    (r1, m1), (r0, m0) = (done[f'wall_em_hlld_blend_m4_{e}'] for e in ('e0002_t14', 'e00001'))
    t = 1.3
    loss = {k: 1 - np.interp(t, a['t'], a[k]) / np.interp(t, b['t'], b[k])
            for k, a, b in (('slope', r1, r0), ('breaking', m1, m0), ('both', m1, m0))}
    num['loss'] = {k: float(v) for k, v in loss.items()}
    out.append(f'   M_A = 4 at azimuth 180, what the slope at eps = 0.002 has lost by t = {t} against 0.0001: run '
               f"{100 * loss['slope']:.1f}%, the trapped wave alone {100 * loss['breaking']:.1f}%, with the front's own "
               f"{100 * loss['both']:.1f}%")
    return out, num


def percent(v):
    return f'{100 * v:.0f}%' if v > 0.005 else 'nothing'


def other(key, i):
    """The largest slope of the model at a shock, 128 cells, with the choices OTHER[i]"""
    m = c.model(par_of(f'wice_ac_{key}_n128'), mw.SHOCKS[key].tmax, 128, **OTHER[i])
    return c.largest(m['t'], m['both'], m['period'])[0]


def job(a):
    return dict(shock=shock, control=c.control, other=other)[a[0]](*a[1:])


def text_of_predictions(workers):
    out = ['Predictions for the fourth batch of wICE runs (wice4/), made before the runs',
           f'{datetime.datetime.now():%Y-%m-%d %H:%M}', '',
           'Does the ceiling rule hold at other shocks? The rule: the ripple that a fast wave of eps = 0.01 raises at the critical',
           'angle grows to the slope that the linear theory has when the trapped wave behind the front breaks. Slopes are k_y',
           '|zeta| over eps, running means over two periods.', '', 'SHA-1 of what made this:']
    here = os.path.dirname(os.path.abspath(__file__))
    for p in MADE_BY + [f'wice4/{n}.par' for n in mw.RUNS]:
        with open(os.path.join(here, p), 'rb') as g:
            out.append(f'   {hashlib.sha1(g.read()).hexdigest()}  {p}')
    jobs = [('shock', k) for k in mw.SHOCKS] + [('other', k, i) for k in mw.SHOCKS for i in range(len(OTHER))]
    jobs += [('control', n) for n in c.CONTROLS]
    with ProcessPoolExecutor(workers) as ex:
        res = dict(zip(jobs, ex.map(job, jobs)))
    shocks = {k: res['shock', k] for k in mw.SHOCKS}
    control, num = controls({n: res['control', n] for n in c.CONTROLS})
    out += [READING, 'PREDICTIONS', '', "What the front's own steepening takes off is an estimate, good to a factor of about two (see",
            'the errors below): the last columns are the largest slope over R with half and with twice as much of it.', '',
            '                         R      R here   linear   the trapped    with the front\'s own steepening',
            '                                         curve    wave breaks    largest  over R   takes off   half    twice']
    for k, s in shocks.items():
        run, m = mw.SHOCKS[k], s[128]
        lin, brk, both = (m[f'most_{v}'][0] for v in ('linear', 'breaking', 'both'))
        own = 1 - both / brk
        s['over'] = [both / s['rule'], brk * (1 - 0.5 * own) / s['rule'], brk * (1 - 2 * own) / s['rule']]
        s['own'] = own
        s['others'] = [res['other', k, i] for i in range(len(OTHER))]
        out.append(f'   theta {run.theta:g}, M_A {run.mach:<5g}  {s["rule"]:.2f}    {s["here"]["slope"]:.2f}     {lin:.2f}     {brk:.2f}'
                   f'           {both:.2f}     {s["over"][0]:.2f}     {100 * own:4.0f}%       {s["over"][1]:.2f}    {s["over"][2]:.2f}')
    out += ['', 'So the rule should be confirmed at all four. Without the front\'s own steepening the largest slopes would be '
            + ', '.join(f'{s[128]["most_breaking"][0] / s["rule"]:.2f}' for s in shocks.values()),
            'times R. It is at M_A = 8 that the two differ most, and there the estimate is least certain.', '']
    for k, s in shocks.items():
        run, m, two = mw.SHOCKS[k], s[128], s[64]
        t, R = m['t'], s['rule']
        times = [v for v in np.arange(0.1, 1.51, 0.1) if v <= run.tmax - c.LAST * m['period']]
        past = float(t[np.argmax(m['linear'] > FAILED * R)])
        s['past'] = past
        t1 = s['here']['t1']
        out += [f'theta_Bn {run.theta:g}, M_A {run.mach:g}: wice_ac_{k}_n128 and _n64, to t = {run.tmax:g}, theta_c {s["theta_c"]:.4f}, '
                f'period {m["period"]:.4f}',
                f'   R = {R:.2f} (here {s["here"]["slope"]:.3f}, at t_1 = {t1:.3f}): confirmed from {R * (1 - CONFIRMED):.2f} to '
                f'{R * (1 + CONFIRMED):.2f}, failed if still on the linear curve when that passes {FAILED * R:.2f}, at t = {past:.2f}',
                c.row('t', t, t, times), c.row('linear', t, m['linear'], times),
                c.row('the trapped wave breaks', t, m['breaking'], times), c.row("and the front's own steepening", t, m['both'], times),
                f"   the incident wave's steepening takes up to {100 * s['steepens']:.0f}% off the linear curve; the front's own takes off "
                f"{percent(1 - np.interp(t1, t, m['both'] / np.maximum(m['breaking'], 1e-9)))} at t_1 and "
                f'{percent(s["own"])} of the largest slope, {m["most_both"][0]:.2f} at t = {m["most_both"][1]:.2f}',
                f'   with 3 or 6 harmonics in its terms, or fewer resonances: {min(s["others"]):.2f} to {max(s["others"]):.2f}',
                f'   2 k_y over k_y, largest: {m["most_both_second"][0]:.2f} at t = {m["most_both_second"][1]:.2f}, and without it '
                f'{m["most_breaking_second"][0]:.2f}; |a_tr|, largest: {m["most_both_a"][0]:.2f} and {m["most_breaking_a"][0]:.2f}',
                f'   at 64 cells: largest slope {two["most_both"][0]:.2f}, without it {two["most_breaking"][0]:.2f}, '
                f'linear {two["most_linear"][0]:.2f}',
                f"   the wall's echo is back from t = {s['echo']['back']:.2f} and adds at most {s['echo']['most']:.2f} to the slope", '']
    out += ['THE SHOCKS WITHOUT A WAVE, at 64 cells to t = 0.2 (check_shock allows 1e-2)', ''] + [flat(r) for r in mw.mp.FLAT] + ['']
    err = [linear_error(n, cells) for n, cells in (('wice_ac_e00003_t3_n128', 128), ('wall_ac_hlld_blend_e0001_t25', 64))]
    known, loss = mw.mp.name_of(mw.mp.KNOWN), num['loss']
    read, here = reading_error(known), c.rule(os.path.join(OUTDIR, known, 'run.par'), mw.mp.KNOWN.tmax)['slope']
    own = (loss['both'] - loss['breaking']) / (loss['slope'] - loss['breaking'])
    out += ['ERRORS, from runs that exist (the M_A = 3 shock at 45 degrees unless said)', '',
            'The largest slope, eps = 0.01 but for e002 (0.02) and e0005 (0.005), 64 cells but for n128:', *control,
            "   So the model is within a few per cent where the front's own steepening matters little. Where it matters the model",
            f"   finds {loss['both'] / loss['slope']:.0%} of what is lost, and {own:.0%} of the front's own part of it. It has no cubic terms.",
            'The scheme: runs too weak to steepen (eps = 0.0003 at 128 cells, 0.001 at 64) are within '
            + ' and '.join(f'{100 * v:+.1f} to {100 * w:+.1f}%' for v, w in err) + ' of the', '   linear theory until t = 1.2.',
            f"The reading: on the M_A = 3 run in this batch's set-up, at 64 cells, the record of the front gives slopes "
            f'{100 * read[0]:+.1f} to {100 * read[1]:+.1f}%',
            f'   from those of its snapshots (harmonics.py). Its largest slope is {num[known]["run"] / here:.2f} of its ceiling rule, {here:.2f}.']
    return out, dict(shocks=shocks, controls=num, linear_error=err, reading_error=read, confirmed=CONFIRMED, failed=FAILED,
                     follows=FOLLOWS)


def plain(v):
    if isinstance(v, dict):
        return {str(k): plain(x) for k, x in v.items()}
    if isinstance(v, (list, tuple, np.ndarray)):
        return [plain(x) for x in v]
    return round(float(v), 6) if isinstance(v, (float, np.floating)) else v


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--workers', type=int, default=1)
    ap.add_argument('--draft', help='write to this instead, and do not insist on being first')
    args = ap.parse_args()
    path = args.draft or PATH
    if not args.draft:
        have = [p for p in (PATH + '.txt', PATH + '.json') if os.path.exists(p)]
        have += [n for n in mw.RUNS if os.path.exists(os.path.join(OUTDIR, n))]
        if have:
            raise SystemExit(f'not a prediction any more: {have} exist')
    out, num = text_of_predictions(args.workers)
    with open(path + '.json', 'w') as g:
        json.dump(plain(num), g)
    with open(path + '.json', 'rb') as g:
        out += ['', f'The numbers, for ceiling.py: {os.path.basename(path)}.json, SHA-1 {hashlib.sha1(g.read()).hexdigest()}']
    with open(path + '.txt', 'w') as g:
        g.write('\n'.join(out) + '\n')
    print('\n'.join(out))
    for p in (path + '.txt', path + '.json'):
        if not args.draft:
            os.chmod(p, 0o444)
        with open(p, 'rb') as g:
            print(f'wrote {p}, SHA-1 {hashlib.sha1(g.read()).hexdigest()}')


if __name__ == '__main__':
    main()
