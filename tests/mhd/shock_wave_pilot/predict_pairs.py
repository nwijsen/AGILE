"""Predictions for the runs with two fast waves at once (README.md, "Two waves
at once"; make_pars.PAIRS), made before the runs: here A to D at 64 cells per
wavelength of the long wave, and on wICE (wice5/) A and D at 128 and E, in 3D,
at 64. Of each wave (pairs.py):

  A, B, C  its waves run the same way: harmonics of one base wave in
           ceiling.py's model, which steepen together on the way in and behind
           the front;
  D, E     the weak wave runs another way: the linear theory for what arrives
           of it, with the scheme's damping of the waves behind the front; the
           strong wave has its own ceiling, as alone.

With them the rule by which the runs are read (pairs.READING), the linear
theory itself (without steepening or damping), and the errors.

    python predict_pairs.py [--workers N]   # OUTDIR/pairs_predictions.txt and .json, read-only
    python predict_pairs.py --draft FILE    # the same to FILE.txt, .json, with the runs there or not

It stops if its files, or any of the runs, exist.
"""
import argparse
import datetime
import hashlib
import json
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import make_wice5 as mw
import pairs as p
from ceiling import OUTDIR
from make_wice import mp

PATH = os.path.join(OUTDIR, 'pairs_predictions')
HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = {mp.name_of(r): (os.path.join(OUTDIR, mp.name_of(r), 'run.par'), 64) for r in mp.PAIR} | {
    n: (os.path.join(mw.DEST, f'{n}.par'), r.cells) for n, r in mw.RUNS.items()}
TIMES = [0.2, 0.4, 0.6, 0.8, 1.0, 1.1]
MADE_BY = ['predict_pairs.py', 'pairs.py', 'make_wice5.py', 'ceiling.py', 'make_pars.py', 'make_wice4.py', 'make_wice3.py',
           'make_wice.py', 'emission.py', 'second_order.py', 'ringing.py', 'harmonics.py', 'shocklets.py',
           '../shock_wall/shock_waves.py', '../shock_wall/shock_rh.py']
# the model set up independently, at t = 0.6, 0.8, 1.0, 1.1: (run, wave): slopes over the own eps
OTHER = {('c', 1): (2.89, 3.12, 3.32, 3.41), ('c', 0): (2.66, 2.96, 3.19, 3.29), ('a', 1): (1.22, 1.07, 1.22, 1.32),
         ('b', 1): (1.94, 2.00, 2.11, 2.16), ('d', 1): (3.21, 3.94, 4.62, 4.95), ('e', 1): (3.03, 3.21, 3.33, 3.38)}


def run_of(name):
    """The model for one run: {t, cells, waves: per wave the arrays, their means over SPAN and its share}"""
    par, cells = RUNS[name]
    m = p.model(par, cells)
    t = m['t']
    keep = slice(None, None, max(1, round(0.01 / (t[1] - t[0]))))
    waves = []
    for n in (0, 1):
        w = dict(m[n], switch_on=p.switch_on(par, n, t))
        w = {k: np.asarray(v, float) for k, v in w.items()}
        means = {k: p.mean(t, v) for k, v in w.items()}
        share = means.get('breaking', means['linear']) / means['linear']
        waves.append({k: v[keep] for k, v in w.items()} | dict(mean=means, share=share))
    return dict(t=t[keep], cells=cells, waves=waves)


def long_alone():
    """(the run, the model) of the long wave alone, mean slopes over SPAN: the run's, the trapped wave's, with the own terms"""
    name = p.ALONE
    run = p.c.read(os.path.join(OUTDIR, name))
    m = p.c.model(os.path.join(OUTDIR, name, 'run.par'), 1.2, 64)
    return [p.mean(run['t'], run['slope'])] + [p.mean(m['t'], m[k]) for k in ('linear', 'breaking', 'both')]


def job(a):
    return run_of(a) if a else long_alone()


def text_of_predictions(workers):
    out = ['Predictions for the runs with two fast waves at once (shock_wave_pilot/README.md, "Two waves at once"), made before',
           f'the runs: {datetime.datetime.now():%Y-%m-%d %H:%M}', '',
           'Each wave is at the critical angle of its direction along the theta_Bn = 45, M_A = 3 shock. Slopes are k_t |zeta|',
           'over the wave\'s own eps, running means over two periods; means are over t = '
           f'{p.SPAN[0]:g} to {p.SPAN[1]:g}.', '', 'SHA-1 of what made this:']
    for q in MADE_BY + [os.path.relpath(par, HERE) for par, _ in RUNS.values()]:
        with open(os.path.join(HERE, q), 'rb') as g:
            out.append(f'   {hashlib.sha1(g.read()).hexdigest()}  {q}')
    with ProcessPoolExecutor(workers) as ex:
        jobs = [*RUNS, None]
        res = dict(zip(jobs, ex.map(job, jobs)))
    alone = res.pop(None)
    out += [p.READING, 'PREDICTIONS', '',
            'arrives: what of the wave reaches the front; switch-on: the linear theory for the wave as it starts, undamped; linear:',
            'for what arrives, with the scheme\'s damping behind the front; trapped: the trapped wave behind the front breaks; own:',
            'and the front\'s own terms take their part. The share is that of the trapped wave alone (own terms in brackets).', '',
            '   run               wave            arrives  switch-on   linear   trapped    own       share        by the rule']
    for name, r in res.items():
        for i, w in enumerate(r['waves']):
            m, k = w['mean'], p.letter(name)
            c = next((q for q in res if p.letter(q) == 'c' and res[q]['cells'] == r['cells']), None)
            own = f"({m['both'] / m['linear']:.2f})" if 'both' in m else ''
            if p.LIMITED.get(k) and i == 1:
                other = res[c]['waves'][p.CONTROL[k][1]]['share'] if c else 1.0
                rule = f"limited: {w['share'] / other:.2f} of its share in C, below {p.LIMITED[k]}" if c else f"limited: below {p.LIMITED[k]}"
            elif k in 'de' and i == 1:
                rule = f'not limited: above {p.FREE}'
            elif r['waves'][i]['mean'].get('breaking') and name[-1:] != 'c' and mp.PAIRS[k][i][1] > 5e-3:
                rule = f"keeps its ceiling, {m['breaking'] * (1 - p.KEPT):.2f} to {m['breaking'] * (1 + p.KEPT):.2f}"
            else:
                rule = 'the control'
            out.append(f'   {name if i == 0 else "":<17s} {p.waves_of(name)[i]:<15s} {m["arrives"]:.2f}     {m["switch_on"]:5.2f}     '
                       f'{m["linear"]:5.2f}   ' + ''.join(f'{m[q]:6.2f}   ' if q in m else '   -     ' for q in ('breaking', 'both'))
                       + f'  {w["share"]:.2f} {own:<6s}  {rule}')
    out += ['', 'So in A the strong wave should limit the weak one that runs with it, and in B too, less; in D and E, where the weak',
            'one runs another way, it should not. At 64 cells the scheme alone takes the reversed wave of D to '
            f"{res['wall_pair_d']['waves'][1]['mean']['linear'] / res['wall_pair_d']['waves'][1]['mean']['switch_on']:.2f} of the",
            f"linear theory itself, and at 128 to {res['wice_pair_d_n128']['waves'][1]['mean']['linear'] / res['wice_pair_d_n128']['waves'][1]['mean']['switch_on']:.2f}: "
            'hence the shares, which leave that out.', '', 'In time:', '',
            f'   {"t":<76s}' + ''.join(f'{v:7.2f}' for v in TIMES)]
    for name, r in res.items():
        for i, w in enumerate(r['waves']):
            for k, label in (('switch_on', 'linear theory itself'), ('linear', 'linear theory for what arrives, damped'),
                             ('breaking', 'the trapped wave breaks'), ('both', "and the front's own terms"), ('arrives', 'what arrives')):
                if k in w:
                    out.append(f'   {name + ", " + p.waves_of(name)[i] if k == "switch_on" else "":<34s} {label:<41s}'
                               + ''.join(f'{v:7.2f}' for v in np.interp(TIMES, r['t'], w[k])))
    out += ['', 'AGAINST THE MODEL SET UP INDEPENDENTLY, the weak wave\'s slope at t = 0.6, 0.8, 1.0, 1.1 (there: here):', '']
    for (k, i), v in OTHER.items():
        name = f'wall_pair_{k}' if k != 'e' else 'wice_pair_e_n64'
        w = res[name]['waves'][i]
        key = 'switch_on' if k in 'de' else 'breaking'
        here = np.interp(TIMES[2:], res[name]['t'], w[key])
        out.append(f'   {name}, {p.waves_of(name)[i]:<15s} ' + ' '.join(f'{a:.2f}:{b:.2f}' for a, b in zip(v, here)))
    out += ['   D and E there are the linear theory itself. The strong wave there: 2.2 to 2.3 (long), 2.0 to 2.2 (short).', '',
            'ERRORS', '',
            f'   The long wave alone ({p.ALONE}): mean slope {alone[0]:.2f} in the run, {alone[2]:.2f} in the model and',
            f'   {alone[3]:.2f} with the front\'s own terms, {alone[1]:.2f} in the linear theory. So the model is within a few per cent of it.',
            '   The reading: from records made of the linear theory, with the front spread over three cells, the mean slopes come',
            '   out 1.0 to 2.6% too high (waves that run together, across, and reversed), and the shares with them.',
            '   Not in the model: what the strong wave does to a weak one that runs across it, which is what D and E test.']
    return out, dict(runs=res, alone=alone, rule=dict(limited=p.LIMITED, free=p.FREE, kept=p.KEPT, flat=p.FLAT, span=p.SPAN))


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
        have = [q for q in (PATH + '.txt', PATH + '.json') if os.path.exists(q)]
        have += [n for n in RUNS if os.path.exists(os.path.join(OUTDIR, n, f'{n}_front.dat'))]
        if have:
            raise SystemExit(f'not a prediction any more: {have} exist')
    out, num = text_of_predictions(args.workers)
    with open(path + '.json', 'w') as g:
        json.dump(plain(num), g)
    with open(path + '.json', 'rb') as g:
        out += ['', f'The numbers, for pairs.py: {os.path.basename(path)}.json, SHA-1 {hashlib.sha1(g.read()).hexdigest()}']
    with open(path + '.txt', 'w') as g:
        g.write('\n'.join(out) + '\n')
    print('\n'.join(out))
    for q in (path + '.txt', path + '.json'):
        if not args.draft:
            os.chmod(q, 0o444)
        with open(q, 'rb') as g:
            print(f'wrote {q}, SHA-1 {hashlib.sha1(g.read()).hexdigest()}')


if __name__ == '__main__':
    main()
