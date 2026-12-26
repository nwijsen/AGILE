"""The second batch of wICE runs (wice2/) against the predictions
predict_wice2.py froze in OUTDIR/wice2_predictions.txt and its addendum, by
the reading rule written there. The predicted numbers are read from those
files, not computed again.

    python check_wice2.py       # OUTDIR/wice2_check.txt (also printed)

harmonics.py must have analysed the runs (<run>/harmonics.npz).
"""
import datetime
import hashlib
import os
import re

import numpy as np

import harmonics as h
import off_critical as o
import ringing as r
import shocklets as sh
from harmonics import OUTDIR
from predict_wice2 import CEILING, PATH, PATH_ADD, RUNS

SHA = {PATH: '422bcf68369ffa11fdae2fb26dd1c54b0420af27', PATH_ADD: '547b9d6c064ef839632e3f0caa8a21de1a5cb0d2'}
NUM = r'(-?[0-9.]+|-|nan)'
LAG = (0.5, 1.0)            # the phase lag's window in t, as the rule's


def numbers(text):
    return np.array([np.nan if v in ('-', 'nan') else float(v) for v in re.findall(NUM, text)])


def text_of(path):
    with open(path) as f:
        text = f.read()
    if hashlib.sha1(text.encode()).hexdigest() != SHA[path]:
        raise SystemExit(f'{path} is not the file that was frozen')
    return text


def frozen():
    """{run: predictions} from the frozen file and its addendum"""
    out = {}
    for block in re.split(r'\n(?=== )', text_of(PATH).split('\nPREDICTIONS\n')[1]):
        name = block.strip().split('\n')[0][3:].split(':')[0]
        if name not in RUNS:
            continue
        lines, p = block.split('\n'), dict(shocks={}, A={})
        for i, ln in enumerate(lines):
            m = re.match(r'\s+PREDICTED \((.*)\)', ln)
            if m:
                p['shocks'][m.group(1)] = dict(classes=lines[i + 1].split(), early=numbers(lines[i + 2].split('earliest')[1]),
                                               late=numbers(lines[i + 3].split('latest')[1]))
            if ln.strip().startswith('t ='):
                p['t'] = numbers(ln.split('=')[1])
            m = re.match(r'\s+\|A_tr\| PREDICTED, ([0-9.e-]+)\s+(.*)', ln)
            if m:
                p['A'][float(m.group(1))] = numbers(m.group(2))
            m = re.match(r'\s+tolerance (\d+)% \((.*?)\)(?:, after t = ([0-9.]+) (\d+)% \(time\))?', ln)
            if m:
                p['tol'] = float(m.group(1)) / 100, m.group(2), *((float(m.group(3)), float(m.group(4)) / 100)
                                                                  if m.group(3) else (np.inf, 0))
            m = re.search(r'x_N <= 2 L = ([0-9.]+): by the steady criterion (breaks|does not break); by the model '
                          r'\(time domain\) (breaks|does not break)', ln)
            if m:
                p['bound'] = float(m.group(1)), m.group(2) == 'breaks', m.group(3) == 'breaks'
        out[name] = p
    for ln in text_of(PATH_ADD).split('\n'):
        m = re.match(r'\s+(wice_\S+)\s+([0-9.e-]+)\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)', ln)
        if m and m.group(1) in out:
            out[m.group(1)].setdefault('s1', []).append(float(m.group(3)))
    return out


def f(v, w='5.2f'):
    return ' '.join(' ' * (int(w[0]) - 1) + '-' if not np.isfinite(a) else format(a, w) for a in v)


def lag(d):
    """mean over LAG of the ripple's phase over 4a, degrees (positive: late)"""
    sel = (d['t'] > LAG[0] - 1e-6) & (d['t'] < LAG[1] + 1e-6)
    return float(np.degrees(np.angle(np.sum(d['c'][sel, 0] / d['c_4a'][0, sel] / np.abs(d['c'][sel, 0] / d['c_4a'][0, sel])))))


def check():
    pred = frozen()
    sh.XN, sh.EDGES = o.XN, np.arange(0.02, 0.4201, 0.02)
    out = [f'The second batch against its frozen predictions (check_wice2.py), {datetime.datetime.now():%Y-%m-%d %H:%M}',
           'predictions and reading rule: wice2_predictions.txt and wice2_predictions_addendum.txt', '']
    verdicts = []
    for name in RUNS:
        p, d, run = pred[name], h.load(name), sh.Run(name, keep=False)
        cells = h.cells(d)
        lam = 2 * np.pi / run.kn / 0.0894926884
        t, a = d['t'], np.nan_to_num(np.abs(d['tr1']) / d['eps'])
        out += [f'== {name}: eps = {run.eps:g}, {cells} cells, t = {t[-1]:g}', f'   x_N                       {o.row_x()}']
        miss = counted = 0
        for k, (rule, q) in enumerate(p['shocks'].items()):
            scale, ceil_ = (1.0, CEILING[cells]) if k == 0 else (0.5, CEILING[128])
            first = r.first_shocks(run, lam, scale, ceil_)
            w, g = o.running(run.t, run.width * scale), o.running(run.t, run.G)
            w[run.t < 0.199] = g[run.t < 0.199] = np.nan
            met = []
            for i, c in enumerate(q['classes']):
                shock = np.isfinite(first[i])
                if c == 'open':
                    met.append('open')
                elif c == 'shock':
                    met.append('met' if shock and q['early'][i] - 1e-9 <= first[i] <= q['late'][i] + 1e-9 else 'MISS')
                else:
                    met.append('MISS' if shock else 'met')
            if k == 0:
                counted = sum(v != 'open' for v in met)
                miss = met.count('MISS')
            out += [f'   {rule}', '     predicted               ' + ' '.join(f'{v:>5s}' for v in q['classes']),
                    f'       from t, earliest      {f(q["early"])}', f'               latest        {f(q["late"])}',
                    '     run: shock from t =     ' + f(first),
                    f'       smallest width        {f(np.nanmin(w, axis=0), "5.1f")}  (cells of {128 if k else cells}; '
                    'a shock: at most 6)',
                    f'       largest gradient      {f(np.nanmax(g, axis=0), "5.1f")}  (over a sine\'s; a shock: at least '
                    f'{0.8 * ceil_ * lam:.1f})',
                    '     verdict                 ' + ' '.join(f'{v:>5s}' for v in met)]
        # |A_tr|
        tt = p['t']
        run_a = np.interp(tt, t, a)
        err = np.array([min(abs(run_a[j] / v[j] - 1) for v in p['A'].values()) for j in range(tt.size)])
        tol = np.where(tt <= p['tol'][2] + 1e-9, p['tol'][0], p['tol'][3])
        ok = (err <= tol)[tt > 0.199]
        a_ok = bool(np.all(ok))
        out += [f'   t =                       {f(tt)}', f'   |A_tr| run                {f(run_a)}',
                f'     predicted               {f(next(iter(p["A"].values())))}',
                f'     off by                  {f(100 * err, "5.1f")} %, tolerance {100 * p["tol"][0]:.0f}% ({p["tol"][1]})'
                + (f', after t = {p["tol"][2]:g} {100 * p["tol"][3]:.0f}% (time)' if np.isfinite(p['tol'][2]) else '')
                + ': ' + ('met' if a_ok else 'MISS')]
        fails = miss > counted / 4 or not a_ok
        verdicts.append((name, counted, miss, a_ok, fails))
        out.append(f'   the model {"FAILS" if fails else "holds"} for this run: {miss} of {counted} counted x_N missed, '
                   f'|A_tr| {"within" if a_ok else "outside"} its tolerance')
        s1, sp = o.when(t, d['sigma_tr']), np.mean(p['s1'])
        dt = 0.1 if run.eps < 0.005 else 0.05
        c = t > 0.199
        out.append(f'   sigma_tr = 1: run {s1:.3f}, predicted {sp:.3f} (within {dt:g}): '
                   + ('met' if abs(s1 - sp) <= dt else 'MISS') + f'; sigma_tr at the end {d["sigma_tr"][-1]:.2f}; '
                   f'largest |A_tr| {a[c].max():.2f} at t = {t[c][a[c].argmax()]:.2f}')
        if 'bound' in p:
            near = r.XN <= p['bound'][0] + 1e-9
            breaks = bool(np.isfinite(r.first_shocks(run, lam, 1.0, CEILING[cells])[near]).any())
            out.append(f'   bounded growth, x_N <= 2 L = {p["bound"][0]:.3f}: the run {"breaks" if breaks else "does not break"}; '
                       f'the steady criterion ({"breaks" if p["bound"][1] else "does not"}) '
                       + ('met' if breaks == p['bound'][1] else 'MISS')
                       + f'; the model in time ({"breaks" if p["bound"][2] else "does not"}) '
                       + ('met' if breaks == p['bound'][2] else 'MISS'))
        if run.eps < 0.005:
            lv = h.breaking_numbers(d, {name: d})['leaves']
            ok = np.isfinite(lv) and (abs(lv - 1.20) <= 0.05 + 1e-9 if cells == 128 else lv >= 1.20 - 1e-9)
            if not np.isfinite(lv) and cells == 256:
                ok = True
            out.append(f'   the ripple leaves the driven theory for good: {f([lv])} (predicted '
                       + ('1.15-1.25' if cells == 128 else 'not before 1.20') + '): ' + ('met' if ok else 'MISS'))
        out.append('')
    out.append('the ripple\'s lag behind 4a, mean over 0.5 <= t <= 1 at eps = 0.0025 (degrees):')
    for name in ('wall_ac_hlld_blend_e00025_t2', 'wice_ac_e00025_t2_n128', 'wice_ac_e00025_t3_n128', 'wice_ac_e00025_t22_n256'):
        if os.path.exists(os.path.join(OUTDIR, name, 'harmonics.npz')):
            d = h.load(name)
            out.append(f'   {name:<30s}{h.cells(d):4d} cells  {lag(d):5.2f}')
    out += ['   predicted at 256 cells: 2.0-2.3 if it falls with the cell size, 3.2 if it does not', '',
            'Summary: run, counted x_N, missed, |A_tr| within tolerance, model']
    out += [f'   {n:<26s} {c:3d} {m:3d}  {"yes" if q else "no ":>3s}  {"FAILS" if fl else "holds"}' for n, c, m, q, fl in verdicts]
    return '\n'.join(out)


def main():
    text = check()
    print(text)
    with open(os.path.join(OUTDIR, 'wice2_check.txt'), 'w') as g:
        g.write(text + '\n')


if __name__ == '__main__':
    main()
