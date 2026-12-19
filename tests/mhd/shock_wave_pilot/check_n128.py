"""The 128-cell runs of wice/ against the predictions predict_n128.py froze
in OUTDIR/n128_predictions.txt, by the reading rule written there.

The predicted numbers are read from that file, not computed again.

    python check_n128.py        # OUTDIR/n128_check.txt (also printed)

harmonics.py must have analysed the runs (<run>/harmonics.npz).
"""
import datetime
import math
import os
import re

import numpy as np

import harmonics as h
import off_critical as o
import shocklets as sh
from harmonics import OUTDIR
from predict_n128 import EDGES, PATH, RUNS, classify

SHA = '730c2d035d635278ce0e0f3dd4ff646f9c26d760'      # of the frozen file
NUM = r'(-?[0-9.]+|-|nan)'


def numbers(text):
    return np.array([np.nan if v in ('-', 'nan') else float(v) for v in re.findall(NUM, text)])


def frozen():
    """{run: predictions} and the linearity pair's, from the frozen file"""
    with open(PATH) as f:
        text = f.read()
    import hashlib
    if hashlib.sha1(text.encode()).hexdigest() != SHA:
        raise SystemExit(f'{PATH} is not the file that was frozen')
    pred = text.split('\nPREDICTIONS\n')[1]
    blocks = re.split(r'\n(?=== )', pred)
    out, pair = {}, {}
    for b in blocks:
        head = b.split('\n')[0]
        name = head[3:].split(':')[0]
        lines = b.split('\n')
        if name in RUNS:
            p = dict(classes=next(ln for ln in lines if ln.strip().startswith('PREDICTED')).split()[1:],
                     early=numbers(next(ln for ln in lines if 'earliest' in ln).split('earliest')[1]),
                     late=numbers(next(ln for ln in lines if ln.strip().startswith('latest')).split('latest')[1]),
                     t=numbers(next(ln for ln in lines if ln.strip().startswith('t =')).split('=')[1]), A={}, s1={},
                     cap={})
            for i, ln in enumerate(lines):
                m = re.match(r'\s+\|A_tr\| PREDICTED, ([0-9.]+)\s+(.*)', ln)
                if m:
                    d = float(m.group(1))
                    p['A'][d] = numbers(m.group(2))
                    m2 = re.search(r'sigma_tr = 1 at (\S+) .*largest (\S+) at t = (\S+)', lines[i + 2])
                    p['s1'][d], p['cap'][d] = float(m2.group(1)), (float(m2.group(2)), float(m2.group(3)))
                m = re.search(r'leaves the driven theory between t = (\S+) and (\S+)', ln)
                if m:
                    p['leaves'] = float(m.group(1)), float(m.group(2))
                m = re.search(r'to x_N = 0.11, 0.21, 0.31, 0.41: (.*)', ln)
                if m:
                    p['entropy'] = {float(k): numbers(v) for k, v in re.findall(r'([0-9.]+):\s+([0-9. -]+)', m.group(1))}
            out[name] = p
        elif 'linearity pair' in head:
            pair['t'] = numbers(lines[1].split('=')[1])
            for ln in lines[2:]:
                m = re.match(r'\s+PREDICTED, ([0-9.]+)\s+(.*)', ln)
                if m:
                    pair[float(m.group(1))] = numbers(m.group(2))
    return out, pair


def f(v, w='5.2f'):
    return ' '.join(' ' * (int(w[0]) - 1) + '-' if not np.isfinite(a) else format(a, w) for a in v)


def check():
    pred, pair = frozen()
    sh.XN = o.XN
    out = [f'The 128-cell runs against the frozen predictions (check_n128.py), {datetime.datetime.now():%Y-%m-%d %H:%M}',
           f'predictions: n128_predictions.txt (SHA-1 {SHA}), reading rule there', '']
    verdicts, amp = [], {}
    for name, coarse in RUNS.items():
        p, d = pred[name], h.load(name)
        run = sh.Run(name, keep=False)
        lam = 2 * math.pi / run.kn / 0.0894926884
        b = classify(run, lam, 128)
        t, a = d['t'], np.nan_to_num(np.abs(d['tr1']) / d['eps'])
        amp[name] = t, a
        out += [f'== {name}: eps = {run.eps:g}, t = {t[-1]:g}', f'   x_N                       {o.row_x()}',
                '   predicted                 ' + ' '.join(f'{v:>5s}' for v in p['classes']),
                f'     from t, earliest        {f(p["early"])}', f'             latest          {f(p["late"])}',
                '   run, 128-cell rule        ' + ' '.join(f'{q[0]:>5s}' for q in b),
                f'     from t =                {f([q[1] for q in b])}',
                f'     smallest width          {f([q[2] for q in b], "5.1f")}',
                f'     largest gradient        {f([q[3] for q in b], "5.1f")}']
        if coarse:
            b64 = o.classify_fine(run, sh.Run(coarse, keep=False), lam)
            out.append('     against 64 cells        ' + ' '.join(f'{q[0]:>5s}' for q in b64))
        met = []
        for i, c in enumerate(p['classes']):
            if c == 'open':
                met.append('open')
            elif c == 'shock':
                ok = b[i][0] == 'shock' and p['early'][i] - 1e-9 <= b[i][1] <= p['late'][i] + 1e-9
                met.append('met' if ok else 'MISS')
            else:
                met.append('met' if b[i][0] != 'shock' else 'MISS')
        counted = [m for m in met if m != 'open']
        miss = counted.count('MISS')
        out.append('   verdict                   ' + ' '.join(f'{v:>5s}' for v in met))
        # |A_tr|
        tt = p['t']
        run_a = np.interp(tt, t, a)
        tol = 0.03 if coarse else 0.07
        err = np.array([min(abs(run_a[j] / p['A'][k][j] - 1) for k in p['A']) for j in range(tt.size)])
        c = tt > 0.199
        a_ok = bool(np.all(err[c] <= tol))
        out += [f'   t =                       {f(tt)}', f'   |A_tr| run                {f(run_a)}']
        out += [f'     predicted, {k:<11g}{f(v)}' for k, v in p['A'].items()]
        out.append(f'     off by (nearer)         {f(100 * err, "5.1f")} %, tolerance {100 * tol:.0f}%: '
                   + ('met' if a_ok else 'MISS'))
        s1 = o.when(t, d['sigma_tr'])
        sel = t > 0.199
        jc = int(np.argmax(np.where(sel, a, -1)))
        out.append(f'   sigma_tr = 1: run {s1:.3f}, predicted ' + ', '.join(f'{v:.3f}' for v in p['s1'].values())
                   + f'; largest |A_tr|: run {a[jc]:.2f} at t = {t[jc]:.2f}, predicted '
                   + ', '.join(f'{v[0]:.2f} at {v[1]:.2f}' for v in p['cap'].values())
                   + f'; sigma_tr at the end {d["sigma_tr"][-1]:.2f}')
        fails = miss > len(counted) / 4 or not a_ok
        verdicts.append((name, len(counted), miss, a_ok, fails))
        out.append(f'   the model {"FAILS" if fails else "holds"} for this run: {miss} of {len(counted)} counted '
                   f'x_N missed, |A_tr| {"within" if a_ok else "outside"} {100 * tol:.0f}%')
        if name == 'wice_ac_e00025_t2_n128':
            cp, sp = np.mean([v[0] for v in p['cap'].values()]), np.mean(list(p['s1'].values()))
            phys = abs(a[jc] / cp - 1) <= 0.03 and abs(s1 - sp) <= 0.05
            out.append(f'   the cap: largest |A_tr| {a[jc]:.2f} against {cp:.2f} ({100 * (a[jc] / cp - 1):+.1f}%), sigma_tr = 1 '
                       f'at {s1:.3f} against {sp:.3f}: ' + ('physics, not the resolution' if phys else 'not shown to be '
                                                            'resolution independent by the rule'))
        if 'leaves' in p:
            lv = h.breaking_numbers(d, {name: d})['leaves']
            lo, hi = p['leaves']
            if hi > t[-1] and lo > t[-1]:
                ok = not np.isfinite(lv)
            else:
                ok = np.isfinite(lv) and lo - 1e-9 <= lv <= hi + 1e-9 if lo <= t[-1] else not np.isfinite(lv)
            out.append(f'   the ripple leaves the driven theory (|c1/c1_4a| < 0.95 for good): run '
                       + (f'{lv:.3f}' if np.isfinite(lv) else 'not by the end') + f', predicted {lo:.2f}-{hi:.2f}: '
                       + ('met' if ok else 'MISS'))
        if 'entropy' in p:
            sh.EDGES = EDGES
            tb, m, q = sh.Run(name, keep=False).budget()
            late = tb > 0.699
            j = [4, 9, 14, 19]
            mm, qq = np.nanmean(m[late], 0)[j], q[late].mean(0)[j]
            se = (np.nanstd(m[late], 0) / np.sqrt(np.maximum(np.isfinite(m[late]).sum(0), 1)))[j]
            ok_a = (np.abs(mm - qq) <= 2 * se) | ((mm >= qq / 1.5) & (mm <= qq * 1.5)) | ((mm > qq) & (mm - qq < 0.5e-5))
            mods = np.array(list(p['entropy'].values()))
            lo, hi = mods.min(0) / 2.3, mods.max(0) / 1.3
            ok_b = (1e5 * qq >= lo) & (1e5 * qq <= hi)
            out += ['   entropy from x_N = 0.03, 1e-5, t >= 0.7, to x_N =  0.11  0.21  0.31  0.41',
                    f'     measured                              {f(1e5 * mm)}',
                    f'     +-                                    {f(1e5 * se)}',
                    f'     exact shocks of the measured jumps    {f(1e5 * qq)}',
                    f'     the jumps\' predicted range            {f(lo)}', f'                                           {f(hi)}',
                    '     measured as the jumps make it (2 se, factor 1.5, or < 0.5e-5 above): '
                    + ' '.join('met' if v else 'MISS' for v in ok_a),
                    '     the jumps as predicted (x_N = 0.21-0.41 count): ' + ' '.join('met' if v else 'MISS' for v in ok_b)]
        out.append('')
    (ta, aa), (tb_, ab) = amp['wice_ac_e00006_t3_n128'], amp['wice_ac_e00003_t3_n128']
    tt = pair['t']
    ratio = np.interp(tt, ta, aa) / np.interp(tt, tb_, ab)
    off = np.array([min(abs(ratio[j] - pair[k][j]) for k in pair if k != 't') for j in range(tt.size)])
    c = tt > 0.199
    out += ['== the linearity pair: |A_tr|/eps at eps = 0.0006 over that at 0.0003', f'   t =                       {f(tt)}',
            f'   run                       {f(ratio, "5.3f")}']
    out += [f'   predicted, {k:<15g}{f(v, "5.3f")}' for k, v in pair.items() if k != 't']
    out.append('   within 0.02 of the prediction: ' + ('met' if np.all(off[c] <= 0.02) else 'MISS')
               + f' (largest difference {off[c].max():.3f})')
    out += ['', 'Summary: run, counted x_N, missed, |A_tr| within tolerance, model fails']
    out += [f'   {n:<26s} {c_:3d} {m_:3d}  {"yes" if a_ else "no ":>3s}  {"FAILS" if fl else "holds"}'
            for n, c_, m_, a_, fl in verdicts]
    return '\n'.join(out)


def main():
    text = check()
    print(text)
    with open(os.path.join(OUTDIR, 'n128_check.txt'), 'w') as g:
        g.write(text + '\n')


if __name__ == '__main__':
    main()
