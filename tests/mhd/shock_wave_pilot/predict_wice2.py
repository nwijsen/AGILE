"""Predictions for the second batch of wICE runs (wice2/), made before the
runs, from ringing.py's model with the scheme's damping at the run's
resolution (0.0072 and 0.013 n^3.1 per unit time at 128 cells, a young and
an old wave; times 2^-3.1 at 256), and the bounded-growth criterion
(ringing.py --bound) for the runs above theta_c.

|A_tr| is anchored on the nearest run that exists, times the model's ratio
of the new run to it: across the angle, eps, the resolution, the box, or in
time past the anchor's end. Each kind of anchoring is tried on runs that
exist first (CONTROLS), and its tolerance in the reading rule is the largest
error it made there.

    python predict_wice2.py             # OUTDIR/wice2_predictions.txt, read-only; about 35 minutes
    python predict_wice2.py --addendum  # the times of sigma_tr = 1, which the first file lacks:
                                        # OUTDIR/wice2_predictions_addendum.txt, read-only; about 25 minutes

Each stops if its file, or any of the runs, exists.
"""
import argparse
import datetime
import hashlib
import math
import os
import shutil

import numpy as np

import harmonics as h
import off_critical as o
import ringing as r
from harmonics import HERE, OUTDIR, sw

PATH = os.path.join(OUTDIR, 'wice2_predictions.txt')
PATH_ADD = os.path.join(OUTDIR, 'wice2_predictions_addendum.txt')
WICE2 = os.path.join(HERE, 'wice2')
K256 = 2**-r.POWER
DAMP = {64: ((0.063, 0.042),), 128: ((0.0072, 0.0048), (0.013, 0.0084)),
        256: ((0.0072 * K256, 0.0048 * K256), (0.013 * K256, 0.0084 * K256))}
CEILING = {64: 4.4, 128: 9.3, 256: 9.3 * 2**1.08}     # the shock's gradient over a sine's, times 0.8 in the rule
# the runs: (anchor, how), the anchor a run that exists
RUNS = {
    'wice_acp05_n128': ('wall_acp1_hlld_blend_n128', 'angle'),
    'wice_acp1_e002_n128': ('wall_acp1_hlld_blend_n128', 'eps'),
    'wice_acp2_e002_n128': ('wall_acp2_hlld_blend', 'eps and resolution'),
    'wice_ac_e00025_t3_n128': ('wice_ac_e00025_t2_n128', 'box, then time'),
    'wice_ac_e00025_t22_n256': ('wice_ac_e00025_t2_n128', 'resolution, then time'),
}
# (run, anchor, how): the same anchoring on runs that exist
CONTROLS = [
    ('wall_acp1_hlld_blend', 'wall_ac_hlld_blend', 'angle'),
    ('wall_acp2_hlld_blend', 'wall_acp1_hlld_blend', 'angle'),
    ('wall_acp1_hlld_blend', 'wall_acp2_hlld_blend', 'angle'),
    ('wall_acp1_hlld_blend_n128', 'wall_ac_hlld_blend_n128', 'angle'),
    ('wall_ac_hlld_blend_e002_t06', 'wall_ac_hlld_blend', 'eps'),
    ('wall_ac_hlld_blend_e0005_t15', 'wall_ac_hlld_blend', 'eps'),
    ('wice_ac_e00025_t2_n128', 'wall_ac_hlld_blend_n128', 'eps'),
    ('wice_ac_e00025_t2_n128', 'wall_ac_hlld_blend', 'eps and resolution'),
    ('wice_ac_e0001_t25_n128', 'wall_ac_hlld_blend_e00025_t2', 'eps and resolution'),
    ('wice_ac_e00025_t2_n128', 'wall_ac_hlld_blend_e00025_t2', 'resolution'),
    ('wice_ac_e0001_t25_n128', 'wall_ac_hlld_blend_e0001_t25', 'resolution'),
    ('wall_ac_hlld_blend_e00025_t2', 'wall_ac_hlld_blend_e00025', 'box'),
    ('wice_ac_e0001_t25_n128', 'wice_ac_e0001_t25_n128', 'time'),
    ('wice_ac_e00006_t3_n128', 'wice_ac_e00006_t3_n128', 'time'),
]
T_ANCHOR = 2.0          # 'time': the anchor's last time used, the model's growth after it
RULE = """
Reading rule, fixed from the controls above before any prediction below was computed

Shocks in the runs by off_critical.RULE_FINE at the run's resolution: width <= 6 cells, level, gradient >= 0.8 times
the shock's (9.3 at 128 cells; at 256 cells 19.6, the 64-to-128 growth again) lambda_tr/lambda_c, from t = 0.2, per x_N
bin. Primary: the 'free' model at both dampings; 'reflect' is reported, not judged.
  shock predicted      where both dampings make one. Met if the run has one there, from 0.1 before the earlier to 0.1
                       after the later of the two times at eps >= 0.01; at eps = 0.0025 from 0.1 before to 0.25 after,
                       both times (0.01/eps)^(2/3).
  no shock predicted   where neither does. Met if the run has none there.
  open                 where only one does. Not counted.
  |A_tr|               the anchored value, at every tabulated t from 0.2 on, within the tolerance of its kind of
                       anchoring (CONTROLS: the largest error there, rounded up to the next 1%, at least 3%).
The model fails for a run if it misses more than a quarter of its counted x_N bins, or |A_tr| anywhere.
Bounded growth (runs above theta_c), two verdicts, each judged: the steady criterion, which breaks the bound wave if
sigma_max = L/(e l_b) >= 1 (ringing.py --bound), and the model's, in time, which breaks it if either damping makes a
shock at x_N <= 2 L. A verdict is met if the run has a shock at x_N <= 2 L when it says the wave breaks, and none there
when it says it does not.
The ripple leaves the driven theory (|c1/c1_4a| below 0.95 for good) at eps = 0.0025: at 128 cells within 0.05 of the
first batch's 1.20; at 256 cells not before 1.20 (it came later at 128 than at 64 cells).
The ripple's lead over 4a (mean over 0.5 <= t <= 1, eps = 0.0025): 3.2 deg at 128 and 5.1 at 64 cells in the first
batch. At 256 cells 2.0-2.3 deg if it falls with the cell size as the first two resolutions say, 3.2 if it does not.
"""


def f(v, w='5.2f'):
    return ' '.join(' ' * (int(w[0]) - 1) + '-' if not np.isfinite(a) else format(a, w) for a in v)


def sha(path):
    with open(path, 'rb') as g:
        return hashlib.sha1(g.read()).hexdigest()


def par_of(name):
    p = os.path.join(WICE2, f'{name}.par')
    return p if os.path.exists(p) else os.path.join(OUTDIR, name, 'run.par')


def cells_of(par):
    return int(round(0.1 / (float(sw.read_par([par])['meshlist']['xprobmax1'])
                            / int(sw.read_par([par])['meshlist']['domain_nx1']))))


def run_models(name, both=True, reflect=True):
    """[(damping, setup, {'free': record, 'reflect': record})] at the run's
    resolution; with both False the young wave's damping only, with reflect
    False 'free' only"""
    par = par_of(name)
    cells = cells_of(par)
    p = sw.read_par([par])
    eps, tmax = float(p['usr_list']['wave_amp']), float(p['stoplist']['time_max'])
    out, s = [], None
    d = r.temp_run(par)
    try:
        for damp, din in DAMP[cells][:2 if both else 1]:
            if cells == 256:
                kw = dict(damp_in=din, incident='plane')
            elif abs(eps - 0.01) < 1e-9:
                kw = dict()
            else:
                kw = dict(damp_in=din)
            if s is None or kw:
                s = r.Setup(d, 6, tmax, cells, damp, **kw)
            s.damp, s.eps, s.cells = damp, eps, cells
            m = {q: r.model(s, s.lin, q == 'reflect', r.XN) for q in (('free', 'reflect') if both and reflect
                                                                       else ('free',))}
            out.append((damp, s, m))
    finally:
        shutil.rmtree(d)
    return out


_CACHE = {}


def front(name):
    """(t, |A_tr|/eps) of the free model at the young wave's damping, cached"""
    if name not in _CACHE:
        m = run_models(name, both=False)[0][2]['free']
        _CACHE[name] = (m.t, m.front)
    return _CACHE[name]


def measured(name):
    z = h.load(name)
    return z['t'], np.nan_to_num(np.abs(z['tr1']) / z['eps'])


def anchored(t, name, anchor, how, model=None):
    """|A_tr| of name at t from the anchor run: the anchor times the model's
    ratio, and past the anchor's end (or past T_ANCHOR for 'time') the model
    times its ratio there"""
    tm, am = model if model is not None else front(name)
    ta, aa = measured(anchor)
    tn, an = front(anchor)
    stop = T_ANCHOR if 'time' in how else ta[-1]
    tc = np.minimum(t, stop)
    with np.errstate(divide='ignore', invalid='ignore'):
        ratio = np.interp(tc, ta, aa) / np.interp(tc, tn, an)
    return np.interp(t, tm, am) * ratio


def control_error(name, anchor, how):
    t, a = measured(name)
    stop = min(t[-1], 1e9 if how != 'time' else t[-1])
    tt = np.array([v for v in (0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0, 1.25, 1.5, 1.75, 2.0, 2.25, 2.45, 2.75, 2.95)
                   if v <= stop + 1e-6 and (how != 'time' or v > T_ANCHOR + 1e-6)])
    pred = anchored(tt, name, anchor, how)
    return tt, np.interp(tt, t, a), pred


def times(tmax):
    return np.array([v for v in (0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0, 1.25, 1.5, 1.75, 2.0, 2.2, 2.5, 2.75, 3.0)
                     if v < tmax + 0.01])


def main():
    if os.path.exists(PATH):
        raise SystemExit(f'{PATH} exists')
    have = [n for n in RUNS if os.path.exists(os.path.join(OUTDIR, n))]
    if have:
        raise SystemExit(f'not a prediction any more: {have} exist')
    r.sh.XN = r.XN
    out = [f'Predictions for the second batch of wICE runs (predict_wice2.py), {datetime.datetime.now():%Y-%m-%d %H:%M}',
           '', 'Made before any output of these runs was here. Model: ringing.py, incident harmonics up to 6 k, the '
           'damping at the run\'s resolution: 0.0072 and 0.013 per unit time at the fundamental at 128 cells (a young '
           'and an old wave), times 2^-3.1 at 256 cells, n^3.1 times that at harmonic n. At 256 cells the incident wave '
           'is a plane wave damped as the scheme damps it there.',
           'Amplitudes per eps. |A_tr|: at the front, harmonics.py\'s window. SHA-1 of what made this:']
    for p in ['predict_wice2.py', 'ringing.py', 'make_wice.py'] + [f'wice2/{n}.par' for n in RUNS]:
        out.append(f'   {sha(os.path.join(HERE, p))}  {p}')
    out += ['', '', 'CONTROLS: each kind of anchoring on runs that exist; |A_tr| of the run and as anchored, and the '
            'largest error from t = 0.2 on', '']
    worst = {}
    for name, anchor, how in CONTROLS:
        tt, run_a, pred = control_error(name, anchor, how)
        err = np.abs(pred / run_a - 1)
        worst[how] = max(worst.get(how, 0), np.nanmax(err))
        out += [f'== {name} from {anchor} ({how})', f'   t =         {f(tt)}', f'   run         {f(run_a)}',
                f'   anchored    {f(pred)}', f'   error (%)   {f(100 * err, "5.1f")}; largest {100 * np.nanmax(err):.1f}%']
        print(out[-5], flush=True)
    tol = {k: max(0.03, math.ceil(100 * v) / 100) for k, v in worst.items()}
    out += ['', 'tolerance by kind of anchoring: ' + ', '.join(f'{k} {100 * v:.0f}%' for k, v in tol.items())]
    out += [RULE, '', 'PREDICTIONS', '']
    bound = {n: r.bound_numbers(par_of(n), eps=(float(sw.read_par([par_of(n)])['usr_list']['wave_amp']),))
             for n in RUNS if 'acp' in n}
    for name, (anchor, how) in RUNS.items():
        res = run_models(name)
        s = res[0][1]
        eps, cells, tt = s.eps, s.cells, times(s.t[-1])
        lam = r.lam_ratio(s)
        scale_eps = (0.01 / eps)**(2 / 3)
        lo, hi = (0.1, 0.1) if eps >= 0.01 - 1e-9 else (0.1 * scale_eps, 0.25 * scale_eps)
        rules = [('at the run\'s resolution', 1.0, CEILING[cells])]
        if cells == 256:
            rules.append(('as steep as a shock at 128 cells', 0.5, CEILING[128]))
        out += [f'== {name}: eps = {eps:g}, {cells} cells, t = {s.t[-1]:g}; anchored on {anchor} ({how})',
                f'   x_N                       {o.row_x()}']
        for rl, scale, ceil_ in rules:
            first = [r.first_shocks(m['free'], lam, scale, ceil_) for _, _, m in res]
            verdict, a0, a1 = [], [], []
            for i in range(len(r.XN)):
                c = [np.isfinite(q[i]) for q in first]
                v = 'open' if any(c) != all(c) else 'shock' if all(c) else 'no'
                verdict.append(v)
                a0.append(min(q[i] for q in first) - lo if v == 'shock' else np.nan)
                a1.append(max(q[i] for q in first) + hi if v == 'shock' else np.nan)
            out += [f'   PREDICTED ({rl})', '                             ' + ' '.join(f'{v:>5s}' for v in verdict),
                    f'     from t, earliest        {f(a0)}', f'             latest          {f(a1)}']
            for (damp, _, m), q in zip(res, first):
                out.append(f'     free, damping {damp:<10.3g}{f(q)}')
            for damp, _, m in res:
                out.append(f'     reflect, damping {damp:<7.3g}{f(r.first_shocks(m["reflect"], lam, scale, ceil_))}')
        out.append(f'   t =                       {f(tt)}')
        for damp, _, m in res:
            a = np.nan_to_num(anchored(m['free'].t, name, anchor, how, model=(m['free'].t, m['free'].front)))
            c = m['free'].t > 0.199
            sig = np.r_[0, np.cumsum(0.5 * (a[1:] + a[:-1]) * np.diff(m['free'].t))] / s.unit
            out += [f'   |A_tr| PREDICTED, {damp:<8.3g}{f(np.interp(tt, m["free"].t, a))}',
                    f'     free model            {f(np.interp(tt, m["free"].t, m["free"].front))}',
                    f'     sigma_tr = 1 at {o.when(m["free"].t, sig):.3f}; largest {a[c].max():.2f} at t = '
                    f'{m["free"].t[c][a[c].argmax()]:.2f}']
        out.append(f'     tolerance {100 * tol.get(how.split(",")[0], 0.03):.0f}% ({how.split(",")[0]})'
                   + (f', after t = {T_ANCHOR:g} {100 * tol["time"]:.0f}% (time)' if 'time' in how else ''))
        if name in bound:
            b = bound[name]
            q = b['per'][eps]
            near = r.XN <= 2 * b['L'] + 1e-9
            model_breaks = any(np.isfinite(r.first_shocks(m['free'], lam, 1.0, CEILING[cells])[near]).any()
                               for _, _, m in res)
            out += [f'   bounded growth: L = {b["L"]:.4f}, |v_g| = {abs(b["vg"]):.4f}, |A| = {b["amp"]:.2f}, '
                    f'l_b = {q["lb"]:.4f}, sigma_max = L/(e l_b) = {q["smax"]:.2f}; t_b(A) = {q["t1"]:.3f}, beat with '
                    f'the cut-off wave T = {2 * math.pi / abs(b["dw"]):.2f}',
                    f'     PREDICTED at x_N <= 2 L = {2 * b["L"]:.3f}: by the steady criterion '
                    f'{"breaks" if q["smax"] >= 1 else "does not break"}; by the model (time domain) '
                    f'{"breaks" if model_breaks else "does not break"}']
        out.append('')
        print('\n'.join(out[-8:]), flush=True)
    with open(PATH, 'w') as g:
        g.write('\n'.join(out) + '\n')
    os.chmod(PATH, 0o444)
    print(f'wrote {PATH}, SHA-1 {sha(PATH)}')


def addendum():
    """sigma_tr = 1, from the anchored |A_tr| (the first file divided 0 by 0
    at t = 0 there, which left it NaN) and from the free model"""
    if os.path.exists(PATH_ADD):
        raise SystemExit(f'{PATH_ADD} exists')
    have = [n for n in RUNS if os.path.exists(os.path.join(OUTDIR, n))]
    if have:
        raise SystemExit(f'not a prediction any more: {have} exist')
    r.sh.XN = r.XN
    out = [f'Addendum to wice2_predictions.txt (predict_wice2.py --addendum), {datetime.datetime.now():%Y-%m-%d %H:%M}',
           '', 'Made before any output of the runs was here. The first file left the time of sigma_tr = 1 NaN: its '
           'anchored |A_tr| divided 0 by 0 at t = 0. Here it is, from the same anchoring with that one value set to '
           'zero, and from the free model alone. sigma_tr = int |A_tr| dt / (0.01 t_b) at the front (harmonics.py\'s '
           'window). Judged as the first file judges |A_tr|: met within 0.05 in t (0.1 at eps = 0.0025).',
           'SHA-1 of what made this, and of the first file:']
    for p in ['predict_wice2.py', 'ringing.py', 'make_wice.py'] + [f'wice2/{n}.par' for n in RUNS]:
        out.append(f'   {sha(os.path.join(HERE, p))}  {p}')
    out += [f'   {sha(PATH)}  wice2_predictions.txt', '',
            f'   {"run":<26s}{"damping":>9s}   sigma_tr = 1 at: anchored, model;  sigma_tr at the end: anchored, model']
    for name, (anchor, how) in RUNS.items():
        for damp, s, m in run_models(name, reflect=False):
            t, fm = m['free'].t, np.nan_to_num(m['free'].front)
            a = np.nan_to_num(anchored(t, name, anchor, how, model=(t, m['free'].front)))
            sig = [np.r_[0, np.cumsum(0.5 * (v[1:] + v[:-1]) * np.diff(t))] / s.unit for v in (a, fm)]
            out.append(f'   {name:<26s}{damp:>9.3g}   {o.when(t, sig[0]):8.3f} {o.when(t, sig[1]):8.3f}'
                       f'          {sig[0][-1]:8.2f} {sig[1][-1]:8.2f}')
            print(out[-1], flush=True)
    with open(PATH_ADD, 'w') as g:
        g.write('\n'.join(out) + '\n')
    os.chmod(PATH_ADD, 0o444)
    print(f'wrote {PATH_ADD}, SHA-1 {sha(PATH_ADD)}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--addendum', action='store_true', help='the times of sigma_tr = 1, after the first file')
    if ap.parse_args().addendum:
        addendum()
    else:
        main()
