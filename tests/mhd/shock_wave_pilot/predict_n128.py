"""Predictions for the 128-cell runs of wice/, from the model of ringing.py
with the scheme's damping at 128 cells per wavelength.

The damping of the transmitted fundamental is wave_damping's down_n128_e00001,
0.0072 per unit time for a young wave and 0.013 for an old one, and n^3.1
times that for its harmonic n. Every run is predicted with both. The incident
wave is wave_damping's up_n128 at eps = 0.01; at other amplitudes its
harmonics are those of a plane wave damped at 0.0048 or 0.0084 n^3.1.

    python predict_n128.py      # OUTDIR/n128_predictions.txt, read-only; about 15 minutes

It stops if that file exists.
"""
import datetime
import hashlib
import os
import shutil
import tempfile

import numpy as np

import harmonics as h
import off_critical as o
import ringing as r
import shocklets as sh
from harmonics import HERE, OUTDIR, pw, sw

PATH = os.path.join(OUTDIR, 'n128_predictions.txt')
DAMP = {64: ((0.063, 0.042),), 128: ((0.0072, 0.0048), (0.013, 0.0084))}    # transmitted, incident
# the runs to predict, their runs at 64 cells
RUNS = {'wice_acm1_n128': 'wall_acm1_hlld_blend', 'wice_acm2_n128': 'wall_acm2_hlld_blend',
        'wice_ac_e00025_t2_n128': 'wall_ac_hlld_blend_e00025_t2',
        'wice_ac_e0001_t25_n128': 'wall_ac_hlld_blend_e0001_t25',
        'wice_ac_e00006_t3_n128': None, 'wice_ac_e00003_t3_n128': None}
# runs that exist, for the model's error: (run, at 64 cells)
CONTROLS = {'wall_ac_hlld_blend_n128': 'wall_ac_hlld_blend', 'wall_acp1_hlld_blend_n128': 'wall_acp1_hlld_blend',
            'wall_acm1_hlld_blend': None, 'wall_acm2_hlld_blend': None, 'wall_ac_hlld_blend_e0005_t15': None,
            'wall_ac_hlld_blend_e00025_t2': None, 'wall_ac_hlld_blend_e0001_t25': None}
EDGES = np.arange(0.02, 0.4201, 0.02)
BINS = 0.5 * (EDGES[1:] + EDGES[:-1])
AT = np.r_[r.XN, BINS]
NX = len(r.XN)
RULE = """
Reading rule, fixed from the controls above before any prediction below was computed

Primary: the 'free' model at both dampings. 'reflect' is reported, not judged. Shocks in the runs as in RULE_FINE of
off_critical.py (width <= 6 cells, level, gradient >= 0.8 * 9.3 lambda_tr/lambda_c), from t = 0.2 on.
  shock predicted      where both dampings make one. Met if the run has one there, from 0.1 before the earlier to 0.1
                       after the later of the two times at eps = 0.01. At lower eps the window is -0.1 to +0.25 times
                       (0.01/eps)^(2/3): the model broke early by up to 0.36 at eps = 0.005.
  no shock predicted   where neither does. Met if the run has none there.
  open                 where only one does, and at theta_c for x_N >= 0.2, where the model made shocks at 128 cells
                       that the run does not have. Not counted.
  |A_tr|               the anchored value: the run at 64 cells times model(128)/model(64). Met within 3% at every
                       tabulated t from 0.2 on (the controls: 2%). Without a run at 64 cells: the model times run/model of eps = 0.001 at
                       64 cells at the same t (its last value past 2.45), within 7%.
The model fails for a run if it misses more than a quarter of its counted x_N, or |A_tr| anywhere.
The cap at sigma_tr ~ 1 is physics and not the resolution if at eps = 0.0025 the largest |A_tr| is within 3% of the
anchored one and it comes to sigma_tr = 1 within 0.05 of the predicted time.
The two smallest amplitudes are linear to the extent that their |A_tr|/eps agree as predicted within 2%.
The ripple leaves the driven theory (|c1/c1_4a| below 0.95 for good) at 0.325 (0.01/eps)^(2/3), from the eps = 0.01
runs, to 2.0 (0.001/eps)^(2/3), from the eps = 0.001 run; not before t = 3 at eps = 0.0003.
Entropy at -2 deg: if its excess over the jumps' at 64 cells (2.6 times) is the floor of 64 cells, then at 128 cells
the measured entropy is within 2 standard errors or a factor 1.5 of that of the measured jumps, or above it by less
than 0.5e-5, what the smooth +1 deg run makes at 128 cells. The entropy of the run's jumps at x_N = 0.21-0.41 is the
model's over 1.3 to 2.3: the model made 1.3-1.4 times the run's at 128 cells (theta_c) and 1.9-2.3 times at 64 (-1
and -2 deg).
"""


def f(v, w='5.2f'):
    return ' '.join('    -' if not np.isfinite(a) else format(a, w) for a in v)


def sha(path):
    with open(path, 'rb') as g:
        return hashlib.sha1(g.read()).hexdigest()


def classify(rec, lam, cells):
    """[(class, from, smallest width, largest gradient)] at XN, from t = 0.2"""
    c = rec.t > 0.199
    q = type('Rec', (), dict(t=rec.t[c], eps=rec.eps, A=rec.A[c][:, :NX], G=rec.G[c][:, :NX], width=rec.width[c][:, :NX]))
    if cells == 64:
        return [(b[0], b[1], b[4], b[5]) for b in o.classify(q, lam)]
    return [(b[0] if b[0] in ('shock', 'weak') else 'no', *b[1:4]) for b in o.classify_fine(q, q, lam)]


def entropy(s, m, eps):
    """entropy of exact shocks of the model's jumps made from BINS[0] to each
    bin, t >= 0.7, per mass (shocklets.Run.heat and budget)"""
    inter, sol = s.inter, s.inter.sol
    k = s.k
    _, _, _, R = sh.fast_vector(inter, pw.scales(sol))
    pick, a, om = [0, 1, 2, 4, 5, 6], 0.04, abs(inter.omega_n - k @ inter.q2[1:4])
    ds3 = sh.weak_shock(sol.downstream()[pick], sol.gamma, k[:2] / s.kn, R[pick], a, om / s.kn) / a**3
    q = np.where(m.width[:, NX:] < sh.SHARP, ds3 * (m.jump[:, NX:] * eps)**3 * om / (2 * np.pi), 0)
    q = q[(m.t > 0.699)].mean(0)
    return np.r_[0, np.cumsum(0.5 * (q[1:] + q[:-1]))] * (EDGES[1] - EDGES[0]) / inter.q2[1]


def run_models(par, cells):
    """[(damping, setup, {'free': record, 'reflect': record})]"""
    out, s = [], None
    with tempfile.TemporaryDirectory() as d:
        shutil.copy(par, os.path.join(d, 'run.par'))
        p = sw.read_par([par])
        eps, tmax = float(p['usr_list']['wave_amp']), float(p['stoplist']['time_max'])
        first = abs(eps - 0.01) < 1e-9
        for damp, damp_in in DAMP[cells]:
            if s is None or not first:
                s = r.Setup(d, 6, tmax, cells, damp, None if first else damp_in)
            s.damp, s.eps = damp, eps
            m = {q: r.model(s, s.lin, q == 'reflect', AT) for q in ('free', 'reflect')}
            out.append((damp, s, m))
    return out


def times(tmax):
    return np.array([v for v in (0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0, 1.25, 1.5, 1.75, 2.0, 2.25, 2.45, 2.75, 2.95)
                     if v < tmax + 0.01])


def sigma1(t, a, unit):
    a = np.nan_to_num(a)
    return o.when(t, np.r_[0, np.cumsum(0.5 * (a[1:] + a[:-1]) * np.diff(t))] / unit)


def bins(lab, b):
    return [f'     {lab:<24s}' + ' '.join(f'{q[0]:>5s}' for q in b), f'       from t =              {f([q[1] for q in b])}',
            f'       smallest width        {f([q[2] for q in b], "5.1f")}',
            f'       largest gradient      {f([q[3] for q in b], "5.1f")}']


def measured(name):
    z = h.load(name)
    return z['t'], np.nan_to_num(np.abs(z['tr1']) / z['eps'])


def main():
    if os.path.exists(PATH):
        raise SystemExit(f'{PATH} exists')
    have = [n for n in RUNS if os.path.exists(os.path.join(OUTDIR, n))]
    if have:
        raise SystemExit(f'not a prediction any more: {have} exist')
    sh.XN = r.XN
    out = [f'Predictions for the 128-cell runs of wice/ (predict_n128.py), {datetime.datetime.now():%Y-%m-%d %H:%M}', '',
           'Made before any output of those runs was here. Model: ringing.py, incident harmonics up to 6 k, with the '
           'damping at 128 cells,', '0.0072 and 0.013 per unit time at the fundamental (a young and an old wave, '
           'wave_damping), n^3.1 times that at harmonic n.', 'Amplitudes per eps. |A_tr|: at the front, harmonics.py\'s '
           'window. Widths in cells, gradients over a sine\'s. SHA-1 of what made this:']
    for p in ['predict_n128.py', 'ringing.py'] + [f'wice/{n}.par' for n in RUNS]:
        out.append(f'   {sha(os.path.join(HERE, p))}  {p}')
    out += ['', '', 'CONTROLS: the same model on runs that exist', '']
    fronts = {}
    for name, coarse in CONTROLS.items():
        cells = 128 if 'n128' in name else 64
        res, run = run_models(os.path.join(OUTDIR, name, 'run.par'), cells), sh.Run(name)
        s, (tz, az) = res[0][1], measured(name)
        tt = times(run.t[-1])
        out += [f'== {name}: eps = {run.eps:g}, {cells} cells', f'   x_N                       {o.row_x()}']
        out += bins('run', classify(run, r.lam_ratio(s), cells))
        for damp, _, m in res:
            for q in m:
                out += bins(f'{q}, damping {damp:g}', classify(m[q], r.lam_ratio(s), cells))
        out += [f'   t =                       {f(tt)}', f'     |A_tr| run              {f(np.interp(tt, tz, az))}']
        for damp, _, m in res:
            fronts[name, damp] = m['free'].t, m['free'].front
            out += [f'     {q + f", damping {damp:g}":<24s}{f(np.interp(tt, m[q].t, m[q].front))}' for q in m]
        if coarse:
            fronts_c = run_models(os.path.join(OUTDIR, coarse, 'run.par'), 64)[0][2]['free']
            tc, ac = measured(coarse)
            for damp, _, m in res:
                a = np.interp(tt, tc, ac) * np.interp(tt, m['free'].t, m['free'].front) / np.interp(tt, fronts_c.t, fronts_c.front)
                out.append(f'     anchored, {damp:<14g}{f(a)}')
        out.append(f'     sigma_tr = 1 at: run {sigma1(tz, az, s.unit):.3f}, free '
                   + ', '.join(f'{sigma1(m["free"].t, m["free"].front, s.unit):.3f}' for _, _, m in res)
                   + f'; largest |A_tr|: run {az.max():.2f}, free ' + ', '.join(f'{m["free"].front.max():.2f}' for _, _, m in res))
        if run.eps == 0.01:
            e = entropy(s, res[0][2]['free'], run.eps)
            sh.EDGES = EDGES
            _, _, p = sh.Run(name).budget()
            tb = np.array([t for t in run.t if t >= 0.09])
            out += [f'     entropy from x_N = {BINS[0]:.2f}, 1e-5, t >= 0.7, to x_N = 0.11, 0.21, 0.31, 0.41: the run\'s jumps '
                    f'{f(1e5 * p[tb > 0.699].mean(0)[[4, 9, 14, 19]])}; free {f(1e5 * e[[4, 9, 14, 19]])}']
        out.append('')
        print(name, flush=True)
    out += [RULE, '', 'PREDICTIONS', '']
    pair = {}
    for name, coarse in RUNS.items():
        res = run_models(os.path.join(HERE, 'wice', f'{name}.par'), 128)
        s = res[0][1]
        eps, tt, lam = s.eps, times(s.t[-1]), r.lam_ratio(s)
        critical = '_ac_' in name
        b = [classify(m['free'], lam, 128) for _, _, m in res]
        lo, hi = (0.1, 0.1) if eps == 0.01 else (0.1 * (0.01 / eps)**(2 / 3), 0.25 * (0.01 / eps)**(2 / 3))
        verdict, a0, a1 = [], [], []
        for i in range(NX):
            c = [q[i][0] == 'shock' for q in b]
            isopen = any(c) != all(c) or (critical and r.XN[i] > 0.199 and any(c))
            verdict.append('open' if isopen else 'shock' if all(c) else 'no')
            t = [q[i][1] for q in b]
            a0.append(min(t) - lo if verdict[-1] == 'shock' else np.nan)
            a1.append(max(t) + hi if verdict[-1] == 'shock' else np.nan)
        out += [f'== {name}: eps = {eps:g}, t = {s.t[-1]:g}' + (f' (at 64 cells: {coarse})' if coarse else ''),
                f'   x_N                       {o.row_x()}',
                '   PREDICTED                 ' + ' '.join(f'{v:>5s}' for v in verdict),
                f'     from t, earliest        {f(a0)}', f'             latest          {f(a1)}']
        for damp, _, m in res:
            for q in m:
                out += bins(f'{q}, damping {damp:g}', classify(m[q], lam, 128))
        out.append(f'   t =                       {f(tt)}')
        if coarse:
            tc, ac = measured(coarse)
            mt, mf = fronts[coarse, 0.063]
        else:
            tc, ac = measured('wall_ac_hlld_blend_e0001_t25')
            mt, mf = fronts['wall_ac_hlld_blend_e0001_t25', 0.063]
        for damp, _, m in res:
            t, a = m['free'].t, m['free'].front
            sel = np.minimum(t, 2.45)
            with np.errstate(divide='ignore', invalid='ignore'):
                anch = np.nan_to_num(a * np.interp(sel, tc, ac) / np.interp(sel, mt, mf))
            pair.setdefault(damp, {})[name] = t, a
            c = t > 0.199
            out += [f'   |A_tr| PREDICTED, {damp:<8g}{f(np.interp(tt, t, anch))}',
                    f'     free model            {f(np.interp(tt, t, a), "5.2f")}',
                    f'     sigma_tr = 1 at {sigma1(t, anch, s.unit):.3f} (free {sigma1(t, a, s.unit):.3f}); largest '
                    f'{anch[c].max():.2f} at t = {t[c][anch[c].argmax()]:.2f} (free {a[c].max():.2f})']
        if coarse:
            out.append(f'     the run at 64 cells     {f(np.interp(tt, tc, ac))}')
        if critical:
            out.append(f'   the ripple leaves the driven theory between t = {0.325 * (0.01 / eps)**(2 / 3):.2f} and '
                       f'{2.0 * (0.001 / eps)**(2 / 3):.2f}')
        else:
            out.append('   entropy of the model\'s jumps from x_N = 0.03, 1e-5, t >= 0.7, to x_N = 0.11, 0.21, 0.31, 0.41: '
                       + '; '.join(f'{damp:g}: {f(1e5 * entropy(s, m["free"], eps)[[4, 9, 14, 19]])}' for damp, _, m in res))
        out.append('')
        print(name, flush=True)
    out += ['== the linearity pair: |A_tr|/eps at eps = 0.0006 over that at 0.0003', f'   t =                       {f(times(3.0))}']
    for damp, q in pair.items():
        (t, a), (_, b) = q['wice_ac_e00006_t3_n128'], q['wice_ac_e00003_t3_n128']
        out.append(f'   PREDICTED, {damp:<15g}{f(np.interp(times(3.0), t, a) / np.interp(times(3.0), t, b), "5.3f")}')
    with open(PATH, 'w') as g:
        g.write('\n'.join(out) + '\n')
    os.chmod(PATH, 0o444)


if __name__ == '__main__':
    main()
