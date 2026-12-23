"""Predictions for the third batch of wICE runs (wice3/, make_wice3.py), made
before the runs, each of them twice:

  theory   the equations alone: the linear theory (shock_waves.FreeRipple,
           SwitchOn) with what the front makes of itself and of the wave that
           drives it (second_order.py), and no more dissipation than ends a
           kink;
  scheme   the same with the scheme's error at the run's resolution: the
           offset delta of the front's response and the factor by which a
           captured front answers a wave more strongly (emission.py), both
           measured on runs that exist (sources), and the damping of the
           waves on either side of it (wave_damping).

The shocklets behind the strongly driven front come from ringing.py's model,
fed with the ripple found here.

Each way of using a short run for a longer one is tried first on runs that
exist (controls), and the tolerances of the reading rule come from these.

    python predict_wice3.py [--workers N]   # OUTDIR/wice3_predictions.txt and .json, read-only
    python predict_wice3.py --draft FILE    # the same to FILE.txt, .json, with the runs there or not

It stops if its files, or any of the runs, exist.
"""
import argparse
import datetime
import hashlib
import json
import math
import os
import shutil

import numpy as np

import emission as e
import harmonics as h
import make_wice3 as mw
import off_critical as o
import ringing as r
import second_order
from emission import OUTDIR, ShockSolution, mp, sw

PATH = os.path.join(OUTDIR, 'wice3_predictions')
K = e.K
DAMP_IN = {64: 0.042, 128: 0.0048, 256: 0.0048 * 2**-h.POWER}       # the incident wave's (wave_damping)
MADE_BY = ['predict_wice3.py', 'make_wice3.py', 'make_pars.py', 'emission.py', 'second_order.py', 'ringing.py',
           'harmonics.py', 'off_critical.py', '../shock_wall/shock_waves.py']
FREE = {4.0: {32: 'wall_free_hlld_blend_m4_t2_n32', 64: 'wall_free_hlld_blend_m4', 128: 'wall_free_hlld_blend_m4_t05_n128'},
        2.6: {32: 'wall_free_hlld_blend_m26_t2_n32', 64: 'wall_free_hlld_blend_m26',
              128: 'wall_free_hlld_blend_m26_e0004_t05_n128'}}
DRIVEN = {32: 'wall_em_hlld_blend_m4_e00001_n32', 64: 'wall_em_hlld_blend_m4_e00001',
          128: 'wall_em_hlld_blend_m4_e000005_t05_n128'}
STRONG = 'wall_em_hlld_blend_m4_e0002_t14'
SHORT, LONG = (0.1, 0.35), (0.3, 1.85)      # windows for delta: what a run to 0.5 has, and one to 2
KINK = 0.4
NEAREST = 0.04              # nearer to the front the runs do not separate the fast wave well
ASKED = {3.0e-3: 'levels off at 3.2 (t = 1.2); linear theory 6.8 at the end', 1.0e-2: 'peaks at 1.6 (t = 0.5); linear theory 3.7 at the end'}
TIMES = (0.5, 1.0, 2.0, 3.0, 4.0, 5.0, 5.8)
TIMES_STRONG = {3.0e-3: (0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 1.9), 1.0e-2: (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.75, 0.9)}


def record(name):
    return e.Record(os.path.join(OUTDIR, name))


def grid(tmax):
    return np.arange(int(tmax / e.DT + 1e-6) + 1) * e.DT


def at(t, y, times):
    return np.array([y[int(round(v / e.DT))] for v in times])


def plain(v):
    """v for json: complex numbers as [real, imaginary]"""
    if isinstance(v, dict):
        return {str(k): plain(a) for k, a in v.items()}
    if isinstance(v, (tuple, list, np.ndarray)):
        return [plain(a) for a in v]
    return [float(v.real), float(v.imag)] if np.iscomplexobj(v) else float(v)


def f(v, w='6.2f'):
    return ' '.join(format(a, w) if np.isfinite(a) else ' ' * (int(w.split('.')[0].strip('+')) - 1) + '-' for a in v)


# ---------------------------------------------------------------------------
# the scheme's error, from the runs that exist
# ---------------------------------------------------------------------------

def linear_part(rec, res):
    """The run's part at azimuth 180 without what the ripple makes of itself,
    which a slope of 0.01 lets it feel, with the front's error of the last
    fit in res"""
    th = e.free_theory(rec.sol, rec.ky, res['t'], res['zeta0'] * rec.ky, rec.cells, (0.0, res['front-'][0]))
    with np.errstate(divide='ignore', invalid='ignore'):
        return np.where(np.abs(th['-']) > 0, res['run-'] * th['-lin'] / th['-'], res['run-'])


def fronts_error(rec, res, window):
    """What the scheme makes of a free ripple in the window: {side: (the
    front's own part of delta, factor)} at azimuth 180 (-) and 0 (+), and all
    of delta at 180 (total), which the driven front takes"""
    emits, nu = float(rec.par['usr_list']['mach_a']) > 3, e.NU[rec.cells]
    q, out = dict(res), {}
    for _ in range(4 if emits else 1):
        d = e.scheme_shift(q, *window, '-', nu)
        out['-'] = q['front-'] = d['delta'], d['factor']
        if emits:
            q['run-'] = linear_part(rec, dict(res, **{'front-': out['-']}))
    d = e.scheme_shift(res, *window, '+', nu)
    out['+'] = d['delta'], d['factor']
    out['total'] = e.scheme_shift(q, *window)['delta']
    return out


def sources():
    """{M_A: {cells: fronts_error, and with driven the factor by which the
    front answers a wave more strongly}}; the free runs {(M_A, cells):
    (record, analysis)}; the report"""
    err, runs, out = {}, {}, []

    def line(d):
        return ', '.join(f'{d[s][0]:.2f} x {abs(d[s][1]):.3f} {e.deg(d[s][1]):+.0f} deg' for s in '-+')
    for mach, names in FREE.items():
        err[mach] = {}
        out.append(f'   M_A = {mach:g}: the front\'s own part of delta, and the factor, at azimuth 180, 0; the waves behind it are '
                   'damped at NU')
        for cells, name in names.items():
            rec = record(name)
            res = e.free_run(rec)
            runs[mach, cells] = rec, res
            w = SHORT if res['t'][-1] < 1 else LONG
            d = err[mach][cells] = fronts_error(rec, res, w)
            d['short'] = dict(d) if w == SHORT else fronts_error(rec, res, SHORT)
            out.append(f'     {cells:3d} cells  {line(d)} (t = {w[0]:g} to {w[1]:g}); all of delta at 180: {d["total"]:.2f}  {name}')
            if w == LONG:
                out.append(f'                {line(d["short"])} (t = {SHORT[0]:g} to {SHORT[1]:g}); {d["short"]["total"]:.2f}')
    # 256 cells: the front's part as c1 h + c2 h^2 in the cell size h
    q = {n: err[4.0][n]['short'] for n in (64, 128)}
    err[4.0][256] = {s: (0.75 * q[128][s][0] - 0.125 * q[64][s][0], 1.0) for s in '-+'}
    out.append(f'     256 cells  {line(err[4.0][256])}: from 64 and 128 as c1 h + c2 h^2 in the cell size h')
    for cells, name in DRIVEN.items():
        d = e.driven_run(record(name), {c: dict(delta=v['total']) for c, v in err[4.0].items() if c != 256})
        err[4.0][cells]['driven'] = d['factor']
        out.append(f'     {cells:3d} cells  the front answers a wave {abs(d["factor"]):.3f} times as strongly, '
                   f'{e.deg(d["factor"]):+.1f} deg (misfit {d["misfit"]:.3f})  {name}')
    return err, runs, out


def for_driven(err):
    """err[4.0] as emission.DrivenTheory wants it"""
    return {c: dict(delta=d['total'], **({'factor': d['driven']} if 'driven' in d else {}))
            for c, d in err.items() if 'total' in d}


# ---------------------------------------------------------------------------
# the runs, by the theory and with the scheme's error
# ---------------------------------------------------------------------------

def with_error(sol, t, slope, cells, d):
    """a free ripple with the scheme's error d (fronts_error)"""
    th = e.free_theory(sol, K, t, slope, cells, (d['+'][0], d['-'][0]))
    for s in '-+':
        th[s] = th[s] * d[s][1]
    return th


def free_pair(run, err, t):
    """(theory, scheme) of a free ripple"""
    sol = ShockSolution(mp.shock_par(run.mach))
    return e.free_theory(sol, K, t, run.amp), with_error(sol, t, run.amp, run.cells, err[run.mach][run.cells])


def arrivals(par, t, cells=None, nin=6):
    """the incident wave's harmonics at the front, per wave_amp: a simple
    wave's, or damped by the scheme on the way"""
    sol = ShockSolution(par)
    wave = sw.IncidentWave(sol, par)
    inter = sw.Interaction(sol, wave)
    tb = h.breaking_time(sol.upstream(), sol.gamma, wave.kvec, wave.dq, wave.omega)
    age = h.age(inter, np.array([sol.shock_position(v) for v in t]), t)
    if cells:
        return r.plane_wave(age, tb, DAMP_IN[cells], nin)
    return [(-1j)**(n - 1) * h.simple_wave(age / tb, n) for n in range(1, nin + 1)]


def driven_pair(par, cells, err, t):
    """(theory, scheme) of a driven front: DrivenTheory and its harmonics"""
    out = []
    for c in (None, cells):
        th = e.DrivenTheory(par, t, arrivals(par, t, c), c, for_driven(err[4.0]) if c else None, nmax=32)
        out.append((th, th.steepen()))
    return out


def kink(t, two):
    """when the second harmonic of the slope over its first, two, reaches the
    0.4 that a simple wave has when it breaks"""
    late = np.nonzero((two >= KINK) & (t > 0.1))[0]
    return t[late[0]] if len(late) else np.nan


def waves_behind(job):
    """ringing.py's model of the wave behind a strongly driven front, fed
    with the ripple (t, harmonics): the record at off_critical.XN"""
    par, cells, ideal, ripple = job
    tmax = float(sw.read_par([par])['stoplist']['time_max'])
    d = r.temp_run(par)
    try:
        kw = dict(damp_in=0.0, fine_t=4 if tmax < 1.5 else 2, filt=200.0) if ideal else dict(damp_in=DAMP_IN[cells])
        s = r.Setup(d, 6, tmax, cells, 0.0 if ideal else e.NU[cells], incident='plane', span=12.0, **kw)
        field = s.front(second_order.at_emission(s.inter.sol, s.inter.kt[0]), 16, ripple)[2]
        rec = r.model(s, field)
    finally:
        shutil.rmtree(d)
    return dict(t=rec.t, G=rec.G, width=rec.width, A=np.abs(rec.A[..., 1]), front=rec.front, lam=r.lam_ratio(s), unit=s.unit)


# ---------------------------------------------------------------------------
# what is known already: the same on runs that exist
# ---------------------------------------------------------------------------

def controls(err, runs):
    """The 64-cell runs from their first half unit of time, as the 128-cell
    ones are predicted here: (report, errors)"""
    out, worst = ['CONTROLS: the runs at 64 cells predicted from their start (t < 0.5) alone, as those at 128 cells are below; '
                  'run over prediction', ''], {}
    for mach in (4.0, 2.6):
        rec, res = runs[mach, 64]
        t, tt = res['t'], (0.5, 1.0, 1.5, 2.0, 2.5, 2.8)
        th = with_error(rec.sol, t, res['zeta0'] * rec.ky, 64, err[mach][64]['short'])
        for side, az in (('-', 180), ('+', 0)):
            q = at(t, res['run' + side] / np.where(th[side] == 0, 1, th[side]), tt)
            q0 = at(t, res['run' + side] / np.where(res['theory' + side] == 0, 1, res['theory' + side]), tt)
            worst[f'free {mach:g} {az}'] = float(np.abs(np.abs(q) - 1).max())
            out += [f'   free ripple, M_A = {mach:g}, azimuth {az}, at t =  {f(tt)}', f'     over the prediction          {f(np.abs(q), "6.3f")}; '
                    f'phase (deg) {f(np.degrees(np.angle(q)), "+6.0f")}', f'     over the theory alone        {f(np.abs(q0), "6.3f")}']
    short = {c: dict(delta=err[4.0][c]['short']['total']) for c in (32, 64)}
    rec = record(DRIVEN[64])
    short[64]['factor'] = e.driven_run(rec, short, stop=SHORT[1])['factor']
    for name, tt in ((DRIVEN[64], (0.5, 0.75, 1.0, 1.25, 1.5, 1.85)), (STRONG, (0.25, 0.5, 0.75, 1.0, 1.2, 1.25))):
        rec = record(name)
        d = e.driven_run(rec, short)
        q, q0 = (at(d['t'], d['run'][1] / np.where(v == 0, 1, v), tt) for v in (d['steep'][1], d['linear'][1]))
        two = [at(d['t'], 2 * np.abs(a[2]) / np.maximum(np.abs(a[1]), 1e-12), tt) for a in (d['run'], d['steep'])]
        worst[f'driven {rec.amp:g}'] = float(np.abs(np.abs(q[1:]) - 1).max())
        out += [f'   driven, eps = {rec.amp:g}, at t =            {f(tt)}', f'     over the prediction          {f(np.abs(q), "6.3f")}; '
                f'phase (deg) {f(np.degrees(np.angle(q)), "+6.0f")}', f'     over the linear theory       {f(np.abs(q0), "6.3f")}',
                f'     second harmonic of the slope {f(two[0], "6.3f")}; predicted {f(two[1], "6.3f")}']
    # the wave behind that front (waves_behind), and what it would be behind one that does not steepen itself
    path = os.path.join(OUTDIR, STRONG, 'run.par')
    par = sw.read_par([path])
    t = grid(float(par['stoplist']['time_max']))
    th = e.DrivenTheory(par, t, arrivals(par, t, 64), 64, short, nmax=32)
    st = th.steepen()
    lin = np.zeros_like(st)
    lin[1:len(th.scheme)] = th.scheme[1:]
    models, run = [waves_behind((path, 64, False, (t, c))) for c in (st, lin)], r.sh.Run(STRONG, keep=False)
    i = o.XN >= NEAREST - 1e-9
    out += [f'   the wave behind this front, at x_N =   {f(o.XN[i])}; run | model | the same with a front that does not steepen itself']
    for v in (0.8, 1.0, 1.2, 1.3):
        j, *jm = (int(np.argmin(np.abs(q - v))) for q in (run.t, *(m['t'] for m in models)))
        for lab, a, b in (('steepness', run.G[j], 'G'), ('|A_tr|/eps', np.abs(run.A[j, :, 1]) / run.eps, 'A')):
            out.append(f'     t = {v:.1f}, {lab:10s}  {f(a[i], "5.2f")} | ' + ' | '.join(f(m[b][k][i], '5.2f') for m, k in zip(models, jm)))
    return out, worst


# ---------------------------------------------------------------------------
# the reading rule
# ---------------------------------------------------------------------------

RULE = """
READING RULE, fixed from the controls before the runs

What is measured, by emission.py from the records of the front (free_run, driven_run): |c_-| and |c_+|, the parts of a
free ripple at azimuths 180 and 0 per zeta_0; |zeta| k_y/eps of a driven one; its 2:1, the second harmonic of its slope
over the first (for the free ripples 2:1 is listed below but not judged); and the kink, when 2:1 first reaches 0.4, a
simple wave's when it breaks. Behind the strongly driven fronts also the fast wave, from the snapshots (shocklets.Run at
off_critical.XN). The last 0.15 of a record is left out.

The GPU test comes first: its records must agree with the CPU's (wice3/check_gpu.py), or no other run counts.

1. Each run against its two columns at the tabulated times; a column is met if the run is within the tolerance at every
   one of them. Tolerances: |c_-| at M_A = 4 and |zeta| 3% + 1% t; |c_-| at M_A = 2.6 and |c_+| at M_A = 4 10%; |c_+| at
   M_A = 2.6, which is under 0.004 from t = 2 on, 30%; |zeta| of the two strongly driven fronts 6% up to the kink and 12%
   after it; 2:1 25%, or 0.01 where that is more, from t = 0.2 until 0.4 after the kink, when it comes to hang on how the
   model damps the short harmonics; the time of the kink 25%. The runs at 64 cells: twice these, as the scheme's error is
   of first order in the cell size.
     "scheme" met, "theory" missed: the difference is the scheme's, and the theory holds once that is allowed for.
     both met: they are too close to tell apart there, and the run agrees with the theory.
     "theory" met, "scheme" missed: the error found in short runs does not apply to this one.
     both missed: the theory, or this use of it, fails there.
   In a driven run the scheme's error is the least certain, as the factor that a short run gives is too large, by 4% at
   64 cells (CONTROLS). It cannot hide the growth in the three long driven runs, whose two columns are 20 to 45% apart
   by t = 5.8.
2. The shock emits: at M_A = 4, |c_-(5.8)/c_-(2)| > 0.9, and over t = 0.5 to 5.85 a constant amplitude fits better than
   t^-3/2; at M_A = 2.6 the same ratio is below 0.6. Both must hold.
3. The ringing is neutral: g, the slope of ln|c_-(run)/c_-(theory)| over t = 0.5 to 2 (emission.growth), at 64, 128 and
   256 cells, plus the damping NU of the waves at each, extrapolated to zero cell size (emission.to_zero) by a line
   through 128 and 256 cells and by a parabola through all three. Met if both are within 0.015 of zero. Above 0.03 in
   both, the ringing grows by itself, which the linear theory excludes. Anything else is open.
4. The emission frequency is a resonance: from t = 5 to 5.8 the ripple at 87.0897 deg grows by more than 10% and that at
   87.2 by less than 5%, and at t = 5.8 the first is more than 20% above both others.
5. The front steepens itself: at eps = 0.003 and 0.01 the ripple is below 0.6 of the linear theory's at the last tabulated
   time, its largest value is within 12% of the predicted one, and the kink comes at the predicted time within 25%. The
   steep wave behind it is then the front's: the first shocklets are at the smallest x_N that counts, and come later
   farther out.
6. Shocklets behind the strongly driven front, by two resolutions only (off_critical.forms: from when on the front is as
   many cells wide in both, within 15%, and 1.7 times as steep in the finer), never by a width in cells. Per x_N bin
   from 0.04 on: where "scheme" has one, met if the runs have one within 0.15 (eps = 0.01) or 0.3 (0.003) of its time in
   t; where it has none, met if they have none. Bins where the model has one only in the last 0.15 are not counted. The
   model fails if it misses more than a quarter of the counted bins, both amplitudes together.
"""


def free_text(name, run, pair, t):
    """the lines and the numbers of a free ripple"""
    th, sc = pair
    tt = [v for v in TIMES if v < t[-1] - 0.14]
    out = [f'== {name}: free ripple, M_A = {run.mach:g}, {run.cells} cells, k_y zeta_0 = {run.amp:g}, t = {run.tmax:g}',
           f'   at t =                       {f(tt)}']
    num = dict(t=tt)
    for side, az in (('-', 180), ('+', 0)):
        a, b = at(t, th[side], tt), at(t, sc[side], tt)
        num['theory' + side], num['scheme' + side] = np.abs(a).tolist(), np.abs(b).tolist()
        num['phase' + side] = np.degrees(np.angle(b / a)).tolist()
        out += [f'   |c| at azimuth {az:3d}, theory     {f(np.abs(a), "6.4f")}', f'                       scheme     {f(np.abs(b), "6.4f")}',
                f'     phase, scheme - theory     {f(num["phase" + side], "+6.0f")} deg']
    if np.any(th['2:1']):
        num['two theory'], num['two scheme'] = at(t, th['2:1'], tt).tolist(), at(t, sc['2:1'], tt).tolist()
        out.append(f'   2:1, theory | scheme         {f(num["two theory"], "6.3f")} | {f(num["two scheme"], "6.3f")}')
    if t[-1] > 3:
        for lab, c in (('theory', th['-']), ('scheme', sc['-'])):
            q = e.rates(t, c, (0.5, t[-1] - 0.15))
            i, j = (int(round(v / e.DT)) for v in (2.0, 5.8))
            num[f'ratio {lab}'], num[f'fits {lab}'] = float(abs(c[j] / c[i])), [float(v) for v in q['res']]
            num[f'omega {lab}'] = float(abs(q['omega']))
            out.append(f'   azimuth 180, {lab}: |c(5.8)/c(2)| = {abs(c[j] / c[i]):.3f}; residual over t = 0.5 to {t[-1] - 0.15:.2f} of '
                       f'a constant amplitude {q["res"][0]:.3f}, of t^-3/2 {q["res"][1]:.3f}; omega = {abs(q["omega"]):.3f}')
    return out, num


def driven_text(name, run, pair, t):
    (th, a), (sc, b) = pair
    strong = run.amp > 1e-3
    tt = TIMES_STRONG[run.amp] if strong else TIMES
    lin = th.linear[1]
    ang = mp.ANGLES[run.angle][0]
    out = [f'== {name}: driven at {ang:g} deg, eps = {run.amp:g}, {run.cells} cells, t = {run.tmax:g}; omega_N - omega_e = '
           f'{abs(th.inter.omega_n) - th.so.om:+.3f}', f'   at t =                       {f(tt)}']
    num = {'t': list(tt), 'omega_N - omega_e': float(abs(th.inter.omega_n) - th.so.om)}
    for lab, c in (('linear', lin), ('theory', a[1]), ('scheme', b[1])):
        num[lab] = (np.abs(at(t, c, tt)) * th.ky).tolist()
        out.append(f'   |zeta| k_y/eps, {lab:6s}       {f(num[lab])}')
    num['phase'] = np.degrees(np.angle(at(t, b[1] / np.where(a[1] == 0, 1, a[1]), tt))).tolist()
    out.append(f'     phase, scheme - theory     {f(num["phase"], "+6.0f")} deg')
    for lab, c in (('theory', a), ('scheme', b)):
        two = 2 * np.abs(c[2]) / np.maximum(np.abs(c[1]), 1e-12)
        num['two ' + lab] = at(t, two, tt).tolist()
        end = t <= t[-1] - 0.15
        j = int(np.argmax(np.abs(c[1][end])))
        num['largest ' + lab] = float(np.abs(c[1][j]) * th.ky), float(t[j])
        num['kink ' + lab] = float(kink(t, two))
        level = t[int(np.argmax(np.abs(c[1]) >= 0.98 * np.abs(c[1][j])))]
        out.append(f'   2:1, {lab}                  {f(num["two " + lab], "6.3f")}; largest |zeta| k_y/eps {num["largest " + lab][0]:.2f} at '
                   f't = {t[j]:.2f}, 98% of it from {level:.2f}; kink '
                   + (f'at {num["kink " + lab]:.2f}' if np.isfinite(num['kink ' + lab]) else 'none'))
    if strong:
        still = float(np.abs(sw.SwitchOn(th.inter, run.tmax).ripple(np.array([run.tmax]))[0]) / run.amp * th.ky)
        num['linear at the end'] = float(np.abs(lin[-1]) * th.ky), still
        out.append(f'   the estimate to check: {ASKED[run.amp]}. Linear theory here: {num["linear at the end"][0]:.2f} at t = {run.tmax:g}, '
                   f'or {still:.2f} if the arriving wave did not steepen')
    return out, num


def text_of_predictions(workers=1):
    out = ['Predictions for the third batch of wICE runs (predict_wice3.py), ' + f'{datetime.datetime.now():%Y-%m-%d %H:%M}', '',
           'Made before any output of these runs was here. Each twice: "theory", the equations alone, and "scheme", with the '
           "scheme's error at the run's resolution.", 'SHA-1 of what made this:']
    here = os.path.dirname(os.path.abspath(__file__))
    for p in MADE_BY + [f'wice3/{n}.par' for n in [*mw.TEST, *mw.RUNS]] + ['wice3/check_gpu.py'] + [f'wice3/{n}.ref' for n in mw.TEST]:
        with open(os.path.join(here, p), 'rb') as g:
            out.append(f'   {hashlib.sha1(g.read()).hexdigest()}  {p}')
    err, runs, lines = sources()
    num = dict(scheme=plain(err))
    out += ['', "THE SCHEME'S ERROR, from runs that exist: 1/zeta_hat off by delta", ''] + lines + ['']
    print('\n'.join(out[-len(lines) - 3:]), flush=True)
    lines, worst = controls(err, runs)
    num['controls'] = worst
    out += lines + ['', 'largest error of the controls: ' + ', '.join(f'{k} {100 * v:.1f}%' for k, v in worst.items())]
    print('\n'.join(lines + out[-1:]), flush=True)
    out += [RULE, 'PREDICTIONS', '']
    num['runs'], grow, strong = {}, {}, {}
    for name, run in mw.RUNS.items():
        t = grid(run.tmax)
        if run.angle == 'free':
            pair = free_pair(run, err, t)
            lines, num['runs'][name] = free_text(name, run, pair, t)
            if run.mach > 3:
                grow[run.cells] = {k: e.growth({'t': t, 'run-': c['-'], 'theory-': e.free_theory(ShockSolution(
                    mp.shock_par(4.0)), K, t)['-']})[0] for k, c in zip(('theory', 'scheme'), pair)}
        else:
            par = sw.read_par([os.path.join(here, 'wice3', f'{name}.par')])
            pair = driven_pair(par, run.cells, err, t)
            lines, num['runs'][name] = driven_text(name, run, pair, t)
            if run.amp > 1e-3:
                strong.setdefault(run.amp, {})[run.cells] = name, t, pair[0][1], pair[1][1]
        out += lines + ['']
        print('\n'.join(lines) + '\n', flush=True)
    rec, res = runs[4.0, 64]
    g64 = e.growth(res)
    zero = {k: e.to_zero({n: g[k] + (e.NU[n] * -1 if k == 'theory' else 0) for n, g in grow.items()}) for k in ('theory', 'scheme')}
    num['growth'] = dict({k: {str(n): float(g[k]) for n, g in grow.items()} for k in ('theory', 'scheme')},
                         zero={k: [float(v) for v in z] for k, z in zero.items()}, run64=[float(v) for v in g64])
    out += ['== the growth of the ringing at M_A = 4 over the theory\'s, over t = 0.5 to 2', '   cells per wavelength          '
            + ' '.join(f'{n:8d}' for n in sorted(grow)) + '   zero cell size: line, parabola']
    for k in ('theory', 'scheme'):
        out.append(f'   {k:28s} ' + ' '.join(f'{grow[n][k]:+8.4f}' for n in sorted(grow)) + '   %+.4f, %+.4f' % zero[k])
    out += [f'   the run at 64 cells that exists (k_y zeta_0 = 0.01) has {g64[0]:+.4f}, its halves within {g64[1]:.4f}', '']
    print('\n'.join(out[-6:]), flush=True)
    jobs, key = [], []
    for eps, q in strong.items():
        for cells, (name, t, a, b) in sorted(q.items(), reverse=True):
            par = os.path.join(here, 'wice3', f'{name}.par')
            jobs.append((par, cells, False, (t, b)))
            key.append((eps, cells))
            if cells == 128:
                jobs.append((par, cells, True, (t, a)))
                key.append((eps, 'theory'))
    if workers > 1:
        import multiprocessing
        with multiprocessing.Pool(workers) as pool:
            recs = dict(zip(key, pool.map(waves_behind, jobs, chunksize=1)))
    else:
        recs = dict(zip(key, map(waves_behind, jobs)))
    num['shocklets'] = {}
    for eps in strong:
        lines, num['shocklets'][str(eps)] = shocklet_text(eps, *(recs[eps, k] for k in (128, 64, 'theory')))
        out += lines + ['']
        print('\n'.join(lines), flush=True)
    return out, num


def shocklet_text(eps, fine, coarse, ideal):
    """where and when the wave behind the front breaks"""
    class Rec:
        def __init__(self, q):
            self.t, self.G, self.width, self.front, self.eps = q['t'], q['G'], q['width'], q['front'], 1.0
            self.A = np.zeros(q['A'].shape + (2,))
            self.A[..., 1] = q['A']
    a, b, c = Rec(fine), Rec(coarse), Rec(ideal)
    unresolved, both = o.forms(a, b)
    first = r.first_shocks(c, ideal['lam'], 1.0, 9.3)
    tt = TIMES_STRONG[eps]
    end = a.t[-1] - 0.15
    out = [f'== the wave behind the front at eps = {eps:g} (wice_em_e{str(eps).replace(".", "")}_n128 and _n64)',
           f'   x_N                                       {o.row_x()}',
           f'   theory: as steep as a shock at 128 cells  {f(first, "5.2f")}',
           f'   scheme: a shocklet by two resolutions     {f(both, "5.2f")}   (counted: x_N >= {NEAREST:g}, before {end:.2f})',
           f'           64 cells stop resolving it        {f(unresolved, "5.2f")}',
           f'   |A_tr|/eps behind the front at t =   {f(tt)}']
    num = dict(xn=o.XN.tolist(), theory=first.tolist(), scheme=both.tolist(), unresolved=unresolved.tolist(), t=list(tt))
    for lab, q in (('theory', c), ('scheme 128', a), ('scheme 64', b)):
        num['A ' + lab] = np.interp(tt, q.t, np.nan_to_num(q.front)).tolist()
        out.append(f'     {lab:12s}                      {f(num["A " + lab])}')
    return out, num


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
    r.sh.XN = o.XN
    out, num = text_of_predictions(args.workers)
    with open(path + '.json', 'w') as g:
        json.dump(num, g, indent=1)
    with open(path + '.json', 'rb') as g:
        out += ['', f'The numbers, for the check: {os.path.basename(path)}.json, SHA-1 {hashlib.sha1(g.read()).hexdigest()}']
    with open(path + '.txt', 'w') as g:
        g.write('\n'.join(out) + '\n')
    for p in (path + '.txt', path + '.json'):
        if not args.draft:
            os.chmod(p, 0o444)
        with open(p, 'rb') as g:
            print(f'wrote {p}, SHA-1 {hashlib.sha1(g.read()).hexdigest()}')


if __name__ == '__main__':
    main()
