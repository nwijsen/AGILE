"""Does the breaking criterion of the critical angle hold on either side of
it? The runs at theta_c - 2, - 1, + 1 and + 2 degrees (make_pars.OFF).

Above theta_c the transmitted fast wave is bound to the shock: an element of
it stays, and its clock is sigma_tr = int |A_tr| dt / (0.01 t_b) at fixed
x_N. Below theta_c it leaves at v_gx > 0, and an element at x_N has
steepened only since it left the shock: the age clock integrates |A_tr|
along x_N = v_gx (t - t0) instead. The seeded ray clock refines that: an
element moves at the group speed of its local wave number, and leaves the
shock already steepened by the 2 k harmonic the incident wave brings.

    python off_critical.py --predict    # before the runs: OUTDIR/off_critical_predictions.txt
    python off_critical.py              # the runs against it: off_critical.txt and .png
    python off_critical.py --fine       # 128 cells against 64: off_critical_n128.txt

The second runs harmonics.py's analysis where its cache is missing.
"""
import argparse
import datetime
import math
import os

import numpy as np

import harmonics as h
from harmonics import OUTDIR, pw, sw
import shocklets as sh

NAMES = {-2: 'wall_acm2_hlld_blend', -1: 'wall_acm1_hlld_blend', 0: 'wall_ac_hlld_blend',
         1: 'wall_acp1_hlld_blend', 2: 'wall_acp2_hlld_blend'}
XN = np.array([0.0125, 0.025, 0.04, 0.07, 0.1, 0.15, 0.2, 0.3, 0.4])
RULE = """
Reading rule for a secondary shock at 64 cells, fixed before the runs

Set on the theta_c reference, with lambda_tr/lambda_c scaling the wavelength. A sine is 18 cells wide there and the
64-cell ceiling of the steepest gradient is 4.4 times a sine's. Per x_N bin, once |A_tr| > 0.2 eps, on means
over 0.1 in t (8 snapshots):
  shock        width <= 6 cells, changing by less than 1 cell over the next 0.1, and gradient >= 0.8 * 4.4
               lambda_tr/lambda_c. From: the middle of the first such window.
  no shock     gradient <= 2 and width >= 12 cells throughout.
  unresolved   everything else, whatever it looks like: stalled at >= 8 cells, or between 6 and 8.
The entropy budget (shock frame, from x_N = 0.03, the planar run's start-up noise taken out) over t >= 0.7 confirms a
shock if it is more than 2 standard errors above zero and within 2 standard errors or a factor 2 of exact shocks of
the measured jumps; it is not decisive if those predict less than 2 standard errors. A run has a confirmed shock
only with both. A shock by width and gradient alone is reported as that.
The ripple leaves the driven theory when |c1/c1_4a| stays below 0.95 to the end (theta_c: 0.325, at sigma_tr = 0.68),
and when |c1 - c1_4a| stays above 0.15 of the largest |c1_4a| so far (theta_c: about 0.5). The second is the one to
trust where the theory's ripple beats.
Which clock: at theta_c the front first got down to 6 cells 0.05 to 0.1 after sigma = 1. A clock is right in a bin if
the shock there comes 0 to 0.15 after its sigma = 1, and no shock comes where it stays below 1.

What separates the clocks: at -1 and -2 deg only the fixed-x_N clock puts a shock at x_N <= 0.04. At +1 and +2 deg
the fixed-x_N clock breaks the wave from the shock outward. A bound wave off resonance loses less ripple when it
breaks than at theta_c ("damped" below), so at +2 deg the ripple may hardly leave the theory even if it breaks.
The switch-on also excites the cut-off wave (v_gx = 0), which beats with the steady one, so |A_tr| does not settle
in 0.27/|dtheta| but oscillates to t = 1.
"""
FINE = {-2: 'wice_acm2_n128', -1: 'wice_acm1_n128', 0: 'wall_ac_hlld_blend_n128', 1: 'wall_acp1_hlld_blend_n128'}
# the scan at theta_c at 128 cells (wice/), with its runs at 64 cells
FINE_SCAN = {'wice_ac_e00025_t2_n128': 'wall_ac_hlld_blend_e00025_t2',
             'wice_ac_e0001_t25_n128': 'wall_ac_hlld_blend_e0001_t25',
             'wice_ac_e00006_t3_n128': None, 'wice_ac_e00003_t3_n128': None,
             'wice_acp05_n128': None, 'wice_acp1_e002_n128': None, 'wice_acp2_e002_n128': None,
             'wice_ac_e00025_t3_n128': 'wall_ac_hlld_blend_e00025_t2',
             'wice_ac_e00025_t22_n256': 'wice_ac_e00025_t2_n128'}
# the steepest gradient of a shock over a sine's, by cells per wavelength (measured at 64 and 128; at 256 the same
# growth again, as predict_wice2.py)
CEILING = {64: 4.4, 128: 9.3, 256: 9.3 * 2**1.08}
RULE_FINE = """
Reading rule at 128 cells against 64, fixed before the theta_c + 1 deg run at 128 cells

A shock is as many cells wide at both resolutions and its gradient follows the resolution (theta_c: 4.4 times a
sine's at 64 cells, 9.3 at 128). A smooth front is twice as many cells wide at 128 and its gradient stays. Per x_N
bin, once |A_tr| > 0.2 eps, on means over 0.1 in t:
  shock        width <= 6 cells at 128, changing by less than 1 cell over the next 0.1, and gradient >= 0.8 * 9.3
               lambda_tr/lambda_c. From: the middle of the first such window.
  no shock     at every time from 0.2 on (start-up noise before) the gradient at 128 is at most 1.25 times that at 64 and the width in cells at least
               1.6 times: the front at 64 cells was resolved, and is smooth.
  unresolved   everything else: a front that still sharpens with the resolution without getting down to a shock.
The run breaks if any bin has a shock, does not if every bin out to x_N = 0.1 has none, and is undecided otherwise.
If sigma_tr is the clock, the shock comes at x_N = 0.0125, 0.025, 0.04 within 0.15 after t = 0.38, 0.43, 0.50.
The entropy budget is measured as for theta_c at 128 cells (shocklets.py, no planar run) and judged as at 64 cells;
not decisive where exact shocks of the measured jumps make less than 2 standard errors.
"""
NU_BROKEN = (0.8, 1.2)      # the damping that reproduces the cap at theta_c


def clocks(A, t, x, vg, unit):
    """sigma on (t, x) from |A|(t, x), in units of unit = 0.01 t_b: at fixed
    x, and along the group ray x = vg (t - t0) since the shock"""
    dt = t[1] - t[0]
    here = np.zeros_like(A)
    here[1:] = np.cumsum(0.5 * (A[1:] + A[:-1]), axis=0) * dt
    ray = np.full_like(A, np.nan)
    if vg is not None and vg > 1e-3:
        u = np.linspace(0, 1, 161)
        dx = x[1] - x[0]
        for j in range(t.size):
            tau = np.minimum(x / vg, t[j])[None, :] * u[:, None]        # back along the ray
            ft, fx = (t[j] - tau) / dt, np.maximum(x - vg * tau, 0) / dx
            a = np.minimum(np.floor(ft + 1e-9).astype(int), t.size - 2)
            c = np.minimum(np.floor(fx + 1e-9).astype(int), x.size - 2)
            p, q = ft - a, fx - c
            v = ((1 - p) * ((1 - q) * A[a, c] + q * A[a, c + 1])
                 + p * ((1 - q) * A[a + 1, c] + q * A[a + 1, c + 1]))
            ray[j] = (0.5 * (v[1:] + v[:-1]) * np.diff(tau, axis=0)).sum(0)
    return here / unit, ray / unit


def seeded_rays(a1, a2, t, x, inter, gamma, k, unit):
    """sigma on (t, x) along the rays of the local wave number, from the
    complex envelopes a1 at k_t and a2 at 2 k_t of the linear theory. An
    element leaves the shock at sigma_0 = 2 |A_2/A_1| cos(its phase from the
    simple wave's -90 deg)"""
    A, q2 = np.abs(a1), inter.q2
    s = 1 if inter.omega_n - k @ q2[1:4] > 0 else -1

    def om(kx):
        kv = np.array([kx, *inter.kt])
        kn = np.linalg.norm(kv)
        return kv @ q2[1:4] + s * kn * math.sqrt(sw.fast_slow_speeds(q2[0], q2[4], q2[5:8], gamma, kv / kn)[1])

    g = np.linspace(-200, 200, 1601)
    vg = np.gradient([om(v) for v in g], g)
    one = np.where(A > 0, a1, 1.0)
    V = np.interp(np.gradient(np.unwrap(np.angle(one), axis=1), x, axis=1), g, vg)
    i0 = 4                                                  # the seed, just behind the shock
    seed = np.maximum(2 * (1j * a2[:, i0] / one[:, i0]**2).real * A[:, i0], 0)
    dt, out = t[1] - t[0], np.zeros_like(A)
    for j in range(1, t.size):
        xb = x - V[j] * dt
        new = (xb < 0) & (V[j] > 0)
        out[j] = (np.where(new, seed[j], np.interp(xb, x, out[j - 1]))
                  + A[j] / unit * np.where(new, np.minimum(x / np.maximum(V[j], 1e-9), dt), dt))
    return out, seed


def when(t, s, level=1.0):
    """first time s(t) reaches level, interpolated"""
    j = np.nonzero(s >= level)[0]
    if j.size == 0:
        return np.nan
    j = j[0]
    return t[j] if j == 0 else t[j - 1] + (level - s[j - 1]) / (s[j] - s[j - 1]) * (t[j] - t[j - 1])


def linear(off, tmax=1.0, dt=0.00625):
    """The linear theory of one run, driven by the incident wave as the scheme
    steepens it at this resolution (wave_damping)"""
    rundir = os.path.join(OUTDIR, NAMES[off])
    sol, wave, inter, swon = h.theory(rundir)
    k, l_tr, tb = h.trapped_mode(inter)
    mode = inter.modes[sw.families(inter)['fast'][0]]
    t = np.arange(int(round(tmax / dt)) + 1) * dt
    lam = 2 * math.pi / np.linalg.norm(wave.kvec)
    dx = lam / 64
    tb_in = h.breaking_time(sol.upstream(), sol.gamma, wave.kvec, wave.dq, wave.omega)
    xc = np.array([sol.shock_position(v) for v in t]) - 16 * dx
    A1, A2 = h.reference(dict(t_b=tb_in, eps=wave.amp, dx=dx), h.age(inter, xc, t))[:2]
    drv = h.driven(swon, t, A1)
    damped = [h.driven(sw.SwitchOn(inter, tmax, nu=nu), t, A1) for nu in NU_BROKEN]
    x = np.arange(0, 385) * dx
    L = sh.fast_vector(inter, pw.scales(sol))[0]
    ts = np.maximum(t, 1e-9)
    win = x[(x >= h.FRONT_LAMBDA[0] * lam + 2 * abs(inter.xi))
            & (x <= h.FRONT_LAMBDA[1] * lam + 2 * abs(inter.xi))]

    def front(th):
        return np.abs((th.field(ts, win, 'fast') @ l_tr).mean(1)) / wave.amp

    a1 = drv.field(ts, x) @ L / wave.amp
    inter2 = h.harmonic_interaction(rundir, 2)
    a2 = h.driven(sw.SwitchOn(inter2, tmax), t, -1j * A2).field(ts, x) @ L / wave.amp
    A = np.abs(a1)
    a = front(drv)
    A[0] = a1[0] = a[0] = 0.0
    r = dict(off=off, angle=math.degrees(math.atan2(wave.kvec[1], wave.kvec[0])), t=t, x=x, A=A,
             front=a, front_nom=front(swon), front_damped=[front(d) for d in damped],
             ripple=np.abs(drv.ripple(t)) / dx,
             damped=[np.abs(d.ripple(t)) / dx for d in damped],
             kx=mode['kx'], vg=mode['vgx'], tb=tb, lam=2 * math.pi / np.linalg.norm(k),
             steady=abs(inter.amps[sw.families(inter)['fast'][0]] * (L @ mode['r'])) / wave.amp,
             xi=abs(inter.xi) / dx, room=sol.xmax - np.array([sol.shock_position(v) for v in t]))
    unit = h.EPS_TRANS * tb / wave.amp
    r['unit'] = unit
    r['sig_front'] = np.r_[0, np.cumsum(0.5 * (a[1:] + a[:-1])) * dt] / unit
    r['here'], r['ray'] = clocks(A, t, x, r['vg'], unit)
    r['seeded'], r['seed'] = seeded_rays(a1, a2, t, x, inter, sol.gamma, k, unit)
    return r


def settle(t, a, tol=0.1):
    """when a(t) is within tol of its mean over the last quarter for good"""
    off = np.abs(a / a[t >= 0.75 * t[-1]].mean() - 1) > tol
    return t[min(np.nonzero(off)[0][-1] + 1, t.size - 1)]


def predictions(res):
    f = lambda v: ' '.join('    -' if not np.isfinite(a) else f'{a:5.2f}' for a in v)      # noqa: E731
    out = [f'Off the critical angle: predictions from the linear theory (off_critical.py --predict), '
           f'{datetime.datetime.now():%Y-%m-%d %H:%M}', '',
           'eps = 0.01, 64 cells per wavelength, t = 0 to 1. Theory: the switch-on response driven by the '
           'incident wave as the scheme steepens it (wave_damping up_n64). Amplitudes per eps. "Front": '
           "harmonics.py's window, 0.125-0.375 incident wavelengths + 2|xi| behind the shock. theta_c is the "
           'run already made, a check of the method (measured there: sigma_tr = 1 at 0.417, cap 1.82).', '']
    for r in res:
        t, x = r['t'], r['x']
        jt = [int(np.argmin(np.abs(t - v))) for v in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0)]
        t1 = when(t, r['sig_front'])
        a1 = np.interp(t1, t, r['front'])
        radiates = r['off'] < 0
        out += [f'== theta_c {r["off"]:+d} deg ({r["angle"]:.4f}), {NAMES[r["off"]]}' if r['off'] else
                f'== theta_c ({r["angle"]:.4f}), {NAMES[0]}',
                f'   transmitted fast wave: k_x = {r["kx"]:.2f}, '
                + (f'v_gx = {r["vg"]:.3f} (NIF)' if r['vg'] is not None else
                   f'bound, e-folding length {1 / r["kx"].imag:.4f}')
                + f', wavelength {r["lam"]:.4f}, t_b(0.01) = {r["tb"]:.3f}, steady |A_tr| '
                + ('at the shock ' if r['vg'] is None else '') + f'{r["steady"]:.2f}; steady ripple {r["xi"]:.3f} cells',
                '   t                      0.10  0.20  0.30  0.40  0.50  0.60  0.80  1.00',
                f'   |A_tr| at the front   {f(r["front"][jt])}' + (f'   within 10% of its final value from t = '
                                                                    f'{settle(t, r["front"]):.2f}' if r['off'] else ''),
                f'     wave not steepened  {f(r["front_nom"][jt])}',
                f'     damped at 0.8, 1.2  {f(r["front_damped"][0][jt])}\n                         '
                f'{f(r["front_damped"][1][jt])}',
                f'   sigma_tr at the front {f(r["sig_front"][jt])}',
                f'   ripple (cells)        {f(r["ripple"][jt])}',
                f'     damped over this    {f(r["damped"][0][jt] / r["ripple"][jt])}\n                         '
                f'{f(r["damped"][1][jt] / r["ripple"][jt])}',
                f'   fixed-x_N clock: sigma_tr = 1 at the front at t = {t1:.3f}; the ripple leaves the theory at '
                f'{when(t, r["sig_front"], 0.85):.2f}-{t1:.2f}; cap 1.05 * {a1:.2f} = {1.05 * a1:.2f} (the linear '
                f'|A_tr| goes on to {r["front"].max():.2f})']
        ix = [int(np.argmin(np.abs(x - v))) for v in XN]
        out += [f'   x_N                   {row_x()}', f'     |A_tr| at t = 0.5   {f(r["A"][int(np.argmin(np.abs(t - 0.5))), ix])}',
                f'     fixed-x_N sigma = 1 {f([when(t, r["here"][:, i]) for i in ix])}']
        ts = np.array([when(t, r['seeded'][:, i]) for i in range(x.size)])
        js = int(np.nanargmin(ts))
        out += [f'     seeded rays  = 1     {f(ts[ix])}',
                f'     (the seed sigma_0 at the shock, t = 0.2, 0.3, 0.4, 0.5: '
                f'{f([np.interp(v, t, r["seed"]) for v in (0.2, 0.3, 0.4, 0.5)])}; first at t = {ts[js]:.2f}, x_N = '
                f'{x[js]:.3f}; nearest at x_N = {x[np.isfinite(ts)].min():.3f})']
        if radiates:
            tr = np.array([when(t, r['ray'][:, i]) for i in range(x.size)])
            ok = np.isfinite(tr)
            jb = int(np.nanargmin(tr))
            xs = r['vg'] * r['unit'] / r['steady']
            out += [f'     age clock sigma = 1 {f(tr[ix])}',
                    f'   age clock: x_b = v_gx 0.01 t_b / |A_tr| = {xs:.3f}, reached at t >= {xs / r["vg"]:.2f}; with the '
                    f'switch-on |A_tr|(t, x_N), nearest break at x_N = {x[ok].min():.3f}, first at t = {tr[jb]:.2f} '
                    f'(x_N = {x[jb]:.3f}); sigma_age at the front never above '
                    f'{np.nanmax(r["ray"][:, (x > 0.0125) & (x < 0.0375)]):.2f}',
                    f'   x_b {"inside" if xs < 0.1 else "outside"} x_N < 0.1: no break at the front, the ripple stays on '
                    'the driven theory',
                    f'   room behind the shock: {np.interp(xs / r["vg"], t, r["room"]):.2f} when the wave reaches '
                    f'x_b, {r["room"][-1]:.2f} at the end; the wave itself gets to {r["vg"] * t[-1]:.2f}']
        else:
            out.append(f'   room behind the shock: {np.interp(t1, t, r["room"]):.2f} at sigma_tr = 1')
        out.append('')
    return '\n'.join(out)


def row_x():
    return ' '.join(f'{v:5.3g}' for v in XN)


# ---------------------------------------------------------------------------
# the runs against the predictions
# ---------------------------------------------------------------------------

WIN = 0.1                   # RULE's running window in t
BUDGET_FROM = 0.7
TIMES = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)


def linear_cached(off):
    """linear(off), kept in the run's directory"""
    path = os.path.join(OUTDIR, NAMES[off], 'linear.npz')
    if not os.path.exists(path):
        r = linear(off)
        np.savez(path, **{k: v for k, v in r.items() if v is not None})
    d = np.load(path)
    r = {k: (d[k].item() if d[k].ndim == 0 else d[k]) for k in d.files}
    r.setdefault('vg', None)
    return r


def running(t, v):
    """mean of v (nt, nx) over [t, t + WIN] for every t, NaN past the end"""
    out = np.full(v.shape, np.nan)
    for j in range(t.size):
        sel = (t > t[j] - 1e-9) & (t < t[j] + WIN - 1e-9)
        if t[j] + WIN <= t[-1] + 1e-9:
            out[j] = np.mean(v[sel], axis=0)
    return out


def classify(r, lam_ratio):
    """RULE per x_N bin: (class, time, mean width and gradient of the last
    window, the smallest mean width, the largest mean gradient)"""
    t, out = r.t, []
    W, G, A = (running(t, v) for v in (r.width, r.G, np.abs(r.A[..., 1]) / r.eps))
    step = int(round(WIN / (t[1] - t[0])))
    for i in range(len(XN)):
        ok = (t > 0.05) & np.isfinite(W[:, i]) & (A[:, i] > 0.2)
        if not ok.any():
            out.append(('weak', *[np.nan] * 5))
            continue
        w, g = W[:, i], G[:, i]
        level = np.r_[np.abs(w[step:] - w[:-step]), np.full(step, np.nan)]
        level = np.where(np.isfinite(level), level, np.r_[np.full(step, np.nan), np.abs(w[step:] - w[:-step])])
        hit = ok & (w <= 6) & (level < 1) & (g >= 0.8 * 4.4 * lam_ratio)
        last = np.nonzero(ok)[0][-1]
        if hit.any():
            c, when_ = 'shock', t[np.nonzero(hit)[0][0]] + 0.5 * WIN
        elif np.nanmax(g[ok]) <= 2 and np.nanmin(w[ok]) >= 12:
            c, when_ = 'none', np.nan
        else:
            c, when_ = 'unres', np.nan
        out.append((c, when_, w[last], g[last], np.nanmin(w[ok]), np.nanmax(g[ok])))
    return out


def cells(r):
    """cells per incident wavelength of a run"""
    return int(round(0.1 / r.dx))


def classify_fine(r, r64, lam_ratio, ceiling=9.3):
    """RULE_FINE per x_N bin: (class, time, smallest width, largest gradient,
    smallest width and largest gradient over those at 64 cells). Without a run
    at 64 cells (r64 None) only a shock is told apart ('-': none)"""
    t, out = r.t, []
    W, G, A = (running(t, v) for v in (r.width, r.G, np.abs(r.A[..., 1]) / r.eps))
    W64, G64 = ((np.array([np.interp(t, r64.t, v[:, i], right=np.nan) for i in range(len(XN))]).T
                 for v in (running(r64.t, r64.width), running(r64.t, r64.G))) if r64 is not None
                else (np.ones_like(W), np.ones_like(G)))
    step = int(round(WIN / (t[1] - t[0])))
    for i in range(len(XN)):
        w, g = W[:, i], G[:, i]
        ok = (t > 0.05) & np.isfinite(w) & np.isfinite(W64[:, i]) & (A[:, i] > 0.2)
        if not ok.any():
            out.append(('weak', *[np.nan] * 5))
            continue
        nxt = np.r_[np.abs(w[step:] - w[:-step]), np.full(step, np.nan)]
        prv = np.r_[np.full(step, np.nan), np.abs(w[step:] - w[:-step])]
        hit = ok & (w <= 6) & (np.where(np.isfinite(nxt), nxt, prv) < 1) & (g >= 0.8 * ceiling * lam_ratio)
        late = ok & (t > 0.199)
        rw, rg = (w / W64[:, i])[late].min(initial=9), (g / G64[:, i])[late].max(initial=0)
        c = 'shock' if hit.any() else '-' if r64 is None else 'none' if rg <= 1.25 and rw >= 1.6 else 'unres'
        out.append((c, t[np.nonzero(hit)[0][0]] + 0.5 * WIN if hit.any() else np.nan, w[ok].min(), g[ok].max(), rw, rg))
    return out


def forms(r, coarse):
    """per x_N bin, two times from the fronts of r and coarse, at half the
    resolution, on means over WIN in t, from t = 0.2 and where |a_1| > 0.2
    eps: when coarse stops resolving the front (its width in cells is less
    than 1/sqrt(2) of r's for good; both resolve a smooth front, 1/2), and
    when it is a shocklet by RULE_FINE's own test (as many cells wide in
    both, within 15%, and 1.7 times as steep in r, for good). NaN if never.
    No width in cells is needed: a weaker shock is more cells wide (6.5-7 at
    eps = 0.0025 against 4.5-5 at 0.01)"""
    wf, wc = running(r.t, r.width), running(coarse.t, coarse.width)
    gf, gc = running(r.t, r.G), running(coarse.t, coarse.G)
    a = running(r.t, np.abs(r.A[..., 1]) / r.eps)
    keep = (r.t > 0.199) & (r.t <= min(r.t[-1], coarse.t[-1]) - WIN + 1e-9)
    t, out = r.t[keep], np.full((2, len(XN)), np.nan)
    for i in range(len(XN)):
        ok = a[keep, i] > 0.2
        ratio = np.where(ok, wf[keep, i] / np.interp(t, coarse.t, wc[:, i]), np.nan)
        steep = np.where(ok, gf[keep, i] / np.interp(t, coarse.t, gc[:, i]), np.nan)
        for k, bad in enumerate((~(ratio < math.sqrt(2)), ~((ratio <= 1.15) & (steep >= 1.7)))):
            last = np.nonzero(bad)[0]
            j = last[-1] + 1 if last.size else 0
            if j < t.size:
                out[k, i] = t[j] + 0.5 * WIN
    return out


def report_fine(name, coarse):
    """the run name at 128 (or 256) cells against coarse at half that (or
    64), or alone (coarse None)"""
    f = lambda v, w='5.2f': ' '.join(' ' * (int(w[0]) - 1) + '-' if not np.isfinite(a) else format(a, w) for a in v)  # noqa: E731,E501
    r = sh.Run(name, keep=False)
    r64 = sh.Run(coarse, keep=False) if coarse else None
    n, nc = cells(r), cells(r64) if coarse else 0
    b = classify_fine(r, r64, 2 * math.pi / r.kn / 0.0894926884, CEILING[n])
    long = r.t[-1] > 1.01
    rows = [v for v in (0.2, 0.4, 0.6, 0.8, 1.0, 1.25, 1.5, 1.75, 2.0, 2.25, 2.5, 2.75, 2.95) if v <= r.t[-1]] if long \
        else (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
    out = [f'== {name}: eps = {r.eps:g}, {n} cells' + (f', against {coarse} at {nc}' if coarse else ', alone'),
           f'   x_N                      {row_x()}']
    for lab, key, q in (('width', 'width', '5.1f'), ('gradient', 'G', '5.1f'), ('jump / eps', 'jump', '5.2f')):
        for v in rows:
            c = [getattr(a, key)[(a.t > v - 0.026) & (a.t < v + 0.026)].mean(0) / (a.eps if key == 'jump' else 1)
                 if a is not None and v <= a.t[-1] + 1e-6 else np.full(len(XN), np.nan) for a in (r, r64)]
            out.append(f'     {lab:<10s} t = {v:<4.2f}    {f(c[0], q)}' + (f'   at {nc}: {f(c[1], q)}' if coarse else ''))
    out += ['     class                  ' + ' '.join(f'{q[0]:>5s}' for q in b)]
    if coarse and n == 2 * nc:
        q = forms(r, r64)
        out += [f'     unresolved at {nc:<3d} from {f(q[0])}', f'     shocklet by both from  {f(q[1])}']
    out += [f'     {lab:<23s}{f([q[i] for q in b], w)}' for i, lab, w in (
        (1, 'from t =', '5.2f'), (2, 'smallest width', '5.1f'), (3, 'largest gradient', '5.1f'),
        (4, 'width over 64, least', '5.2f'), (5, 'gradient over 64, most', '5.2f'))]
    out.append(f'     fixed clock, measured  {f([when(r.t, r.sigma[:, i]) for i in range(len(XN))])}')
    C = 0.5 * (sh.EDGES[1:] + sh.EDGES[:-1])
    tb, m, p = r.budget()
    out.append(f'   entropy made from x_N = {C[0]:.2f}, 1e-5; x_N = {f(C[1:])}')
    epochs = [e for e in ((0.2, 0.6), (0.6, 1.0), (1.0, 1.5), (1.5, 2.0), (2.0, 2.5), (2.5, 3.01)) if e[0] < r.t[-1]] \
        if long else ((0.2, 0.4), (0.45, 0.7), (0.7, 1.01))
    for lo, hi in epochs:
        s = (tb > lo - 1e-6) & (tb < hi)
        e = np.nanstd(m[s], axis=0) / np.sqrt(np.maximum(np.isfinite(m[s]).sum(0), 1))
        out += [f'     t = {lo:.2f}-{hi:.2f} measured  {f(1e5 * np.nanmean(m[s], 0)[1:])}',
                f'                 +-        {f(1e5 * e[1:])}', f'                 predicted {f(1e5 * p[s].mean(0)[1:])}']
    if os.path.exists(os.path.join(OUTDIR, name, 'harmonics.npz')):
        times = rows if long else TIMES
        for lab, e in ((str(n), h.load(name)), (str(nc), h.load(coarse) if coarse else None)):
            if e is None:
                continue
            t, c, th = e['t'], e['c'][:, 0], e['c_4a'][0]
            jt = [int(np.argmin(np.abs(t - v))) if v <= t[-1] + 1e-6 else t.size for v in times]
            with np.errstate(invalid='ignore', divide='ignore'):
                a, at = np.abs(e['tr1']) / e['eps'], np.abs(e['tr1'] / e['f1'][:, h.FAMS.index('fast')]) / e['eps']
                q = np.abs(c / th)
            pad = lambda v: np.r_[v, np.nan][jt]        # noqa: E731
            use = t > 0.05
            vec = np.abs(c - th) / np.maximum.accumulate(np.abs(th))
            out += [f'   {lab} cells: t =            {f(times)}', f'     |A_tr| at the front    {f(pad(a))}',
                    f'       over the theory      {f(pad(a / at))}', f'     ripple over 4a         {f(pad(q))}',
                    f'     sigma_tr = 1 at {when(t, e["sigma_tr"]):.3f}; largest |A_tr| {np.nanmax(a):.2f}; the ripple leaves 4a: '
                    f'ratio at {departs(t[use], q[use] < 0.95):.3f}, vector at {departs(t[use], vec[use] > 0.15):.3f}']
    return '\n'.join(out) + '\n'


def departs(t, ok):
    """the first time from which ok (the run is off the theory) holds to the end"""
    back = np.nonzero(~ok)[0]
    j = back[-1] + 1 if back.size else 0
    return t[j] if j < t.size else np.nan


def analyse(off, planar):
    name = NAMES[off]
    lin, d, r = linear_cached(off), h.load(name), sh.Run(name)
    t, c, th = d['t'], d['c'][:, 0], d['c_4a'][0]
    with np.errstate(invalid='ignore', divide='ignore'):
        ratio = np.abs(c / th)
        a_th = np.abs(d['tr1'] / d['f1'][:, h.FAMS.index('fast')]) / d['eps']
    vec = np.abs(c - th) / np.maximum.accumulate(np.abs(th))
    use = t > 0.05
    a = np.abs(d['tr1']) / d['eps']
    tb, m, p = r.budget(planar, later=True)
    late = tb > BUDGET_FROM - 1e-6
    n = np.isfinite(m[late]).sum(0)
    err = np.nanstd(m[late], axis=0) / np.sqrt(np.maximum(n, 1))
    return dict(off=off, name=name, lin=lin, d=d, r=r, t=t, ratio=ratio, vec=vec, a=a, a_th=a_th,
                leaves=departs(t[use], ratio[use] < 0.95), leaves_vec=departs(t[use], vec[use] > 0.15),
                sigma1=when(t, d['sigma_tr']), cap=np.nanmax(a), t_cap=t[int(np.nanargmax(a))],
                bins=classify(r, 2 * math.pi / r.kn / 0.0894926884),
                bud=(np.nanmean(m[late], 0), err, p[late].mean(0)))


def report(res):
    f = lambda v, w='5.2f': ' '.join(' ' * (int(w[0]) - 1) + '-' if not np.isfinite(a) else format(a, w) for a in v)  # noqa: E731,E501
    out = [f'Off the critical angle: the runs (off_critical.py), {datetime.datetime.now():%Y-%m-%d %H:%M}',
           'predictions and reading rule: off_critical_predictions.txt', '']
    C = 0.5 * (sh.EDGES[1:] + sh.EDGES[:-1])
    for s in res:
        t, lin, r = s['t'], s['lin'], s['r']
        jt = [int(np.argmin(np.abs(t - v))) for v in TIMES]
        pr = np.interp(t, lin['t'], lin['front'])
        tp = when(lin['t'], lin['sig_front'])
        ix = [int(np.argmin(np.abs(lin['x'] - v))) for v in XN]
        b = s['bins']
        out += [f'== theta_c {s["off"]:+d} deg, {s["name"]}',
                f'   t                        {f(TIMES)}',
                f'   |A_tr| at the front: run {f(s["a"][jt])}',
                f'     driven theory          {f(s["a_th"][jt])}',
                f'     predicted              {f(pr[jt])}',
                f'   ripple over 4a           {f(s["ratio"][jt])}',
                f'     |c1 - 4a| / max |4a|   {f(s["vec"][jt])}',
                f'     phase (deg)            {f(np.degrees(np.angle(s["d"]["c"][jt, 0] / s["d"]["c_4a"][0, jt])), "5.0f")}',
                f'     4a (cells)             {f(np.abs(s["d"]["c_4a"][0, jt]) / s["d"]["dx"])}',
                f'     damped 0.8, 1.2        {f(np.interp(TIMES, lin["t"][1:], (lin["damped"][0] / lin["ripple"])[1:]))}',
                f'                            {f(np.interp(TIMES, lin["t"][1:], (lin["damped"][1] / lin["ripple"])[1:]))}',
                f'   sigma_tr = 1 at the front: {s["sigma1"]:.3f} (predicted {tp:.3f}); cap {s["cap"]:.2f} at t = '
                f'{s["t_cap"]:.2f} (predicted {1.05 * np.interp(tp, lin["t"], lin["front"]):.2f}; linear maximum '
                f'{np.nanmax(s["a_th"]):.2f}); the ripple leaves 4a: ratio at {s["leaves"]:.3f}, vector at '
                f'{s["leaves_vec"]:.3f}',
                f'   x_N                      {row_x()}']
        for lab, tt in (('width', 'width'), ('gradient', 'G')):
            for v in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9):
                sel = (t > v - 0.026) & (t < v + 0.026)
                out.append(f'     {lab:<9s}t = {v:.1f}      {f(getattr(r, tt)[sel].mean(0), "5.1f")}')
        out += ['     class                  ' + ' '.join(f'{q[0]:>5s}' for q in b),
                f'     from t =               {f([q[1] for q in b])}',
                f'     smallest width         {f([q[4] for q in b], "5.1f")}',
                f'     largest gradient       {f([q[5] for q in b], "5.1f")}',
                f'     jump / eps, t >= 0.9   {f(r.jump[t > 0.899].mean(0) / r.eps)}',
                f'     fixed clock, measured  {f([when(t, r.sigma[:, i]) for i in range(len(XN))])}',
                f'       predicted            {f([when(lin["t"], lin["here"][:, i]) for i in ix])}',
                f'     seeded rays            {f([when(lin["t"], lin["seeded"][:, i]) for i in ix])}']
        if s['off'] < 0:
            out.append(f'     age clock              {f([when(lin["t"], lin["ray"][:, i]) for i in ix])}')
        m, e, p = s['bud']
        out += [f'   entropy made from x_N = {C[0]:.2f}, 1e-5, t >= {BUDGET_FROM}; x_N = {f(C[1:])}',
                f'     measured  {f(1e5 * m[1:])}', f'     +-        {f(1e5 * e[1:])}',
                f'     predicted {f(1e5 * p[1:])}', '']
    return '\n'.join(out)


def figure(res, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(4, len(res), figsize=(3.4 * len(res), 11.5), layout='constrained', sharey='row',
                             squeeze=False)
    blue, orange, green = '#257de0', '#f47230', '#00b894'
    for col, s in enumerate(res):
        t, lin, r = s['t'], s['lin'], s['r']
        ok = t > 0.03
        ax = axes[0, col]
        ax.plot(lin['t'], lin['front'], color=h.INK, lw=1.2, label='linear theory, predicted')
        ax.plot(t[ok], s['a'][ok], 'o', ms=3, color=blue, label='run')
        ax.axvline(s['sigma1'], color=h.INK2, lw=0.9, ls=':', label='σ_tr = 1')
        ax.set_title('θ_c' + (f' {s["off"]:+d}°' if s['off'] else ''), loc='left', fontsize=11, color=h.INK)
        ax.set_ylim(0, 2.8)
        ax = axes[1, col]
        ax.plot(lin['t'], lin['ripple'], color=h.INK2, lw=0.9, label='predicted')
        ax.plot(t[ok], np.abs(s['d']['c_4a'][0, ok]) / s['d']['dx'], color=h.INK, lw=1.2,
                label='driven by the measured arrival')
        ax.plot(t[ok], np.abs(s['d']['c'][ok, 0]) / s['d']['dx'], 'o', ms=3, color=blue, label='run')
        ax.set_ylim(0, 0.36)
        ax = axes[2, col]
        for i, c in ((1, blue), (4, orange), (6, green)):
            ax.semilogy(t[ok], r.width[ok, i], 'o-', ms=2.4, lw=0.9, color=c, label=f'x_N = {XN[i]:g}')
        ax.axhspan(3, 6, color=h.GRID, lw=0, zorder=0)
        ax.set(ylim=(3, 40), yticks=[3, 6, 8, 12, 18, 30], yticklabels=['3', '6', '8', '12', '18', '30'])
        ax.minorticks_off()
        for ax in axes[:3, col]:
            ax.set(xlim=(0, 1), xlabel='t')
        ax = axes[3, col]
        x = lin['x']
        for key, c, ls, lab in (('here', h.INK, '-', 'fixed x_N'), ('ray', h.INK, '--', 'age, one v_gx'),
                                ('seeded', orange, '-', 'local rays, seeded')):
            if key == 'ray' and s['off'] >= 0:
                continue
            ax.plot(x, [when(lin['t'], lin[key][:, i]) for i in range(x.size)], color=c, ls=ls, lw=1.3, label=lab)
        for i, q in enumerate(s['bins']):
            if q[0] == 'shock':
                ax.plot(XN[i], q[1], 'o', ms=6, color=blue)
            elif q[0] != 'weak':
                ax.plot(XN[i], 0.03, 'x' if q[0] == 'unres' else '_', ms=7, color=h.INK2)
        ax.plot([], [], 'o', color=blue, label='shock, from')
        ax.plot([], [], 'x', color=h.INK2, ls='none', label='unresolved')
        ax.plot([], [], '_', color=h.INK2, ls='none', label='no shock')
        ax.set(xlim=(0, 0.42), ylim=(0, 1), xlabel='x_N')
        for ax in axes[:, col]:
            ax.grid(color=h.GRID, lw=0.6)
            ax.set_axisbelow(True)
            for side in ('top', 'right'):
                ax.spines[side].set_visible(False)
            ax.tick_params(colors=h.INK2, labelsize=8)
    for ax, lab in zip(axes[:, 0], ('|A_tr| / ε at the front', 'ripple (cells)', 'width of the front (cells)',
                                    't at σ = 1, and of the shock')):
        ax.set_ylabel(lab, fontsize=9, color=h.INK)
        ax.legend(frameon=False, fontsize=7.5)
    axes[3, 0].get_legend().remove()
    axes[3, -1].legend(*axes[3, 0].get_legend_handles_labels(), frameon=False, fontsize=7.5, loc='center right')
    fig.suptitle('Off the critical angle: ε = 0.01, 64 cells/λ', x=0.01, ha='left', fontsize=12, color=h.INK)
    fig.savefig(path, dpi=110)
    plt.close(fig)


# pairs of runs at theta_c at two resolutions (fine, coarse, t_1 = when sigma_tr = 1) and what the model without
# damping says of the first shocklet (ringing.py --delay)
PAIRS = {'ε = 0.0025, 128 over 64 cells': ('wice_ac_e00025_t3_n128', 'wall_ac_hlld_blend_e00025_t2', 1.005, 1.25),
         'ε = 0.0025, 256 over 128 cells': ('wice_ac_e00025_t22_n256', 'wice_ac_e00025_t3_n128', 1.004, 1.25),
         'ε = 0.01, 128 over 64 cells': ('wall_ac_hlld_blend_n128', 'wall_ac_hlld_blend', 0.417, 0.487)}


def figure_widths(path, i=3):
    """the front's width in cells at x_N = XN[i] at eps = 0.0025 and three
    resolutions, and its ratio between two resolutions against t/t_1"""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, (a, b) = plt.subplots(1, 2, figsize=(12.5, 4.8), layout='constrained')
    width = {}
    for name, lab, col, at in (('wall_ac_hlld_blend_e00025_t2', '64 cells', '#9cc5f3', 0.62),
                               ('wice_ac_e00025_t3_n128', '128 cells', '#257de0', 0.62),
                               ('wice_ac_e00025_t22_n256', '256 cells', '#0d3f7a', 0.62),
                               ('wall_ac_hlld_blend_n128', 'ε = 0.01, 128 cells', '#f47230', None)):
        run = sh.Run(name, keep=False)
        t, w = run.t + 0.5 * WIN, running(run.t, run.width)[:, i]
        width[name] = run.t, w
        c = np.isfinite(w) & (t > 0.4)              # start-up noise before
        a.plot(t[c], w[c], color=col, lw=2)
        x_, y_ = (t[c][-1], w[c][-1]) if at is None else (at, np.interp(at, t[c], w[c]))
        a.annotate(lab, (x_, y_), xytext=(6, 0 if at is None else 5), textcoords='offset points',
                   va='center' if at is None else 'bottom', fontsize=9, color=h.INK)
    a.axhline(6, color=h.INK2, lw=0.9, ls='--')
    a.text(3.0, 5.85, 'the 6-cell rule', fontsize=8.5, color=h.INK2, ha='right', va='top')
    a.set(yscale='log', xlim=(0.3, 3.05), ylim=(4, 80), yticks=[4, 5, 6, 8, 10, 20, 40, 80],
          yticklabels=['4', '5', '6', '8', '10', '20', '40', '80'], xlabel='t')
    a.minorticks_off()
    a.set_title(f'width of the steepest front in cells, x_N = {XN[i]:g} (ε = 0.0025 in blue)', loc='left', fontsize=10,
                color=h.INK)
    for (lab, (fine, coarse, t1, model)), col in zip(PAIRS.items(), ('#257de0', '#0d3f7a', '#f47230')):
        if coarse not in width:
            r_ = sh.Run(coarse, keep=False)
            width[coarse] = r_.t, running(r_.t, r_.width)[:, i]
        (tf, wf), (tc, wc) = width[fine], width[coarse]
        ratio = np.where(tf <= tc[-1] - WIN + 1e-9, wf / np.interp(tf, tc, wc), np.nan)
        c = np.isfinite(ratio) & (tf > 0.199)
        b.plot((tf[c] + 0.5 * WIN) / t1, ratio[c], color=col, lw=2, label=lab)
        b.axvline(model / t1, color=col, lw=0.9, ls=':')
    for v, lab in ((2, 'a smooth front, resolved by both'), (1, 'a shocklet: as many cells wide in both')):
        b.axhline(v, color=h.INK2, lw=0.9, ls='--')
        b.text(1.98 if v == 2 else 0.42, v + (0.03 if v == 2 else -0.03), lab, fontsize=8.5, color=h.INK2,
               ha='right' if v == 2 else 'left', va='bottom' if v == 2 else 'top')
    b.text(1.27, 2.3, 'dotted: the first shocklet in\nthe model without damping', fontsize=8.5, color=h.INK2, va='top')
    b.set(xlim=(0.4, 2.0), ylim=(0.8, 2.35), xlabel='t / t₁   (t₁: σ_tr = 1)')
    b.set_title('the same width, finer run over coarser', loc='left', fontsize=10, color=h.INK)
    b.legend(frameon=False, fontsize=8.5, loc='center right', bbox_to_anchor=(1.0, 0.55), labelcolor=h.INK)
    for ax in (a, b):
        ax.grid(color=h.GRID, lw=0.6)
        ax.set_axisbelow(True)
        for side in ('top', 'right'):
            ax.spines[side].set_visible(False)
        ax.tick_params(colors=h.INK2, labelsize=8.5)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--predict', action='store_true', help='write the predictions (before the runs)')
    ap.add_argument('--only', type=int, nargs='*', help='only these offsets in degrees')
    ap.add_argument('--fine', type=int, nargs='*', help='the runs at 128 cells against those at 64 (default: all of '
                    'FINE and FINE_SCAN)')
    args = ap.parse_args()
    if args.fine is not None:
        sh.XN, sh.EDGES = XN, np.arange(0.02, 0.4201, 0.02)
        pairs = [(FINE[o], NAMES.get(o)) for o in (args.fine or [1, 0, -1, -2])]
        if not args.fine:
            pairs += [(n, c) for n, c in FINE_SCAN.items() if os.path.exists(os.path.join(OUTDIR, n))]
        for n, _ in pairs:
            if not os.path.exists(os.path.join(OUTDIR, n, 'harmonics.npz')):
                h.process(n)
        text = RULE_FINE + '\n' + '\n'.join(report_fine(n, c) for n, c in pairs)
        print(text)
        if not args.fine:
            with open(os.path.join(OUTDIR, 'off_critical_n128.txt'), 'w') as f:
                f.write(text)
            if all(os.path.exists(os.path.join(OUTDIR, n)) for v in PAIRS.values() for n in v[:2]):
                figure_widths(os.path.join(OUTDIR, 'shocklet_widths.png'))
        return
    if args.predict:
        text = predictions([linear(o) for o in sorted(NAMES)])
        print(text)
        with open(os.path.join(OUTDIR, 'off_critical_predictions.txt'), 'w') as f:
            f.write(text + '\n' + RULE)
        return
    sh.XN, sh.EDGES = XN, np.arange(0.02, 0.4201, 0.02)
    planar = sh.Run(sh.PLANAR)
    offs = sorted(NAMES) if args.only is None else args.only
    for o in offs:
        if not os.path.exists(os.path.join(OUTDIR, NAMES[o], 'harmonics.npz')):
            h.process(NAMES[o])
    res = [analyse(o, planar) for o in offs]
    text = report(res)
    print(text)
    if args.only is None:
        with open(os.path.join(OUTDIR, 'off_critical.txt'), 'w') as f:
            f.write(text + '\n')
        figure(res, os.path.join(OUTDIR, 'off_critical.png'))


if __name__ == '__main__':
    main()
