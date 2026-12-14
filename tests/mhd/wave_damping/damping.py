"""Numerical damping and dispersion of one linear wave in a uniform plasma
(README.md), from each run's <run>_fourier.txt.

F(t), the Fourier component of the primitive variables at the wave's k, is
projected with the left eigenvectors of the linearised equations at that k
(shock_waves.matrix) on each mode that has its own frequency: a_m(t). For
the mode the run started with, A(t) = a(t) exp(i omega t)/a(0), omega its
exact frequency on the grid, is exp(-nu t - i d_omega t) when the scheme
damps it at the rate nu and shifts its frequency by d_omega. Fits of ln|A|
and arg A against t give, per run:

  nu over 0.2 <= t <= 2, and over t <= 0.5 and the last 0.5 (it grows
  while the limiter flattens the crests), 1/nu, and |A| at t = 0.5, 1
  and 2;
  the amplitude lost per wave period, 1 - exp(-2 pi nu/omega'), omega' =
  c|k| the frequency in the frame of the plasma;
  the phase speed error d_omega/omega' (positive: the run's wave is
  faster) and how far its phase is ahead at t = 2;
  the largest amplitude any other mode at k reaches, relative to a(0);
  the share of the perturbation not in the fundamental at t = 2, and the
  amplitudes of the harmonics 2k and 3k relative to the fundamental's;
and, over the resolutions of a series, the order of nu, and of nu over
t <= 0.5, in the cells per wavelength.

A wave of amplitude eps breaks at t_b = 1/(|k| d_lambda), d_lambda the
amplitude of its characteristic speed omega/|k| over it (0.45-0.81 at
eps = 0.01). Each run that breaks by its end is compared with the inviscid
simple wave at sigma = t/t_b (inviscid()): |A| with its fundamental, up to
t_b also times |A| of the same run at eps = 1e-4, and the harmonics with
its own.

    python damping.py [OUTDIR]

writes OUTDIR/damping.txt (also printed) and OUTDIR/damping.png.
"""

import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, '..', 'shock_wall'))
import shock_waves as sw  # noqa: E402
from make_pars import EPS, EPS_LIN, EPS_MID, OUTDIR, RUNS  # noqa: E402
from shock_rh import read_par  # noqa: E402

NV = 9                      # rho v1 v2 v3 p b1 b2 b3 psi in <run>_fourier.txt
T_FIT = 0.2                 # fit nu from here on


def load(rundir):
    name = os.path.basename(os.path.normpath(rundir))
    par = read_par([os.path.join(rundir, 'run.par')])
    usr = par['usr_list']
    d = np.loadtxt(os.path.join(rundir, f'{name}_fourier.txt'), ndmin=2)
    out = dict(name=name, q0=np.array(usr['q0'], dtype=float),
               dq=np.array(usr['dq'], dtype=float),
               k=2 * math.pi * np.array(usr['wave_k'], dtype=float),
               gamma=float(par['mhd_list']['mhd_gamma']), t=d[:, 0],
               mean=d[:, 1:1 + NV], var=d[:, 1 + NV:1 + 2 * NV])
    out['F'] = [d[:, 1 + 2 * NV * (n + 1):1 + 2 * NV * (n + 1) + NV]
                + 1j * d[:, 1 + 2 * NV * (n + 1) + NV:1 + 2 * NV * (n + 2)]
                for n in range(3)]
    return out


def modes(q0, gamma, k):
    """The modes of the linearised equations at k that have a frequency of
    their own (the entropy and div B modes share one and are left out):
    {label: (omega on the grid, right eigenvector, left eigenvector)}"""
    a = sw.matrix(q0, gamma, k)
    w, r = np.linalg.eig(a)
    wl, l = np.linalg.eig(a.T)
    rho, v, p, b = q0[0], q0[1:4], q0[4], q0[5:8]
    kn = np.linalg.norm(k)
    _, cf2, cs2 = sw.fast_slow_speeds(rho, p, b, gamma, k / kn)
    ca = abs(k @ b) / kn / math.sqrt(rho)
    out = {}
    for j, om in enumerate(w):
        wp = (om - k @ v).real                       # in the plasma frame
        if abs(wp) < 1e-8 * kn * math.sqrt(cf2):
            continue
        speeds = {'fast': math.sqrt(cf2), 'slow': math.sqrt(cs2), 'alfven': ca}
        kind = min(speeds, key=lambda s: abs(abs(wp) / kn - speeds[s]))
        i = int(np.argmin(np.abs(wl - om)))
        out[kind + ('+' if wp > 0 else '-')] = (om.real, r[:, j], l[:, i])
    return out


def amplitude(F, mode):
    """complex amplitude of mode (from modes()) in the Fourier components F
    (..., 8)"""
    _, r, l = mode
    return (F @ l) / (l @ r)


def breaking_time(run, launched):
    """t_b = 1/(|k| d_lambda), when the wave would break, d_lambda the
    amplitude of the characteristic speed omega/|k| of mode launched over
    the run's initial perturbation dq"""
    q0, dq, k = run['q0'], run['dq'], run['k']
    kn = np.linalg.norm(k)

    def speed(q):
        return modes(q, run['gamma'], k)[launched][0] / kn

    h = 1e-3
    return 2 * h / (kn * abs(speed(q0 + h * dq) - speed(q0 - h * dq)))


def inviscid(sigma, n=1, m=4001):
    """amplitude of the harmonic n of the inviscid simple wave u_t + u u_x = 0
    from u = sin(x), at sigma = t/t_b: Fubini's 2 J_n(n sigma)/(n sigma)
    until it breaks at sigma = 1, then Blackstock's (1966), the shock where
    phi = sigma sin(phi) in (0, pi); towards the sawtooth's 2/(n (1 + sigma))"""
    phi_sh = 0.0
    if sigma > 1:
        lo, hi = 0.0, math.pi
        for _ in range(60):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if sigma * math.sin(mid) > mid else (lo, mid)
        phi_sh = (lo + hi) / 2
    phi = np.linspace(phi_sh, math.pi, m)
    f = np.cos(n * (phi - sigma * np.sin(phi))) * np.cos(phi)
    return 2 / (n * math.pi) * (math.sin(phi_sh) + np.sum((f[1:] + f[:-1]) * np.diff(phi)) / 2)


def analyse(run):
    """everything the summary prints, for one run (from load())"""
    t, F1 = run['t'], run['F'][0][:, :8]
    md = modes(run['q0'], run['gamma'], run['k'])
    a0 = {m: amplitude(F1[0], md[m]) for m in md}
    launched = max(a0, key=lambda m: abs(a0[m]))
    om = md[launched][0]
    a = amplitude(F1, md[launched])
    A = a * np.exp(1j * om * t) / a[0]
    lnA, ph = np.log(np.abs(A)), np.unwrap(np.angle(A))
    fit = t >= T_FIT
    nu = -np.polyfit(t[fit], lnA[fit], 1)[0]
    # the rate grows while the limiter flattens the crests (the 3k harmonic
    # builds up to a fixed shape), so also the rate up to t = 0.5, which a
    # young wave sees, and over the last 0.5
    young, old = t <= 0.5, t >= t[-1] - 0.5
    nu_young_old = (-np.polyfit(t[young], lnA[young], 1)[0],
                    -np.polyfit(t[old], lnA[old], 1)[0])
    d_om = -np.polyfit(t, ph, 1)[0]
    kn = np.linalg.norm(run['k'])
    om_p = abs(om - run['k'] @ run['q0'][1:4])
    leak = {m: np.max(np.abs(amplitude(F1, md[m]))) / abs(a[0])
            for m in md if m != launched}
    worst = max(leak, key=leak.get)
    # the perturbation in units of the background (and of the wave's phase
    # speed for v): the share outside k at the last sample, and the
    # amplitudes at 2k and 3k relative to the one at k
    q0 = run['q0']
    c = om_p / kn
    s = np.array([q0[0], c, c, c, q0[4], *[np.linalg.norm(q0[5:8])] * 3])
    var = np.sum(run['var'][-1, :8] / s**2)
    power = [np.sum(np.abs(run['F'][n][:, :8])**2 / 2 / s**2, axis=1) for n in range(3)]
    a2, a3 = np.sqrt(power[1] / power[0]), np.sqrt(power[2] / power[0])
    return dict(launched=launched, nu=nu, nu_young_old=nu_young_old, d_om=d_om,
                om_p=om_p, A_end=abs(A[-1]), t_end=t[-1], t=t, A=A,
                A_at=[float(np.interp(tt, t, np.abs(A))) for tt in (0.5, 1.0)],
                drift_end=math.degrees(d_om * t[-1]),
                per_period=1 - math.exp(-2 * math.pi * nu / om_p),
                leak=(worst, leak[worst]), outside=1 - power[0][-1] / var,
                harmonics=(a2[-1], a3[-1]), a3=a3, rate=local_rate(t, lnA),
                t_b=breaking_time(run, launched),
                check0=np.linalg.norm(F1[0] - run['dq']) / np.linalg.norm(run['dq']))


def local_rate(t, lnA, half=0.05):
    """(t, -d ln|A|/dt) by centred differences over t +- half"""
    h = max(1, int(round(half / np.median(np.diff(t)))))
    return t[h:-h], -(lnA[2 * h:] - lnA[:-2 * h]) / (t[2 * h:] - t[:-2 * h])


def summary(results):
    rows = ['run                  wave     nu         1/nu   |A| at t = 0.5, 1,  lost per   phase      phase      most leaked mode   outside k  A_2k/A_k,',
            '                         (nu to t = 0.5, last 0.5)  t_end           period     speed err  ahead at   (amplitude / a0)   at t_end   A_3k/A_k',
            '                                                                                                 t_end                                     at t_end',
            '']
    # the theta_c waves, then the transmitted one; each by amplitude (1e-4,
    # the scheme alone, first), state and resolution; the runs at rest last
    rank = {EPS_LIN: 0, EPS: 1, EPS_MID: 2}
    order = sorted(results, key=lambda n: (RUNS[n][1] != 'theta_c', RUNS[n][4],
                                           rank[RUNS[n][3]], RUNS[n][0] != 'up',
                                           RUNS[n][2]))
    for name in order:
        r = results[name]
        rows.append(
            f'{name:<20s} {r["launched"]:<8s} {r["nu"]:9.3e} {1 / r["nu"]:8.3g}  '
            f'{r["A_at"][0]:.4f} {r["A_at"][1]:.4f} {r["A_end"]:.4f}  '
            f'{r["per_period"]:9.2e}  {r["d_om"] / r["om_p"]:+9.2e}  {r["drift_end"]:+7.1f}°   '
            f'{r["leak"][0]:<7s} {r["leak"][1]:8.1e}   {r["outside"]:8.1e}  '
            f'{r["harmonics"][0]:.1e}, {r["harmonics"][1]:.1e}')
        rows.append(f'{"":<20s} {"":<5s} ({r["nu_young_old"][0]:.3e}, {r["nu_young_old"][1]:.3e})'
                    f'{"":>34s}initial state vs dq: {r["check0"]:.1e}')
    # the order of nu in N over each series of resolutions
    series = {}
    for name, r in results.items():
        state, wave, n, eps, rest = RUNS[name]
        series.setdefault((state, wave, eps, rest), []).append(
            (n, r['nu'], r['nu_young_old'][0], r['d_om'] / r['om_p']))
    rows += ['', 'order in the cells per wavelength N: nu ~ N^-p (nu to t = 0.5 ~ N^-p_young), '
             'phase speed error ~ N^-q:']
    for key, pts in series.items():
        if len(pts) < 2:
            continue
        pts.sort()
        orders = ', '.join(f'N = {n0}-{n1}: p = {math.log(v0 / v1) / math.log(n1 / n0):.2f} '
                           f'({math.log(y0 / y1) / math.log(n1 / n0):.2f}), '
                           f'q = {math.log(abs(e0 / e1)) / math.log(n1 / n0):.2f}'
                           for (n0, v0, y0, e0), (n1, v1, y1, e1) in zip(pts, pts[1:]))
        rows.append(f'   {key[0]:<5s} {key[1]:<12s} eps = {key[2]:<7g}: {orders}')
    return '\n'.join(rows + steepening(results))


def steepening(results):
    """the runs that break, against the inviscid simple wave: its harmonics
    B_n at t/t_b, and up to t_b also B_1 times |A| at eps = 1e-4"""
    rows = ['', 'the runs that break at t_b, against the inviscid simple wave '
            '(harmonics B_n at t/t_b; Fubini, then Blackstock):',
            '   run              t_b    max |A/B_1 - 1| to t_b:   max |A/B_1 - 1|   |A|/B_1    '
            'A_2k/A_k, A_3k/A_k at t_end',
            '                           alone, times |A|(1e-4)    after t_b         at t_end   '
            '(B_2/B_1, B_3/B_1)']
    broken = [n for n in results if results[n]['t_b'] < results[n]['t_end']]
    for name in sorted(broken, key=lambda n: (RUNS[n][1] != 'theta_c', RUNS[n][4],
                                              RUNS[n][0] != 'up', RUNS[n][2])):
        r = results[name]
        state, wave, n, eps, rest = RUNS[name]
        t, A, t_b = r['t'], np.abs(r['A']), r['t_b']
        B = np.array([inviscid(tt / t_b) for tt in t])
        before, after = t <= t_b, t >= t_b
        lin = [m for m in results if RUNS[m] == (state, wave, n, EPS_LIN, rest)]
        scheme = '-'
        if lin:
            A_lin = np.interp(t, results[lin[0]]['t'], np.abs(results[lin[0]]['A']))
            scheme = f'{np.max(np.abs(A / (B * A_lin) - 1)[before]):.4f}'
        s_end = r['t_end'] / t_b
        b1 = inviscid(s_end)
        rows.append(f'   {name:<16s} {t_b:.3f}  {np.max(np.abs(A / B - 1)[before]):.4f}, {scheme:<6s}'
                    f'            {np.max(np.abs(A / B - 1)[after]):.4f}            {A[-1] / B[-1]:.4f}     '
                    f'{r["harmonics"][0]:.3f}, {r["harmonics"][1]:.3f} '
                    f'({inviscid(s_end, 2) / b1:.3f}, {inviscid(s_end, 3) / b1:.3f})')
    return rows if broken else []


def figure(results, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    ink, ink2, grid = '#191919', '#666666', '#e6e6e6'
    ramp = {32: '#84b9f3', 64: '#257de0', 128: '#0e3d7e'}
    cols = {'up': '#257de0', 'down': '#f47230', 'trans': '#00b894'}
    names = {'up': 'upstream, θ_c', 'down': 'downstream, θ_c',
             'trans': 'downstream, the transmitted wave'}
    fig, axes = plt.subplots(2, 3, figsize=(16.5, 8))

    def style(ax):
        ax.grid(color=grid, lw=0.6)
        ax.set_axisbelow(True)
        for side in ('top', 'right'):
            ax.spines[side].set_visible(False)
        ax.tick_params(colors=ink2, labelsize=8)

    def series(state, eps):
        """(N, result) of one series, by N"""
        key = ('down', 'transmitted') if state == 'trans' else (state, 'theta_c')
        return sorted(((RUNS[n][2], r) for n, r in results.items()
                       if RUNS[n][:2] == key and RUNS[n][3] == eps and not RUNS[n][4]),
                      key=lambda p: p[0])

    styles = ((EPS_LIN, '-', 2.0), (EPS_MID, ':', 1.3), (EPS, '--', 1.3))
    eps_proxies = [Line2D([], [], color=ink, lw=w, ls=ls) for _, ls, w in styles]
    eps_labels = ['ε = 10⁻⁴: the scheme alone', 'ε = 10⁻³',
                  'ε = 0.01, the shock runs\': steepening too']
    theory = Line2D([], [], color=ink, lw=0.9)
    for ax, state in zip(axes[0], ('up', 'down')):
        for eps, ls, w in styles:
            for n, r in series(state, eps):
                ax.semilogy(r['t'], np.abs(r['A']), color=ramp[n], lw=w, ls=ls)
        broken = series(state, EPS)
        if broken:
            # the inviscid simple wave at eps = 0.01, and where it breaks
            r = broken[0][1]
            ax.semilogy(r['t'], [inviscid(tt / r['t_b']) for tt in r['t']], color=ink, lw=0.9)
            ax.axvline(r['t_b'], color=ink2, lw=0.6, ls=':')
            ax.annotate(r'$t_b$', (r['t_b'], 0.93), fontsize=9, color=ink2, va='center',
                        textcoords='offset points', xytext=(3, 0))
        ax.set_title(f'{names[state]}: amplitude of the fast wave', fontsize=9.5,
                     color=ink, loc='left')
        ax.set_xlabel('t (code units)', color=ink, fontsize=9)
        ax.set_ylabel('|a(t)| / |a(0)|', color=ink, fontsize=9)
        ax.legend([Line2D([], [], color=ramp[n], lw=2) for n in ramp] + eps_proxies + [theory],
                  [f'N = {n} cells per wavelength' for n in ramp] + eps_labels
                  + ['ε = 0.01, inviscid (Fubini, then Blackstock)'],
                  frameon=False, fontsize=7.5, loc='lower left')
        style(ax)
    for ax, key, label in ((axes[1, 0], 'nu', 'damping rate ν (per unit time)'),
                           (axes[1, 1], 'err', 'phase speed error Δω/ω′ (the run ahead)')):
        for state in ('up', 'down', 'trans'):
            for eps, ls, w in styles:
                pts = series(state, eps)
                if not pts:
                    continue
                ys = [p[1]['nu'] if key == 'nu' else p[1]['d_om'] / p[1]['om_p'] for p in pts]
                ax.loglog([p[0] for p in pts], ys, marker='o', ls=ls, lw=w, ms=6,
                          color=cols[state], mfc=cols[state] if ls == '-' else 'white')
        for name, r in results.items():
            st, wave, n, eps, rest = RUNS[name]
            if rest:
                y = r['nu'] if key == 'nu' else r['d_om'] / r['om_p']
                ax.loglog([n], [y], 'x', color=cols[st], ms=8, mew=1.6)
        if key == 'nu':
            pts = series('up', EPS_LIN)
            if pts:
                n0, y0 = pts[0][0], pts[0][1]['nu']
                for p, txt in ((2, 'N⁻²'), (3, 'N⁻³')):
                    ns = np.array([32, 128])
                    ax.loglog(ns, y0 * (ns / n0)**-p, color=ink2, lw=0.8, ls=':')
                    ax.annotate(txt, (128, y0 * (128 / n0)**-p), fontsize=8, color=ink2,
                                textcoords='offset points', xytext=(4, -3))
        ax.set_xlabel('cells per wavelength N', color=ink, fontsize=9)
        ax.set_ylabel(label, color=ink, fontsize=9)
        ax.set_xticks([32, 64, 128])
        ax.set_xticklabels(['32', '64', '128'])
        ax.minorticks_off()
        style(ax)
    axes[1, 0].legend([Line2D([], [], color=cols[s], lw=2, marker='o') for s in cols]
                      + eps_proxies + [Line2D([], [], color=ink2, ls='', marker='x', mew=1.6)],
                      [names[s] for s in cols] + eps_labels
                      + ['at rest on the grid (ε = 0.01)'], frameon=False, fontsize=7.5)
    # why nu grows with the wave's age: the limiter clips the crests until
    # the third harmonic reaches a fixed share
    for ax, key, title, label in (
            (axes[0, 2], 'rate', 'upstream, ε = 10⁻⁴: damping rate against time',
             'ν(t) = −d ln|a|/dt (over ±0.05)'),
            (axes[1, 2], 'a3', 'upstream, ε = 10⁻⁴: the crests clipped by the limiter',
             'third harmonic |a_3k| / |a_k|')):
        for n, r in series('up', EPS_LIN):
            x, y = r['rate'] if key == 'rate' else (r['t'], r['a3'])
            (ax.semilogy if key == 'rate' else ax.plot)(x, y, color=ramp[n], lw=2)
        if key == 'a3':
            ax.set_ylim(bottom=0)
        ax.set_title(title, fontsize=9.5, color=ink, loc='left')
        ax.set_xlabel('t (code units)', color=ink, fontsize=9)
        ax.set_ylabel(label, color=ink, fontsize=9)
        ax.legend([Line2D([], [], color=ramp[n], lw=2) for n in ramp],
                  [f'N = {n}' for n in ramp], frameon=False, fontsize=7.5,
                  loc='lower right')
        style(ax)
    fig.suptitle('Damping of a fast wave in a uniform plasma (hlld_blend, van Leer, threestep; '
                 'the shock runs\' grid and time step)', x=0.01, ha='left', fontsize=11,
                 color=ink)
    fig.tight_layout()
    fig.savefig(path, dpi=130)


def main():
    outdir = sys.argv[1] if len(sys.argv) > 1 else OUTDIR
    results = {}
    for name in RUNS:
        rundir = os.path.join(outdir, name)
        if os.path.exists(os.path.join(rundir, f'{name}_fourier.txt')):
            run = load(rundir)
            if run['t'][-1] < T_FIT + 0.1:
                print(f'{name}: only to t = {run["t"][-1]:.3g} so far, left out')
                continue
            results[name] = analyse(run)
    if not results:
        raise SystemExit(f'no runs in {outdir}')
    text = summary(results)
    print(text)
    with open(os.path.join(outdir, 'damping.txt'), 'w') as f:
        f.write(text + '\n')
    figure(results, os.path.join(outdir, 'damping.png'))
    print('wrote', os.path.join(outdir, 'damping.txt'), 'and damping.png')


if __name__ == '__main__':
    main()
