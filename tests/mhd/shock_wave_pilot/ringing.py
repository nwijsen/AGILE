"""Does the ringing of the switch-on break the trapped wave near the shock at
theta_c - 1 deg?

Switching the incident wave on excites, besides the steady transmitted fast
wave (omega_N, v_gx > 0), the cut-off wave: omega_c, k_c, where v_gx = 0, so
that it stays at the shock and beats with the steady one. The model here
makes the waveform w(theta, x_N, t) = Re sum a_n exp(i n theta) behind the
shock from the exact linear field w_lin (the switch-on response to the
incident wave and its harmonics, up to 6 k) and quadratic steepening:

    w = w_lin + w',   d a'_n/dt + i (Omega(k_x, n k_t) - n omega_N) a'_n
                        = [-(1/unit) d/dtheta (w^2/2)]_n - 0.063 n^3.1 a_n

with the exact fast-mode dispersion Omega, steepening that breaks a sine of
amplitude eps after unit = 0.01 t_b/eps, and the scheme's damping at 64 cells
(wave_damping). Nothing is fitted. w' starts from zero and leaves through the
shock, which fits the theta_c run best, or is reflected there with -1, the
coefficient at the cut-off ('reflect').

The steady part of w_lin is the pole of the Bromwich integral: the steady
wave behind its front x_N = v_gx t. The ringing is all the rest.

RULE was fixed for --harmonics 2, whose third harmonic at the shock is half
the runs'; the default, 6, came after that result and is judged by the same
rule.

    python ringing.py                   # all angles, the test at -1 deg: ringing.txt
    python ringing.py --harmonics 2     # the test as first run
    python ringing.py --fine            # at 128 cells against the wICE runs: ringing_n128.txt
"""
import argparse
import math
import os
import types

import numpy as np

import harmonics as h
from harmonics import OUTDIR, pw, sw
import off_critical as o
import shocklets as sh

RULE = """
Reading rule, fixed after the model was checked on theta_c and before it was run at any other angle

The runs at 64 cells are known; what is not is what the model does at -1 deg. Primary: the 'free' model (the better
one on theta_c); 'reflect' is reported. Shocks by the 64-cell rule of off_critical.py, in the runs and in the model.
The model is usable if at -1 deg with the whole field it has shocks at x_N = 0.04, 0.07 and 0.1, each within 0.1 in t
of the run's (0.45, 0.48, 0.50), and at +2 deg it has none. Otherwise the test is undecided.
The ringing explains the early shock near the front if, with only the steady part, no shock comes at x_N = 0.04, 0.07
and 0.1, or each comes at least 0.1 later than with the whole field. It does not if they come within 0.05 of it.
Anything between: partly.
It is the beat, and not the ringing steepening by itself, if the ringing alone makes no shock at those x_N and the
cross term 2 S R makes more of the second harmonic than R^2 does, at x_N = 0.04-0.1 at the time of the shock
(second order: a_2 driven by S^2, 2 S R, R^2 and the incident 2 k wave, as parts of the steepening
sigma = Re(2 i a_2/a_1^2) |a_1|).
"""
XN = o.XN
NH, NTH = 42, 128
GAMMA1, POWER = 0.063, 3.1
HALF = 1024                 # cells on either side of the shock, at 64 per wavelength
DT = 0.003125


def projected(th, ts, xn, L, chunk=4096):
    """th.field(ts, xn) @ L of a SwitchOn"""
    w = th.f * np.exp(-(th.n / (0.25 * th.n.max()))**2) * th.dw / (2 * math.pi)
    iw, im = np.nonzero(th.fam >= 0)
    out = np.zeros((len(ts), len(xn)), dtype=complex)
    for a in range(0, iw.size, chunk):
        i, m = iw[a:a + chunk], im[a:a + chunk]
        out += np.exp(-1j * np.outer(ts, th.n[i] * th.dw)) @ ((w[i] * (th.vec[i, m] @ L))[:, None]
                                                              * np.exp(1j * np.outer(th.kx[i, m], xn)))
    return out * np.exp(th.sigma * ts)[:, None]


def plane_wave(ages, t_b, damp, nmax, nh=64, dt=1e-3):
    """harmonics 1 to nmax at the ages of a plane wave that breaks at t_b and
    is damped at damp n^3.1"""
    n, a = np.arange(nh + 1), np.zeros(nh + 1, dtype=complex)
    a[1] = 1
    e = np.exp(-0.5 * dt * damp * n**POWER)

    def f(a):
        w = np.fft.irfft(np.r_[a, np.zeros(nh)] * 2 * nh, 4 * nh)
        return -0.5j * n / t_b * np.fft.rfft(w**2)[:nh + 1] / (2 * nh)
    t = np.arange(int(np.max(ages) / dt) + 2) * dt
    out = [a]
    for _ in t[1:]:
        b = a * e
        a = (b + dt * f(b + 0.5 * dt * f(b))) * e
        out.append(a)
    out = np.array(out)
    return [np.interp(ages, t, out[:, m]) for m in range(1, nmax + 1)]


class Setup:
    """the linear field of one run and what the model needs of its waves"""

    def __init__(self, rundir, nin=6, tmax=1.0, cells=64, damp=GAMMA1, damp_in=None, fine_t=1):
        """damp: the scheme's damping of the transmitted fundamental; damp_in:
        of the incident one, for amplitudes wave_damping has not run"""
        self.damp, f = damp, cells // 64
        self.nh, self.nth, self.half, self.dt = NH * f, NTH * f, HALF * f, DT / fine_t
        sol, wave, inter, swon = h.theory(rundir)
        self.inter, self.gamma = inter, sol.gamma
        self.k, _, tb = h.trapped_mode(inter)
        self.kn = np.linalg.norm(self.k)
        self.unit = h.EPS_TRANS * tb / wave.amp
        self.t = t = np.arange(int(round(tmax / self.dt)) + 1) * self.dt
        self.lam = 2 * math.pi / np.linalg.norm(wave.kvec)
        self.dx = dx = self.lam / cells
        self.x = x = np.arange(self.half) * dx
        self.ny = int(round(2 * math.pi / abs(self.k[1]) / dx))
        tb_in = h.breaking_time(sol.upstream(), sol.gamma, wave.kvec, wave.dq, wave.omega)
        xc = np.array([sol.shock_position(v) for v in t]) - 16 * dx
        age = h.age(inter, xc, t)
        self.A1 = h.reference(dict(t_b=tb_in, eps=wave.amp, dx=dx), age)
        A = self.A1
        B = [h.simple_wave(age / tb_in, n) for n in range(1, nin + 1)]
        loss = np.where(B[2] > 1e-6, A[2] / np.maximum(B[2], 1e-12), 1.0) if nin > 2 else 1.0
        # the incident wave's harmonics: measured to 3 k, above that the
        # simple wave's with the 3 k damping scaled as n^3.1
        if damp_in is None:
            A = [(-1j)**(n - 1) * (A[n - 1] if n <= 3 else B[n - 1] * np.minimum(loss, 1)**((n / 3)**POWER))
                 for n in range(1, nin + 1)]
        else:
            A = [A[0]] + plane_wave(age, tb_in, damp_in, nin)[1:]
        inters = [inter] + [h.harmonic_interaction(rundir, n) for n in range(2, nin + 1)]
        L = sh.fast_vector(inter, pw.scales(sol))[0]
        ts = np.maximum(t, 1e-9)
        self.lin = np.zeros((nin + 1, t.size, x.size), dtype=complex)
        for n in range(1, nin + 1):
            th = swon if n == 1 else sw.SwitchOn(inters[n - 1], tmax, span=60.0 if n == 2 else 60.0 / n)
            self.lin[n] = projected(h.driven(th, t, A[n - 1]), ts, x, L) / wave.amp
        self.lin[:, 0] = 0
        self.a1, self.a2 = self.lin[1], self.lin[2]
        s = self.s = 1 if inter.omega_n - self.k @ inter.q2[1:4] > 0 else -1
        # the cut-off wave: the extremum of Omega(k_x) at k_t
        g = self.k[0] + np.linspace(-40, 40, 80001)
        om = self.omega(g, 1)
        j = int(np.argmin(np.abs(np.gradient(om, g))))
        self.kc, self.wc, self.om2 = g[j], om[j], np.gradient(np.gradient(om, g), g)[j]
        # the steady part behind its front
        m = sw.families(inter)['fast'][0]
        self.vg = inter.modes[m]['vgx']
        if self.vg is not None:
            self.steady_lin = np.array([0 * self.a1] + [self.pole(i, a, L, wave.amp) for i, a in zip(inters, A)])
            self.s1 = self.steady_lin[1]

    def pole(self, inter, a, L, amp):
        m = inter.modes[sw.families(inter)['fast'][0]]
        c = inter.amps[sw.families(inter)['fast'][0]] * (L @ m['r']) / amp
        ret = self.t[:, None] - self.x[None, :] / m['vgx']
        return np.where(ret > 0, c * np.interp(ret, self.t, np.asarray(a, dtype=complex)) * np.exp(1j * m['kx'] * self.x), 0)

    def omega(self, kx, n):
        """the fast wave's NIF frequency at (k_x, n k_t)"""
        q2 = self.inter.q2
        kv = np.array([kx, np.full_like(kx, n * self.inter.kt[0]), np.full_like(kx, n * self.inter.kt[1])])
        kn = np.sqrt((kv**2).sum(0))
        a2, va2 = self.gamma * q2[4] / q2[0], q2[5:8] @ q2[5:8] / q2[0]
        c2 = (q2[5:8] @ kv / kn)**2 / q2[0]
        cf = np.sqrt(0.5 * (a2 + va2 + np.sqrt(np.maximum((a2 + va2)**2 - 4 * a2 * c2, 0))))
        return q2[1:4] @ kv + self.s * kn * cf

    def reflection(self):
        """the shock's coefficient for a fast wave coming back at omega_N, as
        a ratio of w at the shock"""
        i = self.inter
        L = sh.fast_vector(i, pw.scales(i.sol))[0]
        inc = [m for m in i.incoming if (m['label'].startswith('fast'))]
        if not inc:
            return np.nan
        c = types.SimpleNamespace(**i.__dict__)
        _, j2, dG, dH, dU = sw.jump_terms(i.q1, i.q2, self.gamma)
        rows = [0, 1, 2, 3, 4, 6, 7]
        mat = np.zeros((8, 7), dtype=complex)
        for m, mode in enumerate(c.modes):
            mat[:, m] = j2 @ mode['r']
        mat[:, 6] = -1j * i.kt[0] * dG - 1j * i.kt[1] * dH + 1j * i.omega_n * dU
        r = np.linalg.solve(mat[rows], -(j2 @ inc[0]['r'])[rows])
        m = sw.families(i)['fast'][0]
        return r[m] * (L @ i.modes[m]['r']) / (L @ inc[0]['r'])


def model(s, field, reflect=False, at=XN):
    """the waveform for the linear field (n, t, x); a Run-like record at the
    distances at, with |a_1| over harmonics.py's front window"""
    NH, NTH, HALF, DT = s.nh, s.nth, s.half, s.dt
    n = np.arange(NH + 1)
    N = 2 * HALF
    X = (np.arange(N) - HALF) * s.dx
    kx = 2 * math.pi * np.fft.fftfreq(N, s.dx)
    g = s.damp * n**POWER
    nin = len(field)
    # w' over the carrier n k_c, so that the reflection is an odd extension
    prop = np.array([np.exp(-1j * DT * (s.omega(m * s.kc + kx, m) - m * s.inter.omega_n)) if m else 0 * kx for m in n])
    car = np.exp(1j * n[:, None] * s.kc * s.x[None, :])
    edge = 0.5 * (1 - np.tanh((np.abs(X) - 1.35) / 0.06))
    wall = edge[HALF:]
    b = np.zeros((NH + 1, N), dtype=complex)
    ix = [int(np.argmin(np.abs(s.x - v))) for v in at]
    win = [(s.x >= f * s.lam + 2 * abs(s.inter.xi)) for f in h.FRONT_LAMBDA]
    win = win[0] & ~win[1]
    lin = lambda j: field[:, j] * wall        # noqa: E731
    half = np.exp(-0.5 * DT * g)[:, None]

    def total(c, l):        # noqa: E741
        a = c * car
        a[:nin] += l
        return a

    def rhs(a):
        pad = np.zeros((NTH // 2 + 1, a.shape[1]), dtype=complex)
        pad[:NH + 1] = a * NTH / 2
        w = np.fft.irfft(pad, NTH, axis=0)
        return -0.5j * n[:, None] / s.unit * np.fft.rfft(w**2, axis=0)[:NH + 1] * 2 / NTH

    every = int(round(0.0125 / DT))
    rec = dict(t=[], A=[], G=[], width=[], jump=[], front=[])
    nt = s.k[:2] / s.kn
    y = np.arange(s.ny) * s.dx
    for j in range(s.t.size):
        if j % every == 0:
            a = total(b[:, HALF:], lin(j))
            d = np.gradient(a, s.dx, axis=1) * nt[0] + 1j * n[:, None] * s.k[1] * a * nt[1]
            ph = np.exp(1j * np.outer(y, n) * s.k[1])
            W, J, G = [], [], []
            for i in ix:
                w, dn = (ph @ a[:, i]).real, (ph @ d[:, i]).real
                wd, ju, _ = sh.front(w, dn, s.dx)
                W.append(wd)
                J.append(ju)
                G.append(-dn.min() / (s.kn * max(abs(a[1, i]), 1e-12)))
            for q, v in zip(rec, (s.t[j], a[:13, ix].T, G, W, J, abs(a[1, win].mean()))):
                rec[q].append(v)
        if j == s.t.size - 1:
            break
        l0, l1 = lin(j), lin(j + 1)
        c = b[:, HALF:]

        def f(c, l):        # noqa: E741
            a = total(c, l)
            return (rhs(a) - g[:, None] * (a - c * car)) / car
        # damping of w' exactly, around a midpoint step of the rest
        c = c * half
        c = c + DT * f(c + 0.5 * DT * f(c, l0), 0.5 * (l0 + l1))
        b[:, HALF:] = c * half
        if reflect:
            b[:, HALF] = 0
            b[:, 1:HALF] = -b[:, :HALF:-1]
            b[:, 0] = 0
        b = np.fft.ifft(np.fft.fft(b, axis=1) * prop, axis=1) * edge
        b[0] = 0
    r = {q: np.array(v) for q, v in rec.items()}
    return types.SimpleNamespace(eps=1.0, **r)


def second(s, src):
    """the second harmonic a source -i/(2 unit) src makes, free, at second
    order, on (t, x)"""
    N = 2 * HALF
    kx = 2 * math.pi * np.fft.fftfreq(N, s.dx)
    prop = np.exp(-1j * DT * (s.omega(2 * s.kc + kx, 2) - 2 * s.inter.omega_n) - DT * GAMMA1 * 2**POWER)
    car = np.exp(2j * s.kc * s.x)
    X = (np.arange(N) - HALF) * s.dx
    edge = 0.5 * (1 - np.tanh((np.abs(X) - 1.35) / 0.06))
    b, out = np.zeros(N, dtype=complex), np.zeros_like(src)
    f = -0.5j / s.unit * src / car
    for j in range(s.t.size - 1):
        b[HALF:] += 0.5 * DT * f[j]
        b = np.fft.ifft(np.fft.fft(b) * prop) * edge
        b[HALF:] += 0.5 * DT * f[j + 1]
        out[j + 1] = b[HALF:] * car
    return out


def budget(s):
    """sigma at second order, by source: {name: (t, x)}"""
    S, R = s.s1, s.a1 - s.s1
    parts = {'S^2': second(s, S**2), '2 S R': second(s, 2 * S * R), 'R^2': second(s, R**2), 'incident 2k': s.a2}
    one = np.where(np.abs(s.a1) > 1e-6, s.a1, np.inf)
    return {q: (2j * v / one**2).real * np.abs(s.a1) for q, v in parts.items()}


def ringing_report(s):
    """what the ringing is: its amplitude, frequency and wave number"""
    R = s.a1 - s.s1
    dw = s.wc - s.inter.omega_n
    out = [f'   cut-off wave: k_c = {s.kc:.2f} (steady k_x = {s.k[0]:.2f}, v_gx = {s.vg:.3f}), omega_c - omega_N = '
           f'{dw:+.3f}: beat period {2 * math.pi / abs(dw):.2f}; reflection at omega_N {abs(s.reflection()):.2f} at '
           f'{math.degrees(np.angle(s.reflection())):.0f} deg', f'   x_N                    {o.row_x()}']
    ix = [int(np.argmin(np.abs(s.x - v))) for v in XN]
    fr = -np.gradient(np.unwrap(np.angle(R), axis=0), s.t, axis=0)
    fk = np.gradient(np.unwrap(np.angle(np.where(R == 0, 1, R)), axis=1), s.x, axis=1)
    for v in (0.2, 0.3, 0.4, 0.5, 0.7, 0.9):
        j = int(round(v / DT))
        out += [f'     t = {v:.1f} |steady|      {line(np.abs(s.s1[j, ix]))}', f'             |ringing|     {line(np.abs(R[j, ix]))}',
                f'             |sum|         {line(np.abs(s.a1[j, ix]))}',
                f'             frequency     {line(fr[j, ix])}', f'             k_x           {line(fk[j, ix], "5.1f")}']
    return out


def lam_ratio(s):
    return 2 * math.pi / s.kn / 0.0894926884


def line(v, w='5.2f'):
    return ' '.join('    -' if not np.isfinite(a) else format(a, w) for a in v)


def table(s, r, label):
    b = o.classify(r, lam_ratio(s))
    out = [f'   {label}', '     class          ' + ' '.join(f'{q[0]:>5s}' for q in b),
           f'     from t =       {line([q[1] for q in b])}', f'     smallest width {line([q[4] for q in b], "5.1f")}',
           f'     largest grad.  {line([q[5] for q in b], "5.1f")}']
    for v in (0.4, 0.6, 0.9):
        c = (r.t > v - 0.026) & (r.t < v + 0.026)
        out.append(f'     |a_1|/eps {v:.1f}  {line((np.abs(r.A[c, :, 1]) / r.eps).mean(0))}  width '
                   f'{line(r.width[c].mean(0), "5.1f")}')
        out.append(f'     gradient  {v:.1f}  {line(r.G[c].mean(0), "5.1f")}')
    return out, b


def table_fine(s, r, label, r64=None):
    """table() by the 128-cell rule (off_critical.RULE_FINE); against the run
    at 64 cells where r64 is given"""
    b = o.classify_fine(r, r64, lam_ratio(s))
    out = [f'   {label}', '     class          ' + ' '.join(f'{q[0]:>5s}' for q in b),
           f'     from t =       {line([q[1] for q in b])}', f'     smallest width {line([q[2] for q in b], "5.1f")}',
           f'     largest grad.  {line([q[3] for q in b], "5.1f")}']
    for v in (0.4, 0.6, 0.9):
        c = (r.t > v - 0.026) & (r.t < v + 0.026)
        out.append(f'     |a_1|/eps {v:.1f}  {line((np.abs(r.A[c, :, 1]) / r.eps).mean(0))}  width '
                   f'{line(r.width[c].mean(0), "5.1f")}')
    return out


def fine():
    """the model at 128 cells, at the damping of the young and the old wave,
    against the wICE runs at -1 and -2 deg"""
    out = ['The model at 128 cells against the runs (ringing.py --fine); the predictions were frozen in '
           'n128_predictions.txt', '']
    for off in (-1, -2):
        run = sh.Run(o.FINE[off], keep=False)
        out += [f'== theta_c {off:+d} deg, {o.FINE[off]}', f'   x_N                    {o.row_x()}']
        for damp in (0.0072, 0.013):
            s = Setup(os.path.join(OUTDIR, o.FINE[off]), 6, 1.0, 128, damp)
            if damp == 0.0072:
                out += table_fine(s, run, 'run, against the run at 64 cells', sh.Run(o.NAMES[off], keep=False))
            cases = [('whole field', s.lin, False), ('whole field, reflect', s.lin, True)]
            if off == -1:
                cases += [('steady part only', s.steady_lin, False), ('ringing only', s.lin - s.steady_lin, False)]
            for lab, field, ref in cases:
                out += table_fine(s, model(s, field, ref), f'model, damping {damp:g}, {lab}')
        out.append('')
    with open(os.path.join(OUTDIR, 'ringing_n128.txt'), 'w') as f:
        f.write('\n'.join(out) + '\n')
    print('\n'.join(out))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--harmonics', type=int, default=6, help='of the incident wave (2: the test as first run)')
    ap.add_argument('--rule', action='store_true', help='print the reading rule')
    ap.add_argument('--fine', action='store_true', help='at 128 cells against the wICE runs')
    ap.add_argument('offsets', nargs='*', type=int)
    a = ap.parse_args()
    sh.XN = XN
    if a.rule:
        print(RULE)
        return
    if a.fine:
        fine()
        return
    name = f'ringing_{"_".join(f"{v:+d}" for v in a.offsets)}.txt' if a.offsets else 'ringing.txt'
    out = [RULE, f'incident harmonics up to {a.harmonics} k', '']
    for off in a.offsets or [-1, 0, 1, 2, -2]:
        s = Setup(os.path.join(OUTDIR, o.NAMES[off]), a.harmonics)
        out += [f'== theta_c {off:+d} deg']
        if off < 0:
            out += ringing_report(s)
        only = np.where(np.arange(len(s.lin))[:, None, None] == 1, s.lin, 0)
        cases = [('whole field', s.lin, False), ('whole field, reflect', s.lin, True),
                 ('without the incident harmonics', only, False)]
        if off < 0:
            cases += [('steady part only', s.steady_lin, False), ('steady part only, reflect', s.steady_lin, True),
                      ('ringing only', s.lin - s.steady_lin, False)]
        out += table(s, sh.Run(o.NAMES[off]), 'run')[0]
        for lab, field, ref in cases:
            out += table(s, model(s, field, ref), f'model, {lab}')[0]
        if off < 0:
            b = budget(s)
            ix = [int(np.argmin(np.abs(s.x - v))) for v in XN]
            out += ['   second order: sigma by source', f'   x_N                    {o.row_x()}']
            for v in (0.3, 0.4, 0.45, 0.5, 0.6):
                out += [f'     t = {v:.2f} {q:<12s}  {line(w[int(round(v / DT)), ix])}' for q, w in b.items()]
        out.append('')
    with open(os.path.join(OUTDIR, name), 'w') as f:
        f.write('\n'.join(out))
    print('\n'.join(out))


if __name__ == '__main__':
    main()
