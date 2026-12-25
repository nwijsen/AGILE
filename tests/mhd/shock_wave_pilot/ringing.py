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
amplitude eps after unit = 0.01 t_b/eps, and the fundamental's damping by the
scheme at 64 cells (wave_damping). Nothing is fitted. A smooth harmonic is
damped more than n^3.1, as n^4.1 (harmonics.HARMONIC), and the runs' second
and third are; but the limiter keeps a steep front steep, and n^3.1 makes the
model's fronts as wide as the runs' at eps = 0.01, n^4.1 twice as wide. w'
starts from zero and leaves through the shock, which fits the theta_c run
best, or is reflected there with -1, the coefficient at the cut-off
('reflect').

The steady part of w_lin is the pole of the Bromwich integral: the steady
wave behind its front x_N = v_gx t. The ringing is all the rest.

RULE was fixed for --harmonics 2, whose third harmonic at the shock is half
the runs'; the default, 6, came after that result and is judged by the same
rule.

    python ringing.py                   # all angles, the test at -1 deg: ringing.txt
    python ringing.py --harmonics 2     # the test as first run
    python ringing.py --fine            # at 128 cells against the wICE runs: ringing_n128.txt
    python ringing.py --emission        # the ripple driven at the emission speed: ringing_emission.txt
"""
import argparse
import functools
import math
import os
import shutil
import tempfile
import types

import numpy as np

import harmonics as h
from harmonics import OUTDIR, POWER, pw, sw
import emission
import second_order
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
GAMMA1 = 0.063
FRONT = 3.1                 # harmonic n is damped n^FRONT times as fast as the fundamental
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


def plane_wave(ages, t_b, damp, nmax, nh=64, dt=1e-3, power=FRONT, start=((1, 1.0),)):
    """harmonics 1 to nmax at the ages of a plane wave that starts with the
    harmonics start, (n, amplitude) each, and is damped at damp n^power; t_b:
    when the first one alone, at amplitude 1, would break"""
    n, a = np.arange(nh + 1), np.zeros(nh + 1, dtype=complex)
    for m, v in start:
        a[m] = v
    e = np.exp(-0.5 * dt * damp * n**power)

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

    def __init__(self, rundir, nin=6, tmax=1.0, cells=64, damp=GAMMA1, damp_in=None, fine_t=1, incident='measured',
                 filt=0.0, span=60.0, power=FRONT):
        """damp: the scheme's damping of the transmitted fundamental; damp_in:
        of the incident one, for amplitudes wave_damping has not run.
        incident: 'measured' (wave_damping's runs, at 64 and 128 cells),
        'plane' (every harmonic, the fundamental too, a plane wave's damped at
        damp_in) or 'pure' (the fundamental alone, unsteepened). filt adds a
        damping filt (n/NH)^16 that acts only near the last harmonic kept: with
        damp = 0, the sink for what shocks dissipate. span: SwitchOn's; 12
        resolves the fronts to the model's time step. power: harmonic n is
        damped n^power times as fast as the fundamental"""
        self.damp, self.filt, self.power, f = damp, filt, power, cells // 64
        self.nh, self.nth, self.half, self.dt = NH * f, NTH * f, HALF * f, DT / fine_t
        sol, wave, inter, swon = h.theory(rundir)
        if abs(tmax - float(sw.read_par([os.path.join(rundir, 'run.par')])['stoplist']['time_max'])) > 1e-9:
            swon = sw.SwitchOn(inter, tmax, span=span)      # valid up to its own tmax only
        self.wave, self.reach = wave, pw.reach(inter, swon)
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
        if incident == 'pure':
            A = [np.ones(t.size)] + [np.zeros(t.size)] * (nin - 1)
        elif incident == 'plane':
            A = plane_wave(age, tb_in, damp_in, nin, power=power)
        else:
            self.A1 = h.reference(dict(t_b=tb_in, eps=wave.amp, dx=dx), age)
            A = self.A1
            B = [h.simple_wave(age / tb_in, n) for n in range(1, nin + 1)]
            loss = np.where(B[2] > 1e-6, A[2] / np.maximum(B[2], 1e-12), 1.0) if nin > 2 else 1.0
        # the incident wave's harmonics: measured to 3 k, above that the
        # simple wave's with the 3 k damping scaled as n^power
        if incident == 'measured' and damp_in is None:
            A = [(-1j)**(n - 1) * (A[n - 1] if n <= 3 else B[n - 1] * np.minimum(loss, 1)**((n / 3)**power))
                 for n in range(1, nin + 1)]
        elif incident == 'measured':
            A = [A[0]] + plane_wave(age, tb_in, damp_in, nin, power=power)[1:]
        inters = [inter] + [h.harmonic_interaction(rundir, n) for n in range(2, nin + 1)]
        L = sh.fast_vector(inter, pw.scales(sol))[0]
        ts = np.maximum(t, 1e-9)
        self.lin, self.th = np.zeros((nin + 1, t.size, x.size), dtype=complex), [None]
        for n in range(1, nin + 1):
            th = swon if n == 1 else sw.SwitchOn(inters[n - 1], tmax, span=span if n == 2 else span / n)
            self.th.append(h.driven(th, t, A[n - 1]))
            self.lin[n] = projected(self.th[n], ts, x, L) / wave.amp
        self.lin[:, 0] = 0
        self.a1, self.a2 = self.lin[1], self.lin[2]
        self.s = 1 if inter.omega_n - self.k @ inter.q2[1:4] > 0 else -1
        self.kc, self.wc, self.om2 = cutoff(self)
        self.vg = inter.modes[sw.families(inter)['fast'][0]]['vgx']
        self.inters, self.A, self.L = inters, A, L

    @functools.cached_property
    def steady_lin(self):
        """the steady part of the harmonics behind its front, where v_gx > 0"""
        return np.array([0 * self.a1] + [self.pole(i, a) for i, a in zip(self.inters, self.A)])

    @property
    def s1(self):
        return self.steady_lin[1]

    def pole(self, inter, a):
        m = inter.modes[sw.families(inter)['fast'][0]]
        c = inter.amps[sw.families(inter)['fast'][0]] * (self.L @ m['r']) / self.wave.amp
        ret = self.t[:, None] - self.x[None, :] / m['vgx']
        return np.where(ret > 0, c * np.interp(ret, self.t, np.asarray(a, dtype=complex)) * np.exp(1j * m['kx'] * self.x), 0)

    def omega(self, kx, n):
        """the fast wave's NIF frequency at (k_x, n k_t), k_x real"""
        q2 = self.inter.q2
        kv = np.array([kx, np.full_like(kx, n * self.inter.kt[0]), np.full_like(kx, n * self.inter.kt[1])])
        kn = np.sqrt((kv**2).sum(0))
        a2, va2 = self.gamma * q2[4] / q2[0], q2[5:8] @ q2[5:8] / q2[0]
        c2 = (q2[5:8] @ kv / kn)**2 / q2[0]
        cf = np.sqrt(0.5 * (a2 + va2 + np.sqrt(np.maximum((a2 + va2)**2 - 4 * a2 * c2, 0))))
        return q2[1:4] @ kv + self.s * kn * cf

    def front(self, so, nmax, ripple=None):
        """Where the shock emits (so, second_order.SecondOrder at its emission
        frequency): the ripple's harmonics per wave_amp by the linear theory
        and with what the front makes of itself, (nmax + 1, t) each, and the
        linear field with the fast waves that these harmonics send out.
        ripple: (t, those harmonics), instead of finding them here"""
        amp, ts = self.wave.amp, np.maximum(self.t, 1e-9)
        lin = np.array([0 * self.t] + [th.ripple(ts) for th in self.th[1:]])
        if ripple is None:
            push = (amp * self.A[0] * self.inter.inc[0] / self.wave.dq[0], so.shifts(self.wave, nmax))
            c = so.steepen(self.t, lin, self.damp, nmax, abs(so.om) - abs(self.inter.omega_n), self.power, wave=push)
        else:
            c = amp * np.array([np.interp(self.t, ripple[0], v) for v in ripple[1][:nmax + 1]])
        out = np.zeros((nmax + 1, len(self.t), len(self.x)), dtype=complex)
        out[:len(self.lin)] = self.lin
        # the ripple's own harmonics, held after the end and faded out there
        extra = c.copy()
        extra[:len(lin)] -= lin
        n_end = len(self.t) // 8
        fade = np.cos(0.5 * np.pi * np.arange(1, n_end + 1) / n_end)**2
        spec = emission.Spectrum(np.arange(len(self.t) + n_end) * self.dt, band=60.0)
        fast = int(np.argmin(np.abs(so.kx - self.k[0])))
        per_ripple = self.L @ (so.amps[fast] * so.r[fast])
        front = sw.Front(self.inter.sol, self.inter.kt)
        for n in range(1, nmax + 1):
            kx = sw.Response(front).modes(self.inter.omega_n + spec.om / n)[0]
            kx = kx[np.arange(len(kx)), np.argmin(np.abs(kx - self.k[0]), axis=1)]
            a = spec(np.concatenate([extra[n], extra[n, -1] * fade]))
            out[n] += spec.back((a * n * per_ripple / amp)[:, None] * np.exp(1j * n * np.outer(kx, self.x)))[:len(self.t)]
        lin = np.concatenate([lin, np.zeros((nmax + 1 - len(lin), len(self.t)))])
        return lin / amp, c / amp, out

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


def cutoff(s):
    """the cut-off wave: k_c, its frequency and d^2 Omega/dk_x^2 there, the
    extremum of Omega(k_x) at k_t; s has inter, gamma, k, s and omega()"""
    g = s.k[0] + np.linspace(-40, 40, 80001)
    om = s.omega(g, 1)
    j = int(np.argmin(np.abs(np.gradient(om, g))))
    return g[j], om[j], np.gradient(np.gradient(om, g), g)[j]


def model(s, field, reflect=False, at=XN):
    """the waveform for the linear field (n, t, x); a Run-like record at the
    distances at, with |a_1| over harmonics.py's front window"""
    NH, NTH, HALF, DT = s.nh, s.nth, s.half, s.dt
    n = np.arange(NH + 1)
    N = 2 * HALF
    X = (np.arange(N) - HALF) * s.dx
    kx = 2 * math.pi * np.fft.fftfreq(N, s.dx)
    g = s.damp * n**s.power + s.filt * (n / NH)**16
    nin = len(field)
    # w' over the carrier n k_c, so that the reflection is an odd extension
    prop = np.array([np.exp(-1j * DT * (s.omega(m * s.kc + kx, m) - m * s.inter.omega_n)) if m else 0 * kx for m in n])
    car = np.exp(1j * n[:, None] * s.kc * s.x[None, :])
    edge = 0.5 * (1 - np.tanh((np.abs(X) - 1.35) / 0.06))
    wall = edge[HALF:]
    b = np.zeros((NH + 1, N), dtype=complex)
    ix = [int(np.argmin(np.abs(s.x - v))) for v in at]
    win = [(s.x >= f * s.lam + 2 * s.reach) for f in h.FRONT_LAMBDA]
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
    prop = np.exp(-1j * DT * (s.omega(2 * s.kc + kx, 2) - 2 * s.inter.omega_n) - DT * GAMMA1 * 2**s.power)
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


def temp_run(source, **keys):
    """a directory holding source (a par file) as run.par with the par keys
    given changed, for Setup; the caller removes it"""
    from make_wice import setkey
    with open(source) as f:
        text = f.read()
    for k, v in keys.items():
        text = setkey(text, k, v)
    d = tempfile.mkdtemp()
    with open(os.path.join(d, 'run.par'), 'w') as f:
        f.write(text)
    return d


def sigma_front(s, rec):
    """sigma_tr(t) of a model record: its |a_1| over the front window,
    integrated, over 0.01 t_b"""
    a = np.nan_to_num(rec.front)
    return np.r_[0, np.cumsum(0.5 * (a[1:] + a[:-1]) * np.diff(rec.t))] / s.unit


def first_shocks(rec, lam, scale, ceiling=9.3):
    """per distance of rec, when its front first counts as a shock by
    off_critical.RULE_FINE (width <= 6 cells, level to 1 cell over the next
    0.1, gradient >= 0.8 ceiling lambda_tr/lambda_c), the widths taken in
    cells of rec's over scale, from t = 0.2; NaN where it never does"""
    t = rec.t
    W, G = o.running(t, rec.width * scale), o.running(t, rec.G)
    A = o.running(t, np.abs(rec.A[..., 1]) / rec.eps)
    step = int(round(o.WIN / (t[1] - t[0])))
    out = []
    for i in range(W.shape[1]):
        w, g = W[:, i], G[:, i]
        ok = (t > 0.199) & np.isfinite(w) & (A[:, i] > 0.2)
        nxt = np.r_[np.abs(w[step:] - w[:-step]), np.full(step, np.nan)]
        prv = np.r_[np.full(step, np.nan), np.abs(w[step:] - w[:-step])]
        hit = ok & (w <= 6) & (np.where(np.isfinite(nxt), nxt, prv) < 1) & (g >= 0.8 * ceiling * lam)
        out.append(t[np.nonzero(hit)[0][0]] + 0.5 * o.WIN if hit.any() else np.nan)
    return np.array(out)


DENSE = np.round(np.arange(0.005, 0.2001, 0.005), 4)   # x_N for where the first shocklet comes


def breaking(s, rec, cells):
    """(sigma_tr = 1 at, first shocklet as steep as one at 128 cells: when and
    where, the same by the rule at the model's resolution, largest |A_tr|/eps
    and when)"""
    lam = lam_ratio(s)
    sig = sigma_front(s, rec)
    t1 = o.when(rec.t, sig)
    out = [t1]
    for scale, ceil_ in ((128 / cells, 9.3), (1.0, 9.3 * (cells / 128)**1.08)):
        f = first_shocks(rec, lam, scale, ceil_)
        j = int(np.nanargmin(f)) if np.isfinite(f).any() else None
        out += [f[j] if j is not None else np.nan, DENSE[j] if j is not None else np.nan]
    c = rec.t > 0.199
    jc = int(np.argmax(np.where(c, rec.front, -1)))
    return out + [rec.front[jc], rec.t[jc]]


def delay():
    """Item: theta_c at eps = 0.0025 to t = 3 with the scheme's damping at 128
    cells, at 256 (rates times 2^-3.1) and none, with and without the incident
    wave's harmonics (the seed); eps = 0.01 for comparison"""
    k256 = 2**-POWER
    cases = [('damping at 128 cells, young wave', 128, 0.0072, 0.0048, 0.0, 1),
             ('damping at 128 cells, old wave', 128, 0.013, 0.0084, 0.0, 1),
             ('damping at 256 cells, young wave', 256, 0.0072 * k256, 0.0048 * k256, 0.0, 1),
             ('damping at 256 cells, old wave', 256, 0.013 * k256, 0.0084 * k256, 0.0, 1),
             ('no damping (filter at the last harmonics)', 256, 0.0, 0.0, 200.0, 2)]
    out = ['theta_c without the scheme\'s damping (ringing.py --delay): when the trapped wave first makes a front as '
           'steep as a shock at 128 cells (RULE_FINE, widths in cells of 128), and by the rule at the model\'s own '
           'resolution (6 of its cells, gradient 0.8 * 9.3 (N/128)^1.08); x_N every 0.005 from 0.005 to 0.2. The '
           'incident wave a plane wave damped as the scheme damps it at that resolution.', '',
           f'{"":<46s}{"seed":>5s}{"sigma=1":>9s}{"shocklet as 128":>17s}{"at x_N":>8s}{"own rule":>10s}'
           f'{"at x_N":>8s}{"largest |A_tr|":>16s}{"at t":>6s}']
    pars = {0.0025: (os.path.join(h.HERE, 'wice2', 'wice_ac_e00025_t3_n128.par'), 3.0),
            0.01: (os.path.join(OUTDIR, 'wall_ac_hlld_blend_n128', 'run.par'), 1.0)}
    for eps, (par, tmax) in pars.items():
        out.append(f'eps = {eps:g}, t = 0 to {tmax:g}')
        d = temp_run(par)
        try:
            for lab, cells, damp, din, filt, ft in cases:
                if filt and eps >= 0.01 - 1e-9:
                    ft *= 4             # undamped, the explicit step needs to be shorter at the larger eps
                s = Setup(d, 6, tmax, cells, damp, din, ft, incident='plane', filt=filt)
                only = np.where(np.arange(len(s.lin))[:, None, None] == 1, s.lin, 0)
                for seed, field in (('yes', s.lin), ('no', only)):
                    b = breaking(s, model(s, field, False, DENSE), cells)
                    out.append(f'   {lab:<43s}{seed:>5s}{b[0]:9.3f}{b[1]:17.3f}{b[2]:8.3f}{b[3]:10.3f}{b[4]:8.3f}'
                               f'{b[5]:16.2f}{b[6]:6.2f}')
                    print(out[-1], flush=True)
        finally:
            shutil.rmtree(d)
        out.append('')
    with open(os.path.join(OUTDIR, 'ringing_delay.txt'), 'w') as f:
        f.write('\n'.join(out) + '\n')
    print('\n'.join(out))


EPS_BOUND = (0.0005, 0.01, 0.02)
BOUND = {0.5: os.path.join(h.HERE, 'wice2', 'wice_acp05_n128.par'),
         1.0: os.path.join(OUTDIR, 'wall_acp1_hlld_blend_n128', 'run.par'),
         2.0: os.path.join(OUTDIR, 'wall_acp2_hlld_blend', 'run.par')}


def bound_numbers(par, eps=(0.01, 0.02)):
    """The transmitted fast wave above theta_c, bound to the shock: its
    e-folding length L = 1/Im k_x = 1/(k_perp Im kappa), the group velocity
    at that complex root, its steady amplitude at the shock per eps, the
    cut-off wave's frequency over omega_N; per eps the breaking length
    l_b = |v_g| t_b(A) and the bounded steepening sigma_max = L/(e l_b). The
    steady second harmonic the bound wave makes of itself is
    |a_2| = |A|^2 x exp(-2x/L)/(2 unit |v_g|), so sigma = 2|a_2/a_1| =
    (x/l_b) exp(-x/L), largest at x = L"""
    import types
    sol, wave, inter = sw.from_files([par])
    m = sw.families(inter)['fast'][0]
    kx = complex(inter.modes[m]['kx'])
    kt = np.asarray(inter.kt, dtype=float)

    def om(k):
        w = np.linalg.eigvals(sw.matrix(inter.q2, sol.gamma, np.array([k, *kt])))
        return w[np.argmin(np.abs(w - inter.omega_n))]
    dk = 1e-6 * abs(kx)
    vg = (om(kx + dk) - om(kx - dk)) / (2 * dk)
    Lv = sh.fast_vector(inter, pw.scales(sol))[0]
    amp = abs(inter.amps[m] * (Lv @ inter.modes[m]['r'])) / wave.amp
    k, _, tb = h.trapped_mode(inter)
    lite = types.SimpleNamespace(inter=inter, gamma=sol.gamma, k=k,
                                 s=1 if inter.omega_n - k @ inter.q2[1:4] > 0 else -1)
    lite.omega = lambda x, n: Setup.omega(lite, x, n)
    kc, wc, _ = cutoff(lite)
    L = 1 / abs(kx.imag) if abs(kx.imag) > 1e-12 else np.inf
    per = {e: dict(lb=abs(vg) * h.EPS_TRANS * tb / e / amp) for e in eps}
    for e, q in per.items():
        q['smax'] = L / (math.e * q['lb'])
        q['t1'] = h.EPS_TRANS * tb / e / amp            # sigma_tr = 1 at the shock, at the steady amplitude
    return dict(angle=math.degrees(math.atan2(wave.kvec[1], wave.kvec[0])), kx=kx, kperp=np.linalg.norm(kt), L=L,
                vg=vg, amp=amp, tb=tb, dw=wc - inter.omega_n, per=per)


def bound():
    """Item: does the bound wave's second harmonic level off in time above
    theta_c, while at theta_c it keeps growing? The model with a pure
    incident wave (no harmonics, no steepening on its way in), the damping at
    128 cells (0.0072 n^3.1), to t = 3; eps = 0.0005 is the weakly nonlinear
    case, where theta_c does not break by then"""
    out = ['Above theta_c: the bound transmitted wave and its second harmonic (ringing.py --bound)', '',
           'L = 1/Im k_x = 1/(k_perp Im kappa); v_g = dOmega/dk_x at the complex root; |A| the steady amplitude at the '
           'shock per eps; l_b = |v_g| t_b(eps |A|), the breaking length; sigma_max = L/(e l_b), the largest steepening '
           'of the steady bound wave, at x = L; t1 = t_b(eps |A|), when sigma_tr = 1 at the shock at the steady '
           'amplitude; T = 2 pi/|omega_c - omega_N|, the beat with the cut-off wave, the time to come near the steady '
           'state', '',
           f'   {"angle":>8s}{"k_perp":>8s}{"Re kappa":>10s}{"Im kappa":>10s}{"L":>8s}{"|v_g|":>8s}{"arg v_g":>8s}'
           f'{"|A|":>6s}{"T":>7s}  per eps: l_b, sigma_max, t1']
    nums = {}
    for off, par in BOUND.items():
        b = nums[off] = bound_numbers(par, eps=EPS_BOUND)
        out.append(f'   +{off:<4g}deg{b["kperp"]:8.2f}{b["kx"].real / b["kperp"]:10.4f}{b["kx"].imag / b["kperp"]:10.4f}'
                   f'{b["L"]:8.4f}{abs(b["vg"]):8.4f}{math.degrees(np.angle(b["vg"])):8.1f}{b["amp"]:6.2f}'
                   f'{2 * math.pi / abs(b["dw"]):7.2f}  '
                   + '; '.join(f'{e:g}: {q["lb"]:.4f}, {q["smax"]:.2f}, {q["t1"]:.2f}' for e, q in b['per'].items()))
    out.append('')
    at = np.round(np.arange(0.0025, 0.2001, 0.0025), 5)
    pars = {0.0: os.path.join(OUTDIR, 'wall_ac_hlld_blend_n128', 'run.par'), **BOUND}
    ts = (0.25, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0)
    for off, par in pars.items():
        for eps in EPS_BOUND:
            d = temp_run(par, time_max='3.0d0', wave_amp=f'{eps:.4e}')
            try:
                s = Setup(d, 2, 3.0, 128, 0.0072, None, 1, incident='pure')
                rec = model(s, s.lin, False, at)
            finally:
                shutil.rmtree(d)
            a1, a2 = np.abs(rec.A[..., 1]), np.abs(rec.A[..., 2])
            sig = np.where(a1 >= 0.2, 2 * a2 / np.maximum(a1, 1e-12), np.nan)     # where the wave is (0.2 eps)
            lab = 'theta_c' if off == 0 else f'theta_c + {off:g}'
            out.append(f'== {lab} deg, eps = {eps:g}: the second harmonic it makes of itself, |a_2|/eps (and per eps^2, '
                       'times 0.01), and its steepening sigma = 2|a_2/a_1| where |a_1| >= 0.2 eps, largest over x_N, and '
                       'where')
            for v in ts:
                j = int(np.argmin(np.abs(rec.t - v)))
                i = int(np.nanargmax(a2[j]))
                out.append(f'   t = {v:4.2f}: |a_2| {a2[j, i]:.4f} ({a2[j, i] * 0.01 / eps:.4f}) at x_N = {at[i]:.4f}; '
                           f'sigma {np.nanmax(sig[j]):.3f} at '
                           f'{at[int(np.nanargmax(sig[j]))]:.4f}; |a_1| at the shock {a1[j, 0]:.3f}')
            late = rec.t > 1.999
            prof = a2[late].mean(0)
            if off > 0:
                b = nums[off]
                q = b['per'][eps]
                pred = (b['amp']**2 * at * np.exp(-2 * at / b['L']) / (2 * s.unit * abs(b['vg'])))
                pick = [int(np.argmin(np.abs(at - x))) for x in (0.25 * b['L'], 0.5 * b['L'], b['L'], 2 * b['L'])]
                out.append(f'   mean over 2 <= t <= 3 at x_N = L/4, L/2, L, 2L: model {f6(prof[pick])}; steady x exp(-2x/L) '
                           f'{f6(pred[pick])}; peak at x_N = {at[int(np.argmax(prof))]:.4f} (L/2 = {b["L"] / 2:.4f}); '
                           f'sigma_max {np.nanmax(sig[late].mean(0)):.3f} (predicted {q["smax"]:.3f})')
            grow = [np.nanmax(a2[int(np.argmin(np.abs(rec.t - v)))]) for v in (1.5, 2.0, 2.5, 3.0)]
            out.append(f'   largest |a_2| at t = 1.5, 2, 2.5, 3: {f6(grow)}; growth from 1.5 to 3: x{grow[-1] / grow[0]:.2f}')
            first = first_shocks(rec, lam_ratio(s), 1.0)
            out.append(f'   shocklets by the 128-cell rule: ' + (', '.join(f'x_N = {at[i]:.4f} from {first[i]:.2f}' for i in
                                                                       np.nonzero(np.isfinite(first))[0][:3])
                                                              if np.isfinite(first).any() else 'none'))
            out.append('')
            print('\n'.join(out[-12:]), flush=True)
    with open(os.path.join(OUTDIR, 'ringing_bound.txt'), 'w') as f:
        f.write('\n'.join(out) + '\n')
    print('\n'.join(out))


def f6(v):
    return ' '.join(f'{a:.4f}' for a in v)


ABOVE = ('wice_acp05_n128', 'wice_acp1_e002_n128', 'wice_acp2_e002_n128')


def above():
    """The wICE runs above theta_c against the model in time at both dampings
    and the steady criterion: do they break in the switch-on, before the
    bound wave's second harmonic levels off (about T/2, half the beat with
    the cut-off wave)?"""
    out = ['The runs above theta_c against the model (ringing.py --above); predictions: wice2_predictions.txt', '',
           'Shocks by the 128-cell rule per x_N; |a_2|/eps, the second harmonic at x_N <= 2 L (what the incident wave '
           'brings included), and its steepening sigma = 2|a_2/a_1| there where |a_1| >= 0.2 eps', '']
    ts = (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)
    f = lambda v, w='5.2f': ' '.join('    -' if not np.isfinite(a) else format(a, w) for a in v)     # noqa: E731
    for name in ABOVE:
        rundir = os.path.join(OUTDIR, name)
        run = sh.Run(name, keep=False)
        eps = run.eps
        b = bound_numbers(os.path.join(rundir, 'run.par'), eps=(eps,))
        near = XN <= 2 * b['L'] + 1e-9
        lam = 2 * math.pi / run.kn / 0.0894926884
        out += [f'== {name}: eps = {eps:g}, L = {b["L"]:.4f}, sigma_max = {b["per"][eps]["smax"]:.2f}, '
                f'T/2 = {math.pi / abs(b["dw"]):.2f}', f'   x_N                      {o.row_x()}']

        def rows(lab, rec, t, a1, a2):
            fs = first_shocks(rec, lam, 1.0)
            pick = [int(np.argmin(np.abs(t - v))) for v in ts]
            sig = np.where(a1 >= 0.2, 2 * a2 / np.maximum(a1, 1e-12), np.nan)
            return [f'   {lab}', f'     shock from t =         {f(fs)}', f'     t =                    {f(ts)}',
                    f'     largest |a_2|          {f([np.nanmax(a2[j, near]) for j in pick], "5.3f")}',
                    f'     largest sigma          {f([np.nanmax(sig[j, near]) for j in pick])}']
        out += rows('run', run, run.t, np.abs(run.A[..., 1]) / eps, np.abs(run.A[..., 2]) / eps)
        for damp, din in ((0.0072, 0.0048), (0.013, 0.0084)):
            s = Setup(rundir, 6, float(run.t[-1]), 128, damp, None if abs(eps - 0.01) < 1e-9 else din)
            rec = model(s, s.lin)
            out += rows(f'model, damping {damp:g}', rec, rec.t, np.abs(rec.A[..., 1]), np.abs(rec.A[..., 2]))
        out.append('')
    with open(os.path.join(OUTDIR, 'ringing_above.txt'), 'w') as g:
        g.write('\n'.join(out) + '\n')
    print('\n'.join(out))


KINK = 4.0          # the ripple's slope falls this much faster than its fundamental's: a kink


def steepest(c):
    """how much faster than its fundamental's the slope of the ripple c (n,
    t) falls at its steepest, per time"""
    n, th = np.arange(len(c)), np.arange(512) * 2 * math.pi / 512
    fall = (np.exp(1j * np.outer(th, n)) @ (n[:, None]**2 * c)).real
    return np.abs(fall).max(0) / np.maximum(np.abs(c[1]), 1e-30)


def _emission_row(i):
    """a line of emission_runs"""
    from make_wice import mp
    cells, tmax, nmax, at, ts = (h._JOB[k] for k in ('cells', 'tmax', 'nmax', 'at', 'ts'))
    e, (damp, din, power) = h._JOB['rows'][i]
    sol = mp.ShockSolution(mp.shock_par(4.0))
    run = mp.Run('wall', 'em', 'hlld_blend', e, tmax, 'far', cells, 0.05, 4.0, 180, 0.0025, 0.9)
    with tempfile.TemporaryDirectory() as d:
        with open(os.path.join(d, 'run.par'), 'w') as f:
            f.write(mp.par_text(run, None, sol))
        s = Setup(d, 6, tmax, cells, damp, din, 1, incident='plane', span=12.0, power=power)
    lin, c, field = s.front(second_order.at_emission(sol, s.inter.kt[0]), nmax)
    late = np.nonzero((steepest(c) >= KINK) & (s.t > 0.2))[0]
    first = []
    for w in (field, s.lin):
        f = first_shocks(model(s, w, False, at), lam_ratio(s), 128 / cells)
        k = int(np.nanargmin(f)) if np.isfinite(f).any() else None
        first.append(f'{f[k]:.2f}, {at[k]:.2f}' if k is not None else 'none')
    return (f'{e:8g}{f"{damp:g} n^{power:g}":>15s}{s.t[late[0]] if len(late) else np.nan:7.2f}{first[0]:>15s}{first[1]:>15s}   '
            + ' '.join(f'{abs(c[1, k] / lin[1, k]):.3f},{2 * abs(c[2, k] / c[1, k]):.2f}' for k in np.rint(ts / s.dt).astype(int)))


def emission_runs(eps=(1e-3, 3e-4, 1e-4, 5e-5), tmax=8.0, cells=128, nmax=16, workers=1):
    """Item: the wave at the emission speed of the M_A = 4 shock, azimuth 180
    (make_pars 'em'): how long the ripple stays linear, when the front makes a
    kink of itself (second_order.py), and when and where the wave behind it
    first breaks, with the front's own harmonics in it and without"""
    ts = np.arange(1, int(tmax) + 1)
    # the least and the most damping of the harmonics
    damps = {128: ((0.0072, 0.0048, FRONT), (0.013, 0.0084, h.HARMONIC)),
             64: ((0.063, 0.042, FRONT), (0.10, 0.073, h.HARMONIC))}[cells]
    out = [f'A fast wave at the emission speed of the M_A = 4 shock (ringing.py --emission), {cells} cells, incident '
           'wave a plane wave with its harmonics', '',
           '|c1|: the ripple over the linear one; slope 2:1, the second harmonic of the slope of the ripple over the '
           f'first; kink: when that slope falls {KINK:g} times as fast as its fundamental\'s; wave: when and where the '
           'fast wave behind the shock first has a shocklet as steep as at 128 cells, with the harmonics of the front '
           'and without. The damping of harmonic n: of a young wave, n^3.1, and of an old one, n^4.1', '',
           f'{"eps":>8s}{"damping":>15s}{"kink":>7s}{"wave, at x_N":>15s}{"without":>15s}   '
           + ' '.join(f't = {t:<6d}' for t in ts) + '  (|c1|, slope 2:1)']
    rows = [(e, d) for e in eps for d in damps]
    job = dict(rows=rows, tmax=tmax, cells=cells, nmax=nmax, at=np.round(np.arange(0.02, 1.3001, 0.02), 4), ts=ts)
    out += h._map(_emission_row, len(rows), job, workers, lambda i, line: print(line, flush=True))
    with open(os.path.join(OUTDIR, f'ringing_emission{"" if cells == 128 else f"_n{cells}"}.txt'), 'w') as f:
        f.write('\n'.join(out) + '\n')
    print('\n'.join(out))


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
    ap.add_argument('--delay', action='store_true', help='theta_c, eps = 0.0025: breaking with and without damping')
    ap.add_argument('--bound', action='store_true', help='above theta_c: the bound wave\'s second harmonic')
    ap.add_argument('--above', action='store_true', help='the wICE runs above theta_c against the model')
    ap.add_argument('--emission', action='store_true', help='a wave at the emission speed of the M_A = 4 shock')
    ap.add_argument('--workers', type=int, default=1, help='processes for --emission')
    ap.add_argument('offsets', nargs='*', type=int)
    a = ap.parse_args()
    sh.XN = XN
    if a.rule:
        print(RULE)
        return
    if a.fine:
        fine()
        return
    if a.delay:
        delay()
        return
    if a.bound:
        bound()
        return
    if a.above:
        above()
        return
    if a.emission:
        emission_runs(workers=a.workers)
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
