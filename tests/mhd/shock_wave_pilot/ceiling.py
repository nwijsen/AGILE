"""How far does a fast wave at the critical angle ripple a shock before the
slope k_y |zeta| of the ripple levels off (README.md, "The fourth batch")?

  rule     the slope that the linear theory (shock_waves.SwitchOn, for an
           incident wave that keeps its shape) has at t_1, when the trapped
           wave behind the front breaks: sigma_tr = 1, sigma_tr the integral
           over time of its amplitude over the amplitude at which it breaks
           after its t_b (harmonics.trapped_mode). The amplitude is the mean of
           |L.q| at four points of STRIP behind the front;
  linear   the linear theory in time, driven by the incident wave as it
           steepens on its way to the front (ringing.plane_wave);
  breaking the same with the steepening of the trapped wave behind the front
           (ringing.py's model, here with what comes back to the front and
           ripples it), nh harmonics of it;
  both     and with what the front makes of itself (second_order.py's
           quadratic terms, here for a front that is driven and at any
           frequency): both against breaking is what the front's own
           steepening takes off.

Slopes are per eps, running means over two periods of the wave. Several waves
that run the same way along the front are harmonics of one base wave
(harmonics_of) and steepen together, as in the runs with two waves (pairs.py).

The front's quadratic terms are those of the six waves behind it, its
displacement and the incident wave (Front.forms), the waves other than the
trapped one following from the other amplitudes as at the critical frequency.
A pair of waves that comes near the trapped wave at the sum of their
harmonics drives it over the length of their own trains, in time: where
their wave number is within NEAR of k_c per harmonic, the part of their field
that is that wave is evolved with it. Only the first nq harmonics enter these
terms: the expansion loses a derivative at each order, so with many it grows
without bound at the highest, which SINK holds down. No mean over y (n = 0)
and no cubic terms.

    python ceiling.py --control     # the model against runs that exist: ceiling_control.txt
    python ceiling.py RUN ...       # the slope of runs of wice4 from the records of their fronts, against the
                                    # frozen predictions (predict_wice4.py) by their reading rule
"""
import argparse
import json
import math
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import harmonics as h
import ringing
import second_order
import shocklets
from emission import CLEAR, IN_PLANE, Record, Spectrum, modes, resample
from harmonics import OUTDIR, POWER, pw, sw

STRIP = 0.14, 0.42              # behind the front, in wavelengths of the trapped wave
# the scheme's damping by cells per wavelength (wave_damping): of the trapped wave of the M_A = 3 shock at 45
# degrees, and of the incident one
DAMP = {64: 0.063, 128: 0.0072}
DAMP_IN = {64: 0.042, 128: 0.0048}
DAMP_OF = 170.0, 70.2           # k times the phase speed, and k, of the wave that DAMP is for
DAMP_IN_OF = 0.1                # and the wavelength that DAMP_IN is for
NIN = 6                         # harmonics of the incident wave (of the strong one, if there are several)
NEAR = 25.0
SINK = 30.0
LENGTH = 1.0                    # behind the front, in the units of the runs
PER_PERIOD = 15                 # time steps
WINDOW = 1.0                    # behind the front, in wavelengths of the ripple: where its waves are fitted (displacement)
LAST = 2                        # periods at the end of a record in which its running means can be off by more than 1%


def harmonics_of(usr, first=1):
    """The waves of a &usr_list, which must all run the same way, as harmonics of one base wave: {harmonic: complex
    amplitude over the largest}, and wave_k, wave_amp (the largest) and wave_phase of the base wave. The first wave is its
    harmonic first, or the lowest above that for which all the others are harmonics too"""
    each = [sw.one_wave(dict(usr_list=usr), n)['usr_list'] for n in range(max(1, sw.n_waves(dict(usr_list=usr))))]
    k, amp = np.array([u['wave_k'] for u in each], dtype=float), max(abs(u['wave_amp']) for u in each)
    size = k @ k[0] / (k[0] @ k[0])
    if np.abs(k - size[:, None] * k[0]).max() > 1e-9 * np.abs(k).max() or size.min() <= 0:
        raise ValueError('the waves do not run the same way')
    if len({(u['wave_mode'], u['wave_dir']) for u in each}) > 1:
        raise ValueError('the waves are not of one mode')
    first = next((m for m in range(first, 13) if np.abs(m * size - np.round(m * size)).max() < 1e-6), None)
    if first is None:
        raise ValueError('the waves are not harmonics of one wave')
    phase = each[0]['wave_phase'] / first
    start = {int(round(first * s)): u['wave_amp'] / amp * np.exp(1j * math.radians(u['wave_phase'] - round(first * s) * phase))
             for s, u in zip(size, each)}
    return start, dict(wave_k=[v / first for v in k[0]], wave_amp=amp, wave_phase=phase)


def damping(inter, cells, n=1):
    """The scheme's damping of the transmitted fast wave of the harmonic n of inter, where a length of 0.1 has cells"""
    k = h.trapped_mode(inter)[0]
    speed, k = n * (inter.omega_n - k @ inter.q2[1:4]), n * np.linalg.norm(k)
    return DAMP[cells] * abs(speed) / DAMP_OF[0] * (k / DAMP_OF[1])**POWER


def damping_in(lam, cells):
    """and of an incident wave of the wavelength lam"""
    return DAMP_IN[cells] * (DAMP_IN_OF / lam)**(1 + POWER)


class Linear(ringing.Setup):
    """The linear theory of the run of a par file: per harmonic n of the
    incident wave what of it arrives at the front, A (from n = 1), the ripple
    z (n, t) and the fast wave behind the front w (n, t, x), as amplitudes per
    wave_amp over exp(-i n omega_N t). Several waves that run the same way are
    harmonics of one base wave (harmonics_of), which then stands for the
    incident wave, with the largest wave_amp; strong is that wave's harmonic
    and start what they start with. only: one of the waves (from 0) alone.
    first: the harmonic to take the first wave for"""

    def __init__(self, par, tmax, cells=128, steepens=True, per_period=PER_PERIOD, grid=64, only=None, first=1):
        usr = sw.read_par([par])
        self.start, base = harmonics_of((usr if only is None else sw.one_wave(usr, only))['usr_list'], first)
        self.strong = strong = max(self.start, key=lambda m: abs(self.start[m]))
        self.sol, self.wave, self.inter = sol, wave, inter = sw.from_files([par], n=only or 0, **base)
        self.gamma, self.amp, self.cells = sol.gamma, wave.amp, cells
        self.ky, self.period = abs(inter.kt[0]), 2 * math.pi / abs(inter.omega_n) / strong      # of the strong wave
        self.k, _, tb = h.trapped_mode(inter)
        self.unit = h.EPS_TRANS * tb / wave.amp                 # t_b of the trapped wave at the amplitude eps
        self.s = 1 if inter.omega_n - self.k @ inter.q2[1:4] > 0 else -1
        self.kc, self.wc, _ = ringing.cutoff(self)
        self.L = shocklets.fast_vector(inter, pw.scales(sol))[0]
        n = int(math.ceil(tmax / self.period * per_period))
        self.t = t = np.arange(n + 1) * tmax / n
        lam = 2 * math.pi / np.linalg.norm(wave.kvec) / strong
        self.x = np.arange(int(round(LENGTH / lam * grid))) * lam / grid
        # harmonic n is damped at damp n^FRONT: at DAMP's rate for the strong wave, and from there on as a front
        self.damp = damping(inter, cells, strong) / strong**ringing.FRONT
        if steepens:
            tb_in = h.breaking_time(sol.upstream(), sol.gamma, wave.kvec, wave.dq, wave.omega)
            age = h.age(inter, np.array([sol.shock_position(v) for v in t]) - 0.25 * lam, t)
            damp_in = damping_in(lam, cells) / strong**ringing.FRONT
            self.A = ringing.plane_wave(age, tb_in, damp_in, NIN * strong, nh=64 * strong, start=tuple(self.start.items()))
        else:
            self.A = [np.full(len(t), self.start.get(m, 0.0)) for m in range(1, max(self.start) + 1)]
        self.th = []                                            # None where nothing arrives
        for m, a in enumerate(self.A, start=1):
            i = inter if m == 1 else sw.from_files([par], n=only or 0, wave_k=[m * v for v in base['wave_k']],
                                                   wave_amp=base['wave_amp'], wave_phase=m * base['wave_phase'])[2]
            self.th.append(h.driven(sw.SwitchOn(i, tmax, span=30.0 * strong / m), t, a) if np.any(a) else None)
        ts = np.maximum(t, 1e-9)
        self.z = np.array([0j * t] + [th.ripple(ts) / wave.amp if th else 0j * t for th in self.th])

    def strip(self):
        """|a_tr| of the strong wave: the mean of |L.q| at four points of STRIP"""
        x = np.linspace(*STRIP, 4) * 2 * math.pi / np.linalg.norm(self.k) / self.strong
        q = self.th[self.strong - 1].field(np.maximum(self.t, 1e-9), x) @ self.L / self.amp
        return np.abs(q).mean(axis=1)

    def slope(self, z, n=1):
        """The slope n k_y |z| of the harmonic n, running mean over two periods of it"""
        return smooth(self.t, np.abs(z) * n * self.ky, 2 * self.period * self.strong / n)


def smooth(t, v, span):
    """the running mean of v over span"""
    w = int(round(span / (t[1] - t[0]))) | 1
    return np.convolve(np.pad(v, w, 'edge'), np.ones(w) / w, 'same')[w:-w]


def rule(par, tmax):
    """The ceiling rule: t_1 and the slope per eps there (nan if the wave does not break by tmax)"""
    lin = Linear(par, tmax, steepens=False, per_period=60)
    a = lin.strip()
    sigma = np.r_[0, np.cumsum(0.5 * (a[1:] + a[:-1]) * np.diff(lin.t))] / lin.unit
    t1 = float(np.interp(1, sigma, lin.t, right=np.nan))
    return dict(t1=t1, slope=float(np.interp(t1, lin.t, lin.slope(lin.z[1]))), unit=lin.unit, period=lin.period)


class Front:
    """The front of a Linear: its linear response around the critical
    frequency, and its quadratic terms in the amplitudes X_n = (the six waves
    behind it, the displacement, the incident wave) of the harmonics n = -nq to
    nq, all as Re(2 X_n exp(i n theta)); nq and near are for the strong wave of
    lin, whose harmonic lin.strong it is"""

    def __init__(self, lin, nq=4, near=NEAR):
        self.lin, self.nq, self.near = lin, nq * lin.strong, near / lin.strong
        self.ky, self.omega, self.resp = lin.inter.kt[0], lin.inter.omega_n, sw.Response(lin.inter)
        self.so = so = second_order.SecondOrder(lin.inter, lin.wc * (1 + 1e-5))
        self.trapped = f = int(np.argmin(np.abs(so.kx - lin.kc)))
        self.r = so.r.copy()
        self.r[f] /= so.r[f] @ lin.L                            # of unit amplitude
        self.inc = lin.inter.inc / lin.amp
        # the phase of the incident wave at the front: that of its harmonic n is n times as large, and inc has it once
        self.turn = np.exp(1j * (lin.wave.phi0 + lin.wave.kvec[0] * lin.sol.x_start))
        # the other waves per displacement (over n), incident and trapped wave, by the jump conditions
        rows, rest = second_order.ROWS, [i for i in range(6) if i != f]
        behind = (so.down.fx @ self.r.T)[rows]
        moved = (-1j * self.ky * so.dG + 1j * so.om * so.dU)[rows]
        self.others = np.zeros((6, 3), dtype=complex)
        self.others[rest] = np.linalg.lstsq(behind[:, rest], np.column_stack(
            [-moved, (so.up.fx @ self.inc)[rows], -behind[:, f]]), rcond=None)[0]
        self.others[f, 2] = 1
        # and how fast they leave the front
        d = 1e-4 * lin.wc
        k1, k2 = (kx[[int(np.argmin(np.abs(kx - v))) for v in so.kx]] for kx in (so.modes(so.om + d)[0], so.modes(so.om + 2 * d)[0]))
        self.lag = np.where(np.arange(6) == f, 0.0, (k2 - k1) / d)
        self.forms()

    def pair(self, side, a, b):
        """side.pair of second_order: the pair's wave number and field, here
        without what it drives of the trapped wave where it is near that, which
        comes third, as a rate"""
        (na, ka, va, wa), (nb, kb, vb, wb) = a, b
        n, kap = na + nb, ka + kb
        if side is self.so.up or abs(kap / n - self.lin.kc) > self.near:
            return *side.pair(a, b)[:2], 0.0
        s = -1j * (side.advects(va, [kb, nb * self.ky, 0]) @ vb + side.advects(vb, [ka, na * self.ky, 0]) @ va)
        w, r = np.linalg.eig(sw.matrix(side.q0, side.gamma, [kap, n * self.ky, 0]))
        c = np.linalg.solve(r, 0.5 * s if a is b else s)
        j = int(np.argmin(np.abs(w - self.lin.omega(np.array([kap]), n)[0])))
        off = np.arange(8) != j
        rate, c[j] = c[j] * (r[:, j] @ self.lin.L), 0
        c[off] /= 1j * (w - wa - wb)[off]
        return kap, r @ c, rate

    def forms(self):
        """B[n1, n2] (8, 8, 8), the right-hand side of the jump conditions at
        the harmonic n1 + n2 per X_n1 X_n2, and drive, the pairs of waves that
        drive the trapped one: (n1, n2, their indices, wave number, rate)"""
        so, nq, kinc, u1 = self.so, self.nq, self.lin.wave.kvec[0], self.lin.sol.u1
        self.B, self.drive = {}, []

        def wave(n, i):
            """the upstream wave (7) at its own frequency, those behind at so's"""
            return (n, n * kinc, self.inc.astype(complex), n * self.omega) if i == 7 else (
                n, n * so.kx[i], self.r[i].astype(complex), n * so.om)

        def product(n1, i, n2, j):
            side, sign = (so.up, 1.0) if 7 in (i, j) else (so.down, -1.0)
            if 6 in (i, j):                                     # a wave at the displaced front
                m, (n, k, v, _) = (n1, wave(n2, j)) if i == 6 else (n2, wave(n1, i))
                flux = (1j * k * side.fx - 1j * m * self.ky * side.fy + 1j * m * so.om * side.u) @ v
                bn = 1j * k * v[5] - 1j * m * self.ky * v[6]
            else:
                a = wave(n1, i)
                b = a if (n1, i) == (n2, j) else wave(n2, j)
                kap, c, rate = self.pair(side, a, b)
                flux, bn = side.fxx(a[2], b[2]) * (0.5 if a is b else 1.0) + side.fx @ c, c[5]
                if rate and not i == j == self.trapped:         # which has its own steepening
                    self.drive.append((n1, n2, i, j, kap, rate))
            return sign * np.r_[flux[second_order.ROWS], u1 * bn]

        for n2 in range(1, nq + 1):
            for n1 in range(max(-nq, 1 - n2), min(n2, nq - n2) + 1):
                if n1 == 0:
                    continue
                B = self.B[n1, n2] = np.zeros((8, 8, 8), dtype=complex)
                for i in range(8):
                    for j in range(i if n1 == n2 else 0, 8):
                        # not two displacements, and no wave before the front with one behind it
                        if not (i == j == 6 or (7 in (i, j) and i != j and 6 not in (i, j))):
                            B[i, j] = product(n1, i, n2, j)

    def state(self, z, a, w):
        """X from the harmonics (from 0 on) of the displacement, of the incident wave and of the trapped wave at the front"""
        x = np.zeros((self.nq + 1, 8), dtype=complex)
        x[1:, 6], x[1:, 7] = 0.5 * z[1:self.nq + 1], 0.5 * a[1:self.nq + 1] * self.turn**np.arange(self.nq)
        x[:, :6] = np.stack([np.arange(self.nq + 1) * x[:, 6], x[:, 7], 0.5 * w[:self.nq + 1]], axis=1) @ self.others.T
        x[0] = 0
        return np.concatenate([x[:0:-1].conj(), x])

    def own(self, x):
        """What the front makes of itself: a right-hand side of the jump conditions per harmonic, Re(S_n exp(i n theta))"""
        out = np.zeros((self.nq + 1, 8), dtype=complex)
        for (n1, n2), B in self.B.items():
            out[n1 + n2] += 2 * np.einsum('i,ijc,j->c', x[n1 + self.nq], B, x[n2 + self.nq])
        return out

    def amplitude(self, om, kx, vec):
        """The amplitude, |dv| over the phase speed as wave_amp but analytic in om, of fast waves with the fields vec"""
        q2, k2 = self.lin.inter.q2, kx**2 + self.ky**2
        a = np.sqrt(np.sum(vec[..., 1:4]**2, axis=-1) * k2 / (om - kx * q2[1] - self.ky * q2[2])**2 + 0j)
        return np.where((vec[..., 0] / a / self.r[self.trapped][0]).real < 0, -a, a)

    def fast(self, om, kx):
        """Which of the roots kx (n, m) is the fast wave: the one that meets its dispersion relation best"""
        q2 = self.lin.inter.q2
        k2, kb = kx**2 + self.ky**2, kx * q2[5] + self.ky * q2[6]
        a2, va2 = self.lin.gamma * q2[4] / q2[0], q2[5:8] @ q2[5:8] / q2[0]
        cf2 = 0.5 * (a2 + va2 + np.sqrt((a2 + va2)**2 - 4 * a2 * kb**2 / k2 / q2[0]))
        off = np.abs((om[:, None] - kx * q2[1] - self.ky * q2[2])**2 / k2 / cf2 - 1)
        return np.argmin(np.minimum(off, 9), axis=1)

    def field(self, th, xn, chunk=2048):
        """The fast wave of a SwitchOn at the times of the Linear and the distances xn, (t, x)"""
        t, m = np.maximum(self.lin.t, 1e-9), th.inter.kt[0] / self.ky       # m: the harmonic
        om = (th.inter.omega_n + th.n * th.dw + 1j * th.sigma) / m
        i = np.arange(len(om))
        f = self.fast(om, th.kx / m)
        kx = th.kx[i, f]
        c = th.f * np.exp(-(th.n / (0.25 * th.n.max()))**2) * th.dw / (2 * math.pi) * self.amplitude(om, kx / m, th.vec[i, f])
        out = np.zeros((len(t), len(xn)), dtype=complex)
        for a in range(0, len(om), chunk):
            b = slice(a, a + chunk)
            out += (np.exp(-1j * np.outer(t, th.n[b] * th.dw)) * c[b]) @ np.exp(1j * np.outer(kx[b], xn))
        out *= np.exp(th.sigma * t)[:, None]
        out[0] = 0                                              # nothing has left the front yet
        return out

    def answers(self, om, sources):
        """At the frequencies om of the fundamental (Im om > 0): k_x of the
        fast wave that leaves the front, and its amplitude and the
        displacement per fast wave that comes back to the front and per
        right-hand side of sources (m, 8)"""
        i, q2 = np.arange(len(om)), self.lin.inter.q2
        kx, vec = np.linalg.eig(np.linalg.solve(self.resp.ax, om[:, None, None] * np.eye(8) - self.resp.at))
        waves = np.argsort(np.abs(kx - ((om - self.ky * q2[2]) / q2[1])[:, None]), axis=1)[:, 2:]    # without the entropy mode
        back = np.take_along_axis(kx, waves, 1).imag < 0
        if not np.all(back.sum(axis=1) == 1):
            raise RuntimeError('more than one wave comes back to the front')
        j = waves[i, np.argmax(back, axis=1)]
        v = vec[i, :, j] / self.amplitude(om, kx[i, j], vec[i, :, j])[:, None]
        kx, _ = self.resp.modes(om)
        f = self.fast(om, kx)
        a, z = [], []
        for rhs in [-self.resp.rows(v @ self.resp.j2.T, v[:, 5])] + [np.broadcast_to(s, (len(om), 8)) for s in sources]:
            _, r, x = self.resp.solve(om, rhs)
            a.append(self.amplitude(om, kx[i, f], r[i, f]))
            z.append(x)
        return kx[i, f], np.array(a), np.array(z)


def evolve(front, own=True, breaking=True, nh=20, keep=None):
    """The harmonics (nh + 1, t) of the ripple with the steepening of the
    trapped wave and the front's own; and the trapped wave's harmonic of the
    strong wave (lin.strong) in STRIP, (t,). The trapped wave is lin + u + v: the linear one, u what its
    steepening (and drive) makes, in free propagation, and v what the front
    sends out in answer to the u that reaches it and to its own quadratic
    terms. Harmonic n is damped at damp n^FRONT. keep: a dict to put the
    trapped wave w (nh + 1, t, x) and the states x of the front (2 nq + 1, 8, t) in"""
    lin, nq, amp, t, x = front.lin, front.nq, front.lin.amp, front.lin.t, front.lin.x
    nt, nx, dt, dx, n = len(t), len(x), t[1] - t[0], x[1] - x[0], np.arange(nh + 1)
    w_lin = np.zeros((nh + 1, nt, nx), dtype=complex)
    z_lin, a_in = np.zeros((nh + 1, nt), dtype=complex), np.zeros((max(nq, len(lin.A)) + 1, nt), dtype=complex)
    for m, (th, a) in enumerate(zip(lin.th, lin.A), start=1):
        if th:
            w_lin[m], z_lin[m], a_in[m] = front.field(th, x) / amp, lin.z[m], a
    # the front's answers to unit hats of width dt, by lag: the wave it sends out, at the front and behind it, and the
    # ripple. At high frequency the first two are a constant and a delay, which are taken out of the integrals
    dw, sigma = 2 * math.pi / (2.5 * t[-1]), 14.0 / (2.5 * t[-1])
    m = int(2 * math.pi / dt / dw)                              # to the first zero of the hat's transform
    s = np.arange(-m, m + 1) * dw + 1j * sigma
    to_time = np.exp(-1j * np.outer(t, s)) * np.sinc(0.5 * s * dt / math.pi)**2 * dt * dw / (2 * math.pi)
    high = 1j * 1e4 * lin.wc * np.array([1, 2])
    k_high, a_high, _ = front.answers(high, np.eye(8))
    delay = (k_high[1] - k_high[0]) / (high[1] - high[0])
    hats = np.maximum(1 - np.abs(t[:, None] - delay.real * x) / dt, 0)
    sends, moves = (np.zeros((nh + 1, nt, 9), dtype=complex) for _ in range(2))
    out = np.zeros((nh + 1, nt, nx), dtype=complex)
    for k in n[1:]:
        kx, a, z = front.answers(front.omega + s / k, np.eye(8) if own and k <= nq else np.zeros((0, 8)))
        a0, k0 = a_high[:len(a), 1], front.omega * delay + k_high[0] - delay * high[0]
        sends[k, :, :len(a)], moves[k, :, :len(z)] = to_time @ (a.T - a0), to_time @ z.T / k
        sends[k, 0, :len(a)] += a0
        out[k] = to_time @ (np.exp(1j * k * np.outer(kx, x)) - np.exp(1j * np.outer(k * k0 + delay * s, x)))
        out[k] = (out[k] + hats * np.exp(1j * k * k0 * x))[::-1]
    # free propagation from -LENGTH to LENGTH, over the carriers n k_c, into a layer that absorbs
    kk, X = 2 * math.pi * np.fft.fftfreq(2 * nx, dx), (np.arange(2 * nx) - nx) * dx
    step = np.array([np.exp(-1j * dt * (lin.omega(m * lin.kc + kk, m) - m * front.omega)) if m else 0 * kk for m in n])
    carrier = np.exp(1j * n[:, None] * lin.kc * x)
    edge = 0.5 * (1 - np.tanh((np.abs(X) / x[-1] - 0.86) / 0.04))
    loss = lin.damp * n[:, None]**ringing.FRONT
    nth = 4 * max(16, nh)
    sink = SINK * ((np.arange(nq + 1) / nq)**6)[:, None] * front.resp.rows(front.resp.dU, 0.0)
    drive = [(n1, n2, i, j, 2 * amp * rate * np.exp(1j * kap * x), x * front.lag[i], x * front.lag[j])
             for n1, n2, i, j, kap, rate in front.drive] if own else []
    past = np.zeros((2 * nq + 1, 8, nt), dtype=complex)

    def bulk(w, free, j):
        """the sources of u: steepening and drive, and the damping of the rest"""
        f = -loss * free
        if breaking:
            c = np.zeros((nth // 2 + 1, nx), dtype=complex)
            c[:nh + 1] = w * nth / 2
            f = f - 0.5j * n[:, None] / lin.unit * np.fft.rfft(np.fft.irfft(c, nth, axis=0)**2, axis=0)[:nh + 1] * 2 / nth
        for n1, n2, i, k, rate, late1, late2 in drive:
            f[n1 + n2] += (rate * np.interp(t[j] - late1, t[:j + 1], past[n1 + nq, i, :j + 1], left=0)
                           * np.interp(t[j] - late2, t[:j + 1], past[n2 + nq, k, :j + 1], left=0))
        f[0] = 0
        return np.concatenate([np.zeros((nh + 1, nx)), f / carrier * edge[nx:]], axis=1)

    def terms(z, w0, j):
        past[:, :, j] = front.state(z, a_in[:, j], w0)
        return amp * front.own(past[:, :, j]) + sink * z[:nq + 1, None]

    def propagate(f):
        return np.fft.ifft(np.fft.fft(f, axis=1) * step, axis=1)

    u, at_front = np.zeros((nh + 1, 2 * nx), dtype=complex), np.zeros((nh + 1, nt, 9), dtype=complex)
    sent, z = np.zeros((nh + 1, nt), dtype=complex), z_lin.copy()
    w = w_lin[:, 0]
    f0, seen = bulk(w, w, 0), []
    if own:
        at_front[:nq + 1, 0, 1:] = terms(z[:, 0], w[:, 0], 0)
    phase, s1 = x * lin.strong * np.linalg.norm(lin.k), lin.strong
    points = np.nonzero((phase >= 2 * math.pi * STRIP[0]) & (phase <= 2 * math.pi * STRIP[1]))[0]
    seen.append(np.abs(w[s1, points]).mean())
    if keep is not None:
        keep.update(w=np.zeros((nh + 1, nt, nx), dtype=complex), x=past)
        keep['w'][:, 0] = w
    for j in range(1, nt):
        dz, da = (np.einsum('nkc,nkc->n', q[:, j:0:-1], at_front[:, :j]) for q in (moves, sends))
        trail = np.stack([sent[m, :j] @ out[m, nt - 1 - j:nt - 1] for m in n])
        free, push = propagate(u) * np.exp(-dt * loss), propagate(f0)
        f1, zj, w0 = None, z[:, j - 1] + z_lin[:, j] - z_lin[:, j - 1], w[:, 0] if j > 1 else w_lin[:, 1, 0]
        for _ in range(3):
            u = (free + dt * (push if f1 is None else 0.5 * (push + f1))) * edge
            at_front[:, j, 0] = u[:, nx]
            if own:
                at_front[:nq + 1, j, 1:] = terms(zj, w0, j)
            zj = z_lin[:, j] + dz + np.sum(moves[:, 0] * at_front[:, j], axis=1)
            sent[:, j] = da + np.sum(sends[:, 0] * at_front[:, j], axis=1)
            v = trail + sent[:, j, None] * out[:, -1]
            w = w_lin[:, j] + u[:, nx:] * carrier + v
            w0, f1 = w[:, 0], bulk(w, w_lin[:, j] + v, j)
        f0, z[:, j] = f1, zj
        if keep is not None:
            keep['w'][:, j] = w
        seen.append(np.abs(w[s1, points]).mean())
    return z, np.array(seen)


# ---------------------------------------------------------------------------
# a run
# ---------------------------------------------------------------------------

def go_on(rec, om, span=1.0):
    """The record with its last state turning on at the frequency om, fading over span: a record that breaks off spoils the
    ripple that displacement finds before its end"""
    late = np.arange(1, int(span / (rec.t[-1] - rec.t[-2])) + 1) * (rec.t[-1] - rec.t[-2])
    for m in range(1, len(rec.q)):
        turn = np.exp(-1j * m * om * late) * np.cos(0.5 * np.pi * late / span)**2
        rec.q[m] = np.concatenate([rec.q[m], turn[:, None, None] * rec.q[m][-1]])
    rec.xn = np.concatenate([rec.xn, np.repeat(rec.xn[-1:], len(late), axis=0)])
    rec.t = np.concatenate([rec.t, rec.t[-1] + late])


def displacement(rec, t, m, share, band):
    """The displacement of the front at m k_t at the times t, and the density at the front of the waves behind it, as
    emission.decompose has them, but with amplitudes that change linearly with the distance from the front: a wave that
    breaks is not a sum of the modes. share: the incident wave's part of the mass deficit"""
    sol, kt, b = rec.sol, m * rec.kt, CLEAR * rec.dx
    k, spec, scale = np.linalg.norm(kt), Spectrum(t, band), pw.scales(sol)
    x = b + np.arange(int(round(WINDOW * 2 * math.pi / k / rec.dx)) + 1) * rec.dx
    if kt[1]:                                                   # all six waves behind the front, in all variables
        (kx, r), of = sw.Response(sw.Front(sol, kt)).modes(spec.om), list(range(8))
    else:                                                       # the four in the plane of the field
        (kx, r, _), of = modes(sw.Front(sol, kt), spec.om), IN_PLANE
    n, scale = kx.shape[1], scale[of]
    y = (spec(resample(rec.t, rec.at(rec.q[m][..., of], x), t)) / scale).reshape(len(kx), -1)
    a = np.exp(1j * kx[:, None, :] * x[:, None])[:, :, None, :] * np.swapaxes(r[..., of] / scale, 1, 2)[:, None]
    a = np.concatenate([a, a * (x * k)[:, None, None]], axis=-1).reshape(len(kx), -1, 2 * n)
    h = np.swapaxes(a, 1, 2).conj()
    amp = np.linalg.solve(h @ a, h @ y[..., None])[..., 0].reshape(-1, 2, n) * r[:, None, :, 0]
    e = np.exp(1j * kx * b)                                     # the waves from the front to b
    waves = np.sum(amp[:, 0] * (e - 1) / (1j * kx) + amp[:, 1] * k * (b * e / (1j * kx) + (e - 1) / kx**2), axis=1)
    z = spec(resample(rec.t, rec.deficit(b, m) - share, t)) + waves / (sol.rho2 - sol.rho1)
    return spec.back(z), spec.back(np.sum(amp[:, 0], axis=1))


def read(rundir):
    """A run from the record of its front: t, the slope per eps, the ripple's
    second harmonic over its first, 2 |zeta_2| / |zeta_1| (the ratio of their
    slopes), and |a_tr| in STRIP; all running means over two periods"""
    rec = Record(rundir)
    wave = sw.IncidentWave(rec.sol, rec.par)
    inter = sw.Interaction(rec.sol, wave)
    dt = float(rec.par['usr_list']['front_dt'])
    end = int(rec.t[-1] / dt + 1e-6) + 1
    go_on(rec, inter.omega_n)
    t = np.arange(int(rec.t[-1] / dt + 1e-6) + 1) * dt
    z = []
    for m in (1, 2):
        a, share = rec.incident(wave, m)
        zeta, rho = displacement(rec, t, m, share, 4 * abs(inter.omega_n))
        z.append(zeta)
        if m == 1:          # the jump in the waves' density at the front, over that of the shock
            carrier = np.exp(1j * inter.omega_n * t)
            jump = (rho - resample(rec.t, a, t) * inter.inc[0] / carrier) / (rec.sol.rho2 - rec.sol.rho1)
    z[1] = z[1] - 0.5 * z[0] * jump         # the displaced front adds their product to the mass deficit
    k = np.linalg.norm(h.trapped_mode(inter)[0])
    L = shocklets.fast_vector(inter, pw.scales(rec.sol))[0]
    x = np.linspace(*STRIP, 4) * 2 * math.pi / k
    a = np.abs(resample(rec.t, rec.at(rec.q[1], x), t) @ L).mean(axis=1) / wave.amp
    span, ky = 4 * math.pi / abs(inter.omega_n), abs(rec.ky)
    slope, second, a = (smooth(t[:end], v[:end], span) for v in (np.abs(z[0]) * ky / wave.amp, 2 * np.abs(z[1]) * ky / wave.amp, a))
    return dict(t=t[:end], slope=slope, second=second / np.maximum(slope, 1e-9), a=a)


def snapshots(name):
    """The slope of a run without a record, from harmonics.py's analysis of its snapshots: t, slope, second"""
    d = np.load(os.path.join(OUTDIR, name, 'harmonics.npz'))
    par = os.path.join(OUTDIR, name, 'run.par')
    _, wave, inter = sw.from_files([par])
    t = np.linspace(0, d['t'][-1], 400)
    c = [np.interp(t, d['t'], m * np.abs(d['c'][:, m - 1])) * abs(inter.kt[0]) / wave.amp for m in (1, 2)]
    slope, second = (smooth(t, v, 4 * math.pi / abs(inter.omega_n)) for v in c)
    return dict(t=t, slope=slope, second=second / np.maximum(slope, 1e-9))


# ---------------------------------------------------------------------------
# the model
# ---------------------------------------------------------------------------

def model(par, tmax, cells, nq=4, near=NEAR):
    """The slopes of the docstring in time, per eps: linear, breaking and both, with the ripple's second harmonic over its
    first and |a_tr| for the last two; running means over two periods"""
    lin = Linear(par, tmax, cells)
    front, span = Front(lin, nq, near), 2 * lin.period
    out = dict(t=lin.t, period=lin.period, damp=lin.damp, linear=lin.slope(lin.z[1]))
    for key, own in (('breaking', False), ('both', True)):
        z, a = evolve(front, own)
        out[key], second = lin.slope(z[1]), smooth(lin.t, 2 * np.abs(z[2]) * lin.ky, span)
        out[key + '_second'], out[key + '_a'] = second / np.maximum(out[key], 1e-9), smooth(lin.t, a, span)
    return out


def largest(t, v, period):
    """The largest of a running mean over the run, but for its LAST periods: (value, time)"""
    m = t <= t[-1] - LAST * period
    j = int(np.argmax(np.where(m, v, -1)))
    return float(v[j]), float(t[j])


# runs of the M_A = 3 shock at theta_c, at eps 0.01, 0.02 and 0.005, and on the front of the M_A = 4 shock driven at azimuth
# 180, where the ripple grows as t and the front's own steepening does more than the trapped wave's
CONTROLS = ['wall_ac_hlld_blend_n128', 'wall_ac_hlld_blend', 'wall_ac_hlld_blend_t12', 'wall_ac_hlld_blend_e002_t06',
            'wall_ac_hlld_blend_e0005_t15', 'wall_em_hlld_blend_m4_e0002_t14', 'wall_em_hlld_blend_m4_e00001']


def control(name):
    """(run, model) of a run that exists"""
    rundir = os.path.join(OUTDIR, name)
    run = read(rundir) if os.path.exists(os.path.join(rundir, f'{name}_front.dat')) else snapshots(name)
    par = os.path.join(rundir, 'run.par')
    cells = 128 if name.endswith('_n128') else 64
    return run, model(par, min(float(sw.read_par([par])['stoplist']['time_max']), 1.5), cells)


def row(label, t, v, times, form='6.2f'):
    return f'   {label:<34s}' + ' '.join(f'{np.interp(x, t, v):{form}}' for x in times)


def control_report(workers):
    out = ['The model of ceiling.py against runs that exist: slope of the ripple per eps, running means over two periods', '']
    with ProcessPoolExecutor(workers) as ex:
        for name, (run, m) in zip(CONTROLS, ex.map(control, CONTROLS)):
            end = min(run['t'][-1], m['t'][-1])
            times = [v for v in np.arange(0.1, 1.51, 0.1) if v <= end - LAST * m['period']]
            out += [name, row('t', m['t'], m['t'], times), row('run', run['t'], run['slope'], times),
                    row('linear theory', m['t'], m['linear'], times), row('the trapped wave breaks', m['t'], m['breaking'], times),
                    row("and the front's own steepening", m['t'], m['both'], times),
                    row('2 k_y over k_y: run', run['t'], run['second'], times),
                    row('   the trapped wave breaks', m['t'], m['breaking_second'], times),
                    row("   and the front's own steepening", m['t'], m['both_second'], times)]
            if 'a' in run:
                out += [row('|a_tr|: run', run['t'], run['a'], times), row('   the trapped wave breaks', m['t'], m['breaking_a'], times),
                        row("   and the front's own steepening", m['t'], m['both_a'], times)]
            ends = [largest(t, v, m['period'])[0] for t, v in ((run['t'][run['t'] <= end], run['slope'][run['t'] <= end]),
                                                               (m['t'], m['breaking']), (m['t'], m['both']))]
            out += [f'   largest: run {ends[0]:.3f}, the trapped wave alone {ends[1]:.3f} ({100 * (ends[1] / ends[0] - 1):+.1f}%), '
                    f"with the front's own steepening {ends[2]:.3f} ({100 * (ends[2] / ends[0] - 1):+.1f}%)", '']
    return '\n'.join(out)


def judge(name, pred, key, cells):
    """The lines on a run of wice4: its slope against the predictions pred for the shock key, and their reading rule"""
    run, s = read(os.path.join(OUTDIR, name)), pred['shocks'][key]
    m, R = {k: np.array(v) for k, v in s[str(cells)].items()}, s['rule']
    period, far = m['period'], min(run['t'][-1], m['t'][-1])
    times = [v for v in np.arange(0.1, 1.51, 0.1) if v <= far - LAST * period]
    big, at = largest(run['t'], run['slope'], period)
    past = np.nonzero((run['slope'] > pred['failed'] * R) & (run['t'] <= run['t'][-1] - LAST * period))[0]
    follows = run['slope'][past[0]] / np.interp(run['t'][past[0]], m['t'], m['linear']) if past.size else 0
    verdict = ('confirmed' if abs(big / R - 1) <= pred['confirmed'] else
               'failed' if follows >= 1 - pred['follows'] else 'undecided')
    out = [f'{name}, to t = {run["t"][-1]:.2f}', row('t', run['t'], run['t'], times), row('run', run['t'], run['slope'], times)]
    out += [row(label, m['t'], m[k], times) for label, k in (
        ('linear theory', 'linear'), ('the trapped wave breaks', 'breaking'), ("and the front's own steepening", 'both'))]
    for label, k in (('2 k_y over k_y', 'second'), ('|a_tr|', 'a')):
        out += [row(f'{label}: run', run['t'], run[k], times), row('   the trapped wave breaks', m['t'], m[f'breaking_{k}'], times),
                row("   and the front's own steepening", m['t'], m[f'both_{k}'], times)]
    out.append(f'   largest slope {big:.3f} at t = {at:.2f}, {big / R:.2f} of the ceiling rule ({R}); the model {m["most_both"][0]:.3f}, '
               f'and {m["most_breaking"][0]:.3f} without the front\'s own steepening')
    if past.size:
        out.append(f'   it passes {pred["failed"]} of the rule at t = {run["t"][past[0]]:.2f}, at {follows:.2f} of the linear curve')
    return out + [f'   the ceiling rule: {verdict}' + ('' if cells == 128 else ' at 64 cells, which does not decide'), '']


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('runs', nargs='*', help='runs of wice4 in OUTDIR, to read')
    ap.add_argument('--control', action='store_true', help='the model against runs that exist: ceiling_control.txt')
    ap.add_argument('--workers', type=int, default=1)
    args = ap.parse_args()
    if args.control:
        text = control_report(args.workers)
        print(text)
        with open(os.path.join(OUTDIR, 'ceiling_control.txt'), 'w') as f:
            f.write(text + '\n')
    if args.runs:
        with open(os.path.join(OUTDIR, 'wice4_predictions.json')) as f:
            pred = json.load(f)
        for name in args.runs:
            key, cells = name.removeprefix('wice_ac_').rsplit('_n', 1)
            print('\n'.join(judge(name, pred, key, int(cells))))


if __name__ == '__main__':
    main()
