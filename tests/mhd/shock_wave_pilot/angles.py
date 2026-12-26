"""How close in direction must a strong and a weak fast wave at the critical
angle be for the strong one to hold down the ripple of the weak one (README.md,
"All angles at once")?

The model of ceiling.py for that. The weak wave is a linear perturbation of the
strong one, which runs along y and is that of ceiling.evolve. With the wave
vectors along the front kt_w of the weak wave and kt_s of the strong one, the
strong one's harmonics q couple only the partners p of the weak one,

    kt_p = kt_w + p kt_s,   omega_p = omega_w + p omega_s,   p = 0, +-1, ...

(p = 0 the weak wave itself), each a fast wave with a dispersion relation, a
cut-off and an answer of the front of its own. Behind the front

    db_p/dt = -i (Omega_p - omega_p) b_p - loss_p b_p + 1/2 sum_q R(q, p - q) W_q b_(p - q),

W the strong trapped wave, R from the quadratic terms of the equations: for
waves that run the same way the steepening of ceiling.evolve. So the mismatch
delta of two waves is in the dispersion relations, and nothing else says how
wide the coupling is. What the partners send back to the front is answered as
there, and with own the front's quadratic terms in one strong and one weak
amplitude come in, like ceiling.Front.forms. On their way in the waves are
coupled in the same way, with the dispersion relation upstream.

A weak wave that runs exactly along the strong one is its own mirror partner
(kt_p = -kt_w for some p), so its ripple depends on its phase against the
strong one; for any other direction the phase is a shift along the front.

    python angles.py --check    # against ceiling.py's model of run a and the linear theory of run e
"""
import argparse
import json
import math
import os
from concurrent.futures import ProcessPoolExecutor
from types import SimpleNamespace

import numpy as np

import ceiling as c
import harmonics as h
import pairs
import ringing
import second_order
from ceiling import OUTDIR, POWER, sw

NH = 24                         # harmonics of the strong wave
NQ = 4                          # and those in the front's own terms
DETUNED = 0.5                   # partners this far from their cut-off frequency, over it, have no part in the front's own terms,
                                # which are those of waves near the cut-off
SPAN = 0.6, 1.1                 # the times of the means, as in pairs.py


class Strong:
    """The strong wave of a par file, alone: ceiling.Linear, .Front and .evolve, with the trapped wave w (NH + 1, t, x) and
    the front's states x"""

    def __init__(self, par, cells, own, tmax=None, nh=NH):
        self.par, self.cells, self.own, self.nh = par, cells, own, nh
        usr = sw.read_par([par])
        tmax = float(usr['stoplist']['time_max']) if tmax is None else tmax
        self.lin = lin = c.Linear(par, tmax, cells, only=0)
        self.front, keep = c.Front(lin, NQ), {}
        self.z, self.seen = c.evolve(self.front, own, nh=nh, keep=keep)
        self.w, self.x = keep['w'], keep['x']
        self.kt, self.omega = np.array([lin.inter.kt[0], 0.0]), lin.inter.omega_n
        self.phase = lin.wave.phi0 + lin.wave.kvec[0] * lin.sol.x_start
        # on the way in, by age
        lam = 2 * math.pi / np.linalg.norm(lin.wave.kvec)
        self.age = h.age(lin.inter, np.array([lin.sol.shock_position(v) for v in lin.t]) - 0.25 * lam, lin.t)
        self.ages = np.arange(int(self.age.max() / 1e-3) + 2) * 1e-3
        tb = h.breaking_time(lin.sol.upstream(), lin.gamma, lin.wave.kvec, lin.wave.dq, lin.wave.omega)
        self.damp_in = c.damping_in(lam, cells)
        self.incoming = np.array(ringing.plane_wave(self.ages, tb, self.damp_in, nh, nh=max(64, nh)))


class Partner:
    """The fast waves of one kt_p at the frequency omega_p, of either sign: the cut-off k_c, the field r of the trapped wave
    of unit amplitude (|dv| over the phase speed, density up), and the front's answers"""

    def __init__(self, sol, kt, omega):
        self.front = front = sw.Front(sol, kt)
        front.omega_n = omega
        self.kt, self.omega, self.q2, self.gamma = np.asarray(kt, dtype=float), omega, front.q2, sol.gamma
        self.resp = sw.Response(front)
        # the branch, omega = k.v + s |k| c: that whose cut-off is nearer to omega
        cut = {s: s * sw.critical_frequency(front, s) for s in (1, -1)}
        self.s = min(cut, key=lambda s: abs(omega - cut[s]))
        self.wc = cut[self.s]
        kn = np.linalg.norm(kt)
        g = np.linspace(-20, 20, 40001) * kn
        self.kc = g[np.argmin(self.s * self.free(g))]
        for _ in range(4):                      # Newton on the group velocity
            d = 1e-4 * kn
            f = self.free(self.kc + d * np.array([-1, 0, 1]))
            self.kc -= 0.5 * d * (f[2] - f[0]) / (f[2] - 2 * f[1] + f[0])
        self.k = np.array([self.kc, *self.kt])
        self.r = unit(front.q2, self.gamma, self.k, self.s)

    def free(self, kx):
        """The fast wave's frequency at (k_x, kt), k_x real"""
        kx = np.asarray(kx, dtype=float)
        return kx * self.q2[1] + self.kt @ self.q2[2:4] + self.s * np.sqrt(self.speed2(kx) * (kx**2 + self.kt @ self.kt))

    def speed2(self, kx):
        q2 = self.q2
        k2, kb = kx**2 + self.kt @ self.kt, kx * q2[5] + self.kt @ q2[6:8]
        a2, va2 = self.gamma * q2[4] / q2[0], q2[5:8] @ q2[5:8] / q2[0]
        return 0.5 * (a2 + va2 + np.sqrt((a2 + va2)**2 - 4 * a2 * kb**2 / k2 / q2[0]))

    def amplitude(self, om, kx, vec):
        """ceiling.Front.amplitude"""
        k2 = kx**2 + self.kt @ self.kt
        a = np.sqrt(np.sum(vec[..., 1:4]**2, axis=-1) * k2 / (om - kx * self.q2[1] - self.kt @ self.q2[2:4])**2 + 0j)
        return np.where((vec[..., 0] / a / self.r[0]).real < 0, -a, a)

    def fast(self, om, kx):
        """ceiling.Front.fast"""
        k2 = kx**2 + self.kt @ self.kt
        off = np.abs((om[:, None] - kx * self.q2[1] - self.kt @ self.q2[2:4])**2 / k2 / self.speed2(kx) - 1)
        return np.argmin(np.minimum(off, 9), axis=1)

    def answers(self, om, sources):
        """ceiling.Front.answers"""
        i = np.arange(len(om))
        kx, vec = np.linalg.eig(np.linalg.solve(self.resp.ax, om[:, None, None] * np.eye(8) - self.resp.at))
        waves = np.argsort(np.abs(kx - ((om - self.kt @ self.q2[2:4]) / self.q2[1])[:, None]), axis=1)[:, 2:]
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

    def driven(self, inc, t, a, xn):
        """The ripple (t,) and the fast wave behind the front (t, x) of an incident wave of the complex amplitude inc at the
        front, times the envelope a(t) over exp(-i omega_p t)"""
        self.front.inc = inc
        th = h.driven(sw.SwitchOn(self.front, t[-1], span=30.0), t, a)
        ts = np.maximum(t, 1e-9)
        om, i = self.omega + th.n * th.dw + 1j * th.sigma, np.arange(len(th.n))
        f = self.fast(om, th.kx)
        kx = th.kx[i, f]
        w = th.f * np.exp(-(th.n / (0.25 * th.n.max()))**2) * th.dw / (2 * math.pi) * self.amplitude(om, kx, th.vec[i, f])
        out = (np.exp(-1j * np.outer(ts, th.n * th.dw)) * w) @ np.exp(1j * np.outer(kx, xn)) * np.exp(th.sigma * ts)[:, None]
        out[0] = 0
        return th.ripple(ts), out

    def modes(self):
        """The six waves behind the front at the cut-off, all real: their k_x and fields, the trapped one of unit amplitude,
        its index, and the time per distance that they take from the front"""
        def at(om):
            kx, vec = self.resp.modes(np.array([om * (1 + 1e-9j * self.s)]))
            return kx[0].real, np.array([(v / v[np.argmax(np.abs(v))]).real for v in vec[0]])
        d = 1e-4 * self.wc
        kx, r = at(self.wc * (1 + 1e-5))
        f = int(np.argmin(np.abs(kx - self.kc)))
        r[f] = self.r
        k1, k2 = (q[[int(np.argmin(np.abs(q - v))) for v in kx]] for q in (at(self.wc * (1 + 1e-5) + n * d)[0] for n in (1, 2)))
        return kx, r, f, np.where(np.arange(6) == f, 0.0, (k2 - k1) / d)


def unit(q, gamma, k, s):
    """The fast wave of wave vector k on the branch s of unit amplitude, density up"""
    r = sw.eigenmode(q[0], q[4], q[5:8], gamma, k, 'fast', s)[1]
    return r * np.sign(r[0])


class Bulk:
    """The quadratic terms of the equations on one side of the front (second_order.Side), for any direction along it"""

    def __init__(self, side):
        self.side, self.q0, self.gamma = side, side.q0, side.gamma
        self.fz = sw.flux_jacobian(side.q0, side.gamma, 2)

    def source(self, a, b):
        """of the waves a, b = (k, field, frequency)"""
        return -1j * (self.side.advects(a[1], b[0]) @ b[1] + self.side.advects(b[1], a[0]) @ a[1])

    def modes(self, k):
        return np.linalg.eig(sw.matrix(self.q0, self.gamma, k))

    def rate(self, a, b, free, r):
        """How fast the waves a and b, of unit amplitude, make that of k_a + k_b with the frequency nearest to free and the
        field r of unit amplitude"""
        w, v = self.modes(a[0] + b[0])
        j = int(np.argmin(np.abs(w - free)))
        return np.linalg.solve(v, self.source(a, b))[j] * (v[:, j] @ r) / (r @ r)

    def upstream(self, a, b):
        """The field that the incident waves a and b make together, without the fast wave they drive (Weak.arrive has it)"""
        w, v = self.modes(a[0] + b[0])
        x = np.linalg.solve(v, self.source(a, b))
        off = np.arange(8) != np.argmin(np.abs(w - a[2] - b[2]))
        x[off] /= 1j * (w - a[2] - b[2])[off]
        x[~off] = 0
        return v @ x

    def downstream(self, a, b, partner, near):
        """The field that the waves a and b make together at the front, and the rate at which they drive the trapped wave of
        partner where they are near it, which is then left out of the field. Left out too is what the waves that leave
        the front, but for the trapped one, make up for: it does not move the front, and diverges where a and b are of one family"""
        s, k, om = self.source(a, b), a[0] + b[0], (a[2] + b[2]) * (1 + 1e-7j)
        ax = self.side.ax
        root, v = np.linalg.eig(np.linalg.solve(ax, om * np.eye(8) - sw.matrix(self.q0, self.gamma, [0, *k[1:]])))
        g = np.linalg.solve(v, np.linalg.solve(ax, s).astype(complex))
        off = (om - root * self.q0[1] - k[1:] @ self.q0[2:4])**2 / (root**2 + k[1:] @ k[1:]) / partner.speed2(root) - 1
        keep = np.argsort(np.abs(off))[:2]                              # the trapped wave and that which comes back, both fast
        field = v[:, keep] @ (g[keep] / (1j * (k[0] - root[keep])))
        if min(abs(k[0] - partner.kc), *np.abs(k[0] - root[keep])) > near:
            return field, 0.0
        w, r = self.modes(k)
        j = int(np.argmin(np.abs(w - partner.free(k[0]))))
        x = np.linalg.solve(r, s)[j]
        return field - r[:, j] * x / (1j * (w[j] - om)), x * (r[:, j] @ partner.r) / (partner.r @ partner.r)


class Weak:
    """The weak wave n of the par file of a Strong, or of the wave vector k (radians), with its partners. Its slope
    |kt_w| |zeta| over its own eps in slope, what of it arrives in a, over t"""

    def __init__(self, strong, n=1, k=None, phase=None):
        self.strong, lin = strong, strong.lin
        usr = sw.one_wave(sw.read_par([strong.par]), n if k is None else 0)
        if k is not None:
            usr['usr_list'].update(wave_k=list(np.asarray(k) / (2 * math.pi)), wave_phase=0.0, wave_amp=lin.amp)
        if phase is not None:
            usr['usr_list']['wave_phase'] = phase
        self.sol, self.lin, self.t = lin.sol, lin, lin.t
        self.wave = wave = sw.IncidentWave(lin.sol, usr)
        self.inter = sw.Interaction(lin.sol, wave)
        self.kt, self.omega = np.array(wave.kvec[1:]), self.inter.omega_n
        self.along = self.kt[0] / strong.kt[0]                          # in units of the strong wave
        self.p = np.arange(math.ceil(-strong.nh - self.along), math.floor(strong.nh - self.along) + 1)
        self.zero = int(np.nonzero(self.p == 0)[0][0])
        mirror = np.nonzero((np.linalg.norm(self.kt[None] * 2 + self.p[:, None] * strong.kt, axis=1) < 1e-6 * np.linalg.norm(self.kt))
                            & (np.abs(2 * self.omega + self.p * strong.omega) < 1e-6 * abs(self.omega)))[0]
        self.mirror = int(mirror[0]) if mirror.size else None
        self.partners = [Partner(lin.sol, self.kt + p * strong.kt, self.omega + p * strong.omega) for p in self.p]
        self.arrive()
        self.evolve()

    def arrive(self):
        """The partners on their way in: self.a (p, t), over exp(-i omega_p t), with the incident field self.inc of each"""
        st, lin, p = self.strong, self.lin, self.p
        up = Bulk(st.front.so.up)
        q1, g, ks = up.q0, lin.gamma, lin.wave.kvec
        k = self.wave.kvec + p[:, None] * ks
        def free(v, u):
            f = sw.fast_slow_speeds(q1[0], q1[4], q1[5:8], g, v / np.linalg.norm(v))[1]
            return v @ q1[1:4] + u * math.sqrt(f) * np.linalg.norm(v)
        carry = self.omega + p * st.omega
        s = [min((1, -1), key=lambda u: abs(free(v, u) - w)) for v, w in zip(k, carry)]
        om, r = np.array([free(v, u) for v, u in zip(k, s)]), np.array([unit(q1, g, v, u) for v, u in zip(k, s)])
        rs = unit(q1, g, ks, lin.wave.s)
        few = np.nonzero(np.abs(self.along + p) <= 2 * c.NIN)[0]                # harmonics of the coupled set
        n = len(p)
        R = np.zeros((n, n), dtype=complex)
        for i in few:
            for j in few:
                q = p[i] - p[j]
                if q and abs(q) <= st.nh:
                    R[i, j] = 0.5 * lin.amp * up.rate((q * ks, rs, 0.0), (k[j], r[j], 0.0), om[i], r[i])
        self.rate_in = R
        loss = st.damp_in * (np.linalg.norm(k, axis=1) / np.linalg.norm(ks))**ringing.FRONT
        W = np.zeros((2 * st.nh + 1, len(st.ages)), dtype=complex)
        W[st.nh + 1:] = st.incoming
        W[:st.nh] = st.incoming[::-1].conj()
        index = np.clip(p[:, None] - p[None] + st.nh, 0, 2 * st.nh)
        dt = st.ages[1] - st.ages[0]
        e = np.exp(-(1j * (om - carry) + loss) * dt / 2)
        b = np.zeros((n, len(st.ages)), dtype=complex)
        b[self.zero, 0] = 1
        for m in range(len(st.ages) - 1):
            half = 0.5 * (W[:, m] + W[:, m + 1])
            u = b[:, m] * e
            M = R * half[index]
            b[:, m + 1] = (u + dt * M @ (u + 0.5 * dt * M @ u)) * e
        self.a = np.array([np.interp(st.age, st.ages, v) for v in b])
        # the incident field at the front, of unit amplitude, with the phases of the two waves there. A wave may start with
        # its density down: its sign is that of the wave_amp convention
        sign = np.sign(self.wave.dq[0]) * np.sign(lin.wave.dq[0])**p
        phase = self.wave.phi0 + self.wave.kvec[0] * lin.sol.x_start + p * st.phase
        self.inc = r * (sign * np.exp(1j * phase))[:, None]

    def evolve(self):
        """ceiling.evolve for the partners: self.z (p, t), the displacements per eps of the weak wave"""
        st, lin, p, parts = self.strong, self.lin, self.p, self.partners
        t, x, n = lin.t, lin.x, len(p)
        nt, nx, dt, dx = len(t), len(x), t[1] - t[0], x[1] - x[0]
        w_lin, z_lin = np.zeros((n, nt, nx), dtype=complex), np.zeros((n, nt), dtype=complex)
        for i in np.nonzero(np.abs(self.a).max(axis=1) > 1e-5)[0]:
            z_lin[i], w_lin[i] = parts[i].driven(self.inc[i], t, self.a[i], x)
        self.z_lin = z_lin
        close = np.array([abs(w.omega - w.wc) < DETUNED * abs(w.wc) for w in parts])
        few = np.nonzero((np.abs(self.along + p) <= NQ + 1e-9) & close)[0] if st.own else np.zeros(0, dtype=int)
        # the front's answers to hats of width dt, by lag
        dw, sigma = 2 * math.pi / (2.5 * t[-1]), 14.0 / (2.5 * t[-1])
        m = int(2 * math.pi / dt / dw)
        s = np.arange(-m, m + 1) * dw + 1j * sigma
        to_time = np.exp(-1j * np.outer(t, s)) * np.sinc(0.5 * s * dt / math.pi)**2 * dt * dw / (2 * math.pi)
        high = 1j * 1e4 * lin.wc * np.array([1, 2])
        sends, moves = (np.zeros((n, nt, 9), dtype=complex) for _ in range(2))
        out = np.zeros((n, nt, nx), dtype=complex)
        for i, w in enumerate(parts):
            src = np.eye(8) if i in few else np.zeros((0, 8))
            k_high, a_high, _ = w.answers(high, src)
            delay = (k_high[1] - k_high[0]) / (high[1] - high[0])
            kx, a, z = w.answers(w.omega + s, src)
            a0, k0 = a_high[:, 1], w.omega * delay + k_high[0] - delay * high[0]
            sends[i, :, :len(a)], moves[i, :, :len(z)] = to_time @ (a.T - a0), to_time @ z.T
            sends[i, 0, :len(a)] += a0
            hats = np.maximum(1 - np.abs(t[:, None] - delay.real * x) / dt, 0)
            out[i] = to_time @ (np.exp(1j * np.outer(kx, x)) - np.exp(1j * np.outer(k0 + delay * s, x)))
            out[i] = (out[i] + hats * np.exp(1j * k0 * x))[::-1]
        kk, X = 2 * math.pi * np.fft.fftfreq(2 * nx, dx), (np.arange(2 * nx) - nx) * dx
        step = np.array([np.exp(-1j * dt * (w.free(w.kc + kk) - w.omega)) for w in parts])
        carrier = np.array([np.exp(1j * w.kc * x) for w in parts])
        edge = 0.5 * (1 - np.tanh((np.abs(X) / x[-1] - 0.86) / 0.04))
        ks = np.array([lin.kc, *st.kt])
        # the weak wave is damped as it is alone, and its partners from there on as a front (ceiling.Linear)
        own = np.linalg.norm(parts[self.zero].k)
        loss = c.damping(self.inter, st.cells) * (np.array([np.linalg.norm(w.k) for w in parts]) / own)[:, None]**ringing.FRONT
        part = -np.expm1(-dt * loss) / loss                             # dt, but for the damping during the step
        # the strong wave's harmonics couple the partners
        down, rs = Bulk(st.front.so.down), unit(lin.inter.q2, lin.gamma, ks, lin.s)
        R = np.zeros((n, n), dtype=complex)
        for i, a in enumerate(parts):
            for j, b in enumerate(parts):
                q = p[i] - p[j]
                if q and abs(q) <= st.nh:
                    kap = q * ks[0] + b.kc
                    R[i, j] = 0.5 * lin.amp * down.rate((q * ks, rs, 0.0), (b.k, b.r, 0.0), a.free(kap), a.r)
        self.rate = R
        W = np.zeros((2 * st.nh + 1, nx), dtype=complex)
        index = np.clip(p[:, None] - p[None] + st.nh, 0, 2 * st.nh)
        B, drive, others = self.forms(few) if st.own else ({}, [], {})
        lag = {i: v[3] for i, v in others.items()}
        lag_s = st.front.lag
        sink = c.SINK * (np.abs(self.along + p) / NQ)**6
        past = np.zeros((n, 8, nt), dtype=complex)
        nq = st.front.nq

        def bulk(w, freed, j):
            f = -loss * freed
            W[st.nh + 1:], W[:st.nh] = st.w[1:, j], st.w[:0:-1, j].conj()
            f = f + np.einsum('ij,ijx,jx->ix', R, W[index], w, optimize=True)
            for q, i1, k1, i2, i3, rate, phase in drive:
                f[i3] += rate * phase * (np.interp(t[j] - x * lag_s[i1], t[:j + 1], st.x[q + nq, i1, :j + 1], left=0)
                                         * np.interp(t[j] - x * lag[k1][i2], t[:j + 1], past[k1, i2, :j + 1], left=0))
            return np.concatenate([np.zeros((n, nx)), f / carrier * edge[nx:]], axis=1)

        def terms(z, w0, j):
            s = np.zeros((n, 8), dtype=complex)
            for i in few:
                past[i, 6, j], past[i, 7, j] = 0.5 * z[i], 0.5 * self.a[i, j]
                past[i, :6, j] = others[i][2] @ np.array([past[i, 6, j], past[i, 7, j], 0.5 * w0[i]])
            for (q, i, k), b in B.items():
                s[k] += 2 * lin.amp * (st.x[q + nq, :, j] @ b.reshape(8, -1)).reshape(8, 8).T @ past[i, :, j]
            return s + sink[:, None] * z[:, None] * np.array([w.resp.rows(w.resp.dU, 0.0) for w in parts])

        def propagate(f):
            return np.fft.ifft(np.fft.fft(f, axis=1) * step, axis=1)

        u, at_front = np.zeros((n, 2 * nx), dtype=complex), np.zeros((n, nt, 9), dtype=complex)
        sent, z = np.zeros((n, nt), dtype=complex), z_lin.copy()
        w = w_lin[:, 0]
        if st.own:
            at_front[few, 0, 1:] = terms(z[:, 0], w[:, 0], 0)[few]
        f0 = bulk(w, w, 0)
        for j in range(1, nt):
            dz, da = (np.einsum('nkc,nkc->n', q[:, j:0:-1], at_front[:, :j]) for q in (moves, sends))
            trail = np.stack([sent[m, :j] @ out[m, nt - 1 - j:nt - 1] for m in range(n)])
            freed, push = propagate(u) * np.exp(-dt * loss), propagate(f0)
            f1, zj, w0 = None, z[:, j - 1] + z_lin[:, j] - z_lin[:, j - 1], w[:, 0] if j > 1 else w_lin[:, 1, 0]
            for _ in range(3):
                u = (freed + part * (push if f1 is None else 0.5 * (push + f1))) * edge
                at_front[:, j, 0] = u[:, nx]
                if st.own:
                    at_front[few, j, 1:] = terms(zj, w0, j)[few]
                zj = z_lin[:, j] + dz + np.sum(moves[:, 0] * at_front[:, j], axis=1)
                sent[:, j] = da + np.sum(sends[:, 0] * at_front[:, j], axis=1)
                v = trail + sent[:, j, None] * out[:, -1]
                w = w_lin[:, j] + u[:, nx:] * carrier + v
                w0, f1 = w[:, 0], bulk(w, w_lin[:, j] + v, j)
            f0, z[:, j] = f1, zj
        self.z = z

    def forms(self, few):
        """The front's quadratic terms in one strong and one weak amplitude, as ceiling.Front.forms: B[q, i, k], from the
        strong harmonic q and the partner i to k; the pairs that drive a trapped wave; and per partner the six waves, k_x and
        fields, how they follow from the displacement, the incident and the trapped wave, and their delays"""
        st, lin, fr = self.strong, self.lin, self.strong.front
        up, down = Bulk(fr.so.up), Bulk(fr.so.down)
        rows, u1 = second_order.ROWS, lin.sol.u1
        dG, dH, dU = self.partners[0].resp.dG, self.partners[0].resp.dH, self.partners[0].resp.dU
        others = {}
        for i in few:
            w = self.partners[i]
            kx, r, f, lag = w.modes()
            rest = [m for m in range(6) if m != f]
            behind = (down.side.fx @ r.T)[rows]
            moved = (-1j * w.kt[0] * dG - 1j * w.kt[1] * dH + 1j * w.wc * dU)[rows]
            o = np.zeros((6, 3), dtype=complex)
            o[rest] = np.linalg.lstsq(behind[:, rest], np.column_stack(
                [-moved, (up.side.fx @ self.inc[i])[rows], -behind[:, f]]), rcond=None)[0]
            o[f, 2] = 1
            others[i] = kx, r, o, lag, f
        ks, so = lin.wave.kvec, fr.so

        def strong(q, m):
            # in fr, whose incident wave has its phase in the state
            if m == 7:
                return np.array([q * ks[0], q * st.kt[0], 0]), fr.inc if q > 0 else fr.inc.conj(), q * st.omega
            return np.array([q * so.kx[m], q * st.kt[0], 0]), fr.r[m].astype(complex), q * so.om

        def weak(i, m):
            w = self.partners[i]
            if m == 7:
                kin = self.wave.kvec + self.p[i] * ks
                return np.array([kin[0], *w.kt]), self.inc[i].astype(complex), w.omega
            return np.array([others[i][0][m], *w.kt]), others[i][1][m].astype(complex), w.wc

        def at_front(side, kt, om, wave):
            """a wave at the front displaced with (kt, om)"""
            k, v, _ = wave
            flux = (1j * k[0] * side.side.fx - 1j * kt[0] * side.side.fy - 1j * kt[1] * side.fz + 1j * om * side.side.u) @ v
            return flux, 1j * k[0] * v[5] - 1j * kt[0] * v[6] - 1j * kt[1] * v[7]

        B, drive, where = {}, [], {self.p[i]: i for i in few}
        for q in [v for v in range(-NQ, NQ + 1) if v]:
            for i in few:
                k3 = where.get(self.p[i] + q)
                if k3 is None:
                    continue
                target, b = self.partners[k3], np.zeros((8, 8, 8), dtype=complex)
                near = c.NEAR * np.linalg.norm(target.kt) / st.kt[0]
                for m in range(8):
                    for l in range(8):          # noqa: E741
                        if m == l == 6 or (7 in (m, l) and m != l and 6 not in (m, l)):
                            continue
                        side, sign = (up, 1.0) if 7 in (m, l) else (down, -1.0)
                        if m == 6:
                            flux, bn = at_front(side, q * st.kt, q * so.om, weak(i, l))
                        elif l == 6:
                            w = self.partners[i]
                            flux, bn = at_front(side, w.kt, w.wc, strong(q, m))
                        else:
                            va, vb = strong(q, m), weak(i, l)
                            f, rate = (up.upstream(va, vb), 0.0) if side is up else down.downstream(va, vb, target, near)
                            flux, bn = side.side.fxx(va[1], vb[1]) + side.side.fx @ f, f[5]
                            if rate and not (m == fr.trapped and l == others[i][4]):
                                drive.append((q, m, i, l, k3, 2 * lin.amp * rate, np.exp(1j * (va[0] + vb[0])[0] * lin.x)))
                        b[m, l] = sign * np.r_[flux[rows], u1 * bn]
                B[q, i, k3] = b
        return B, drive, others

    # -- what is read of it ------------------------------------------------------------------------------------------------
    def of(self, z):
        """The slope |kt_w| |zeta| from the partners' z: a running mean over two periods"""
        z = z[self.zero] + (0 if self.mirror is None else z[self.mirror].conj())
        return c.smooth(self.t, np.abs(z) * np.linalg.norm(self.kt), 4 * math.pi / abs(self.omega))

    @property
    def slope(self):
        return self.of(self.z)

    @property
    def arrives(self):
        a = self.a[self.zero]
        if self.mirror is not None:
            a = a + self.a[self.mirror].conj() * np.vdot(self.inc[self.zero], self.inc[self.mirror].conj()) / np.vdot(
                self.inc[self.zero], self.inc[self.zero])
        return a

    def linear(self):
        """The slope of the linear theory for what arrives, with the scheme's damping of the waves behind the front (pairs.py)"""
        z = pairs.linear(self.inter, self.t, self.arrives, c.damping(self.inter, self.strong.cells))
        return c.smooth(self.t, np.abs(z) * np.linalg.norm(self.kt), 4 * math.pi / abs(self.omega))

    def means(self):
        """arrives, linear, slope, share: means over SPAN"""
        m = (self.t >= SPAN[0] - 1e-9) & (self.t <= SPAN[1] + 1e-9)
        lin, slope = self.linear()[m].mean(), self.slope[m].mean()
        return SimpleNamespace(arrives=np.abs(self.arrives)[m].mean(), linear=lin, slope=slope, share=slope / lin)


def mismatch(st, w):
    """The mismatch of the weak wave w and the strong one (Strong): omega_c(k1) + omega_c(k2) - omega_c(k1 + k2)"""
    sol = st.lin.sol
    both = [abs(Partner(sol, k, o).wc) for k, o in ((st.kt, st.omega), (w.kt, w.omega), (st.kt + w.kt, st.omega + w.omega))]
    return both[0] + both[1] - both[2]


def one(job):
    """(what, means and curves of the weak wave n): job = (par, cells, own, n, k, phase)"""
    par, cells, own, n, k, phase = job
    w = Weak(Strong(par, cells, own), n, k, phase)
    m = w.means()
    return dict(arrives=m.arrives, linear=m.linear, slope=m.slope, share=m.share, t=w.t, curve=w.slope, line=w.linear(),
                azimuth=math.degrees(math.atan2(w.kt[1], w.kt[0])), kt=np.linalg.norm(w.kt), period=2 * math.pi / abs(w.omega),
                full=w.z[w.zero] + (0 if w.mirror is None else w.z[w.mirror].conj()))


CHECKS = {'a, 64 cells': ('wall_pair_a', 64, 0.37), 'a, 128 cells': ('wice_pair_a_n128', 128, 0.34),
          'd, 128 cells': ('wice_pair_d_n128', 128, 1.02), 'e, 64 cells': ('wice_pair_e_n64', 64, 0.96)}


def check(workers):
    """The model against that of ceiling.py (run a, frozen in pairs_predictions.json) and against the runs with two waves"""
    with open(pairs.PRED) as f:
        frozen = json.load(f)['runs']
    jobs = [(os.path.join(OUTDIR, n, 'run.par'), cells, own, 1, None, None) for n, cells, _ in CHECKS.values() for own in (False, True)]
    with ProcessPoolExecutor(workers) as ex:
        res = list(ex.map(one, jobs))
    out = ['The weak wave of the runs with two waves, in the model of angles.py with k_z: means over t = 0.6 to 1.1. The first number:',
           'the trapped wave breaks, the second: and the front\'s own terms.', '',
           f'   {"":<14s} {"azimuth":<9s} {"arrives":<9s} {"linear":<8s} {"slope":<13s} {"the same in ceiling.py":<24s} {"share":<13s} the run']
    for (label, (name, _, share)), a, b in zip(CHECKS.items(), res[::2], res[1::2]):
        m = frozen[name]['waves'][1]['mean']
        old = f"{m['breaking']:.2f}, {m['both']:.2f}" if 'breaking' in m else f"{m['linear']:.2f} (linear)"
        out.append(f"   {label:<14s} {a['azimuth']:<9.1f} {a['arrives']:<9.2f} {a['linear']:<8.2f} {a['slope']:.2f}, {b['slope']:<8.2f}"
                   f" {old:<24s} {a['share']:.2f}, {b['share']:<8.2f} {share:.2f}")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--check', action='store_true', help='the model against the runs with two waves')
    ap.add_argument('--workers', type=int, default=2)
    args = ap.parse_args()
    if not args.check:
        ap.error('nothing to do: --check')
    print('\n'.join(check(args.workers)))


if __name__ == '__main__':
    main()
