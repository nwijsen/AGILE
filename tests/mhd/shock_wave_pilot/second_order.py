"""The shock at second order: what a ripple makes of itself where the shock
emits spontaneously (README.md, "Spontaneous emission").

At first order a ripple Re(2 Z_1 exp(i theta)), theta = k_y y - omega t, at
the emission frequency omega_e is a solution without any incident wave. The
quadratic terms of the equations behind the shock and of the jump conditions
make its harmonics from it, and because the shock has no length scale of its
own the harmonic N meets it at N omega_e and N k_y, a zero of the dispersion
function again. So each harmonic grows, resonantly:

    dZ_N/dt = sum_(n1 + n2 = N) G(n1, n2) Z_n1 Z_n2,   zeta = sum_n Z_n exp(i n theta)

with G = gamma n1 n2 k omega, gamma close to 1 and nearly the same for all
pairs: about zeta_t = -gamma (omega/k) (d zeta/dy)^2, a front that steepens
into kinks (Majda & Rosales 1983 for detonations). A ripple of constant slope
s = k |zeta| does so after 1/(2 gamma omega s). A wave Re(A exp(i theta)) that
drives the front from upstream shifts the ripple's speed along it as well:

    dZ_N/dt = -(i omega/2) (c+ (N - 1) A Z_(N-1) + c- (N + 1) conj(A) Z_(N+1)),

about zeta_t = -c (omega/k_y) a dzeta/dy for the wave a. That matters while
the ripple's slope is a few times the wave's amplitude or less.
SecondOrder.steepen follows the harmonics in time.

SecondOrder solves the second-order problem exactly for waves of one kind,
real k_x behind the shock: the fields that every pair of first-order waves
makes in the bulk (growing with x where the pair is itself a mode), and the
jump conditions at the displaced front. G is what these leave over on the left
null vector of the jump conditions, over that of their derivative.

    python second_order.py      # the check, on a driven front off resonance: what the first
                                # two orders leave of the full equations goes as the cube of the
                                # amplitude; then gamma, c+ and c- on the M_A = 4 shock
"""

import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'shock_wall'))
import shock_waves as sw  # noqa: E402

ROWS = sw.Response.ROWS                 # mass, momentum, energy, B_y, B_z
GAMMA_CUT = -1.0, 2.5
SHIFT_CUT = 8.0
IDEAL_CUTS = (0.5, 1.2), 5.0            # next to the poles' neighbours: gamma and c- without them


class Side:
    """One side of the shock, state q0. Waves are (n, kappa, vec, w), the sum
    of vec exp(i (kappa x + n k_y y - w t)) over them the first-order field"""

    def __init__(self, q0, gamma, ky):
        self.q0, self.gamma, self.ky = np.asarray(q0, dtype=float), gamma, ky
        self.fx, self.fy = (sw.flux_jacobian(self.q0, gamma, d) for d in (0, 1))
        self.u = np.array([sw.conserved(self.q0 + 1e-30j * e, gamma).imag / 1e-30 for e in np.eye(8)]).T
        self.ax = sw.matrix(self.q0, gamma, [1, 0, 0])

    def fxx(self, a, b, h=3e-4):
        """The second derivative of the x flux along a and b"""
        f = lambda d: sw.flux(self.q0 + h * d, self.gamma, 0)       # noqa: E731
        return (f(a + b) - f(a - b) - f(b - a) + f(-a - b)) / (4 * h * h)

    def advects(self, a, k, h=1e-5):
        """The change of the matrix of wave vector k by the field a"""
        return (sw.matrix(self.q0 + h * a, self.gamma, k) - sw.matrix(self.q0 - h * a, self.gamma, k)) / (2 * h)

    def pair(self, a, b):
        """The field that the waves a and b make together, (c0 + c1 x) exp(i
        kappa x): kappa, c0, c1. c1 /= 0 where the pair is itself a mode"""
        (na, ka, va, wa), (nb, kb, vb, wb) = a, b
        n, kap = na + nb, ka + kb
        s = -1j * (self.advects(va, [kb, nb * self.ky, 0]) @ vb + self.advects(vb, [ka, na * self.ky, 0]) @ va)
        s = 0.5 * s if a is b else s
        op = 1j * (sw.matrix(self.q0, self.gamma, [kap, n * self.ky, 0]) - (wa + wb) * np.eye(8))
        u, w, vh = np.linalg.svd(op)
        null = int(np.sum(w <= 1e-7 * w[0]))
        if null == 0:
            return kap, np.linalg.solve(op, s), 0 * s
        r, l = vh[-null:].conj().T, u[:, -null:].conj().T       # noqa: E741
        c1 = r @ np.linalg.lstsq(l @ self.ax @ r, l @ s, rcond=1e-10)[0]
        return kap, np.linalg.lstsq(op, s - self.ax @ c1, rcond=1e-9)[0], c1

    def terms(self, waves, zeta, n):
        """The second-order x flux through the front at harmonic n, but for
        the free waves there and its own displacement; the same for the
        normal field; and the fields the pairs make. zeta: [(n, Z_n, w)]"""
        flux, bn, made = np.zeros(8, dtype=complex), 0j, []
        for i, a in enumerate(waves):
            for b in waves[i:]:
                if a[0] + b[0] == n:
                    flux += self.fxx(a[2], b[2]) * (0.5 if a is b else 1.0)
                    made.append(self.pair(a, b))
                    flux += self.fx @ made[-1][1]
                    bn += made[-1][1][5]
        for m, z, w in zeta:
            for na, k, v, _ in waves:
                if m + na == n:
                    flux += z * (1j * k * self.fx - 1j * m * self.ky * self.fy + 1j * w * self.u) @ v
                    bn += z * (1j * k * v[5] - 1j * m * self.ky * v[6])
        return flux, bn, made


class SecondOrder:
    """The second order of a front (shock_waves.Front with k_z = 0) at the
    frequency omega, where all its downstream modes are real"""

    def __init__(self, front, omega):
        self.front, self.om, self.ky = front, omega, front.kt[0]
        gamma = front.sol.gamma
        self.up, self.down = (Side(q, gamma, self.ky) for q in (front.q1, front.q2))
        _, _, self.dG, _, self.dU = sw.jump_terms(front.q1, front.q2, gamma)
        self.kx, self.r = self.modes(omega)

    def modes(self, om):
        kx, vec = sw.Response(self.front).modes(np.array([om * (1 + 1e-9j)]) if om > 0 else
                                                np.array([om * (1 - 1e-9j)]))
        if np.abs(kx.imag).max() > 1e-6 * abs(self.ky):
            raise RuntimeError(f'evanescent modes at omega = {om}: k_x = {kx[0]}')
        return kx[0].real, np.array([(v / v[np.argmax(np.abs(v))]).real for v in vec[0]])

    def matrix(self, n, om=None):
        """The jump conditions at harmonic n (7 x 7): the six modes and the
        displacement"""
        if om is None:
            om, r = self.om, self.r
        else:                               # the modes of om in the order and scale of self.r
            kx, r = self.modes(om)
            j = [int(np.argmin(np.abs(kx - k))) for k in self.kx]
            r = r[j] * np.array([1.0 / (r[m] @ self.r[i] / (self.r[i] @ self.r[i])) for i, m in enumerate(j)])[:, None]
        return np.column_stack([self.down.fx @ r.T, -1j * n * self.ky * self.dG + 1j * n * om * self.dU])[ROWS]

    def resonance(self, h=1e-3):
        """At a zero of D: the modes' amplitudes per displacement, the left
        null vector and what it makes of the derivative by omega"""
        u, w, vh = np.linalg.svd(self.matrix(1))
        if w[-1] > 1e-6 * w[-2]:
            raise RuntimeError(f'omega = {self.om} is no zero of D: singular values {w[-2:]}')
        v = vh[-1].conj() / vh[-1].conj()[6]
        self.amps, self.left = v[:6], u[:, -1].conj()
        self.slope = self.left @ (self.matrix(1, self.om + h) - self.matrix(1, self.om - h)) @ v / (2 * h)
        return self

    def ripple(self, n):
        """The free ripple of unit Z_n: its waves, and itself"""
        return ([(n, n * k, n * a * r, n * self.om) for k, a, r in zip(self.kx, self.amps, self.r)
                 if abs(a) > 1e-12 * abs(self.ky)], [(n, 1.0, n * self.om)])

    def driven(self, inc, kinc):
        """The steady response to the wave Re(inc exp(i (kinc x + theta))):
        the waves behind the front and before it, and the ripple"""
        a = 0.5 * np.linalg.solve(self.matrix(1), (self.up.fx @ inc)[ROWS])
        down, up = [(1, k, c * r, self.om) for k, c, r in zip(self.kx, a, self.r)], [(1, kinc, 0.5 * inc, self.om)]
        conj = lambda w: [(-n, -k, v.conj(), -om) for n, k, v, om in w]     # noqa: E731
        return down + conj(down), up + conj(up), [(1, a[6], self.om), (-1, np.conj(a[6]), -self.om)]

    def growth(self, n1, n2):
        """dZ_(n1 + n2)/dt per Z_n1 Z_n2, both orders counted together"""
        waves, zeta = self.ripple(n1)
        if n2 != n1:
            waves, zeta = (a + b for a, b in zip((waves, zeta), self.ripple(n2)))
        return 1j * (self.left @ self.down.terms(waves, zeta, n1 + n2)[0][ROWS]) / self.slope

    def drive(self, dq):
        """dZ_1/dt of an incident wave of complex amplitude dq (physical
        field: twice the real part)"""
        return -1j * (self.left @ (self.up.fx @ dq)[ROWS]) / self.slope

    def shifts(self, wave, nmax, d=0.02):
        """c+ and c- of the incident wave (shock_waves.IncidentWave), as the
        array [2, nmax + 1] over the harmonic n of the ripple that it meets.
        The wave is put off resonance by d, above it and below: its response
        is then steady, and so is what it makes with the free ripple n. That
        grows by the wave's own ripple (growth) and by c"""
        q, gamma, c = self.up.q0, self.up.gamma, np.zeros((2, nmax + 1))

        def mode(kx):
            kv = np.array([kx, self.ky, 0.0])
            speed, dq = sw.eigenmode(q[0], q[4], q[5:8], gamma, kv, wave.mode, wave.s)
            return kv @ q[1:4] + wave.s * speed * np.linalg.norm(kv), dq
        for off in (d, -d):
            kx = wave.kvec[0] * self.ky / wave.kvec[1]
            for _ in range(8):              # Newton
                h = 1e-4 * abs(self.ky)
                kx += (self.om + off - mode(kx)[0]) * 2 * h / (mode(kx + h)[0] - mode(kx - h)[0])
            down, up, zeta = SecondOrder(self.front, self.om + off).driven(mode(kx)[1], kx)
            for i, n1 in enumerate((1, -1)):
                own = [[w for w in part if w[0] == n1] for part in (down, up, zeta)]
                for n2 in range(1 if n1 == 1 else 2, nmax + 1):
                    n, (waves, free) = n1 + n2, self.ripple(n2)
                    flux = (self.up.terms(own[1], own[2] + free, n)[0] - self.down.terms(own[0] + waves, own[2] + free, n)[0])
                    if n1 == n2:            # without what each makes with itself
                        flux += (self.down.terms(own[0], own[2], n)[0] + self.down.terms(waves, free, n)[0]
                                 - self.up.terms(own[1], own[2], n)[0])
                    z = np.linalg.solve(self.matrix(n, self.om + n1 * off / n), flux[ROWS])[6]
                    g = self.growth(n1, n2) * (2 if n1 == n2 else 1)
                    c[i, n2] -= 0.5 * ((-1j * n1 * off * z - g * own[2][0][1]) / (0.5 * n2 * self.om)).imag
        return c

    def kernel(self, nmax):
        """gamma(n1, n2) for |n1|, |n2| <= nmax, 1 <= n1 + n2 <= nmax, as an
        array [N, n1 + nmax]: dZ_N/dt = k omega sum_n1 gamma n1 n2 Z_n1 Z_n2"""
        g = np.zeros((nmax + 1, 2 * nmax + 1))
        for n in range(1, nmax + 1):
            for n1 in range((n + 1) // 2, nmax + 1):
                n2 = n - n1
                if n2 != 0:
                    c = (self.growth(n1, n2) / (abs(self.ky) * abs(self.om) * n1 * n2)).real
                    g[n, n1 + nmax] = g[n, n2 + nmax] = c if n1 == n2 else 0.5 * c
        return g

    def steepen(self, t, lin, damp=0.0, nmax=32, detune=0.0, power=4.1, kernel=None, wave=None, cuts=(GAMMA_CUT, SHIFT_CUT)):
        """The ripple's harmonics c (nmax + 1, nt), zeta = Re sum c_n exp(i n
        (k_y y - omega_N t)), at the evenly spaced times t: lin (nin + 1, nt),
        what the linear theory gives them, plus what the front makes of
        itself, damped at damp n^power, or at damp[n]. detune is omega_e -
        omega_N. wave: the incident wave's complex amplitude A at the times t
        and its shifts(). Near a few ratios n1/n2 the pair is a wave that
        comes back to the front, and gamma and c- have a pole; that takes time
        and room to build up, so they are cut there (cuts). It does not matter
        while the harmonics above the kink's are damped; with little damping
        only IDEAL_CUTS keep the level that the ripple reaches after a kink"""
        g = np.clip(self.kernel(nmax) if kernel is None else kernel, *cuts[0])
        amp, c = (np.zeros(len(t)), np.zeros((2, nmax + 1))) if wave is None else wave
        c = -0.5j * abs(self.om) * np.arange(nmax + 1) * np.clip(c, -cuts[1], cuts[1])
        n, n1 = np.arange(nmax + 1), np.arange(-nmax, nmax + 1)
        n2 = n[:, None] - n1
        ok = np.abs(n2) <= nmax
        w, j2 = abs(self.ky) * abs(self.om) * g * n1 * n2 * ok, np.where(ok, n2 + nmax, 0)
        dt = t[1] - t[0]
        e = np.exp(-0.5 * dt * (1j * n * detune + (damp if np.ndim(damp) else damp * n**power)))
        z_lin = np.zeros((nmax + 1, len(t)), dtype=complex)
        z_lin[:len(lin)] = 0.5 * np.asarray(lin)
        z, out = np.zeros(nmax + 1, dtype=complex), z_lin.copy()

        def rate(a, amp):
            full = np.concatenate([a[:0:-1].conj(), a])
            r = np.sum(w * full * full[j2], axis=1)
            r[1:] += amp * (c[0] * a)[:-1]
            r[:-1] += np.conj(amp) * (c[1] * a)[1:]
            r[0] = 0
            return r
        for j in range(len(t) - 1):         # RK4 with the damping exact
            a, b, m = z_lin[:, j], z_lin[:, j + 1], 0.5 * (z_lin[:, j] + z_lin[:, j + 1])
            mid = 0.5 * (amp[j] + amp[j + 1])
            k1 = rate(z + a, amp[j])
            k2 = rate(e * (z + 0.5 * dt * k1) + m, mid)
            k3 = rate(e * z + 0.5 * dt * k2 + m, mid)
            k4 = rate(e * (e * z + dt * k3) + b, amp[j + 1])
            z = e * e * (z + dt / 6 * k1) + dt / 3 * e * (k2 + k3) + dt / 6 * k4
            out[:, j + 1] = z + b
        return 2 * out


def at_emission(sol, ky):
    """SecondOrder at the emission frequency for k_y, of either sign"""
    fr = sw.FreeRipple(sol, abs(ky), 0.5)
    om, _ = fr.ringing(1.004 * fr.critical(math.copysign(1.0, ky)))
    return SecondOrder(sw.Front(sol, [ky, 0.0]), abs(om)).resonance()


def check(inter, seed=1):
    """The residuals of the full equations on the first two orders of a
    driven front (Interaction), at three amplitudes"""
    s = SecondOrder(inter, inter.omega_n)
    sol, waves, made, z2 = inter.sol, {}, {'down': {}, 'up': {}}, 0
    waves['down'], waves['up'], zeta = s.driven(inter.inc, inter.wave.kvec[0])
    for n in (2, 0):
        fd, bd, made['down'][n] = s.down.terms(waves['down'], zeta, n)
        fu, bu, made['up'][n] = s.up.terms(waves['up'], zeta, n)
        if n == 2:
            x = np.linalg.solve(s.matrix(2), (fu - fd)[ROWS])
            z2, k, r = x[6], 2 * s.kx, s.r
            bn = abs(bd + x[:6] @ s.r[:, 5] - bu - 2j * s.ky * z2 * (sol.by2 - sol.by1))
        else:               # the mean: the modes along x and the front's velocity
            lam, vec = np.linalg.eig(s.down.ax.real)
            r = np.array([np.eye(8)[0]] + [vec[:, j].real for j in range(8) if lam[j] > 1e-9 and abs(lam[j] - sol.u2) > 1e-6])
            x = np.linalg.solve(np.column_stack([s.down.fx @ r.T, -s.dU])[ROWS], (fu - fd)[ROWS])
            mean, k = x[6].real, np.zeros(6)
        made['down'][n] += [(kk, c * v, 0 * v) for kk, c, v in zip(k, x[:6], r)]

    def field(side, x, th, d):
        """q and its derivatives by x, y and t"""
        q0 = s.up.q0 if side == 'up' else s.down.q0
        out = np.array([q0, 0 * q0, 0 * q0, 0 * q0], dtype=complex)
        add = lambda n, k, e, ex: np.array([e, 1j * k * e + ex, 1j * n * s.ky * e, -1j * n * s.om * e])     # noqa: E731
        for n, k, v, _ in waves[side]:
            out += add(n, k, d * v * np.exp(1j * (k * x + n * th)), 0)
        for n in (2, -2, 0):
            for k, c0, c1 in made[side][abs(n)]:
                if n < 0:
                    k, c0, c1 = -k, c0.conj(), c1.conj()
                ph = d**2 * np.exp(1j * (k * x + n * th))
                out += add(n, k, (c0 + c1 * x) * ph, c1 * ph)
        return out.real
    rng, out = np.random.default_rng(seed), []
    pts = rng.uniform(0, 1, (20, 3)) * [0.05, 0.1, 0.01]
    for d in (4e-3, 2e-3, 1e-3):
        res = [0.0, 0.0]
        for x, y, t in pts:
            th = s.ky * y - s.om * t
            q, qx, qy, qt = field('down', x, th, d)
            pde = qt + (sw.matrix(q, sol.gamma, [1, 0, 0]) @ qx + sw.matrix(q, sol.gamma, [0, 1, 0]) @ qy).real
            e1, e2 = 2 * d * zeta[0][1] * np.exp(1j * th), 2 * d**2 * z2 * np.exp(2j * th)
            z = (e1 + e2).real + d**2 * mean * t
            zy, zt = (1j * s.ky * (e1 + 2 * e2)).real, (-1j * s.om * (e1 + 2 * e2)).real + d**2 * mean
            f = [(sw.flux(q, sol.gamma, 0) - zy * sw.flux(q, sol.gamma, 1) - zt * sw.conserved(q, sol.gamma)).real
                 for q in (field('down', z, th, d)[0], field('up', z, th, d)[0])]
            res = [max(res[0], np.abs(pde).max()), max(res[1], np.abs(f[0] - f[1])[ROWS].max())]
        out.append((d, *res))
    return out, bn


def main():
    from make_wice import mp
    par = mp.shock_par(4.0)
    a = math.radians(80.0)
    usr = dict(par['usr_list'], wave_mode='fast', wave_dir=1, wave_amp=1.0,
               wave_k=[10 * math.cos(a), -10 * math.sin(a), 0.0], x_shock0=0.0)
    par = dict(par, usr_list=usr)
    sol = mp.ShockSolution(par)
    out, bn = check(sw.Interaction(sol, sw.IncidentWave(sol, par)))
    print('a fast wave at 80 deg, azimuth 180, into the M_A = 4 shock: the residuals of the full equations on the first '
          'two orders')
    for d, p, j in out:
        print(f'   amplitude {d:g}: equations {p:.3e}, over amplitude^3 {p / d**3:.4g}; jump conditions {j:.3e}, '
              f'over amplitude^3 {j / d**3:.4g}')
    print(f'   [n.B] at second order {bn:.1e}')
    s = at_emission(sol, -2 * math.pi * 10)
    print(f'gamma at the emission frequency {s.om:.4f}:')
    for n1, n2 in ((1, 1), (1, 2), (1, 3), (2, 3), (1, 7), (2, -1), (3, -1), (3, -2), (8, -7)):
        g = s.growth(n1, n2) / (abs(s.ky) * s.om * n1 * n2) * (1 if n1 == n2 else 0.5)
        print(f'   {n1:+d} {n2:+d}: {g.real:+.4f} {g.imag:+.1e}i')
    a = math.radians(87.0897)
    par = dict(par, usr_list=dict(usr, wave_k=[10 * math.cos(a), -10 * math.sin(a), 0.0]))
    c = s.shifts(sw.IncidentWave(sol, par), 8)
    print('the fast wave that drives it there: c+ on the harmonics 1 to 8 of the ripple ' + ' '.join(f'{v:.2f}' for v in c[0, 1:])
          + '; c- on 2 to 8 ' + ' '.join(f'{v:.2f}' for v in c[1, 2:]))


if __name__ == '__main__':
    main()
