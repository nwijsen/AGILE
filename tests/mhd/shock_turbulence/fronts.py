"""The ripple of a front that many waves hit, from the record of the front
(<run>_front.dat), and the linear theory for it (README.md, "What the runs
showed").

Everything is per line k_y = 2 pi m/L, m > 0, in the shock's own frame: a
field is the real part of the sum over m of q_m(t, x_N) exp(i k_y y_N), so
waves with k_y < 0 are in q_m as their complex conjugates. x_N is the
distance behind the unperturbed front.

  measured  the mass deficit around the front over rho2 - rho1, less the
            waves in the strip ahead of the front and behind it (Fronts.z);
  linear    the linear response of the front (shock_waves.Response) to the
            field that arrives (Fronts.arrives), in one integral over the
            frequency per line for all its waves, with what the start of the
            run leaves behind the front (Theory.solve);
  captured  the same for a front that is captured on the grid (Theory.ripple);
  switch-on the same for the exact sum of the waves as they start, undamped:
            the sum of the switch-on responses of all of them.

What arrives is the recorded field D cells ahead of the front, carried to it
by the linearised equations of the upstream plasma. No fit that tells the waves
apart enters: on the lines with many waves there is none.

    python fronts.py [RUN ...] > results.txt    # default: the runs of the study that there are; draws ripple.png

prints per run what arrives D cells ahead of the front, line by line, and how
steep it is there (Fronts.ahead); and the ripple, as the rms over SPAN of
k_y |zeta| over the rms amplitude of the waves, against the linear theory. The
share is the ratio of the two. A run whose record ends before SPAN does is left
out.

Fields with a known displacement set CLEAR and WINDOW. Of the seven waves, by
the model of expect.py, Fronts reads lines 2 to 5 at most 0.4% and lines 6 to 8,
which others hold down, 2 to 3% too high. Of the linear waves of weak and half it
reads every line to 0.3% and 0.6%. go_on does not foretell the 60 waves of a line,
so there the stretch behind the front has to be one that the slow waves cross
before the record ends.
"""

import glob
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, '..', 'shock_wave_pilot'), os.path.join(HERE, '..', 'shock_wall')]
import emission as em  # noqa: E402
import shock_waves as sw  # noqa: E402
from inflow import pw, scales, waves_of  # noqa: E402

OUTDIR = os.path.join(HERE, '..', 'output', 'shock_turbulence')
SPAN = 0.6, 1.1                 # the times that the tables are over
WINDOWS = (0.2, 0.4), (0.4, 0.6), (0.6, 0.8), (0.8, 1.05)

D = 8                           # cells ahead of the front where the arriving field is taken
CLEAR = 5                       # cells behind it left out of the fit of the waves there
WINDOW = 1.0, 0.35              # and how far that reaches, in wavelengths along the front: with one wave per line, and with many
UNIT = dict(alone=0.01)         # the control is held against the seven waves: in units of their rms amplitude
BAND = 1000.0                   # frequencies kept: the front is recorded every 0.0025
# the scheme's damping of the fast wave behind the front at 64 cells per wavelength of 0.1
# (tests/mhd/wave_damping), whose k_y is 2 pi DAMP_OF, and its power of k
DAMP, DAMP_OF, POWER = 0.063, 9.828, 4.1
# a captured front answers as if 1/zeta_hat, zeta_hat the transform of its free ripple, were off by
# FRONT k_y^2 dx u2 (emission.scheme_shift): one number for all waves towards +y and one for those towards -y, from
# the run half
FRONT = -0.344 - 0.189j, -0.312 + 0.085j
GRID = 256                      # points along y
CHOSEN = ('The phases of the seven waves were chosen (README.md): with random ones they break before the front in 28% of the\n'
          '  draws, and the model of expect.py has 0.77 (0.70 to 0.84) of the linear ripple on lines 5 to 8, against 0.71')
ORDER, PAST, LONGER = 24, 0.6, 0.25      # go_on: terms, the times it learns from, and how far it goes


class Record(em.Record):
    """The record of the front of a run with any waves"""

    def __init__(self, rundir, par, sol):
        self.name, self.par, self.sol = par['filelist']['base_filename'], par, sol
        raw = np.fromfile(os.path.join(rundir, f'{self.name}_front.dat'))
        if raw[0] > 0:                          # one k_y and its double
            (self.nup, nwin, nv), (self.dx, ky, xs, u2, xmin) = (int(v) for v in raw[:3]), raw[3:8]
            self.k, rec = np.array([[ky, 0.0], [2 * ky, 0.0]]), raw[9:]
        else:
            nk = int(-raw[0])
            (self.nup, nwin, nv), (self.dx, xs, u2, xmin) = (int(v) for v in raw[1:4]), raw[4:8]
            self.k, rec = raw[9:9 + 2 * nk].reshape(nk, 2), raw[9 + 2 * nk:]
        size = 2 + (1 + 2 * len(self.k)) * nv * nwin
        rec = rec[:rec.size // size * size].reshape(-1, size)
        self.t, self.f = rec[:, 0], rec[:, 2:].reshape(-1, 1 + 2 * len(self.k), nwin, nv)
        self.xn = xmin + (rec[:, 1:2] + np.arange(nwin) + 0.5) * self.dx - (xs - u2 * self.t[:, None])

    def line(self, ky):
        """The record with ky as the k_t of em.Record's methods"""
        self.kt, self.ky = np.array([ky, 0.0]), ky
        self.q = [self.f[:, 0], self.component(self.kt)]
        return self


class Line:
    """The waves on the lines +-m of an inflow: their amplitudes dq (n, 8) at
    x_N = 0 and t = 0 for exp(i(k_x x_N + k_y y_N - om t)), k_y > 0"""

    def __init__(self, waves, sol, m, ly):
        i = np.nonzero(np.abs(np.abs(waves.k[:, 1]) * ly - m) < 0.5)[0]
        k = 2 * math.pi * waves.k[i]
        om = waves.omega[i] + k @ np.asarray(sol.V)
        a = waves.dq[i] * np.exp(1j * (np.radians(waves.phase[i]) + k[:, 0] * sol.x_start))[:, None]
        back = k[:, 1] < 0
        self.kx, self.om = np.where(back, -k[:, 0], k[:, 0]), np.where(back, -om, om)
        self.dq = np.where(back[:, None], a.conj(), a)

    def field(self, x, t):
        """(len(t), len(x), 8)"""
        return np.einsum('tn,xn,nv->txv', np.exp(-1j * np.outer(t, self.om)), np.exp(1j * np.outer(x, self.kx)), self.dq)


class Theory:
    """The linear response of the front at k_t = (k_y, k_z) to what arrives at
    it, with the waves behind it damped at nu: at the frequencies of spec"""

    def __init__(self, sol, kt, spec, nu=0.0):
        self.front = sw.Front(sol, kt)
        self.spec, self.nu, self.resp = spec, nu, sw.Response(self.front)
        self.ax, self.ay = (sw.matrix(self.front.q1, sol.gamma, e) for e in ([1, 0, 0], [0, *self.front.kt]))

    def ripple(self, q, off=None):
        """The displacement for the field q (frequencies, 8) at the front, whose
        1/zeta_hat is off by off, for waves towards +y and -y (see FRONT)"""
        om, (sol, ky) = self.spec.om + 1j * self.nu, (self.front.sol, self.front.kt[0])
        z = self.solve(om, q)[2]
        if off:
            free = sw.FreeRipple(sol, ky, 1.0, span=4.0)
            up = 0.5 * (1 + np.tanh(om.real / (em.WIDTH * ky * sol.u2)))
            z = z / (1 + (off[0] * up + off[1] * (1 - up)) * free.resp.solve(om, free._rhs(om))[2])
        return self.spec.back(z)

    def solve(self, om, q):
        """k_x and the amplitudes of what goes out behind the front, and the
        displacement: Response.solve, but with a seventh mode there. The
        waves fill the upstream up to the front at t = 0, so B_x jumps there.
        Across a front that moves it is continuous, so the jump stays behind in
        the plasma, as a sheet of div B where the front started. The equations
        in conservation form have the force B div B, which the sheet balances:
        b = 2k/k^2 - B/(k.B), p = B^2/(k.B) and v = 0 per unit of k.b"""
        r, q2, (ky, kz) = self.resp, self.front.q2, self.front.kt
        b, k = q2[5:8], np.stack([(om - ky * q2[2] - kz * q2[3]) / q2[1], np.full(len(om), ky), np.full(len(om), kz)], axis=1)
        sheet = np.zeros((len(om), 1, 8), dtype=complex)            # times k.B
        sheet[:, 0, 4], sheet[:, 0, 5:8] = b @ b, 2 * (k @ b / np.sum(k**2, axis=1))[:, None] * k - b
        kx, behind = r.modes(om)
        kx, behind = np.concatenate([kx, k[:, :1]], axis=1), np.concatenate([behind, sheet], axis=1)
        moved = r.rows(-1j * (ky * r.dG + kz * r.dH) + 1j * om[:, None] * r.dU, np.full(len(om), -1j * (self.front.kt @ r.dbt)))
        a = np.concatenate([r.rows(behind @ r.j2.T, behind[..., 5]), moved[:, None]], axis=1)
        x = np.linalg.solve(np.swapaxes(a, 1, 2), r.rows(q @ r.j1.T, q[:, 5])[..., None])[..., 0]
        return kx, x[:, :7, None] * behind, x[:, 7]

    def carry(self, q, d, line):
        """The function that gives, at any x_N, the transform of the upstream
        field whose transform at x_N = -d is q, and which the waves of line
        fill at t = 0"""
        lam, r = np.linalg.eig(np.linalg.solve(self.ax, self.spec.om[:, None, None] * np.eye(8) - self.ay))
        inv = np.linalg.inv(r)
        p0 = np.einsum('fij,fj->fi', inv, q)
        # A_x dq/dx = i (om - k_y A_y) q + q(x, t = 0)
        source = np.einsum('fij,nj->fni', inv, np.linalg.solve(self.ax, line.dq.T).T * np.exp(-1j * line.kx * d)[:, None])

        def at(x):
            e = np.exp(1j * lam * (x + d))
            f = np.exp(1j * line.kx * (x + d))[None, :, None]
            p = p0 * e + np.sum(source * (f - e[:, None]) / (1j * (line.kx[None, :, None] - lam[:, None])), axis=1)
            return np.einsum('fij,fj->fi', r, p)
        return at


def go_on(y, dt):
    """The signals y (nt, ...), all sums of the same few oscillations, for a time
    LONGER longer, fading out: a record that breaks off spoils what is found from
    it before its end. Each value follows from the ORDER before it, by
    coefficients that fit all signals over the last PAST"""
    z = y.reshape(len(y), -1)
    z = z / max(np.abs(z).max(), 1e-300)
    n, past = int(round(LONGER / dt)), z[-min(int(PAST / dt), len(z)):]
    a = np.stack([past[ORDER - 1 - j:len(past) - 1 - j].ravel() for j in range(ORDER)], axis=1)
    h = a.conj().T @ a
    c = np.linalg.solve(h + 1e-9 * np.trace(h).real * np.eye(ORDER), a.conj().T @ past[ORDER:].ravel())
    out = np.concatenate([y, np.zeros((n,) + y.shape[1:], dtype=complex)])
    for i in range(len(y), len(out)):
        out[i] = np.tensordot(c, out[i - 1:i - 1 - ORDER:-1], axes=1)
    fade = np.cos(0.5 * math.pi * np.arange(1, n + 1) / n)**2
    out[len(y):] *= fade[(...,) + (None,) * (y.ndim - 1)]
    return out


def behind(rec, x, y, spec):
    """The waves behind the front at rec's k_y from the transforms y
    (frequencies, x, variables) of the field at the distances x, by the modes of
    the dispersion relation with amplitudes that may change linearly with the
    distance: the transforms of their density at the front and of its integral
    from there to CLEAR cells behind it (as ceiling.displacement, which has other CLEAR and WINDOW)"""
    sol, b, k = rec.sol, CLEAR * rec.dx, abs(rec.ky)
    kx, r, _ = em.modes(sw.Front(sol, rec.kt), spec.om)
    scale = np.array([sol.rho2, sol.u1, sol.u1, sol.p2, sol.bmag, sol.bmag])
    y = (y / scale).reshape(len(kx), -1)
    a = np.exp(1j * kx[:, None, :] * x[:, None])[:, :, None, :] * np.swapaxes(r[..., em.IN_PLANE] / scale, 1, 2)[:, None]
    a = np.concatenate([a, a * (x * k)[:, None, None]], axis=-1).reshape(len(kx), -1, 8)
    h = np.swapaxes(a, 1, 2).conj()
    amp = np.linalg.solve(h @ a, h @ y[..., None])[..., 0].reshape(-1, 2, 4) * r[:, None, :, 0]
    e = np.exp(1j * kx * b)
    return (np.sum(amp[:, 0], axis=1),
            np.sum(amp[:, 0] * (e - 1) / (1j * kx) + amp[:, 1] * k * (b * e / (1j * kx) + (e - 1) / kx**2), axis=1))


class Fronts:
    """The front of a run: at the evenly spaced times t, per line m (from 1 to
    nm) the measured displacement z[m - 1], the linear one for what arrives
    lin, that of a captured front cap, and the switch-on one of the waves as
    they start on"""

    def __init__(self, rundir, nm=None, record=None):
        self.par, self.sol, self.waves = waves_of(rundir)
        rec = self.rec = record or Record(rundir, self.par, self.sol)
        self.name, sol = self.par['filelist']['base_filename'], self.sol
        self.amp = math.sqrt(np.sum(self.waves.amp**2) / 2)
        self.unit = UNIT.get(self.name, self.amp)
        self.ly = float(self.par['meshlist']['xprobmax2'])
        self.lines = np.unique(np.round(np.abs(self.waves.k[:, 1]) * self.ly).astype(int))
        self.lines = self.lines[self.lines > 0]
        nm = nm or 2 * self.lines[-1]
        dt = float(self.par['usr_list']['front_dt'])
        self.t = t = np.arange(int(rec.t[-1] / dt + 1e-6) + 1) * dt if len(rec.t) else np.zeros(1)
        nt = len(t)
        if nt <= ORDER:                         # too short for go_on: main leaves such a run out
            return
        spec = em.Spectrum(np.arange(nt + int(round(LONGER / dt))) * dt, BAND)
        d, b = D * rec.dx, CLEAR * rec.dx
        jump, window = sol.rho2 - sol.rho1, WINDOW[len(self.waves.amp) > len(self.lines)]
        node, weight = np.polynomial.legendre.leggauss(8)
        deficit, ahead, after = np.zeros((3, nm, len(t)), dtype=complex)
        self.lin, self.cap, self.on = np.zeros((3, nm, len(t)), dtype=complex)
        self.have = sorted({int(round(abs(k[0]) * self.ly / 2 / math.pi)) for k in rec.k})
        for m in range(1, nm + 1):
            if m not in self.have:
                continue
            ky, line = 2 * math.pi * m / self.ly, Line(self.waves, sol, m, self.ly)
            r = rec.line(ky)
            th = Theory(sol, [ky, 0.0], spec, DAMP * (m / self.ly / DAMP_OF)**POWER * (rec.dx * 640)**(POWER - 1))
            x = b + np.arange(int(min(window * self.ly / m, (r.xn.shape[1] - r.nup - 2) * r.dx - b) / r.dx)) * r.dx
            # the field ahead of the front, the mass deficit around it and the field behind it, one after the other
            cum = r.at(-np.cumsum(r.q[1][..., 0], axis=1) * r.dx, np.array([b, -d]) - 0.5 * r.dx)
            y = np.concatenate([r.at(r.q[1], np.array([-d]))[:, 0], (cum[:, :1] - cum[:, 1:]) / d,
                                r.at(r.q[1][..., em.IN_PLANE], x).reshape(len(r.t), -1)], axis=1)
            y = spec(go_on(em.resample(r.t, y, t), dt))
            at = th.carry(y[:, :8], d, line)
            arrives = at(0.0)
            strip = 0.5 * d * sum(w * at(0.5 * d * (s - 1))[:, 0] for s, w in zip(node, weight))
            rho, part = behind(r, x, y[:, 9:].reshape(len(y), len(x), -1), spec)
            deficit[m - 1] = spec.back((d * y[:, 8] + strip + part) / jump)[:nt]
            ahead[m - 1], after[m - 1] = spec.back(arrives[:, 0])[:nt] / jump, spec.back(rho)[:nt] / jump
            self.lin[m - 1] = th.ripple(arrives)[:nt]
            self.cap[m - 1] = th.ripple(arrives, [c * ky**2 * rec.dx * sol.u2 for c in FRONT])[:nt]
            if len(line.kx):
                th.nu = 0.0
                self.on[m - 1] = th.ripple((1j / (spec.om[:, None] - line.om)) @ line.dq)[:nt]
        # the deficit of a front displaced by zeta where the waves change its jump is zeta times that jump
        e = np.exp(2j * math.pi * np.outer(np.arange(1, nm + 1), np.arange(GRID)) / GRID)
        real = lambda c: (c.T @ e).real                                 # noqa: E731
        zeta = real(deficit) / (1 + real(after) - real(ahead))
        self.z = 2 * np.fft.fft(zeta, axis=1)[:, 1:nm + 1].T / GRID
        self.ky = 2 * math.pi * np.arange(1, nm + 1) / self.ly

    def slope(self, c, span=SPAN):
        """The rms over span of k_y |c| of a displacement c (nm, nt), over unit"""
        return self.ky * size(self.t, c, span) / self.unit

    def ahead(self):
        """D cells ahead of the front at the times rec.t, for the plasma and for
        the waves as they start: the departure from the uniform state per line
        from 0 on, (lines, t, 8), and the compression -div v at GRID points of y,
        (t, GRID)"""
        rec, dx, x = self.rec, self.rec.dx, (np.arange(-2, 3) - D) * self.rec.dx
        diff = np.array([1, -8, 0, 8, -1]) / (12 * dx)
        lines = np.arange(int(round(np.abs(rec.k[:, 0]).max() * self.ly / 2 / math.pi)) + 1)
        field, squeeze = np.zeros((2, len(lines), len(rec.t), 8), dtype=complex), np.zeros((2, len(lines), len(rec.t)), dtype=complex)
        for m in lines:
            if m and m not in self.have:
                continue
            ky = 2 * math.pi * m / self.ly
            q = rec.component([ky, 0.0]) if m else rec.f[:, 0] - self.sol.upstream()
            for i, v in enumerate((rec.at(q, x), Line(self.waves, self.sol, m, self.ly).field(x, rec.t))):
                field[i, m] = v[:, 2] if m else v[:, 2].real        # the mean is real
                squeeze[i, m] = -(v[..., 1] @ diff) - 1j * ky * v[:, 2, 2]
        e = np.exp(2j * math.pi * np.outer(lines, np.arange(GRID)) / GRID)
        return lines, field, np.array([(c.T @ e).real for c in squeeze])


def size(t, v, span=SPAN):
    """The rms over span of |v| (..., t)"""
    on = (t >= span[0] - 1e-9) & (t <= span[1] + 1e-9)
    return np.sqrt(np.mean(np.abs(v[..., on])**2, axis=-1))


def steady(f, lines, run, sent, span=0.2, draws=200):
    """Is the inflow steady? Per window of the length span: the rms, over y and time, of what arrives D cells ahead of the
    front and the energy of each line, both over their means for these waves with all phases equally likely; and the range
    in which 90% of the windows are for such phases"""
    scale, t = scales(f.sol), f.rec.t
    m = np.round(np.abs(f.waves.k[:, 1]) * f.ly).astype(int)
    mean = np.array([np.sum((f.waves.dq[m == n] / scale)**2) / (1 if n else 2) for n in lines])
    part = np.where(lines > 0, 0.5, 1.0)                        # of |q_m|**2 in the mean over y
    keep = np.nonzero(mean)[0]
    window = lambda e: np.concatenate([[math.sqrt(part @ e / (part @ mean))], e[keep] / mean[keep]])       # noqa: E731
    text = lambda v: f' {v[0]:5.3f}        ' + ' '.join(f'{x:4.2f}' for x in v[1:])                        # noqa: E731
    print('\n  Is the inflow steady? The rms and the energy per line over their means, of the plasma | of the waves as they start\n')
    print('  t              rms    line ' + ' '.join(f'{lines[n]:4d}' for n in keep) + '  |   rms    line ' + ' '.join(f'{lines[n]:4d}' for n in keep))
    for i in range(int(round(t[-1] / span))):
        on = (t >= i * span - 1e-9) & (t < (i + 1) * span - 1e-9)
        print(f'  {i * span:3.1f} to {(i + 1) * span:3.1f}  ' + '  | '.join(
            text(window(np.mean(np.sum(np.abs(v[:, on] / scale)**2, axis=-1), axis=1))) for v in (run, sent)))
    rng, x, some = np.random.default_rng(1), -D * f.rec.dx, np.arange(0, span, 4 * (t[1] - t[0]))
    e = np.zeros((draws, len(lines)))
    for n in keep:
        line = Line(f.waves, f.sol, n, f.ly)
        a = line.dq / scale * np.exp(1j * line.kx * x)[:, None]
        phase = np.exp(2j * math.pi * rng.random((draws, len(a))))
        q = np.einsum('tn,rn,nv->rtv', np.exp(-1j * np.outer(some, line.om)), phase, a, optimize=True)
        e[:, n] = np.mean(np.sum(np.abs(q if n else q.real)**2, axis=-1), axis=1)
    lo, hi = np.percentile([window(v) for v in e], (5, 95), axis=0)
    print('  5% of random phases below ' + text(lo) + '\n  95%                       ' + text(hi))


def skewness(v):
    return np.mean(v**3) / np.mean(v**2)**1.5


def snapshots(f, rundir):
    """The compression -div v D cells ahead of the front in the snapshots of a run, by central differences of fourth order
    on the cells: per snapshot its time, the largest value of the plasma and that of the waves as they start"""
    out = []
    for name in sorted(glob.glob(os.path.join(rundir, f'{f.name}[0-9]*.dat'))):
        cube = pw.read_cube(name, f.sol.gamma)
        x, y, t, v = cube['x'], cube['y'], cube['t'], cube['q'][:, :, 0, 1:4]
        i = int(np.argmin(np.abs(x - (f.sol.shock_position(t) - D * f.rec.dx)))) + np.arange(-2, 3)
        exact = f.waves.on_grid(x[i], y, np.array([0.0]), t)[:, :, 0, 1:4]
        roll = lambda a, n: np.roll(a, -n, axis=0)              # noqa: E731
        div = [np.array([1, -8, 0, 8, -1]) @ a[..., 0] / (12 * (x[1] - x[0]))
               + (8 * (roll(a[2, :, 1], 1) - roll(a[2, :, 1], -1)) - roll(a[2, :, 1], 2) + roll(a[2, :, 1], -2)) / (12 * (y[1] - y[0]))
               for a in (v[i], exact)]
        out.append((t, *(float(np.max(-d)) for d in div)))
    return out


def report(f, rundir):
    """The tables of one run"""
    row = lambda name, v: print(f'  {name:46s}' + ' '.join(f'{x:6.3f}' for x in v))                       # noqa: E731
    lines, (run, sent), (dense, start) = f.ahead()
    scale, t = scales(f.sol), f.rec.t
    print(f'\n{f.name}: {len(f.waves.amp)} waves, rms amplitude {f.amp:.4g}, to t = {t[-1]:.3f}')
    if f.name == 'seven':
        print('  ' + CHOSEN)
    print(f'\n  The waves {D} cells ahead of the front, t = {SPAN[0]} to {SPAN[1]}\n')
    row('line k_y L/2 pi', lines[:f.lines[-1] + 1])
    energy = lambda v: np.sum(np.abs(v / scale)**2, axis=-1)                                               # noqa: E731
    on = (t >= SPAN[0]) & (t <= SPAN[1])
    some = np.sum(energy(sent)[:, on], axis=1) > 0
    part = lambda a, b: np.where(some, a / np.where(some, b, 1), 0)[:f.lines[-1] + 1]                       # noqa: E731
    row('energy over that of the waves as they start', part(energy(run)[:, on].sum(axis=1), energy(sent)[:, on].sum(axis=1)))
    along = np.sum((run * sent.conj() / scale**2)[:, on], axis=(1, 2))
    row('amplitude of what is still in step with them', part(np.abs(along), energy(sent)[:, on].sum(axis=1)))
    row('rms of the rest over the rms of them', part(np.sqrt(energy(run - sent)[:, on].sum(axis=1)), np.sqrt(energy(sent)[:, on].sum(axis=1))))
    if len(f.waves.amp) > len(f.lines):
        steady(f, lines, run, sent)
    print('\n  How steep: the compression -div v there, of the plasma against the waves as they start (lines 0 to '
          f'{lines[-1]} of the record)\n')
    print('  t                   largest over y and t      ratio   skewness, plasma  waves')
    for lo, hi in WINDOWS:
        w = (t >= lo) & (t <= hi)
        if w.any():
            a, b = dense[w], start[w]
            print(f'  {lo:4.2f} to {hi:4.2f}     {a.max():10.4g}  {b.max():10.4g}   {a.max() / b.max():6.3f}    {skewness(a):8.3f}      {skewness(b):8.3f}')
    for when, a, b in snapshots(f, rundir):
        if 0 < when <= t[-1] + 1e-6:
            i = int(np.argmin(np.abs(t - when)))
            print(f'  snapshot {when:5.3f}: largest over y on the cells {a:.4g}, waves {b:.4g}, ratio {a / b:.3f}; from the record {dense[i].max():.4g}, {start[i].max():.4g}')
    print(f'\n  The ripple: rms over t = {SPAN[0]} to {SPAN[1]} of k_y |zeta| over {f.unit:.4g}'
          + (', the rms amplitude of the seven waves' if f.name in UNIT else ', the rms amplitude') + '\n')
    z, lin, cap, start = (f.slope(v) for v in (f.z, f.lin, f.cap, f.on))
    seen = np.array([m for m in f.have if 0 < m <= len(f.ky)])
    for name, v in (('line k_y L/2 pi', np.arange(1, len(f.ky) + 1)), ('run', z), ('linear theory for what arrives', lin),
                    ('linear theory for the waves as they start', start)):
        row(name, v[seen - 1])
    k, above = f.lines - 1, seen[seen > f.lines[-1]] - 1        # where there are waves, and the lines above them

    def every(v, span=SPAN):
        """The ripple v on each line with waves, and (root of the sum of the squares) on all of them"""
        s = f.slope(v, span)[k]
        return np.append(s, np.linalg.norm(s)) if len(k) > 1 else s

    row(f'lines {above[0] + 1} to {above[-1] + 1} together: run, linear', [np.linalg.norm(v[above]) for v in (z, lin)])
    print('  of the lines with waves in the inflow: ' + ' '.join(str(m) for m in f.lines) + (', and all of them' if len(k) > 1 else ''))
    row('share: run over linear, for what arrives', every(f.z) / every(f.lin))
    for lo, hi in WINDOWS:
        if hi <= t[-1]:
            row(f'   t = {lo} to {hi}', every(f.z, (lo, hi)) / every(f.lin, (lo, hi)))
    row('rms of run - linear over the linear', every(f.z - f.lin) / every(f.lin))
    row('share of the linear ripple of a captured front', every(f.z) / every(f.cap))
    row('rms of run - that over it', every(f.z - f.cap) / every(f.cap))


def against(strong, weak):
    """The strong run against the weak one with the same waves, both over their rms amplitude: what is not linear.
    The scheme's own error in the front's answer is in both shares alike, so their ratio is without it"""
    print(f'\n{strong.name} against {weak.name}, both over their rms amplitude, t = {SPAN[0]} to {SPAN[1]}\n')
    row = lambda name, v: print(f'  {name:46s}' + ' '.join(f'{x:6.3f}' for x in v))                       # noqa: E731
    k = strong.lines - 1
    row('line k_y L/2 pi', strong.lines)
    for name, v, w in (('ripple, strong over weak', strong.z, weak.z),
                       ('linear theory for what arrives, likewise', strong.lin, weak.lin)):
        whole = weak.slope(w)[k]
        row(name, strong.slope(v)[k] / whole)
        row('rms of the difference over the weak one', weak.slope(v * weak.amp / strong.amp - w)[k] / whole)
    share = lambda f, span=SPAN: (f.slope(f.z, span) / np.where(f.lin.any(axis=1), f.slope(f.lin, span), np.inf))[k]    # noqa: E731
    row('share of strong over the share of weak', share(strong) / share(weak))
    for span in WINDOWS:
        row(f'   t = {span[0]} to {span[1]}', share(strong, span) / share(weak, span))


def running(t, v, span=0.1):
    """The running mean of v over span"""
    w = np.ones(int(round(span / (t[1] - t[0]))) | 1)
    return np.convolve(v, w, 'same') / np.convolve(np.ones(len(v)), w, 'same')


def figure(runs, path):
    """The ripple per line against the linear theory, and the share of the linear ripple in time"""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    ink, soft, colour = '#191919', '#666666', dict(strong='#257de0', weak='#f47230', seven='#00b894', alone='#191919')
    marker = dict(strong='o', weak='s', seven='o', alone='D')
    plt.rcParams.update({'font.size': 10, 'text.color': ink, 'axes.labelcolor': ink, 'xtick.color': soft, 'ytick.color': soft,
                         'axes.edgecolor': '#cccccc', 'axes.spines.top': False, 'axes.spines.right': False,
                         'axes.grid': True, 'axes.axisbelow': True, 'grid.color': '#ebebeb', 'grid.linewidth': 0.8})
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.3), constrained_layout=True)
    label = dict(strong='strong, rms 0.01', weak='weak, rms $10^{-4}$', seven='all seven, rms 0.01', alone='the shortest alone, over the same 0.01')
    for ax, names, title in ((axes[0], ('strong', 'weak'), 'Turbulence: 500 waves'), (axes[1], ('seven', 'alone'), 'Seven critical waves, phases chosen\n(28% of random sets break before the front)')):
        for i, name in enumerate(n for n in names if n in runs):
            f = runs[name]
            m, k = f.lines + (i - 0.5) * 0.16, f.lines - 1
            ax.hlines(f.slope(f.lin)[k], m - 0.3, m + 0.3, color=colour[name], lw=1.5, alpha=0.55)
            ax.plot(m, f.slope(f.z)[k], marker[name], ms=8, color=colour[name], mec='white', mew=1.2, label=label[name])
        ax.plot([], [], '-', color=soft, lw=1.5, alpha=0.7, label='linear theory for what arrives')
        ax.set(title=title, xlabel='line $k_y L/2\\pi$', xlim=(0.4, 8.7), ylim=(0, None), xticks=range(1, 9))
        ax.legend(frameon=False, fontsize=9)
    axes[0].set_ylabel(f'$k_y|\\zeta|$ over the rms amplitude, t = {SPAN[0]} to {SPAN[1]}')
    ax, ends = axes[2], []
    for name, k, text, style in (('seven', [2, 3, 4], 'seven, lines 2–4', '--'), ('seven', [5, 6, 7, 8], 'seven, lines 5–8', '-'),
                                 ('alone', [8], 'line 8 alone', '-'), ('strong', [5, 6, 7, 8], 'strong, lines 5–8', '-')):
        if name in runs:
            f = runs[name]
            w = (f.ky[np.array(k) - 1]**2)[:, None]
            a, b = (np.sqrt(running(f.t, np.sum(w * np.abs(v[np.array(k) - 1])**2, axis=0))) for v in (f.z, f.lin))
            on = (f.t >= 0.1) & (f.t <= SPAN[1])
            ax.plot(f.t[on], (a / b)[on], style, color=colour[name], lw=2, label=text)
    ax.axhline(1, color=soft, lw=1.5, ls=(0, (6, 4)))
    ax.set(title='Ripple over the linear one', xlabel='t', xlim=(0.1, SPAN[1]), ylim=(0, 1.25))
    ax.legend(frameon=False, fontsize=9, loc='lower left')
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    study = ('seven', 'strong', 'weak', 'alone')
    names = sys.argv[1:] or [r for r in study if os.path.exists(os.path.join(OUTDIR, r, f'{r}_front.dat'))]
    runs = {}
    for name in names:
        rundir = name if os.path.isdir(name) else os.path.join(OUTDIR, name)
        f = Fronts(rundir)
        if f.t[-1] < SPAN[1]:
            print(f'\n{f.name} is left out: its record ends at t = {f.t[-1]:.3f}')
            continue
        runs[name] = f
        report(f, rundir)
    for strong, weak in (('strong', 'weak'), ('seven_n16', 'seven_n16_weak')):
        if strong in runs and weak in runs:
            against(runs[strong], runs[weak])
    if any(name in runs for name in study):
        figure(runs, os.path.join(OUTDIR, 'ripple.png'))


if __name__ == '__main__':
    main()
