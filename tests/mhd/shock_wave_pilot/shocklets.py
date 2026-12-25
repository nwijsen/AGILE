"""Does the trapped transmitted fast wave at the critical angle really break?
The shocks themselves, in the snapshots of the theta_c runs.

The trapped wave's waveform w(x, y) is the run's perturbation projected on
a left vector that is 1 on the fast mode and 0 on the entropy, slow and
Alfven modes the shock emits at the same k_t and frequency (fast_vector()).
Ideal MHD has no length scale, so the same vector isolates its harmonics.
Distances x_N are behind the unperturbed shock, columns are at fixed x_N.

  1. the steepest gradient of w along the wave vector over k |A_tr|, 1 for
     a sine, against 1/(1 - sigma) with sigma = int |A_tr| dt / (0.01 t_b)
     at that x_N, and when the two resolutions part; the incident wave,
     which does not break before it arrives, as a control;
  2. the front: crest to trough over that gradient (its width), the jump
     (the ramps on both sides extrapolated to it) and its phase along the
     shock. A discontinuity is as many cells wide at 64 as at 128 cells per
     wavelength, a smooth front half as many;
  3. the harmonics 2 and 3: amplitude, and phase against the fundamental's
     (a steepening simple wave: -90 and 180 deg);
  4. the mean (k = 0) entropy s = ln(p/rho^gamma) - s_2: its budget in the
     shock's frame, flux(b) - flux(a) + d/dt int_a^b, is what is dissipated
     between a and b. Against the entropy of an exact weak fast shock with
     the measured jump (weak_shock()), one per wave period; and the rate at
     which that heating damps the wave.

    python shocklets.py          # about 2 minutes, 15 with the scan at 128 cells

writes OUTDIR/shocklets.txt (also printed), shocklets_maps.png and
shocklets.png.
"""
import datetime
import glob
import hashlib
import math
import os

import numpy as np

import harmonics as h
from harmonics import OUTDIR, pw, sw

FINE, COARSE = 'wall_ac_hlld_blend_n128', 'wall_ac_hlld_blend'
PLANAR = 'wall_ac_hlld_blend_e0001_t25'     # the planar start-up noise at 64 cells
SCAN = ['wall_ac_hlld_blend_e002_t06', COARSE, 'wall_ac_hlld_blend_e0005_t15',
        'wall_ac_hlld_blend_e00025_t2', PLANAR]
# the scan at 128 cells per wavelength (wice/), with its runs at 64 cells
SCAN_FINE = {'wice_ac_e00025_t2_n128': 'wall_ac_hlld_blend_e00025_t2', 'wice_ac_e0001_t25_n128': PLANAR,
             'wice_ac_e00006_t3_n128': None, 'wice_ac_e00003_t3_n128': None,
             'wice_ac_e00025_t3_n128': 'wall_ac_hlld_blend_e00025_t2',
             'wice_ac_e00025_t22_n256': 'wall_ac_hlld_blend_e00025_t2'}
CACHE = 1                                   # of Run's measurements; raise it when they change
XN = np.array([0.0125, 0.025, 0.04, 0.07, 0.1])
EDGES = np.arange(0.02, 0.2401, 0.02)       # the entropy budget's bins of x_N
EPOCHS = ((0.15, 0.30), (0.50, 0.70), (0.70, 0.85), (0.85, 1.01))
SHARP = 8                                   # cells: a front this thin counts as a shock
START_UP = ((-1.0, 0.03), (0.50, 0.62))      # upstream of x_shock0: the entropy spots the start-up leaves,
                                            # at x_shock0 and where its pulse, back from the wall, meets
                                            # the shock


# ---------------------------------------------------------------------------
# the trapped wave
# ---------------------------------------------------------------------------

def fast_vector(inter, scale):
    """(left vector, k, t_b at EPS_TRANS, right eigenvector): the vector
    nearest to the fast mode's left eigenvector, in units of scale, that is
    1 on that mode and 0 on the other modes downstream"""
    k, l_tr, tb = h.trapped_mode(inter)
    s = 1 if inter.omega_n - k @ inter.q2[1:4] > 0 else -1
    _, r = sw.eigenmode(inter.q2[0], inter.q2[4], inter.q2[5:8], inter.sol.gamma, k, 'fast', s)
    fam = sw.families(inter)
    R = np.array([r / scale] + [np.real(inter.modes[fam[f][0]]['r']) / scale
                                for f in h.FAMS if f != 'fast'])
    L = l_tr.real * scale
    L = L + np.linalg.pinv(R, rcond=1e-10) @ (np.eye(len(R))[0] - R @ L)
    return L / scale, k, tb, r


def weak_shock(q0, gamma, n, r, a, c):
    """Entropy jump ln(p/rho^gamma) of the planar shock running along n into
    q0 (rho, u, v, p, bx, by) behind which rho = q0 + a r[rho]: Newton on the
    Rankine-Hugoniot relations from the simple wave a r, speed c"""
    def flux(q, V):
        rho, u, v, p, bx, by = q
        vn, bn, b2 = u * n[0] + v * n[1], bx * n[0] + by * n[1], bx**2 + by**2
        e, pt = p / (gamma - 1) + 0.5 * rho * (u**2 + v**2) + b2 / 2, p + b2 / 2
        return np.array([rho * vn, rho * u * vn + pt * n[0] - bn * bx, rho * v * vn + pt * n[1] - bn * by,
                         (e + pt) * vn - (u * bx + v * by) * bn, bx * vn - u * bn, by * vn - v * bn]) \
            - V * np.array([rho, rho * u, rho * v, e, bx, by])

    def res(z):
        f = flux(z[:6], z[6]) - flux(q0, z[6])
        return np.array([z[0] - q0[0] - a * r[0], *f[:4], f[5] * n[0] - f[4] * n[1],
                         (z[4] - q0[4]) * n[0] + (z[5] - q0[5]) * n[1]])

    z = np.append(q0 + a * r, c)
    for _ in range(50):
        J = np.array([(res(z + e) - res(z - e)) / 2e-6 for e in 1e-6 * np.eye(7)]).T
        dz = np.linalg.solve(J, -res(z))
        z = z + dz
        if np.abs(dz).max() < 1e-13:
            break
    return math.log(z[3] / q0[3]) - gamma * math.log(z[0] / q0[0])


def slope(w, dx, dy, n):
    """n . grad w, central differences, periodic in y"""
    return np.gradient(w, dx, axis=0) * n[0] + (np.roll(w, -1, 1) - np.roll(w, 1, 1)) / (2 * dy) * n[1]


def front(w, dn, dx):
    """(width in cells, jump, row) of the steepest front in the column w(y)
    with slope dn(y) along the wave vector"""
    m, ny = int(np.argmin(dn)), w.size
    ph = np.linspace(-0.5, 0.5, 801)
    p = np.interp(m + ph * ny, np.arange(-ny, 2 * ny), np.tile(w, 3))
    up, dn_ = (ph < -0.08) & (ph > -0.3), (ph > 0.08) & (ph < 0.3)
    jump = np.polyfit(ph[up], p[up], 2)[-1] - np.polyfit(ph[dn_], p[dn_], 2)[-1]
    if dn[m] >= 0:
        return np.nan, 0.0, m
    return np.ptp(p) / -dn[m] / dx, min(max(jump, 0.0), np.ptp(p)), m


def written(rundir):
    """How many snapshots the run writes, by its run.par: t = 0, then one
    every dtsave_dat up to time_max"""
    par = sw.read_par([os.path.join(rundir, 'run.par')])
    return math.ceil(float(par['stoplist']['time_max']) / float(par['savelist']['dtsave_dat']) - 1e-6) + 1


class Run:
    """The snapshots of a run (one z plane: it is uniform in z), the trapped
    wave per snapshot and x_N, and the mean entropy with its flux"""

    MEASURED = ('t', 'x', 'y', 'dx', 'dy', 'xs', 'A', 'G', 'width', 'jump', 'phase', 'heat', 'sigma', 's', 'flux')

    def __init__(self, name, keep=True):
        """keep: hold on to the snapshots (q), which the figures need; without
        it the measurements are cached in <run>/shocklets_<bins>.npz, and a
        run whose snapshots are all gone is read from there. One that has
        only some of them is refused"""
        rundir = os.path.join(OUTDIR, name)
        files, want = h.snapshots(rundir), written(rundir)
        if files and len(files) < want:
            raise SystemExit(f'{name} has only {len(files)} of its {want} snapshots: put the others back, or remove '
                             'these to use its cached measurements')
        self.name = name
        self.sol, self.wave, self.inter, _ = h.theory(rundir)
        sol, inter = self.sol, self.inter
        self.eps, self.q2, self.u2 = self.wave.amp, sol.downstream(), inter.q2[1]
        self.L, k, self.tb, self.r = fast_vector(inter, pw.scales(sol))
        self.kn = np.linalg.norm(k)
        self.n = k[:2] / self.kn
        self.om = abs(inter.omega_n - k @ inter.q2[1:4])        # in the plasma's frame
        pick = [0, 1, 2, 4, 5, 6]
        a = 0.04
        self.ds3 = weak_shock(self.q2[pick], sol.gamma, self.n, self.r[pick], a, self.om / self.kn) / a**3
        bins = np.r_[CACHE, XN, np.nan, EDGES, np.nan, len(files), max(map(os.path.getmtime, files), default=0)]
        path = os.path.join(rundir, f'shocklets_{hashlib.sha1(bins[:-1].tobytes()).hexdigest()[:8]}.npz')
        if not files:
            if keep:
                raise SystemExit(f'{name} has no snapshots, and keep=True needs them')
            self.load(self.left(rundir, bins, want))
            return
        if not keep and os.path.exists(path):
            d = np.load(path)
            if np.array_equal(d['bins'], bins, equal_nan=True):
                self.load(d)
                return
        self.t = np.zeros(len(files))
        for j, f in enumerate(files):           # one at a time: whole snapshots of a long run do not fit in memory
            c = pw.read_cube(f, sol.gamma)
            if j == 0:
                self.x, self.y = c['x'], c['y']
                self.q = np.empty((len(files), *c['q'][:, :, 0].shape))
            self.t[j], self.q[j] = c['t'], c['q'][:, :, 0]
        self.dx, self.dy = self.x[1] - self.x[0], self.y[1] - self.y[0]
        self.xs = np.array([sol.shock_position(t) for t in self.t])
        self.trapped()
        rho, p = self.q[..., 0], self.q[..., 4]
        s = np.log(p / self.q2[4]) - sol.gamma * np.log(rho / self.q2[0])
        self.s = (rho * s).mean(2) / self.q2[0]
        self.flux = (rho * s * (self.q[..., 1] + self.u2)).mean(2) / self.q2[0] / self.u2
        if not keep:
            del self.q
            np.savez(path, bins=bins, **{v: getattr(self, v) for v in self.MEASURED})

    def load(self, d):
        for v in self.MEASURED:
            setattr(self, v, d[v].item() if d[v].ndim == 0 else d[v])

    def left(self, rundir, bins, want):
        """The cache of a run whose snapshots are gone: the one with these
        bins, whatever the number and date of its files (the last two), of
        most files. It must hold all the run wrote"""
        same = [d for d in map(np.load, sorted(glob.glob(os.path.join(rundir, 'shocklets_*.npz'))))
                if np.array_equal(d['bins'][:-2], bins[:-2], equal_nan=True)]
        if not same:
            raise SystemExit(f'{self.name} has no snapshots, and no shocklets_*.npz with these bins')
        d = max(same, key=lambda d: d['bins'][-2])
        if d['bins'][-2] < want:
            raise SystemExit(f'{self.name} has no snapshots, and its shocklets_*.npz holds only {d["bins"][-2]:.0f} of {want}')
        return d

    def waveform(self, j):
        w = (self.q[j] - self.q2) @ self.L
        return w, slope(w, self.dx, self.dy, self.n)

    def column(self, j, xn):
        return int(np.argmin(np.abs(self.x - self.xs[j] - xn)))

    def trapped(self):
        nt, nx = len(self.t), len(XN)
        self.A = np.zeros((nt, nx, 13), dtype=complex)
        self.G, self.width, self.jump, self.phase = (np.full((nt, nx), np.nan) for _ in range(4))
        self.heat = np.zeros((nt, len(EDGES) - 1))
        kt, inter = self.inter.kt, self.inter
        for j, t in enumerate(self.t):
            if t <= 0:
                continue
            w, dn = self.waveform(j)
            for i, a in enumerate(XN):
                c = self.column(j, a)
                self.A[j, i] = 2 * np.fft.rfft(w[c])[:13] / self.y.size
                self.G[j, i] = -dn[c].min() / (self.kn * abs(self.A[j, i, 1]))
                self.width[j, i], self.jump[j, i], m = front(w[c], dn[c], self.dx)
                self.phase[j, i] = math.degrees((kt[0] * (self.y[m] + inter.V[1] * t)
                                                 - inter.omega_n * t) % (2 * math.pi))
            for i, a in enumerate(0.5 * (EDGES[1:] + EDGES[:-1])):
                c = self.column(j, a)
                wd, ju, _ = front(w[c], dn[c], self.dx)
                self.heat[j, i] = self.ds3 * ju**3 * self.om / (2 * math.pi) if wd < SHARP else 0.0
        a = np.abs(self.A[..., 1])
        self.sigma = np.vstack([np.zeros(nx), np.cumsum(
            0.5 * (a[1:] + a[:-1]) * np.diff(self.t)[:, None], axis=0)]) / (h.EPS_TRANS * self.tb)

    def incident(self, j, lo=0.03, hi=0.06):
        """(G, 1/(1 - sigma)) of the incident wave lo to hi ahead of the shock"""
        w0, sol = self.wave, self.sol
        lv = h.left_eigvec(sol.upstream(), sol.gamma, w0.kvec, w0.omega, w0.dq).real
        w = (self.q[j] - sol.upstream()) @ lv
        kn = np.linalg.norm(w0.kvec)
        g = slope(w, self.dx, self.dy, w0.kvec[:2] / kn)
        sel = (self.x < self.xs[j] - lo) & (self.x > self.xs[j] - hi)
        a = 2 * np.abs(np.fft.rfft(w[sel], axis=1)[:, 1]) / self.y.size
        s = h.age(self.inter, self.x[sel].mean(), self.t[j]) \
            / h.breaking_time(sol.upstream(), sol.gamma, w0.kvec, w0.dq, w0.omega)
        return np.mean(np.abs(g[sel]).max(1) / (kn * a)), 1 / (1 - s)

    def budget(self, planar=None, later=False):
        """(t, measured, predicted) entropy dissipated between the first bin
        of EDGES and each later one, per mass; the planar run's entropy, at
        the same distance from the wall, taken out: at the same time, or with
        later from its next snapshot (that entropy rests in the plasma)"""
        C = len(EDGES) - 1
        out = []
        for j, t in enumerate(self.t):
            if t < 0.09:
                continue
            s, f = self.s[j].copy(), self.flux[j].copy()
            if planar is not None:
                b = min(int(np.searchsorted(planar.t, t - 1e-6)), len(planar.t) - 1) if later else \
                    int(np.argmin(np.abs(planar.t - t)))
                if not later and abs(planar.t[b] - t) > 1e-6:
                    continue
                m = min(self.x.size, planar.x.size)
                s[-m:] -= planar.s[b][-m:]
                f[-m:] -= planar.s[b][-m:]
            else:
                lab = self.xs[0] - self.x
                for lo, hi in START_UP:
                    s[(lab > lo) & (lab < hi)] = np.nan
                f[np.isnan(s)] = np.nan
            xn, row = self.x - self.xs[j], np.full((2, C), np.nan)
            for i in range(C):
                sel = (xn >= EDGES[i]) & (xn < EDGES[i + 1])
                if np.isfinite(s[sel]).sum() > 0.6 * (EDGES[1] - EDGES[0]) / self.dx:
                    row[:, i] = np.nanmean(s[sel]), np.nanmean(f[sel])
            out.append((t, row[0], row[1], self.heat[j]))
        t = np.array([o[0] for o in out])
        s, f, q = (np.array([o[i] for o in out]) for i in (1, 2, 3))
        step = EDGES[1] - EDGES[0]

        def cum(a):
            return np.cumsum(np.c_[0 * t, 0.5 * (a[:, 1:] + a[:, :-1])], axis=1) * step / self.u2
        return t, f - f[:, :1] + cum(np.gradient(s, t, axis=0)), cum(q)

    def damping(self, j, i):
        """amplitude damping rate at XN[i] from the shocks' heating there:
        half of p/(gamma - 1) ds/dt over the wave's energy density"""
        r, q2 = self.r, self.q2
        e = 0.25 * (q2[0] * r[1:4] @ r[1:4] + r[5:8] @ r[5:8] + r[4]**2 / (self.sol.gamma * q2[4])) \
            * np.sum(np.abs(self.A[j, i, 1:])**2)
        ds = self.ds3 * self.jump[j, i]**3 * self.om / (2 * math.pi)
        return 0.5 * q2[4] / (self.sol.gamma - 1) * ds / e


# ---------------------------------------------------------------------------
# the report
# ---------------------------------------------------------------------------

def row(values, fmt):
    return ' '.join(format(v, fmt) for v in values)


def first(t, y, level):
    """when y(t) last falls through level for good, interpolated"""
    above = np.nonzero(~(y < level))[0]
    j = above[-1]
    return np.nan if j + 1 >= len(t) else np.interp(level, [y[j + 1], y[j]], [t[j + 1], t[j]])


def part(fine, coarse, i, level=1.5):
    """when the gradient at 128 cells has grown to level times that at 64"""
    t = fine.t[fine.t > 0.19]
    ratio = np.interp(t, fine.t, fine.G[:, i]) / np.interp(t, coarse.t, coarse.G[:, i])
    return first(t, -ratio, -level)


def report(fine, coarse, scan, planar, fine_scan=()):
    out = [f'The trapped wave\'s shocks (shocklets.py), {datetime.datetime.now():%Y-%m-%d %H:%M}', '',
           f'eps = 0.01 at theta_c, 128 against 64 cells per wavelength; columns: x_N = {row(XN, ".4f")}',
           '', '1. steepest gradient over k |A_tr|: 128 cells | 64 cells | 1/(1 - sigma) at 128 (- past sigma = 1)']
    ts = [t for t in fine.t if 0.09 < t < 1.01 and (t < 0.62 or abs(t / 0.1 - round(t / 0.1)) < 1e-6)]
    at = lambda r, t: int(np.argmin(np.abs(r.t - t)))       # noqa: E731
    for t in ts:
        s = fine.sigma[at(fine, t)]
        out.append(f'   t = {t:.2f}  {row(fine.G[at(fine, t)], "5.2f")} | {row(coarse.G[at(coarse, t)], "5.2f")} | '
                   + ' '.join(f'{1 / (1 - v):5.2f}' if v < 1 else '    -' for v in s))
    cols = range(len(XN))
    out += [f'   when: sigma = 1                          {row([np.interp(1, fine.sigma[:, i], fine.t) for i in cols], "5.2f")}',
            f'         128 cells 1.5 times as steep as 64  {row([part(fine, coarse, i) for i in cols], "5.2f")}',
            f'         thinner than {SHARP} cells at 128        '
            f'{row([first(fine.t[1:], fine.width[1:, i], SHARP) for i in cols], "5.2f")}',
            '   the incident wave ahead of the shock at 128 cells, G and 1/(1 - sigma): '
            + ', '.join('t = {:.1f}: {:.2f}, {:.2f}'.format(t, *fine.incident(at(fine, t))) for t in (0.2, 0.3, 0.4, 0.5)),
            '', '2. the front: width in cells, 128 | 64; jump per eps, 128 | 64; its phase along the shock (deg), 128']
    for t in ts:
        a, b = at(fine, t), at(coarse, t)
        out.append(f'   t = {t:.2f}  {row(fine.width[a], "5.1f")} | {row(coarse.width[b], "5.1f")}   '
                   f'{row(fine.jump[a] / fine.eps, "4.2f")} | {row(coarse.jump[b] / coarse.eps, "4.2f")}   '
                   f'{row(fine.phase[a], "4.0f")}')
    out += ['', '3. harmonics at 128 cells: |A_2/A_1|, |A_3/A_1| (sawtooth: 0.5, 0.333), arg(A_2/A_1^2), '
            'arg(A_3/A_1^3) (simple wave: -90, 180)']
    for t in ts:
        A = fine.A[at(fine, t)]
        p3 = np.degrees(np.angle(A[:, 3] / A[:, 1]**3)) % 360
        out.append(f'   t = {t:.2f}  {row(np.abs(A[:, 2] / A[:, 1]), "5.3f")}   {row(np.abs(A[:, 3] / A[:, 1]), "5.3f")}   '
                   f'{row(np.degrees(np.angle(A[:, 2] / A[:, 1]**2)), "5.0f")}   {row(p3, "4.0f")}')
    i = 2
    out.append(f'   n |A_n/A_1| at x_N = {XN[i]}, n = 2 to 12, 128 cells (sawtooth: 1), and 64 cells at t = 0.6')
    for r, t in ((fine, 0.2), (fine, 0.3), (fine, 0.4), (fine, 0.5), (fine, 0.6), (fine, 0.8), (coarse, 0.6)):
        A = np.abs(r.A[at(r, t), i])
        out.append(f'      t = {t:.1f}  {row(np.arange(2, 13) * A[2:] / A[1], "5.2f")}' + ('   (64)' if r is coarse else ''))
    C = 0.5 * (EDGES[1:] + EDGES[:-1])
    out += ['', f'4. mean entropy dissipated between x_N = {C[0]:.2f} and x_N, per mass, 1e-5 (eps/0.01)^2: '
            'measured, its standard error over the snapshots, and that of one exact shock of the measured jump '
            f'per period (ds = {fine.ds3:.3f} jump^3); x_N = {row(C[1:], ".2f")}']
    late = ((0.2, 0.6), (0.6, 1.0), (1.0, 1.5), (1.5, 2.0), (2.0, 2.5), (2.5, 3.01))
    for r, pl, eps in ((fine, None, EPOCHS), (coarse, planar, EPOCHS), (scan[0], planar, ((0.1, 0.3), (0.45, 0.61))),
                       *((f, None, [e for e in late if e[0] < f.t[-1]]) for f in fine_scan if f.eps > 0.0009)):
        t, m, p = r.budget(pl)
        c = 1e5 / (r.eps / 0.01)**2
        out.append(f'   {r.name}')
        for a, b in eps:
            sel = (t > a - 1e-6) & (t < b)
            n = np.isfinite(m[sel]).sum(0)
            with np.errstate(invalid='ignore'):
                err = np.where(n > 1, np.nanstd(m[sel], axis=0) / np.sqrt(np.maximum(n, 1)), np.nan)
            out += [f'      t = {a:.2f}-{b:.2f}  measured  {row(c * np.nanmean(m[sel], axis=0)[1:], "6.2f")}',
                    f'                     +-        {row(c * err[1:], "6.2f")}',
                    f'                     predicted {row(c * p[sel].mean(0)[1:], "6.2f")}']
    j = [at(fine, t) for t in (0.1, 0.2, 0.3, 0.5, 0.8, 1.0)]
    near = [np.nanmean(fine.s[a][(fine.x - fine.xs[a] > 0.02) & (fine.x - fine.xs[a] < 0.06)]) for a in j]
    out += ['   mean entropy itself 0.02 to 0.06 behind the shock at 128 cells, 1e-5, t = 0.1, 0.2, 0.3, 0.5, 0.8, 1: '
            + row(np.array(near) * 1e5, '.1f'),
            '   damping rate of the wave from that heating, per unit time, at 128 cells:']
    for t in (0.5, 0.6, 0.8, 1.0):
        out.append(f'      t = {t:.1f}  {row([fine.damping(at(fine, t), i) for i in range(len(XN))], "5.2f")}')
    out += ['', '5. the amplitude scan (64 cells), at x_N = 0.04: sigma = 1 at; over the last three snapshots '
            'the width (cells; a sine: 18) and the jump per eps; the last time']
    for r in scan:
        s1 = np.interp(1, r.sigma[:, i], r.t) if r.sigma[-1, i] > 1 else np.nan
        out.append(f'   eps = {r.eps:<7g} {s1:5.2f}   '
                   f'{r.width[-3:, i].mean():5.1f} {r.jump[-3:, i].mean() / r.eps:5.2f}   {r.t[-1]:.2f}')
    if fine_scan:
        coarse_of = {r.name: r for r in scan}
        out += ['', f'6. the amplitude scan at 128 and 256 cells; columns x_N = {row(XN, ".4f")}: sigma = 1 at; the '
                'narrowest front, its width in cells (a sine: 36 at 128 cells, 72 at 256) as a mean over 0.1 in t, and '
                'from when; over the last three snapshots the width and the jump per eps. The same at 64 cells (a sine: '
                '18) below, where there is a run']
        for f in fine_scan:
            c = coarse_of.get(SCAN_FINE[f.name])
            for lab, r in ((f'{round(0.1 / f.dx):3d}', f), (' 64', c)):
                if r is None:
                    continue
                s1 = [np.interp(1, r.sigma[:, k], r.t) if r.sigma[-1, k] > 1 else np.nan for k in range(len(XN))]
                w = window_mean(r.t, r.width)
                w[r.t < 0.199] = np.nan
                k = np.nanargmin(w, axis=0)
                out += [f'   eps = {r.eps:<7g} {lab}: sigma = 1   {row(s1, "5.2f")}',
                        f'                   narrowest  {row(w[k, range(len(XN))], "5.1f")}',
                        f'                   at t =     {row(r.t[k], "5.2f")}',
                        f'                   last       {row(r.width[-3:].mean(0), "5.1f")}',
                        f'                   jump/eps   {row(r.jump[-3:].mean(0) / r.eps, "5.2f")}']
    return '\n'.join(out)


def window_mean(t, v, win=0.1):
    """mean of v (nt, nx) over [t, t + win] for every t, NaN past the end"""
    out = np.full(v.shape, np.nan)
    for j in range(t.size):
        if t[j] + win <= t[-1] + 1e-9:
            out[j] = np.nanmean(v[(t > t[j] - 1e-9) & (t < t[j] + win - 1e-9)], axis=0)
    return out


# ---------------------------------------------------------------------------
# the figures
# ---------------------------------------------------------------------------

INK, INK2, GRID, BLUE, ORANGE = h.INK, h.INK2, h.GRID, '#257de0', '#f47230'


def maps(r, path, times=(0.2, 0.3, 0.4, 0.5, 0.6), depth=0.16):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, len(times), figsize=(14.5, 7.4), sharex=True, sharey=True,
                             layout='constrained')
    dvn = abs(r.n @ r.r[1:3])
    for c, t in enumerate(times):
        j = int(np.argmin(np.abs(r.t - t)))
        q = r.q[j]
        div = slope(q[..., 1], r.dx, r.dy, (1, 0)) + slope(q[..., 2], r.dx, r.dy, (0, 1))
        rho = slope(q[..., 0], r.dx, r.dy, r.n)
        xn = r.x - r.xs[j]
        sel = (xn > 5 * r.dx) & (xn < depth)
        # y along the shock, moving with the wave, so a co-moving front stays put
        move = (r.inter.V[1] - r.inter.omega_n / r.inter.kt[0]) * t
        ny, per = r.y.size, r.y.size * r.dy
        roll = int(round(move / r.dy)) % ny
        for k, (f, unit) in enumerate(((-div, dvn), (-rho, abs(r.r[0])))):
            f = np.roll((f - f.mean(1, keepdims=True))[sel], roll, axis=1) / (unit * r.kn * r.eps)
            im = axes[k, c].imshow(np.tile(f, (1, 2)).T, origin='lower', aspect='equal', cmap='RdBu_r',
                                   vmin=-12, vmax=12, interpolation='nearest',
                                   extent=(xn[sel][0], xn[sel][-1], 0, 2))
            axes[k, c].set_aspect((xn[sel][-1] - xn[sel][0]) / 2 * (2 * per / (xn[sel][-1] - xn[sel][0])))
            axes[k, c].tick_params(colors=INK2, labelsize=8)
        axes[0, c].set_title(f't = {t:.1f}', fontsize=10, color=INK, loc='left')
        axes[1, c].set_xlabel('x_N behind the shock', fontsize=9, color=INK)
    axes[0, 0].set_ylabel('compression −∇·v\ny along the shock (periods)', fontsize=9, color=INK)
    axes[1, 0].set_ylabel('density gradient −k̂·∇ρ\ny along the shock (periods)', fontsize=9, color=INK)
    cb = fig.colorbar(im, ax=axes, shrink=0.6, pad=0.01)
    cb.set_label('over that of a sine of amplitude ε (mean along y removed)', fontsize=9, color=INK)
    cb.ax.tick_params(colors=INK2, labelsize=8)
    fig.suptitle('The trapped wave breaking behind the shock, θ_c, ε = 0.01, 128 cells/λ (frame moving with the '
                 'wave along the shock; two periods)', fontsize=11, color=INK, x=0.01, ha='left')
    fig.savefig(path, dpi=110)
    plt.close(fig)


def curves(fine, coarse, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 3, figsize=(14.5, 8.4), layout='constrained')
    i = 2
    two = ((fine, BLUE, '128 cells/λ'), (coarse, ORANGE, '64 cells/λ'))
    at = lambda r, t: int(np.argmin(np.abs(r.t - t)))       # noqa: E731
    shades = ['#9cc5f3', '#257de0', '#0d3f7a']

    ax = axes[0, 0]
    for t, col in zip((0.2, 0.4, 0.6), shades):
        j = at(fine, t)
        w, dn = fine.waveform(j)
        c = fine.column(j, XN[i])
        m, ny = int(np.argmin(dn[c])), fine.y.size
        ax.plot(np.arange(ny) / ny - 0.5, np.roll(w[c] - w[c].mean(), ny // 2 - m) / fine.eps, color=col, lw=2,
                label=f't = {t:.1f}')
    ax.set_title(f'waveform at x_N = {XN[i]}, 128 cells/λ', loc='left', fontsize=10)
    ax.set_xlabel('phase from the front (periods)')
    ax.set_ylabel('w / ε')

    ax = axes[0, 1]
    for r, col, lab in two:
        ax.plot(r.t[2:], r.G[2:, i], 'o-', color=col, lw=2, ms=4, label=lab)
    s, tt = fine.sigma[:, i], np.linspace(0.1, 1, 400)
    g = 1 / (1 - np.minimum(np.interp(tt, fine.t, s), 0.999))
    ax.plot(tt[g < 13], g[g < 13], color=INK, lw=1.2, ls='--', label='1/(1 − σ)')
    ax.set(ylim=(0, 12), xlim=(0, 1))
    ax.set_title(f'steepest gradient over k|A_tr|, x_N = {XN[i]}', loc='left', fontsize=10)
    ax.set_xlabel('t')

    ax = axes[0, 2]
    for r, col, lab in two:
        ax.plot(r.t[2:], r.width[2:, i], 'o-', color=col, lw=2, ms=4, label=lab)
    ax.axhline(5, color=INK2, lw=0.8, ls=':')
    ax.set(yscale='log', ylim=(3, 60), xlim=(0, 1), yticks=[3, 5, 10, 20, 40], yticklabels=['3', '5', '10', '20', '40'])
    ax.minorticks_off()
    ax.set_title(f'width of the front in cells, x_N = {XN[i]}', loc='left', fontsize=10)
    ax.set_xlabel('t')

    ax = axes[1, 0]
    n = np.arange(1, 13)
    for t, col in zip((0.2, 0.4, 0.6), shades):
        A = np.abs(fine.A[at(fine, t), i])
        ax.loglog(n, A[1:] / A[1], 'o-', color=col, lw=2, ms=4, label=f't = {t:.1f}')
    ax.loglog(n, 1 / n, color=INK, lw=1.2, ls='--', label='sawtooth, 1/n')
    ax.set(ylim=(1e-4, 1.5), xticks=[1, 2, 3, 4, 6, 8, 12], xticklabels=['1', '2', '3', '4', '6', '8', '12'])
    ax.minorticks_off()
    ax.set_title(f'harmonics |A_n/A_1| at x_N = {XN[i]}, 128 cells/λ', loc='left', fontsize=10)
    ax.set_xlabel('n')

    ax = axes[1, 1]
    A = fine.A[2:, i]
    ax.plot(fine.t[2:], np.degrees(np.angle(A[:, 2] / A[:, 1]**2)), 'o-', color=BLUE, lw=2, ms=4, label='arg(A₂/A₁²)')
    ax.plot(fine.t[2:], np.degrees(np.angle(A[:, 3] / A[:, 1]**3)) % 360 - 360, 'o-', color=ORANGE, lw=2, ms=4,
            label='arg(A₃/A₁³)')
    for v in (-90, -180):
        ax.axhline(v, color=INK, lw=1.2, ls='--', label='simple wave' if v == -90 else None)
    ax.set(ylim=(-270, 0), xlim=(0, 1), yticks=[-270, -180, -90, 0])
    ax.set_title(f'harmonic phases at x_N = {XN[i]}, 128 cells/λ (deg)', loc='left', fontsize=10)
    ax.set_xlabel('t')

    ax = axes[1, 2]
    C = 0.5 * (EDGES[1:] + EDGES[:-1])
    t, m, p = fine.budget()
    for (a, b), col, lab in ((EPOCHS[0], ORANGE, 'before breaking'), (EPOCHS[3], BLUE, 'after')):
        sel = (t > a - 1e-6) & (t < b)
        use = np.isfinite(m[sel]).sum(0) == sel.sum()
        mm, e = np.nanmean(m[sel], 0), np.nanstd(m[sel], 0) / math.sqrt(sel.sum())
        use[0] = False
        ax.errorbar(C[use], 1e5 * mm[use], 1e5 * e[use], fmt='o', color=col, ms=5, lw=1.2,
                    label=f'run, t = {a:.2f}–{min(b, 1):.2f} ({lab})')
        ax.plot(C, 1e5 * p[sel].mean(0), color=col, lw=1.6, ls='--')
    ax.plot([], [], color=INK2, lw=1.6, ls='--', label='exact shocks of the measured jumps')
    ax.set(xlim=(0.02, 0.24), ylim=(-1.2, 4))
    ax.set_title(f'mean entropy made between x_N = {C[0]:.2f} and x_N, 10⁻⁵', loc='left', fontsize=10)
    ax.set_xlabel('x_N')

    for ax in axes.flat:
        ax.grid(color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        for side in ('top', 'right'):
            ax.spines[side].set_visible(False)
        ax.tick_params(colors=INK2, labelsize=8)
        ax.legend(frameon=False, fontsize=8.5)
    fig.suptitle('The trapped wave\'s shocks at θ_c, ε = 0.01', fontsize=12, color=INK, x=0.01, ha='left')
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main():
    fine = Run(FINE)
    scan = [Run(n, keep=False) for n in SCAN]
    coarse, planar = scan[SCAN.index(COARSE)], scan[SCAN.index(PLANAR)]
    fine_scan = [Run(n, keep=False) for n in SCAN_FINE if os.path.exists(os.path.join(OUTDIR, n))]
    text = report(fine, coarse, scan, planar, fine_scan)
    print(text)
    with open(os.path.join(OUTDIR, 'shocklets.txt'), 'w') as f:
        f.write(text + '\n')
    maps(fine, os.path.join(OUTDIR, 'shocklets_maps.png'))
    curves(fine, coarse, os.path.join(OUTDIR, 'shocklets.png'))


if __name__ == '__main__':
    main()
