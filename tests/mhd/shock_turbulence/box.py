"""The ripple of the front that turbulence in space makes (strong3d and the like, make_runs.py), per line (k_y, k_z) =
2 pi (m_y, m_z)/L of the box: fronts.py, which has the method, with all directions along the front. What differs:

  - the front sends out six waves on every line, not four, and all of them are read behind it;
  - the error of a captured front depends on the azimuth of the waves that run along it: its answer is as if 1/zeta_hat,
    zeta_hat the transform of its free ripple, were off by C k_t^2 dx u2, with C(azimuth) = c0 + c1 cos + c2 cos 2
    (FRONT; even, as the shock is symmetric in z);
  - a line holds k_t and -k_t, waves both ways, and the tables are over rings of |m| and over the angle between k_t and y.

    python box.py [RUN ...] > box.txt     # default: strong3d. A folder, or a run in OUTDIR; 2 minutes each on 6 cores
    python box.py --fit RUN ...           # c0, c1, c2 as those runs have them, on their lines with FINE cells per wavelength
    python box.py RUN --against WEAK      # line by line against the same waves on the same cells at a small amplitude

prints per run what arrives D cells ahead of the front, how steep it is in the snapshots, and the ripple against the linear
theory for it, and draws <run>.png. With --against, what the amplitude does to each line (against), with <run>_against.png; with
--expect FILE, next to the numbers for the lines in that file.
"""

import argparse
import functools
import glob
import math
import multiprocessing
import os
import re

import numpy as np

import fronts as F
from fronts import em, sw
from inflow import pw, scales, waves_of

D, CLEAR = F.D, F.CLEAR         # cells ahead of the front where what arrives is read, and behind it from where the waves are
WINDOW, CELLS = 0.35, 8         # over how many wavelengths along the front, and over how many cells at least
BAND = 600.0                    # frequencies kept: below that at which a captured front flutters
SPAN, WINDOWS = F.SPAN, F.WINDOWS
FRONT = -0.328 - 0.137j, -0.016 - 0.052j, 0j        # c0, c1 and c2: from the run half, along +-y, with c2 = 0, as strong3d_n16 has it
FINE = 30                       # cells per wavelength along the front that a line has at least, for the fit of these
GRID = 64                       # points along y and z
RINGS = np.arange(1, 9)         # |m| to the nearest whole number
SECTORS = (0, 30), (30, 60), (60, 90)
BLUE, ORANGE, INK, SOFT = '#257de0', '#f47230', '#191919', '#666666'


class Record(F.Record):
    """The record of a run that may have been stopped and resumed: of records at the same time the last ones"""

    def __init__(self, rundir, par, sol):
        super().__init__(rundir, par, sol)
        last = np.append(np.minimum.accumulate(self.t[::-1])[::-1][1:], np.inf)
        keep = self.t < last - 1e-9
        if not keep.all():
            self.t, self.f, self.xn = self.t[keep], self.f[keep], self.xn[keep]


class Line(F.Line):
    """The waves on the lines m and -m, m = (m_y, m_z), of an inflow, as F.Line"""

    def __init__(self, waves, sol, m, ly):
        lines, m = np.round(waves.k[:, 1:] * ly).astype(int), np.asarray(m)
        i = np.nonzero(np.all(lines == m, axis=1) | np.all(lines == -m, axis=1))[0]
        k = 2 * math.pi * waves.k[i]
        om = waves.omega[i] + k @ np.asarray(sol.V)
        a = waves.dq[i] * np.exp(1j * (np.radians(waves.phase[i]) + k[:, 0] * sol.x_start))[:, None]
        back = np.any(lines[i] != m, axis=1)
        self.kx, self.om = np.where(back, -k[:, 0], k[:, 0]), np.where(back, -om, om)
        self.dq = np.where(back[:, None], a.conj(), a)
        self.kn = np.linalg.norm(waves.k[i], axis=1)            # |k|/2 pi


class Theory(F.Theory):
    """F.Theory for any k_t, with the error of a captured front per azimuth"""

    def free(self, om):
        """The transform of the ripple of a front that is displaced by exp(i k_t.y) at t = 0 (shock_waves.FreeRipple, which
        has k_z = 0): the field behind it is bent by [[B_y]] (i k_y, k_y^2/k, k_y k_z/k) exp(-k x_N)"""
        r, (ky, kz), sol = self.resp, self.front.kt, self.front.sol
        k, bent = math.hypot(ky, kz), np.zeros((len(om), 8), dtype=complex)
        bent[:, 5:8] = r.dbt[0] * np.array([1j * ky, ky**2 / k, ky * kz / k]) / (-1j * (om - 1j * k * sol.u2 - ky * sol.vy2))[:, None]
        return r.solve(om, r.rows(-r.dU - bent @ r.j2.T, -bent[:, 5]))[2]

    def parts(self, q):
        """For the field q (frequencies, 8) at the front the transforms of its displacement and of its free ripple, the
        latter times k_t^2 u2, and the share of the waves towards +k_t: what captured makes a ripple of"""
        om, k, u2 = self.spec.om + 1j * self.nu, math.hypot(*self.front.kt), self.front.sol.u2
        return self.solve(om, q)[2], self.free(om) * k**2 * u2, 0.5 * (1 + np.tanh(om.real / (em.WIDTH * k * u2)))


def off(c, azimuth):
    """C for waves towards the azimuth (radians)"""
    return c[0] + c[1] * np.cos(azimuth) + c[2] * np.cos(2 * azimuth)


def captured(spec, parts, kt, dx, c=FRONT):
    """The displacement (t) of a front that is captured on cells of dx"""
    z, free, up = parts
    a = math.atan2(kt[1], kt[0])
    return spec.back(z / (1 + dx * (off(c, a) * up + np.conj(off(c, a + math.pi)) * (1 - up)) * free))


def behind(front, x, y, spec, b):
    """The waves behind the front from the transforms y (frequencies, x, 8) of the field at the distances x, by the six modes
    of the dispersion relation with amplitudes that may change linearly with the distance: the transforms of their density at
    the front and of its integral from there to b"""
    k, scale = math.hypot(*front.kt), pw.scales(front.sol)
    kx, r = sw.Response(front).modes(spec.om)
    a = np.exp(1j * kx[:, None, :] * x[:, None])[:, :, None, :] * np.swapaxes(r / scale, 1, 2)[:, None]
    a = np.concatenate([a, a * (x * k)[:, None, None]], axis=-1).reshape(len(kx), -1, 12)
    size = np.linalg.norm(a, axis=1)
    q, tri = np.linalg.qr(a / size[:, None])
    amp = np.linalg.solve(tri, np.swapaxes(q, 1, 2).conj() @ (y / scale).reshape(len(kx), -1, 1))[..., 0] / size
    amp = amp.reshape(-1, 2, 6) * r[:, None, :, 0]
    e = np.exp(1j * kx * b)
    return (np.sum(amp[:, 0], axis=1),
            np.sum(amp[:, 0] * (e - 1) / (1j * kx) + amp[:, 1] * k * (b * e / (1j * kx) + (e - 1) / kx**2), axis=1))


@functools.cache
def load(rundir):
    par, sol, waves = waves_of(rundir)
    return par, sol, waves, Record(rundir, par, sol)


def times(rec, par):
    """The even times that the records are taken to, and the frequencies"""
    dt = float(par['usr_list']['front_dt'])
    nt = int(rec.t[-1] / dt + 1e-6) + 1
    return np.arange(nt) * dt, em.Spectrum(np.arange(nt + int(round(F.LONGER / dt))) * dt, BAND)


def damping(n, dx):
    """The scheme's damping of a fast wave behind the front with |k_t|/2 pi = n"""
    return F.DAMP * (n / F.DAMP_OF)**F.POWER * (dx * 640)**(F.POWER - 1)


def read(args):
    """Of the line m of a run: the transforms of its mass deficit over rho2 - rho1, less what the waves have of it, and of the
    density just ahead of the front and behind it, likewise; Theory.parts for what arrives; the displacement for the waves as
    they start; and what arrives, of the plasma and of those waves, D cells ahead of the front at the times of the record"""
    rundir, m = args
    par, sol, waves, rec = load(rundir)
    ly = float(par['meshlist']['xprobmax2'])
    kt, n = 2 * math.pi * np.array(m) / ly, math.hypot(*m) / ly
    t, spec = times(rec, par)
    dt, dx, d, b, jump = t[1], rec.dx, D * rec.dx, CLEAR * rec.dx, sol.rho2 - sol.rho1
    line, q = Line(waves, sol, m, ly), rec.component(kt)
    th = Theory(sol, kt, spec, damping(n, dx))
    reach = min(max(WINDOW / n, (CLEAR + CELLS) * dx), (rec.xn.shape[1] - rec.nup - 2) * dx)
    x = b + np.arange(int((reach - b) / dx + 1e-6)) * dx
    # the field ahead of the front, the mass deficit around it and the field behind it, one after the other
    cum = rec.at(-np.cumsum(q[..., 0], axis=1) * dx, np.array([b, -d]) - 0.5 * dx)
    ahead = rec.at(q, np.array([-d]))[:, 0]
    y = np.concatenate([ahead, (cum[:, :1] - cum[:, 1:]) / d, rec.at(q, x).reshape(len(rec.t), -1)], axis=1)
    y = spec(F.go_on(em.resample(rec.t, y, t), dt))
    at = th.carry(y[:, :8], d, line)
    arrives = at(0.0)
    strip = 0.5 * d * sum(w * at(0.5 * d * (s - 1))[:, 0] for s, w in zip(*np.polynomial.legendre.leggauss(8)))
    rho, part = behind(th.front, x, y[:, 9:].reshape(len(y), len(x), 8), spec, b)
    parts, th.nu = th.parts(arrives), 0.0
    return dict(deficit=spec.back((d * y[:, 8] + strip + part) / jump)[:len(t)], ahead=spec.back(arrives[:, 0])[:len(t)] / jump,
                after=spec.back(rho)[:len(t)] / jump, parts=parts,
                on=th.ripple((1j / (spec.om[:, None] - line.om)) @ line.dq)[:len(t)],
                came=ahead, sent=line.field(np.array([-d]), rec.t)[:, 0])


def plane(m, c):
    """The real field (GRID, GRID, ...) whose lines m have the amplitudes c (lines, ...)"""
    f = np.zeros((GRID, GRID, *c.shape[1:]), dtype=complex)
    f[m[:, 0] % GRID, m[:, 1] % GRID] = c
    return np.fft.ifft2(f, axes=(0, 1)).real * GRID**2


class Box:
    """The front of a run in space: at the even times t, per line of m the measured displacement z, that of the linear theory
    for what arrives lin, that of a captured front cap, and on of the waves as they start"""

    def __init__(self, rundir, pool):
        self.rundir = rundir
        self.par, self.sol, self.waves, self.rec = load(rundir)
        self.name, self.ly = self.par['filelist']['base_filename'], float(self.par['meshlist']['xprobmax2'])
        self.amp = math.sqrt(np.sum(self.waves.amp**2) / 2)
        m = np.round(self.rec.k * self.ly / (2 * math.pi)).astype(int)
        m[(m[:, 0] < 0) | ((m[:, 0] == 0) & (m[:, 1] < 0))] *= -1
        self.m = m[np.lexsort((m[:, 1], m[:, 0], np.round(np.hypot(*m.T), 6)))]
        self.n, self.kt = np.hypot(*self.m.T), 2 * math.pi * self.m / self.ly
        self.k = np.hypot(*self.kt.T)
        self.t, self.spec = times(self.rec, self.par)
        self.angle = np.degrees(np.arctan2(np.abs(m := self.m)[:, 1], np.abs(m[:, 0])))       # between k_t and y
        out = pool.map(read, [(rundir, tuple(int(v) for v in m)) for m in self.m], chunksize=1)
        self.parts = [o['parts'] for o in out]
        deficit, ahead, after, self.on, self.came, self.sent = (np.array([o[key] for o in out]) for key in ('deficit', 'ahead', 'after', 'on', 'came', 'sent'))
        # the deficit of a front displaced by zeta where the waves change its jump is zeta times that jump
        zeta = plane(self.m, deficit) / (1 + plane(self.m, after) - plane(self.m, ahead))
        self.z = 2 * np.fft.fft2(zeta, axes=(0, 1))[self.m[:, 0], self.m[:, 1]] / GRID**2
        self.lin, self.cap = self.captured((0, 0, 0)), self.captured(FRONT)

    def captured(self, c, lines=None):
        lines = range(len(self.m)) if lines is None else lines
        return np.array([captured(self.spec, self.parts[i], self.kt[i], self.rec.dx, c) for i in lines])[:, :len(self.t)]

    def slope(self, c, span=SPAN):
        """The rms over span of k_t |c| of a displacement c (lines, t), over the rms amplitude of the waves"""
        return self.k * F.size(self.t, c, span) / self.amp


def fit(boxes, span=(0.2, 1.1), steps=3):
    """c0, c1 and c2 of the captured front that the measured displacements of the boxes ask for: least squares in k_t zeta over
    the rms amplitude, over the lines with FINE cells per wavelength or more and the times in span"""
    v = np.zeros(6)
    use = [(np.nonzero(b.n * FINE * b.rec.dx <= b.ly)[0], (b.t >= span[0] - 1e-9) & (b.t <= span[1] + 1e-9)) for b in boxes]
    part = lambda b, z, i, on: (b.k[i, None] / b.amp * z[:, on]).ravel()                                    # noqa: E731
    row = lambda v: np.concatenate([part(b, b.captured(v[:3] + 1j * v[3:], i), i, on) for b, (i, on) in zip(boxes, use)])   # noqa: E731
    y = np.concatenate([part(b, b.z[i], i, on) for b, (i, on) in zip(boxes, use)])
    for _ in range(steps):
        r = row(v)
        a = np.stack([(row(v + 0.01 * e) - r) / 0.01 for e in np.eye(6)], axis=1)
        a, r = np.concatenate([a.real, a.imag]), np.concatenate([(y - r).real, (y - r).imag])
        v = v + np.linalg.lstsq(a, r, rcond=None)[0]
    return v[:3] + 1j * v[3:]


def snapshots(b):
    """Per snapshot its time, the largest compression -div v D cells ahead of the front, over the plane, of the plasma and of
    the waves as they start, and the rms of the two, by central differences of fourth order on the cells"""
    out = []
    diff = np.array([1, -8, 0, 8, -1]) / 12
    for name in sorted(glob.glob(os.path.join(b.rundir, f'{b.name}_snap[0-9]*.dat'))):
        x, y, z, t, v = near_front(name, b)
        if not len(x):
            continue
        exact = b.waves.on_grid(x, y, z, t)[..., 1:4]
        div = [-sum(np.tensordot(diff, a[..., 0], axes=1) if i == 0 else sum(w * np.roll(a[2, ..., i], 2 - j, axis=i - 1) for j, w in enumerate(diff))
                    for i in range(3)) / b.rec.dx for a in (v, exact)]
        out.append((t, *(float(a.max()) for a in div), *(float(np.sqrt(np.mean(a**2))) for a in div)))
    return out


def near_front(name, b):
    """The velocity in a snapshot on the five planes of cells around D cells ahead of the front, (5, ny, nz, 3), and their x,
    y, z and time. Only the blocks there are read"""
    with open(name, 'rb') as f:
        head = pw.dfu.get_header(f)
        _, ixs, offsets, ghost, _ = pw.dfu.get_tree_info(f)
        n, size, dx = np.array(head['block_nx']), np.array(head['domain_nx']), b.rec.dx
        first = int(np.argmin(np.abs((np.arange(size[0]) + 0.5) * dx - (b.sol.shock_position(head['time']) - D * dx)))) - 2
        c = [(np.arange(s) + 0.5) * dx for s in size]
        if first < 0:
            return np.zeros(0), *c[1:], head['time'], None
        v = np.zeros((5, *size[1:], 3))
        for ix, offset, g in zip(ixs, offsets, ghost):
            i0 = (np.array(ix) - 1) * n
            lo, hi = max(first, i0[0]), min(first + 5, i0[0] + n[0])
            if lo < hi:
                w = pw.dfu.strip_ghost(pw.dfu.get_single_block_data(f, offset, pw.dfu.block_shape_with_ghost(head, g), head['size_real']), head, g)
                w = w[lo - i0[0]:hi - i0[0]]
                rho = w[..., head['w_names'].index('rho')]
                for j in range(3):
                    v[lo - first:hi - first, i0[1]:i0[1] + n[1], i0[2]:i0[2] + n[2], j] = w[..., head['w_names'].index(f'm{j + 1}')] / rho
    return c[0][first:first + 5], c[1], c[2], head['time'], v


def groups(b):
    """The rings and the sectors: name and lines of each, and all lines"""
    return ([(f'|m| = {r}', np.round(b.n) == r) for r in RINGS if (np.round(b.n) == r).any()]
            + [(f'{lo} to {hi} deg from y', (b.angle >= lo) & (b.angle < hi + (hi == 90))) for lo, hi in SECTORS] + [('all', b.n > 0)])


def report(b):
    """The tables of one run"""
    t, on = b.rec.t, (b.rec.t >= SPAN[0] - 1e-9) & (b.rec.t <= SPAN[1] + 1e-9)
    print(f'\n{b.name}: {len(b.waves.amp)} waves, rms amplitude {b.amp:.4g}, on {len(b.m)} lines (k_y, k_z), {0.1 / b.rec.dx:.0f} cells per 0.1, '
          f'to t = {t[-1]:.3f}\n\n  The ripple, and what arrives {D} cells ahead of the front: rms over t = {SPAN[0]} to {SPAN[1]}\n')
    scale = scales(b.sol)
    energy = lambda v: np.sum(np.abs(v[:, on] / scale)**2, axis=(1, 2))                                    # noqa: E731
    came, sent, rest = energy(b.came), energy(b.sent), energy(b.came - b.sent)
    size = {k: b.slope(v) for k, v in dict(run=b.z, lin=b.lin, cap=b.cap, on=b.on, dlin=b.z - b.lin, dcap=b.z - b.cap).items()}
    print('                           k_t |zeta| over the rms amplitude     run over    run - that    captured front:       what arrives, over the\n'
          '                           run     linear theory for            the linear   over it       run over  run - that  waves as they start:\n'
          '                    lines          what arrives  waves as sent  what arrives               it        over it     energy  rms of the rest')
    for name, i in groups(b):
        s = {k: np.linalg.norm(v[i]) for k, v in size.items()}
        print(f'  {name:18s} {i.sum():4d}   {s["run"]:6.3f}  {s["lin"]:6.3f}        {s["on"]:6.3f}         {s["run"] / s["lin"]:6.3f}        {s["dlin"] / s["lin"]:6.3f}'
              f'        {s["run"] / s["cap"]:6.3f}    {s["dcap"] / s["cap"]:6.3f}      {came[i].sum() / sent[i].sum():6.3f}  {math.sqrt(rest[i].sum() / sent[i].sum()):6.3f}')
    rings = [(name[-1], i) for name, i in groups(b) if name.startswith('|m|')]
    print('\n  In time:                all lines                             run over that of a captured front\n'
          '                           run     linear   run over it          all    |m| =' + ' '.join(f'{name:>5s}' for name, _ in rings))
    for w in (*WINDOWS, SPAN):
        if w[1] <= b.t[-1] + 1e-9:
            v = [b.slope(c, w) for c in (b.z, b.lin, b.cap)]
            s = [np.linalg.norm(c) for c in v]
            print(f'    t = {w[0]:4.2f} to {w[1]:4.2f}     {s[0]:6.3f}  {s[1]:6.3f}     {s[0] / s[1]:6.3f}           {s[0] / s[2]:6.3f}       '
                  + ' '.join(f'{np.linalg.norm(v[0][i]) / np.linalg.norm(v[2][i]):5.3f}' for _, i in rings))
    shots = [s for s in snapshots(b) if s[0] > 0]
    if shots:
        print(f'\n  How steep: the compression -div v {D} cells ahead of the front, of the plasma and of the waves as they start\n\n'
              '    t        largest over the plane      ratio     rms              ratio')
        for when, a, e, ra, re in shots:
            print(f'    {when:5.3f}   {a:9.4g}  {e:9.4g}      {a / e:6.3f}    {ra:8.4g} {re:8.4g}  {ra / re:6.3f}')


class Against:
    """What the amplitude does to the ripple: the box b against w, the same waves on the same cells at a small amplitude, line by
    line and per unit of rms amplitude, so that what the scheme does to a linear wave drops out. Rms over a span of the times:

      size    the ripple, over that of w
      share   the same for the ripple over that of a captured front for what arrives: below 1 a line levels off
      change  the ripple less that of w, as complex displacements in time, over that of w
      rest    the change less that of the linear ripple of a captured front for what arrives, over the ripple of w"""

    def __init__(self, b, w):
        if (b.m != w.m).any() or len(b.waves.amp) != len(w.waves.amp) or not np.allclose(b.waves.k, w.waves.k) \
           or not np.allclose(b.waves.phase, w.waves.phase) or b.rec.dx != w.rec.dx:
            raise SystemExit(f'{b.name} and {w.name} do not have the same waves on the same cells')
        n = min(len(b.t), len(w.t))
        self.b, self.w, self.t = b, w, b.t[:n]
        self.z, self.cap, self.z0, self.cap0 = b.z[:, :n] / b.amp, b.cap[:, :n] / b.amp, w.z[:, :n] / w.amp, w.cap[:, :n] / w.amp

    def of(self, i, span=SPAN):
        """size, share, change and rest of the lines i together"""
        rms = lambda c: np.linalg.norm(self.b.k[i] * F.size(self.t, c[i], span))                            # noqa: E731
        z, z0 = rms(self.z), rms(self.z0)
        return z / z0, z / rms(self.cap) * rms(self.cap0) / z0, rms(self.z - self.z0) / z0, rms(self.z - self.cap - self.z0 + self.cap0) / z0


def expected(path, name):
    """What a file expects of the run name, {(m_y, m_z): numbers}, from its rows 'm_y m_z |m| angle  numbers | numbers', with one
    part per run in the order of its line 'runs: A | B'"""
    with open(path) as f:
        text = f.read()
    part = [v.strip() for v in re.search(r'^ *runs: (.*)$', text, re.M)[1].split('|')].index(name)
    rows = [(*r[:2], r[2].split('|')[part]) for r in re.findall(r'^ *(\d+) +(-?\d+) +\d+\.\d+ +\d+  (.*)$', text, re.M)]
    return {(int(y), int(z)): [float(v) for v in r.split()] for y, z, r in rows}


def against(b, w, path=None, expect=None):
    """The tables of Against, and its figure in path"""
    a, every = Against(b, w), [(name, i) for name, i in groups(b)]
    print(f'\n{b.name}, rms {b.amp:.4g}, against {w.name}, rms {w.amp:.4g}, line by line, per unit of rms amplitude (box.Against)\n\n'
          f'                           rms over t = {SPAN[0]} to {SPAN[1]}               share in time\n'
          '                    lines   size   share  change    rest     '
          + ' '.join(f'{lo:4.2f}-{hi:4.2f}' for lo, hi in WINDOWS))
    for name, i in every:
        print(f'  {name:18s} {i.sum():4d}  ' + ' '.join(f'{v:6.3f} ' for v in a.of(i)) + '   '
              + ' '.join(f'{a.of(i, span)[1]:8.3f} ' for span in WINDOWS))
    wants = expected(expect, b.name) if expect else {}
    print('\n  Line by line: the ripple k_t |zeta| over the rms amplitude, and as above' + (f'; and as {os.path.basename(expect)} has them' if wants else '')
          + '\n\n  m_y m_z   |m|  angle  ripple    size  share change   rest     share in time' + ('                 expected' if wants else ''))
    lines = [np.arange(len(b.m)) == j for j in range(len(b.m))]
    for j, i in enumerate(lines):
        print(f'  {b.m[j, 0]:3d} {b.m[j, 1]:3d} {b.n[j]:5.2f} {b.angle[j]:6.0f}  {b.slope(b.z)[j]:6.3f}  ' + ' '.join(f'{v:6.3f}' for v in a.of(i)) + '    '
              + ' '.join(f'{a.of(i, span)[1]:6.3f}' for span in WINDOWS) + '     ' + ' '.join(f'{v:6.3f}' for v in wants.get(tuple(b.m[j]), [])))
    if path:
        compare(a, path, [wants.get(tuple(m), [np.nan])[0] for m in b.m] if wants else None)


def style():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 10, 'text.color': INK, 'axes.labelcolor': INK, 'xtick.color': SOFT, 'ytick.color': SOFT,
                         'axes.edgecolor': '#cccccc', 'axes.spines.top': False, 'axes.spines.right': False,
                         'axes.axisbelow': True, 'grid.color': '#ebebeb', 'grid.linewidth': 0.8})
    return plt


def figure(b, path, when=1.0):
    """The ripple per ring against the linear theory, its share of the linear one in time, and the front at a time"""
    plt = style()
    fig, axes = plt.subplots(1, 4, figsize=(15.5, 3.9), constrained_layout=True, width_ratios=(1.15, 1.15, 1, 1.12))
    ring = [i for name, i in groups(b) if name.startswith('|m|')]
    total = lambda v, span: np.array([np.linalg.norm(b.slope(v, span)[i]) for i in ring])                  # noqa: E731
    r, ax = np.arange(1, len(ring) + 1), axes[0]
    ax.hlines(total(b.lin, SPAN), r - 0.35, r + 0.35, color=SOFT, lw=1.5, label='linear theory for what arrives')
    ax.plot(r, total(b.z, SPAN), 'o', ms=8, color=BLUE, mec='white', mew=1.2, label='run')
    ax.set(xlabel='ring $|k_t|L/2\\pi$', xticks=r, ylim=(0, None), title=f'Ripple $k_t|\\zeta|$ over the rms amplitude,\nt = {SPAN[0]} to {SPAN[1]}')
    ax.legend(frameon=False, fontsize=9)
    ax = axes[1]
    whole = lambda v: np.sqrt(F.running(b.t, np.sum(b.k[:, None]**2 * np.abs(v)**2, axis=0)))               # noqa: E731
    on = (b.t >= 0.1) & (b.t <= SPAN[1])
    ax.plot(b.t[on], (whole(b.z) / whole(b.lin))[on], color=BLUE, lw=2, label='run')
    ax.plot(b.t[on], (whole(b.cap) / whole(b.lin))[on], color=ORANGE, lw=2, label='theory of a captured front')
    ax.axhline(1, color=SOFT, lw=1.5, ls=(0, (6, 4)))
    ax.set(xlabel='t', xlim=(0.1, SPAN[1]), ylim=(0, 1.35), title='All lines together, over the linear theory\nfor what arrives')
    ax.legend(frameon=False, fontsize=9, loc='lower right')
    for ax in axes[:2]:
        ax.grid(True)
    i = int(np.argmin(np.abs(b.t - when)))
    maps = [100 * plane(b.m, v[:, i:i + 1])[..., 0] for v in (b.z, b.lin)]
    most = max(np.abs(v).max() for v in maps)
    from matplotlib.colors import LinearSegmentedColormap
    both = LinearSegmentedColormap.from_list('', [BLUE, '#f0f0f0', ORANGE])
    for ax, v, title in zip(axes[2:], maps, ('run', 'linear theory for what arrives')):
        image = ax.imshow(v.T, origin='lower', extent=(0, b.ly, 0, b.ly), cmap=both, vmin=-most, vmax=most, interpolation='bicubic')
        ax.set(xlabel='y', ylabel='z' if ax is axes[2] else '', title=f'Displacement of the front at t = {b.t[i]:.1f},\n{title}')
    fig.colorbar(image, ax=axes[3], label='$100\\,\\zeta$, towards the wall', shrink=0.9)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def compare(a, path, want=None):
    """The figure of against: the size of each line against its |m|, and against the expected one want (lines); and in time"""
    plt, b, rings = style(), a.b, [i for name, i in groups(a.b) if name.startswith('|m|')]
    fig, axes = plt.subplots(1, 2 if want is None else 3, figsize=(9.6 if want is None else 13.6, 3.9), constrained_layout=True)
    size, r = np.array([a.of(np.arange(len(b.m)) == j)[0] for j in range(len(b.m))]), np.arange(1, len(rings) + 1)
    ax, what = axes[0], f'over that at rms {a.w.amp:.0e}'.replace('e-0', 'e-')
    ax.axhline(1, color=SOFT, lw=1.5, ls=(0, (6, 4)))
    ax.plot(b.n, size, 'o', ms=6, color=BLUE, mec='white', mew=0.8, label='each line $(k_y, k_z)$')
    ax.hlines([a.of(i)[0] for i in rings], r - 0.42, r + 0.42, color=INK, lw=2, label='ring, all its lines')
    ticks = [v for v in (0.5, 0.7, 1, 1.4, 2, 3, 4, 6, 8) if 0.85 * size.min() < v < 1.15 * size.max()]
    ax.set(xlabel='$|k_t|L/2\\pi$', xticks=r, title=f'Ripple per rms amplitude at rms {b.amp:.2g},\n{what}, t = {SPAN[0]} to {SPAN[1]}', yscale='log')
    ax.set_yticks(ticks, [f'{v:g}' for v in ticks])
    ax.minorticks_off()
    ax.legend(frameon=False, fontsize=9, loc='upper left')
    if want is not None:
        ax, want = axes[1], np.array(want)
        ends = np.array([min(np.nanmin(want), size.min()), max(np.nanmax(want), size.max())]) * [0.95, 1.05]
        ax.plot(ends, ends, color=SOFT, lw=1.5, ls=(0, (6, 4)))
        ax.plot(want, size, 'o', ms=6, color=BLUE, mec='white', mew=0.8)
        ax.set(xlabel='expected', ylabel='run', xscale='log', yscale='log', xlim=ends, ylim=ends, aspect='equal', title='The same, against what was expected,\nline by line')
        ax.set_xticks(ticks, [f'{v:g}' for v in ticks])
        ax.set_yticks(ticks, [f'{v:g}' for v in ticks])
        ax.minorticks_off()
    ax, on = axes[-1], (a.t >= 0.1) & (a.t <= SPAN[1])
    ax.axhline(1, color=SOFT, lw=1.5, ls=(0, (6, 4)))
    whole = lambda c, i: np.sqrt(F.running(a.t, np.sum(b.k[i, None]**2 * np.abs(c[i])**2, axis=0)))          # noqa: E731
    for name, i, color in (('$|m|$ = 1 to 4', np.round(b.n) <= 4, BLUE), ('$|m|$ = 5 to 8', np.round(b.n) > 4, ORANGE)):
        ax.plot(a.t[on], (whole(a.z, i) / whole(a.z0, i))[on], color=color, lw=2, label=name)
    ax.set(xlabel='t', xlim=(0.1, SPAN[1]), title=f'Ripple per rms amplitude at rms {b.amp:.2g},\n{what}, in time')
    ax.legend(frameon=False, fontsize=9, loc='upper left')
    for ax in axes:
        ax.grid(True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('run', nargs='*', default=['strong3d'])
    ap.add_argument('--fit', action='store_true')
    ap.add_argument('--against', metavar='WEAK')
    ap.add_argument('--expect', metavar='FILE')
    ap.add_argument('--workers', type=int, default=6)
    args = ap.parse_args()
    with multiprocessing.Pool(args.workers) as pool:
        boxes = [Box(run if os.path.isdir(run) else os.path.join(F.OUTDIR, run), pool) for run in args.run + ([args.against] if args.against else [])]
    weak = boxes.pop() if args.against else None
    if weak and weak.t[-1] < SPAN[1]:
        ap.error(f'the record of {weak.name} ends at t = {weak.t[-1]:.3f}')
    for b in boxes:
        if b.t[-1] < SPAN[1]:
            print(f'{b.name} is left out: its record ends at t = {b.t[-1]:.3f}')
    boxes = [b for b in boxes if b.t[-1] >= SPAN[1]]
    if args.fit:
        for each in ([b] for b in boxes) if len(boxes) == 1 else (*([b] for b in boxes), boxes):
            c = fit(each)
            print(f'{" and ".join(b.name for b in each):30s} c0 = {c[0]:.3f}, c1 = {c[1]:.3f}, c2 = {c[2]:.3f}')
        return
    for b in boxes:
        report(b)
        figure(b, os.path.join(b.rundir, f'{b.name}.png'))
        if weak:
            against(b, weak, os.path.join(b.rundir, f'{b.name}_against.png'), args.expect)


if __name__ == '__main__':
    main()
