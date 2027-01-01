"""Alfven waves as strong as in the solar wind: alfven10, alfven20 and alfven20_away, each against its twin, the same waves on the same
cells at delta B/B = 1e-4 (README.md, "Alfven waves").

    python alfven.py [RUN ...]        # those of the three that have ended and are here: three minutes on 5 cores the first time

prints, next to what expectations_alfven.json and expectations_alfven_away.json have for the run:

  what arrives 8 cells ahead of the front (box.D), rms over its plane and over t = 0.6 to 1.1: delta B/B, |B|, B along the mean
  field, the density and the pressure; and the same of the waves as they start;

  the rms tilt of the front, and the one that the twin has per unit of delta B/B;

  the ripple per ring |m|, per unit of delta B/B and over that of the twin, for two questions that are kept apart. Is it the linear
  one of the waves as they are sent?
    size    the ripple
    off     the ripple less that of the twin, as displacements in time
  Is it the linear one for what arrives?
    share   the ripple over the linear one for what arrives, over the same of the twin
    rest    what is left of off without the change of the linear ripple for what arrives
  and between the two
    came    the change of the linear ripple for what arrives: of off the part that the waves have from their way to the front
    press   the linear ripple of the fast and slow waves in what arrives: what the pressure of the Alfven waves has made of them

  how much of the linear ripple the front keeps, for both questions, and how much other ripple it has next to that (keeps), by the
  direction in which the ripple runs along the front: size and share count both, so a loss may not show in them;

  and for alfven20, whose waves run both ways along B, next to alfven20_away, the same waves all turned to run away from the front:
  how much of off comes from the way in, and how much is made at the front (split), over the ripple of the twin and as rms angles,
  and how much of the difference of the two runs, in squares, which add up where rms angles do not;

and draws <run>/<run>.png. box.py has the linear ripple, and reads that of the runs, but for those at delta B/B = 0.2, whose fronts are up
to 5 and 6 cells off their planes: there it is read column by column (columns). What is read is kept in <run>/alfven.npz.
"""

import argparse
import json
import math
import multiprocessing
import os

import numpy as np

import box as B
import fronts as F
from fronts import em

TWIN = dict(alfven10='alfven_weak', alfven20='alfven_weak', alfven20_away='alfven_away_weak', alfven20_n16='alfven_weak_n16')
RUNS = 'alfven10', 'alfven20', 'alfven20_away'
PAIR = 'alfven20', 'alfven20_away'
STRONG = 0.25                   # rms amplitude from which the ripple is read by columns:
NEAR, FAR = 2, 1 / 32           # cells that the front takes to each side, and how far from it the plasma is taken as a straight line
LOST = 3                        # cells that box.py may be off the step of the density in a column
EXPECTED = [os.path.join(F.HERE, f'expectations_alfven{name}.json') for name in ('', '_away')]
STATE = ('delta B/B', '|B|/B', 'B along the mean field', 'density', 'pressure')
NAMES = ('size', 'off', 'share', 'rest', 'came', 'press')
GRID = 48                       # points along y and z for what arrives
WAYS = {'+y': 0, '+z': 90, '-y': 180, '-z': 270, 'all': None}          # directions along the front, degrees from y, 45 to each side


def kinds(args):
    """The linear ripple of a captured front for what arrives on the line m of a run, its Alfven waves alone and its fast and slow
    ones alone: of the eight waves that there are at a frequency, by how far their own is from it"""
    rundir, m = args
    par, sol, waves, rec = B.load(rundir)
    ly = float(par['meshlist']['xprobmax2'])
    kt, d, (t, spec) = 2 * math.pi * np.array(m) / ly, B.D * rec.dx, B.times(rec, par)
    th = B.Theory(sol, kt, spec, B.damping(math.hypot(*m) / ly, rec.dx))
    y = em.resample(rec.t, rec.at(rec.component(kt), np.array([-d]))[:, 0], t)
    q = th.carry(spec(F.go_on(y, t[1])), d, B.Line(waves, sol, m, ly))(0.0)
    kx, r = np.linalg.eig(np.linalg.solve(th.ax, spec.om[:, None, None] * np.eye(8) - th.ay))
    part = np.linalg.solve(r, q[..., None])[..., 0]
    own, kb = spec.om[:, None] - kx * sol.u1, (kx * sol.bx + kt[0] * sol.by1) / math.sqrt(sol.rho1)
    order = np.argsort(np.abs(own), axis=1)                     # the entropy wave and div B go with the plasma,
    with_b = np.minimum(np.abs(own - kb), np.abs(own + kb))     # and two of the others at the Alfven speed along B
    np.put_along_axis(with_b, order[:, :2], np.inf, axis=1)
    order = np.argsort(with_b, axis=1)
    return [B.captured(spec, th.parts(np.einsum('fij,fj->fi', np.take_along_axis(r, i[:, None], axis=2), np.take_along_axis(part, i, axis=1))),
                       kt, rec.dx)[:len(t)] for i in (order[:, :2], order[:, 2:6])]


def columns(args):
    """The displacement of the front of a strong run at some of its records, in its lines: where in each column (y, z) the mass is that
    of the plasma ahead of it up to there and of that behind it from there on, both as straight lines through the cells from NEAR to
    FAR away. guess: the lines as box.py has them, from which the search starts, but for the columns in which that is LOST"""
    rundir, records, m, guess = args
    par, sol, _, rec = B.load(rundir)
    far = int(round(FAR / rec.dx))
    x = np.arange(NEAR, far) + 0.5
    ahead, behind = (np.linalg.pinv(np.stack([np.ones(len(x)), v], axis=1)) for v in (-x, x))
    at, mass = lambda p, s: p[0] + p[1] * s, lambda p, s: (p[0] + 0.5 * p[1] * s) * s
    lines = np.round(rec.k * float(par['meshlist']['xprobmax2']) / (2 * math.pi)).astype(int)
    out = []
    for i, z in zip(records, guess.T):
        f = rec.f[i, :, :, 0]
        rho = np.moveaxis(B.plane(lines, f[1::2] + 1j * f[2::2]) + f[0], -1, 0)
        start = rec.xn[i, 0] - 0.5 * rec.dx
        s = (B.plane(m, z[:, None])[..., 0] - start) / rec.dx           # in cells from the start of the record
        step = (rho > 0.5 * (sol.rho1 + sol.rho2)).argmax(axis=0) + 0.5
        s = np.where(np.abs(s - step) <= LOST, s, step)
        for _ in range(6):
            face = np.round(s).astype(int)
            r = np.take_along_axis(rho, np.clip(face + np.arange(-far, far)[:, None, None], 0, len(rho) - 1), axis=0)
            p, q = np.tensordot(ahead, r[far - NEAR - 1::-1], 1), np.tensordot(behind, r[far + NEAR:], 1)
            have, s = r[far - NEAR:far + NEAR].sum(axis=0) + mass(p, -NEAR) - mass(q, NEAR), s - face
            for _ in range(5):
                s = np.clip(s - (mass(p, s) - mass(q, s) - have) / (at(p, s) - at(q, s)), -NEAR, NEAR)
            s = s + face
        out.append(2 * np.fft.fft2(s * rec.dx + start)[m[:, 0], m[:, 1]] / B.GRID**2)
    return np.array(out).T


class Run:
    """Of a run, per line m (n, 2) at the times t and per unit of amp, the rms amplitude: the ripple z, the linear ones for what
    arrives of a captured front, of all of it cap and of its fast and slow waves press; and ahead (2, 6), the rms of STATE and the
    mean of |B|/B - 1, of what arrives and of the waves as they start"""

    def __init__(self, name, pool):
        self.name, self.dir = name, os.path.join(F.OUTDIR, name)
        kept, record = os.path.join(self.dir, 'alfven.npz'), os.path.join(self.dir, f'{name}_front.dat')
        if not os.path.exists(kept) or os.path.getmtime(kept) < os.path.getmtime(record):
            b = B.Box(self.dir, pool)
            if b.t[-1] < F.SPAN[1]:
                raise SystemExit(f'the record of {name} ends at t = {b.t[-1]:.3f}')
            press = np.array(pool.map(kinds, [(self.dir, tuple(int(v) for v in m)) for m in b.m], chunksize=1))[:, 1]
            z = b.z if b.amp < STRONG else strong(b, pool)
            np.savez(kept, t=b.t, m=b.m, k=b.k, amp=b.amp, dx=b.rec.dx, z=z / b.amp, cap=b.cap / b.amp, press=press / b.amp, ahead=state(b))
        v = np.load(kept)
        self.t, self.m, self.k, self.z, self.cap, self.press, self.ahead = (v[key] for key in ('t', 'm', 'k', 'z', 'cap', 'press', 'ahead'))
        self.amp, self.dx, self.u2 = float(v['amp']), float(v['dx']), B.waves_of(self.dir)[1].u2


def ended(name):
    """Whether a run is here, from its start to its end"""
    path = os.path.join(F.OUTDIR, name, 'run.out')
    if not os.path.exists(path):
        return False
    with open(path, errors='replace') as f:
        return 'Finished AGILE' in f.read()


def strong(b, pool):
    """The displacement of the lines of a box by columns, at its times and in the frame of the shock as box.py has it"""
    turn = np.exp(-1j * np.outer(b.kt[:, 0] * b.sol.V[1], b.rec.t))
    guess = em.resample(b.t, b.z.T, np.minimum(b.rec.t, b.t[-1])).T / turn
    parts = np.array_split(np.arange(len(b.rec.t)), 20)
    z = np.concatenate(pool.map(columns, [(b.rundir, i, b.m, guess[:, i]) for i in parts], chunksize=1), axis=1) * turn
    return em.resample(b.rec.t, z.T, b.t).T


def state(b):
    """Run.ahead of a box"""
    on = np.nonzero((b.rec.t >= F.SPAN[0] - 1e-9) & (b.rec.t <= F.SPAN[1] + 1e-9))[0]
    mean = b.rec.at(b.rec.f[:, 0], np.array([-B.D * b.rec.dx]))[on, 0]
    b0, out = np.array([b.sol.bx, b.sol.by1, 0.0]), []
    size = np.linalg.norm(b0)
    for lines, q0 in ((b.came, mean), (b.sent, b.sol.upstream())):
        f = np.zeros((GRID, GRID, len(on), 8), dtype=complex)
        f[b.m[:, 0] % GRID, b.m[:, 1] % GRID] = lines[:, on]
        q = np.fft.ifft2(f, axes=(0, 1)).real * GRID**2 + q0
        field, rms = np.linalg.norm(q[..., 5:8], axis=-1) / size, lambda v: float(np.sqrt(np.mean(v**2)))
        out.append([rms(np.linalg.norm(q[..., 5:8] - b0, axis=-1)) / size, float(field.std()), rms((q[..., 5:8] - b0) @ b0) / size**2,
                    float(q[..., 0].std()) / b.sol.rho1, float(q[..., 4].std()) / b.sol.p1, float(field.mean()) - 1])
    return np.array(out)


def numbers(r, w, lines, span=F.SPAN):
    """NAMES of the run r against its twin w, for those lines together"""
    n = min(len(r.t), len(w.t))
    rms = lambda c: np.linalg.norm(r.k[lines] * F.size(r.t[:n], c[lines, :n], span))                       # noqa: E731
    a, b = [(v.z[:, :n], v.cap[:, :n]) for v in (r, w)]
    z0 = rms(b[0])
    return [rms(v) / z0 for v in (a[0], a[0] - b[0])] + [rms(a[0]) / rms(a[1]) * rms(b[1]) / z0,
                                                         rms(a[0] - a[1] - b[0] + b[1]) / z0, rms(a[1] - b[1]) / z0, rms(r.press[:, :n]) / z0]


def split(v):
    """off, of the numbers v (NAMES), and what it is the sum of: what comes from the way in and what is made at the front. Off is the
    sum of two displacements, those that came and rest have the size of, and these are the parts of the two along it"""
    off, rest, came = (v[NAMES.index(name)] for name in ('off', 'rest', 'came'))
    return off, (off**2 + came**2 - rest**2) / (2 * off), (off**2 + rest**2 - came**2) / (2 * off)


def ways(r, c):
    """The displacements c of the lines of a run, apart by the way in which they run along the front, towards k_t and towards -k_t
    (2, lines, t): by the sign of their frequency in the frame of the shock, as in box.Theory.parts"""
    spec, out = em.Spectrum(np.arange(len(r.t) + int(round(F.LONGER / r.t[1]))) * r.t[1], B.BAND), []
    for k, y in zip(r.k, c):
        q, up = spec(F.go_on(y.astype(complex)[:, None], r.t[1]))[:, 0], 0.5 * (1 + np.tanh(spec.om.real / (em.WIDTH * k * r.u2)))
        out.append([spec.back(q * share)[:len(r.t)] for share in (up, 1 - up)])
    return np.swapaxes(np.array(out), 0, 1)


def keeps(r, w):
    """Of the ripple of the run r the part along the linear one, and the rms of what is left, over that of the linear one, |m| = 1 to 8: with
    the ripple of the twin w as the linear one, and with that for what arrives, where the part is over the same of the twin. Each per
    direction of WAYS, and for -y in time"""
    n, ring = min(len(r.t), len(w.t)), np.hypot(*r.m.T) < 8.5
    angle = np.degrees(np.arctan2(r.m[:, 1], r.m[:, 0])) + np.array([[0], [180]])
    z, cap, z0, cap0 = (r.k[:, None] * ways(v, c)[..., :n] for v, c in ((r, r.z), (r, r.cap), (w, w.z), (w, w.cap)))
    out = []
    for way, span in [(a, F.SPAN) for a in WAYS.values()] + [(WAYS['-y'], span) for span in F.WINDOWS]:
        on = np.broadcast_to(ring & (way is None or np.abs((angle - way + 180) % 360 - 180) <= 45), angle.shape)
        t = (r.t[:n] >= span[0] - 1e-9) & (r.t[:n] <= span[1] + 1e-9)
        a, b, a0, b0 = (c[on][:, t] for c in (z, cap, z0, cap0))
        part = lambda c, d: np.vdot(d, c).real / np.vdot(d, d).real                                                    # noqa: E731
        left = lambda c, d: np.linalg.norm(c - part(c, d) * d) / np.linalg.norm(d)                                     # noqa: E731
        out.append([part(a, a0), left(a, a0), part(a, b) / part(a0, b0), left(a, b)])
    return np.array(out).T


def tilt(r, w):
    """The rms angle (degrees) of the front of a run, and of that of its twin at the strength of the run"""
    return [math.degrees(math.atan(r.amp * np.linalg.norm(v.k * F.size(v.t, v.z)) / math.sqrt(2))) for v in (r, w)]


def groups(m):
    """The rings 1 to 8, in which the waves are, all of these, and all lines"""
    ring = np.round(np.hypot(*m.T))
    return {**{f'{r}': ring == r for r in B.RINGS}, '1 to 8': ring <= 8, 'all': ring > 0}


def got(r, w):
    """The numbers of a run, as EXPECTED has them"""
    g = groups(r.m)
    return dict(ahead=r.ahead.tolist(), tilt=tilt(r, w), ripple={name: numbers(r, w, i) for name, i in g.items()},
                time=[numbers(r, w, g['all'], span) for span in F.WINDOWS])


def head(v):
    """The first line of a table per ring and in time"""
    return '  |m|                    ' + ''.join(f'{k:>7s}' for k in v['ripple']) + '    all, t = ' + ' '.join(f'{lo:g}-{hi:g}' for lo, hi in F.WINDOWS)


def report(r, v, want, kept):
    """The tables of a run; kept: what keeps has"""
    print(f'\n{r.name}: {B.D} cells ahead of the front, t = {F.SPAN[0]} to {F.SPAN[1]}, rms over the plane\n\n'
          '                              as it arrives  expected     waves as they start')
    for j, name in enumerate((*STATE, 'mean of |B|/B - 1')):
        print(f'  {name:26s}  {v["ahead"][0][j]:9.4f}     ' + (f'{want["ahead"][0][j]:9.4f}' if want else 9 * ' ') + f'     {v["ahead"][1][j]:9.4f}')
    tilts = [('', v['tilt'])] + [(label, want[key]) for label, key in (('expected ', 'tilt'), ('with the error of a captured front ', 'captured')) if want and key in want]
    print('\n  rms tilt of the front ' + ', '.join(f'{label}{a:.2f} (twin: {b:.2f})' for label, (a, b) in tilts) + ' degrees\n\n  The ripple, over that of the twin\n' + head(v))
    for j, name in enumerate(NAMES):
        for label, d in ((name, v), ('   expected', want)):
            if d:
                print(f'  {label:23s}' + ''.join(f'{x[j]:7.3f}' for x in d['ripple'].values()) + '             ' + ' '.join(f'{x[j]:7.3f}' for x in d['time']))
    print('\n  Of the linear ripple the front keeps, and has other ripple next to it, over the linear one, |m| = 1 to 8, by direction\n' + 25 * ' '
          + ''.join(f'{way:>7s}' for way in WAYS) + '     -y, t = ' + ' '.join(f'{lo:g}-{hi:g}' for lo, hi in F.WINDOWS))
    for label, x in zip(('as sent: keeps', '   other', 'what arrives: keeps', '   other'), kept):
        print(f'  {label:23s}' + ''.join(f'{y:7.3f}' for y in x[:len(WAYS)]) + '             ' + ' '.join(f'{y:7.3f}' for y in x[len(WAYS):]))


def compare(got, want):
    """The tables of split for the two runs of PAIR, as far as they are in got: over the ripple of the twin; and, as their twins differ,
    as angles, with the first run less the second"""
    parts = ('off', 'the way in', 'the front')
    print(f'\nThe ripple less the linear one (off) is the sum of what comes from the way in and of what is made at the front.\nOver the ripple of the twin\n{head(next(iter(got.values())))}')
    for name in PAIR:
        if name in got:
            print(f'  {name}')
            rows = [(label, np.array([split(x) for x in (*d[name]['ripple'].values(), *d[name]['time'])]).T) for label, d in (('', got), ('expected', want)) if name in d]
            for j, part in enumerate(parts):
                for label, v in rows:
                    print(f'    {"   " + label if label else part:21s}' + ''.join(f'{x:7.3f}' for x in v[j][:-len(F.WINDOWS)]) + '             ' + ' '.join(f'{x:7.3f}' for x in v[j][-len(F.WINDOWS):]))
    angles, less, squares = [], 'the first less the second', 'the same of their squares'
    for d, tilts in ((got, ('tilt',)), (want, ('captured', 'tilt'))):       # the ripple of the twin, as the rms angle that it gives, times these
        one = {}
        for name in PAIR:
            if name in d:
                v = d[name]['ripple']['all']
                one[name] = np.array([*split(v), v[NAMES.index('came')], v[NAMES.index('rest')]]) * next(d[name][key] for key in tilts if key in d[name])[1]
        if len(one) == len(PAIR):
            x, y = (one[name][:3] for name in PAIR)
            one[less], one[squares] = x - y, x[0] * x - y[0] * y
        angles.append(one)
    print('\nAs rms angles of the front, degrees, all lines, with the two displacements, came and rest, by themselves\n' + 86 * ' ' + 'expected\n' + 30 * ' '
          + (2 * (''.join(f'{part:>12s}' for part in parts) + f'{"came":>8s}{"rest":>8s}' + 4 * ' ')).rstrip())
    for name in (*PAIR, less, squares):
        if name in angles[0]:
            print(f'  {name:28s}' + ''.join(''.join(f'{x:{12 if i < 3 else 8}.2f}' for i, x in enumerate(d[name])) + (5 - len(d[name])) * 8 * ' ' + 4 * ' ' for d in angles if name in d).rstrip())
    if squares in angles[0]:
        print('  Squares add up where rms angles do not. Of the difference in squares the way in makes '
              + ', expected '.join(f'{d[squares][1] / d[squares][0]:.2f}' for d in angles if squares in d))


def figure(r, w, v, want, path, when=1.0):
    """The front at a time next to the linear one for the waves as they are sent and for what arrives; and off and rest per ring"""
    from matplotlib.colors import LinearSegmentedColormap
    plt = B.style()
    fig, axes = plt.subplots(1, 4, figsize=(15.5, 3.9), constrained_layout=True, width_ratios=(1, 1, 1.12, 1.25))
    i, ly = int(np.argmin(np.abs(r.t - when))), 2 * math.pi * np.hypot(*r.m[0]) / r.k[0]
    maps = [r.amp / r.dx * B.plane(r.m, c[:, i:i + 1])[..., 0] for c in (r.z, w.z, r.cap)]
    most, both = max(np.abs(c).max() for c in maps), LinearSegmentedColormap.from_list('', [B.BLUE, '#f0f0f0', B.ORANGE])
    for ax, c, title in zip(axes, maps, (f'The front of {r.name} at t = {r.t[i]:g}', 'the linear one\nfor the waves as they are sent', 'and for what arrives')):
        image = ax.imshow(c.T, origin='lower', extent=(0, ly, 0, ly), cmap=both, vmin=-most, vmax=most, interpolation='bicubic')
        ax.set(xlabel='y', ylabel='z' if ax is axes[0] else '', title=title)
    fig.colorbar(image, ax=axes[2], label='cells, towards the wall', shrink=0.9)
    ax, rings = axes[3], B.RINGS
    for j, color, label in ((1, B.BLUE, 'for the waves as they are sent'), (3, B.ORANGE, 'for what arrives')):
        ax.plot(rings, [v['ripple'][f'{n}'][j] for n in rings], 'o', ms=7, color=color, mec='white', mew=1, label=label)
        if want:
            ax.hlines([want['ripple'][f'{n}'][j] for n in rings], rings - 0.36, rings + 0.36, color=color, lw=2)
    ax.set(xlabel='$|k_t|L/2\\pi$', xticks=rings, ylim=(0, None), title='Ripple less the linear one, over it' + ('\n(lines: expected)' if want else ''))
    ax.legend(frameon=False, fontsize=9)
    ax.grid(True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('run', nargs='*', help=', '.join(TWIN))
    ap.add_argument('--workers', type=int, default=5)
    args = ap.parse_args()
    want = {}
    for path in EXPECTED:
        if os.path.exists(path):
            with open(path) as f:
                want.update(json.load(f))
    for name, pair in want.pop('captured', {}).items():
        want[name]['captured'] = pair
    names = []
    for name in args.run or RUNS:
        missing = [n for n in (name, TWIN[name]) if not ended(n)]
        if missing:
            print(f'{name} is left out: ' + ' and '.join(missing) + (' are' if len(missing) > 1 else ' is') + ' not here or not at the end')
        else:
            names.append(name)
    with multiprocessing.get_context('fork').Pool(args.workers) as pool:
        runs = {name: Run(name, pool) for name in dict.fromkeys([*names, *(TWIN[name] for name in names)])}
    out = {name: got(runs[name], runs[TWIN[name]]) for name in names}
    for name, v in out.items():
        r, w = runs[name], runs[TWIN[name]]
        report(r, v, want.get(name), keeps(r, w))
        figure(r, w, v, want.get(name), os.path.join(r.dir, f'{name}.png'))
    if set(PAIR) & set(out):
        compare(out, want)


if __name__ == '__main__':
    main()
