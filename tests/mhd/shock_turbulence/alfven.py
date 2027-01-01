"""Alfven waves as strong as in the solar wind: alfven10 and alfven20 against alfven_weak, the same waves on the same cells at
delta B/B = 1e-4 (README.md, "Alfven waves").

    python alfven.py [alfven10 alfven20]        # two minutes on 5 cores the first time

prints, next to what expectations_alfven.json has for the run:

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

and draws <run>/<run>.png. box.py has the linear ripple, and reads that of the runs, but for alfven20, whose front is up to 5 cells off
its plane: there it is read column by column (columns). What is read is kept in <run>/alfven.npz.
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

TWIN = dict(alfven10='alfven_weak', alfven20='alfven_weak', alfven20_n16='alfven_weak_n16')
STRONG = 0.25                   # rms amplitude from which the ripple is read by columns:
NEAR, FAR = 2, 1 / 32           # cells that the front takes to each side, and how far from it the plasma is taken as a straight line
EXPECTED = os.path.join(F.HERE, 'expectations_alfven.json')
STATE = ('delta B/B', '|B|/B', 'B along the mean field', 'density', 'pressure')
NAMES = ('size', 'off', 'share', 'rest', 'came', 'press')
GRID = 48                       # points along y and z for what arrives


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
    FAR away. guess: the lines as box.py has them"""
    rundir, records, m, guess = args
    par, _, _, rec = B.load(rundir)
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
        self.amp, self.dx = float(v['amp']), float(v['dx'])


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


def report(r, v, want):
    """The tables of a run"""
    print(f'\n{r.name}: {B.D} cells ahead of the front, t = {F.SPAN[0]} to {F.SPAN[1]}, rms over the plane\n\n'
          '                              as it arrives  expected     waves as they start')
    for j, name in enumerate((*STATE, 'mean of |B|/B - 1')):
        print(f'  {name:26s}  {v["ahead"][0][j]:9.4f}     ' + (f'{want["ahead"][0][j]:9.4f}' if want else 9 * ' ') + f'     {v["ahead"][1][j]:9.4f}')
    print('\n  rms tilt of the front ' + ', '.join(f'{label}{d["tilt"][0]:.2f} (twin: {d["tilt"][1]:.2f})' for label, d in (('', v), ('expected ', want)) if d)
          + ' degrees\n\n  The ripple, over that of the twin\n  |m|                    ' + ''.join(f'{k:>7s}' for k in v['ripple'])
          + '    all, t = ' + ' '.join(f'{lo:g}-{hi:g}' for lo, hi in F.WINDOWS))
    for j, name in enumerate(NAMES):
        for label, d in ((name, v), ('   expected', want)):
            if d:
                print(f'  {label:23s}' + ''.join(f'{x[j]:7.3f}' for x in d['ripple'].values()) + '             ' + ' '.join(f'{x[j]:7.3f}' for x in d['time']))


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
    ap.add_argument('run', nargs='*', default=['alfven10', 'alfven20'])
    ap.add_argument('--workers', type=int, default=5)
    args = ap.parse_args()
    want = {}
    if os.path.exists(EXPECTED):
        with open(EXPECTED) as f:
            want = json.load(f)
    with multiprocessing.get_context('fork').Pool(args.workers) as pool:
        runs = {name: Run(name, pool) for name in dict.fromkeys([*args.run, *(TWIN[name] for name in args.run)])}
    for name in args.run:
        r, w = runs[name], runs[TWIN[name]]
        v = got(r, w)
        report(r, v, want.get(name))
        figure(r, w, v, want.get(name), os.path.join(r.dir, f'{name}.png'))


if __name__ == '__main__':
    main()
