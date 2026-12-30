"""What critical waves keep of their linear ripple in fan, crowd and round (README.md, "Many critical waves"), wave by wave.

box.py reads the front of a run per line (k_y, k_z). A line holds a wave each way, m and -m. They are told apart by their
frequencies: over a span of the times the ripple of a line is fitted by the two, each with an amplitude that is linear in time
(Waves.sizes), and so is the ripple of the linear theory of a captured front for what arrives. All is per unit of rms amplitude
and over the same of the twin, the same waves on the same cells at rms 1e-4, so that what the scheme does to a linear wave drops
out. For the waves of a group, rms:

  size      k_t |zeta|, over that of the twin
  arrives   the same of the linear ripple for what arrives: what the waves have lost, or gained, on their way in
  share     the one over the other: below 1 the ripple levels off

    python crowd.py [RUN ...]       # default: those of fan, crowd, round, fan_n16 and round_n16 that have ended

prints this per ring |m| = 2 to 8 and in time, for crowd and round also of the waves of fan by themselves and by the direction
in which they run, next to what expectations_crowd.json and expectations_crowd_n16.json have, and draws OUTDIR/crowd.png. A run takes 4 minutes on 6 cores the
first time; what box.py reads is kept in <run>/ripple.npz.
"""

import argparse
import json
import math
import multiprocessing
import os

import numpy as np

import box as B
import fronts as F

TWIN = dict(fan='fan_weak', crowd='round_weak', round='round_weak', fan_n16='fan_weak_n16', round_n16='round_weak_n16')
SPANS = F.SPAN, *F.WINDOWS
HALF = 16.0                                     # degrees from +y to which the fan reaches (critical.py)
STEP, WIDE = 0.025, 0.2                         # of the curves in time: a value every STEP, over spans WIDE
EXPECTED = [os.path.join(F.HERE, f'expectations_crowd{n}.json') for n in ('', '_n16')]


class Waves:
    """The critical waves of a run: the displacement z and the linear one cap of its lines m (n, 2) at the times t, and per wave
    its (m_y, m_z), |m|, azimuth in degrees, line and frequency there"""

    def __init__(self, name, t, m, z, cap, waves, sol, ly):
        self.name, self.t, self.z, self.cap = name, t, z, cap
        self.amp = math.sqrt(np.sum(waves.amp**2) / 2)
        self.m = np.round(waves.k[:, 1:] * ly).astype(int)
        self.n, self.azimuth = np.hypot(*self.m.T), np.degrees(np.arctan2(self.m[:, 1], self.m[:, 0]))
        index = {tuple(v): i for i, v in enumerate(m)}
        back = np.array([tuple(v) not in index for v in self.m])
        self.line = np.array([index[tuple(-v if b else v)] for v, b in zip(self.m, back)])
        om = waves.omega + 2 * math.pi * waves.k @ np.asarray(sol.V)
        self.om = np.where(back, -om, om)
        self.k = 2 * math.pi * self.n / ly

    def sizes(self, y, span):
        """Per wave the rms over the span of its part of k_t |y| over the rms amplitude, y one of the displacements of the lines"""
        on = (self.t >= span[0] - 1e-9) & (self.t <= span[1] + 1e-9)
        s, out = np.linspace(-1, 1, on.sum()), np.zeros(len(self.m))
        for line in np.unique(self.line):
            i = np.nonzero(self.line == line)[0]
            e = np.exp(-1j * np.outer(self.t[on], self.om[i]))
            c = np.linalg.lstsq(np.concatenate([e, s[:, None] * e], axis=1), y[line, on], rcond=None)[0].reshape(2, -1)
            out[i] = np.sqrt(np.mean(np.abs(c[0] + s[:, None] * c[1])**2, axis=0))
        return self.k * out / self.amp


def groups(w):
    """name: the waves in it"""
    ring, fan, a = np.round(w.n), np.abs(w.azimuth) <= HALF, np.abs(w.azimuth)
    out = {f'{r}': ring == r for r in range(2, 9)}
    out |= {'2 to 4': ring <= 4, '5 to 8': ring >= 5}
    if not fan.all():
        out |= {f'fan {name}': i & fan for name, i in list(out.items())}
        out |= {f'{lo} to {lo + 30} deg': (a >= lo) & (a < lo + 30 + (lo == 150)) for lo in range(0, 180, 30)}
    return out


def numbers(run, twin, spans=SPANS):
    """{group: (size, arrives, share), each per span}, of a run and its twin (Waves)"""
    if not np.array_equal(run.m, twin.m):
        raise SystemExit(f'{run.name} and {twin.name} do not have the same waves')
    s = np.array([[w.sizes(y, span) for w, y in ((run, run.z), (run, run.cap), (twin, twin.z), (twin, twin.cap))] for span in spans])
    out = {}
    for name, i in groups(run).items():
        z, c, z0, c0 = np.linalg.norm(s[..., i], axis=-1).T
        out[name] = [(z / z0).tolist(), (c / c0).tolist(), (z / c * c0 / z0).tolist()]
    return out


def each(run, twin):
    """Per wave m_y, m_z, size and share over F.SPAN"""
    z, c, z0, c0 = (w.sizes(y, F.SPAN) for w, y in ((run, run.z), (run, run.cap), (twin, twin.z), (twin, twin.cap)))
    return np.column_stack([run.m, z / z0, z / c * c0 / z0])


def curves(run, twin, last=1.1):
    """The share of the rings 5 to 8, and of the waves of the fan in them, in time: {'t', '5 to 8', 'fan 5 to 8'}"""
    t = np.arange(0.5 * WIDE + 0.05, last - 0.5 * WIDE + 1e-9, STEP)
    v = numbers(run, twin, [(x - 0.5 * WIDE, x + 0.5 * WIDE) for x in t])
    return dict(t=t.tolist(), **{k: v[k][2] for k in ('5 to 8', 'fan 5 to 8') if k in v})


def read(name, pool):
    """The Waves of a run in OUTDIR, or None if it has not ended"""
    rundir = os.path.join(F.OUTDIR, name)
    record, kept = os.path.join(rundir, f'{name}_front.dat'), os.path.join(rundir, 'ripple.npz')
    if not os.path.exists(record):
        return None
    if not os.path.exists(kept) or os.path.getmtime(kept) < os.path.getmtime(record):
        par, sol, _ = B.waves_of(rundir)
        if B.Record(rundir, par, sol).t[-1] < F.SPAN[1]:
            return None
        b = B.Box(rundir, pool)
        np.savez(kept, t=b.t, m=b.m, z=b.z, cap=b.cap, lin=b.lin)
    par, sol, waves = B.waves_of(rundir)
    v = np.load(kept)
    return Waves(name, v['t'], v['m'], v['z'], v['cap'], waves, sol, float(par['meshlist']['xprobmax2']))


def report(name, got, want=None):
    """The tables of a run, {numbers, curves, waves}, next to the expected ones"""
    v = got['numbers']
    one = lambda x: ' '.join(f'{a:6.3f}' for a in x)                                            # noqa: E731
    print(f'\n{name}, over {TWIN[name]}' + ('; expected in the second line' if want else '') + '\n\n'
          f'                    t = {F.SPAN[0]} to {F.SPAN[1]}             share in time\n'
          '  |m|                 size arrives share   ' + ' '.join(f'{lo:4.2f}-{hi:4.2f}' for lo, hi in F.WINDOWS))
    for key, row in v.items():
        for label, r in ((key, row), ('', want['numbers'].get(key) if want else None)):
            if r:
                print(f'  {label:18s}{one([x[0] for x in r])}    ' + '  '.join(f'{x:7.3f}' for x in r[2][1:]))
    if want:
        rings = [k for k in v if k in want['numbers'] and k.split()[-1].isdigit() and 'to' not in k]
        off = np.array([[v[k][2][j] - want['numbers'][k][2][j] for j in range(len(SPANS))] for k in rings])
        print(f'  share less the expected one, rms over the {len(rings)} rows with one ring:{math.sqrt(np.mean(off[:, 0]**2)):6.3f}; in time '
              + ' '.join(f'{math.sqrt(np.mean(x**2)):.3f}' for x in off[:, 1:].T))
        a, b = (np.array(w['waves'])[:, 3] for w in (got, want))
        print(f'  wave by wave: share {a.mean():.3f} with a spread of {a.std():.3f}, expected {b.mean():.3f} and {b.std():.3f}; '
              f'the difference {np.mean(a - b):.3f} and {np.std(a - b):.3f}, correlation {np.corrcoef(a, b)[0, 1]:.2f}')


def figure(runs, expected, path):
    """The share of the waves of the fan per ring, and in the rings 5 to 8 in time: runs and expected {name: {numbers, curves, waves}}"""
    plt = B.style()
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(10.6, 4.3), sharey=True, constrained_layout=True)
    among = {n: len(v['waves']) for d in (expected, runs) for n, v in d.items()}
    shown = [(n, key, label.format(among[n]), colour, shift) for n, key, label, colour, shift in (
        ('fan', '', 'fan: {} waves within 16°, rms 0.01', B.BLUE, -0.12), ('crowd', 'fan ', 'crowd: the same waves among {}, rms 0.033', B.ORANGE, 0.0),
        ('round', 'fan ', 'round: the same waves among {}, rms 0.01', B.SOFT, 0.12)) if n in among]
    for n, key, label, colour, shift in shown:
        r = np.arange(2, 9)
        if n in expected:
            v, c = expected[n]['numbers'], expected[n]['curves']
            ax.hlines([v[f'{key}{i}'][2][0] for i in r], r + shift - 0.16, r + shift + 0.16, color=colour, lw=2)
            bx.plot(c['t'], c[f'{key}5 to 8'], color=colour, lw=1.6, ls=(0, (4, 3)))
        if n in runs:
            v, c = runs[n]['numbers'], runs[n]['curves']
            ax.plot(r + shift, [v[f'{key}{i}'][2][0] for i in r], 'o', ms=8, color=colour, mec='white', mew=1.2)
            bx.plot(c['t'], c[f'{key}5 to 8'], color=colour, lw=2.2)
        ax.plot([], [], 'o' if n in runs else '-', color=colour, label=label)
    for a in (ax, bx):
        a.axhline(1, color=B.INK, lw=1.2, ls=(0, (1, 2)))
        a.grid(True)
    ax.set(xlabel='$|k_t|L/2\\pi$', xticks=range(2, 9), ylim=(0, 1.15), ylabel='ripple over the linear one',
           title=f'Mean over t = {F.SPAN[0]} to {F.SPAN[1]}' + ('; short lines: expected' if expected else ''))
    bx.set(xlabel='t', xlim=(0, 1.1), title='$|k_t|L/2\\pi$ = 5 to 8 together, in time' + ('; dashed: expected' if expected else ''))
    ax.legend(frameon=False, fontsize=9, loc='lower left')
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('run', nargs='*', default=list(TWIN))
    ap.add_argument('--workers', type=int, default=6)
    args = ap.parse_args()
    expected = {}
    for path in filter(os.path.exists, EXPECTED):
        with open(path) as f:
            expected |= json.load(f)
    waves, runs = {}, {}
    with multiprocessing.Pool(args.workers) as pool:
        for name in args.run:
            for n in (name, TWIN[name]):
                if n not in waves:
                    waves[n] = read(n, pool)
            if waves[name] is None or waves[TWIN[name]] is None:
                print(f'{name} is left out: it or {TWIN[name]} has not ended')
                continue
            both = waves[name], waves[TWIN[name]]
            runs[name] = dict(numbers=numbers(*both), curves=curves(*both), waves=each(*both).tolist())
            report(name, runs[name], expected.get(name))
    if runs:
        fine = not all(n.endswith('n16') for n in runs)
        pick = lambda d: {n.removesuffix('_n16'): v for n, v in d.items() if n.endswith('n16') != fine}         # noqa: E731
        figure(pick(runs), pick(expected), os.path.join(F.OUTDIR, 'crowd.png' if fine else 'crowd_n16.png'))


if __name__ == '__main__':
    main()
