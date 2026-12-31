"""steep3d against weak3d, the same waves on the same cells at rms 1e-4, next to what was expected (README.md, "In space").

    python steep.py [steep3d | steep3d_n16]     # 4 minutes on 6 cores for steep3d, half a minute for steep3d_n16

prints the numbers of box.py --against (box.Against) per ring |m|, by the angle between k_t and y and for all lines together, the
share in time too, each above what the tables of expectations_steep3d.txt have for the run; then how far the single lines are off.
Draws <run>_share.png in the folder of the run: the share per ring in the four windows, with that of the critical waves of fan,
which share a ceiling, on cells as wide.
"""

import argparse
import multiprocessing
import os
import re

import numpy as np

import box as B
import crowd as C
import fronts as F

TWIN = dict(steep3d='weak3d', steep3d_n16='weak3d_n16')
CRITICAL = dict(steep3d='fan', steep3d_n16='fan_n16')
EXPECTED = os.path.join(F.HERE, 'expectations_steep3d.txt')
NAMES = 'size', 'share', 'change', 'rest'
LEAST = 0.015                   # ripple over the rms amplitude at rms 1e-4 of a line that has waves of its own


def tables(name):
    """{(quantity, span): its numbers for the rings, the sectors and all} that EXPECTED has for the run name"""
    with open(EXPECTED) as f:
        text = re.search(rf'^\d\. THE [A-Z]+, {name}\..*?\n\n(.*?)\n\n', f.read(), re.M | re.S)[1]
    out, timed = {}, None
    for words in (line.split() for line in text.splitlines()[1:]):
        if words[1:] == ['in', 'time']:
            timed = words[0]
        else:
            out[(timed, (float(words[2]), float(words[4]))) if timed else (words[0], F.SPAN)] = np.array(words[-12:], dtype=float)
    return out


def report(a, got, want):
    """The tables of the run a.b, {(quantity, span): numbers} as in tables, and its lines one by one"""
    def row(label, v, form='6.3f'):
        print(f'  {label:26s}' + '  '.join(' '.join(f'{x:{form}}' for x in part) for part in np.split(np.asarray(v), (8, 11))))

    b = a.b
    print(f'\n{b.name} against {a.w.name}, per unit of rms amplitude (box.Against), and what {os.path.basename(EXPECTED)} has\n\n'
          '  |m| or angle' + ' ' * 13 + ''.join(f'{r:6d} ' for r in B.RINGS)
          + ''.join(f' {f"{lo}-{hi}":>6s}' for lo, hi in B.SECTORS) + '      all')
    for (name, span), v in got.items():
        row(f'{name}, {span[0]:4.2f} to {span[1]:4.2f}', v)
        row('  expected', want[name, span])
        row('  run less expected', v - want[name, span], '+6.3f')
    ones = [np.arange(len(b.m)) == j for j in range(len(b.m))]
    run = np.array([[a.of(i)[0]] + [a.of(i, span)[1] for span in F.WINDOWS] for i in ones])
    file = B.expected(EXPECTED, b.name)
    file, own, ring = np.array([file[tuple(m)] for m in b.m]), a.w.slope(a.w.z) > LEAST, np.round(b.n)
    print(f'\n  Line by line, {own.sum()} lines with waves of their own: rms of run less expected, rings and all, and correlation')
    for j, name in enumerate(['size, 0.60 to 1.10'] + [f'share, {lo:4.2f} to {hi:4.2f}' for lo, hi in F.WINDOWS]):
        rms = [np.sqrt(np.mean((run - file)[i, j]**2)) for i in (*(own & (ring == r) for r in B.RINGS), own)]
        row(name, [*rms, np.corrcoef(run[own, j], file[own, j])[0, 1]])


def figure(name, got, want, path):
    """The share per ring in the four windows: the run, what was expected of it, and the critical waves of fan"""
    plt = B.style()
    fig, axes = plt.subplots(1, 4, figsize=(12.6, 3.7), sharey=True, constrained_layout=True)
    fan, r = CRITICAL[name], B.RINGS
    there = os.path.exists(os.path.join(F.OUTDIR, fan, 'ripple.npz'))
    critical = C.numbers(C.read(fan, None), C.read(C.TWIN[fan], None)) if there else None
    for j, (ax, span) in enumerate(zip(axes, F.WINDOWS), 1):
        ax.axhline(1, color=B.INK, lw=1.2, ls=(0, (1, 2)))
        if critical:
            ax.plot(r[1:], [critical[f'{i}'][2][j] for i in r[1:]], 'o', ms=7, color=B.SOFT, mec='white', mew=1,
                    label=f'{fan}: 21 critical waves\nwithin 16°, rms 0.01')
        ax.hlines(want['share', span][:8], r - 0.36, r + 0.36, color=B.ORANGE, lw=2, label='expected')
        ax.plot(r, got['share', span][:8], 'o', ms=7, color=B.BLUE, mec='white', mew=1, label=f'{name}: turbulence,\nrms 0.02')
        ax.set(xlabel='$|k_t|L/2\\pi$', xticks=r, title=f't = {span[0]:g} to {span[1]:g}')
        ax.grid(True)
    axes[0].set(ylabel='ripple over the linear one', ylim=(0.5, 1.1))
    axes[0].legend(frameon=False, fontsize=9, loc='lower left')
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('run', nargs='?', default='steep3d', choices=TWIN)
    ap.add_argument('--workers', type=int, default=6)
    args = ap.parse_args()
    with multiprocessing.Pool(args.workers) as pool:
        a = B.Against(*(B.Box(os.path.join(F.OUTDIR, name), pool) for name in (args.run, TWIN[args.run])))
    want, lines = tables(args.run), [i for _, i in B.groups(a.b)]
    got = {(name, span): np.array([a.of(i, span)[NAMES.index(name)] for i in lines]) for name, span in want}
    report(a, got, want)
    figure(args.run, got, want, os.path.join(a.b.rundir, f'{args.run}_share.png'))


if __name__ == '__main__':
    main()
