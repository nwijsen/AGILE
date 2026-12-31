"""steep3d against weak3d, the same waves on the same cells at rms 1e-4, next to what was expected (README.md, "In space").

    python steep.py [steep3d | steep3d_n16]     # half a minute on 5 cores

prints the numbers of box.py --against (box.Against) per ring |m|, by the angle between k_t and y and for all lines together, the
share in time too, each above what the tables of expectations_steep3d.txt have for the run; then how far the single lines are off,
and how steep the waves are just ahead of the front, from its record. That lacks the lines that only steepening fills: the snapshots
have them, 8 cells ahead of the front in box.py and everywhere ahead of it here, next to the same waves on cells twice as wide.
Draws <run>_share.png in the folder of the run: the share per ring in the four windows, with that of the critical waves of fan,
which share a ceiling, on cells as wide.
"""

import argparse
import glob
import multiprocessing
import os
import re

import numpy as np
from scipy.ndimage import maximum_filter

import box as B
import crowd as C
import fronts as F

TWIN = dict(steep3d='weak3d', steep3d_n16='weak3d_n16')
CRITICAL = dict(steep3d='fan', steep3d_n16='fan_n16')
WIDER = dict(steep3d='steep3d_n16')     # the same waves on cells twice as wide
EXPECTED = os.path.join(F.HERE, 'expectations_steep3d.txt')
NAMES = 'size', 'share', 'change', 'rest'
LEAST = 0.015                   # ripple over the rms amplitude at rms 1e-4 of a line that has waves of its own
AHEAD = 0.05                    # how far ahead of the front the snapshots are read: 8 of the wider cells
APART = 0.02                    # steep places that are closer than this along every axis count as one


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


def compression(args):
    """-div v of the line m of a run, D cells ahead of the front at the times of its record: of the plasma, of the waves as they start"""
    rundir, m = args
    par, sol, waves, rec = B.load(rundir)
    ly = float(par['meshlist']['xprobmax2'])
    kt, x = 2 * np.pi * np.array(m) / ly, (np.arange(5) - 2 - B.D) * rec.dx
    diff = np.array([1, -8, 0, 8, -1]) / (12 * rec.dx)
    both = rec.at(rec.component(kt), x), B.Line(waves, sol, m, ly).field(x, rec.t)
    return [-(q[..., 1] @ diff + 1j * q[:, 2, 2:4] @ kt) for q in both]


def arriving(b, pool):
    """How steep the waves of the run b are just ahead of the front"""
    c = np.array(pool.map(compression, [(b.rundir, tuple(int(v) for v in m)) for m in b.m], chunksize=1))
    f = np.zeros((96, 96, *c.shape[1:]), dtype=complex)                 # as B.plane, on a finer grid
    f[b.m[:, 0], b.m[:, 1]] = c
    top = (np.fft.ifft2(f, axes=(0, 1)).real * 96**2).max(axis=(0, 1))
    at, on = [int(np.argmin(np.abs(b.rec.t - t))) for t in np.arange(1, 7) * 0.2], b.rec.t > 0.1
    over = top[0] / top[1]
    print(f'  {b.name:14s}' + ' '.join(f'{over[i]:6.3f}' for i in at) + '     ' + ' '.join(f'{f(over[on]):6.3f}' for f in (np.min, np.median, np.max))
          + f'      {top[0, on].max() / top[1, on].max():6.3f}')


def snapshots(name):
    """{time: path} of the snapshots of a run"""
    out = {}
    for path in glob.glob(os.path.join(F.OUTDIR, name, f'{name}_snap[0-9]*.dat')):
        with open(path, 'rb') as f:
            out[round(B.pw.dfu.get_header(f)['time'], 3)] = path
    return out


def upstream(name, path):
    """-div v in a snapshot of the run name, (planes, ny, nz), from its third plane of cells to AHEAD before the front, by central
    differences of fourth order: of the plasma, and of the waves as they start. And the width of the cells"""
    _, sol, waves, rec = B.load(os.path.join(F.OUTDIR, name))
    dfu, dx = B.pw.dfu, rec.dx
    with open(path, 'rb') as f:
        head = dfu.get_header(f)
        _, ixs, offsets, ghost, _ = dfu.get_tree_info(f)
        n, (_, ny, nz) = np.array(head['block_nx']), head['domain_nx']
        planes = int((sol.shock_position(head['time']) - AHEAD) / dx + 0.5) + 2
        v = np.zeros((3, planes, ny, nz), dtype=np.float32)
        for i, offset, g in zip((ixs - 1) * n, offsets, ghost):
            if i[0] < planes:
                w = dfu.strip_ghost(dfu.get_single_block_data(f, offset, dfu.block_shape_with_ghost(head, g), head['size_real']), head, g)
                w = w[:planes - i[0]]
                v[:, i[0]:i[0] + n[0], i[1]:i[1] + n[1], i[2]:i[2] + n[2]] = np.moveaxis(w[..., 1:4] / w[..., :1], -1, 0)     # rho, m1 to m3
    kt, a = waves.lines((np.arange(planes) + 0.5) * dx, head['time'])
    m, start = np.round(kt * (ny * dx, nz * dx)).astype(int), np.zeros(v.shape, dtype=np.complex64)
    start[:, :, m[:, 0], m[:, 1]] = (a[..., 1:4] * np.exp(1j * np.pi * dx * kt.sum(axis=1))[:, None, None]).T
    start = np.fft.ifft2(start, axes=(2, 3)).real * ny * nz
    diff = np.array([1, -8, 0, 8, -1]) / (12 * dx)
    return *(-sum(c * (u[0, j:planes - 4 + j] + np.roll(u[1, 2:-2], 2 - j, axis=1) + np.roll(u[2, 2:-2], 2 - j, axis=2)) for j, c in enumerate(diff))
             for u in (v, start)), dx


def steepest(args):
    """How steep the waves of a run are ahead of the front at a time t, with a snapshot of it and one of the same waves on wider cells"""
    (c, start, dx), (wide, _, twice) = upstream(*args[1]), upstream(*args[2])
    top, near = (maximum_filter(q, 2 * round(APART / d) + 1, mode=('nearest', 'wrap', 'wrap')) for q, d in ((c, dx), (wide, twice)))
    i, j, k = np.nonzero((c == top) & (c > 2 * np.sqrt(np.mean(c**2))))
    i, j, k = (q[(i > 0) & (i < len(c) - 1)] for q in (i, j, k))
    ratio, first = c[i, j, k] / near[np.clip(i // 2 - 1, 0, len(wide) - 1), j // 2, k // 2], np.argmax(c[i, j, k])
    return (f'  {args[0]:4.2f}  {c.max():7.3f}  {c.max() / start.max():7.3f}  {ratio[first]:7.3f}   {len(i):6d}   {np.median(ratio):7.3f}    '
            + ' '.join(f'{x:5.3f}' for x in np.sort(ratio)[::-1][:4]))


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
        print(f'\nThe largest compression -div v {B.D} cells ahead of the front, on the lines of the record, over that of the waves as they start\n'
              'at t = 0.2 to 1.2 in steps of 0.2; the smallest, the median and the largest of this over all times after 0.1; and the largest of\n'
              'all times over the largest of those waves\n')
        for b in (a.b, a.w):
            arriving(b, pool)
        fine, wide = snapshots(args.run), snapshots(WIDER.get(args.run, ''))
        both = sorted(set(fine) & set(wide))
        if both:
            print(f'\nAnywhere from the inflow to {AHEAD} before the front, from the snapshots: the largest compression, over that of the waves as they start,\n'
                  f'and over that at the same place in {WIDER[args.run]}, on cells twice as wide: 2 where a wave has broken, as it is as many cells wide in\n'
                  'both. The last also for all places above twice the rms: how many, median, and the four largest\n\n'
                  '     t  largest     start    wider   places    median    largest')
            print('\n'.join(pool.map(steepest, [(t, (args.run, fine[t]), (WIDER[args.run], wide[t])) for t in both])))
    want, lines = tables(args.run), [i for _, i in B.groups(a.b)]
    got = {(name, span): np.array([a.of(i, span)[NAMES.index(name)] for i in lines]) for name, span in want}
    report(a, got, want)
    figure(args.run, got, want, os.path.join(a.b.rundir, f'{args.run}_share.png'))


if __name__ == '__main__':
    main()
