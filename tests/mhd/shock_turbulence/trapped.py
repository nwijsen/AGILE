"""How strongly the scheme damps the waves that stay behind the front in the linear twins of fan, crowd and round, and these runs next to
the forecast that has that damping (expectations_crowd_addendum.txt; README.md, "Many critical waves").

expectations_crowd.json has those waves damped as a lone wave is in a periodic box (box.damping, from ../wave_damping). Among many
waves the scheme takes S times that. front3d, the program of the forecast, was run with S = 1 and with S = 0.4, its linear twins too;
expectations_crowd_addendum.json has the ripple of these twins and, for each run, what is expected at S = 0.55. A twin of AGILE has the
S at which that of front3d has the same ripple, linearly in ln S. The ripple is that of the rings 5 to 8, over the linear theory with
S = 1 for what arrives, for AGILE of a captured front.

    python trapped.py [RUN ...]       # default: those of crowd.py that have ended

prints this per twin, over t = 0.6 to 1.1 and in time, then the tables of crowd.py next to the numbers of the addendum, and draws
OUTDIR/trapped.png, or trapped_n16.png for the runs at 16 cells. It reads the runs as crowd.py does.
"""

import argparse
import json
import multiprocessing
import os

import numpy as np

import crowd as C
import fronts as F

ADDENDUM = os.path.join(F.HERE, 'expectations_crowd_addendum.json')
LOW = 0.4                                       # S of the second of the two twins of front3d


def ripple(w):
    """The ripple of a twin (crowd.Waves) on the rings 5 to 8 over the linear theory, per span of crowd.SPANS"""
    on = C.groups(w)['5 to 8']
    size = lambda y, span: np.linalg.norm(w.sizes(y, span)[on])                                 # noqa: E731
    return np.array([size(w.z, span) / size(w.cap, span) for span in C.SPANS])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('run', nargs='*', default=list(C.TWIN))
    ap.add_argument('--workers', type=int, default=6)
    args = ap.parse_args()
    with open(ADDENDUM) as f:
        want = json.load(f)
    waves, runs = {}, {}
    with multiprocessing.Pool(args.workers) as pool:
        for name in args.run:
            for n in (name, C.TWIN[name]):
                if n not in waves:
                    waves[n] = C.read(n, pool)
    names = [n for n in args.run if waves[n] and waves[C.TWIN[n]]]
    print(f"the ripple of the linear twins over the linear theory, rings 5 to 8:\n{'':28s}t = {F.SPAN[0]} to {F.SPAN[1]}      "
          + '  '.join(f'{a:4.2f}-{b:4.2f}' for a, b in F.WINDOWS))
    for twin in dict.fromkeys(C.TWIN[n] for n in names):
        got, (lone, low) = ripple(waves[twin]), np.array(want['twins'][twin])
        for label, x in ((twin, got), ('  front3d, S = 1', lone), (f'  front3d, S = {LOW}', low),
                         ('  S', LOW**((got - lone) / (low - lone)))):
            print(f'  {label:26s}{x[0]:10.3f}       ' + '  '.join(f'{v:9.3f}' for v in x[1:]))
    for n in names:
        both = waves[n], waves[C.TWIN[n]]
        runs[n] = dict(numbers=C.numbers(*both), curves=C.curves(*both), waves=C.each(*both).tolist())
        C.report(n, runs[n], want[n])
    for suffix in ('', '_n16'):
        of = lambda d: {n.removesuffix('_n16'): d[n] for n in names if n.endswith('_n16') == bool(suffix)}   # noqa: B023, E731
        if of(runs):
            C.figure(of(runs), of(want), os.path.join(F.OUTDIR, f'trapped{suffix}.png'))


if __name__ == '__main__':
    main()
