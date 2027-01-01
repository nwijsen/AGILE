"""The waves of alfven20_away and alfven_away_weak (README.md, "Alfven waves"): those of alfven20, all turned to run away from the front,
against B, like the waves from the Sun ahead of a shock that overtakes the wind. An Alfven wave runs along B the way that its k points:
where that is towards the front, k becomes -k. |k|, amplitude and phase stay.

    python away.py [RUN]        # writes alfven_away.txt, which the two runs read (turb_file of shock_wall), from the list of waves of a run
                                # with the waves of alfven20: alfven_weak_n16, if none is named
"""

import argparse
import math
import os

import numpy as np

import make_runs as mp


def turned(path):
    """k/2 pi, the amplitudes, rms 1 together, and the phases (degrees) of the waves in path, and which of them are turned"""
    with open(path) as f:
        b = np.array([line for line in f if line.startswith('# upstream')][0].split()[7:10], dtype=float)
    v = np.loadtxt(path)
    k, a = v[:, 1:4], v[:, 4]
    towards = k @ b > 0
    return np.where(towards[:, None], -k, k) + 0.0, a / math.sqrt(0.5 * np.sum(a**2)), v[:, 5], towards


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('run', nargs='?', default='alfven_weak_n16')
    run = ap.parse_args().run
    k, a, phase, towards = turned(os.path.join(mp.OUTDIR, run, f'{run}_turb.txt'))
    with open(os.path.join(mp.HERE, mp.AWAY), 'w') as f:
        f.write(f'# the {len(k)} Alfven waves of alfven20, {towards.sum()} of them turned to run away from the front as the others do (away.py)\n'
                '# family (2 alfven), k/2 pi along x, y, z, a, phase in degrees\n')
        f.writelines('2 ' + ' '.join(f'{v:.17g}' for v in (*q, x, p)) + '\n' for q, x, p in zip(k, a, phase))
    print(f'{mp.AWAY}: {len(k)} waves, {towards.sum()} turned')


if __name__ == '__main__':
    main()
