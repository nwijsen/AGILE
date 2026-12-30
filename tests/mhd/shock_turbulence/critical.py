"""The waves of fan, crowd and round (README.md, "Many critical waves"), from the design in ../output/switchon_paper/crowd_design:
critical fast waves, one towards every line (m_y, m_z) of the box of strong3d with 1.5 <= |m| < 8.5, 216 of them. Each is at the
critical angle of its own azimuth, so that each sends a wave behind the front that stays there. The amplitude goes as
|m|**(-5/6): summed over a ring of |m| that is the spectrum of the run seven. The phases are random, from numpy's default_rng(3).
The fan are the 21 of them within 16 degrees of +y.

    python critical.py        # writes critical_fan.txt and critical_all.txt, which the runs read (turb_file of shock_wall)
"""

import math
import os
import tempfile

import numpy as np

import make_runs as mp
from make_runs import sw

HALF = 16.0                     # degrees from +y to which the fan reaches
LOW, HIGH = 1.5, 8.5            # the lines of the waves
RMS = 0.01                      # of the fan
SEED = 3
PAR = {'usr_list': mp.SHOCK, 'mhd_list': {'mhd_gamma': mp.GAMMA}}


def solution():
    """The shock, in the box of the runs"""
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, 'run.par')
        with open(path, 'w') as f:
            f.write(mp.par_text('weak'))
        return sw.ShockSolution(sw.read_par([path]))


def azimuth(m):
    """The direction along the front, degrees from +y"""
    return math.degrees(math.atan2(m[1], m[0]))


def lines(half=180.0):
    """The (m_y, m_z) of the waves within half degrees of +y"""
    n = range(-9, 10)
    return [(i, j) for i in n for j in n if LOW <= math.hypot(i, j) < HIGH and abs(azimuth((i, j))) <= half]


def amplitudes(rms=RMS):
    """{m: a}, with which the fan has the rms amplitude rms"""
    a = {m: math.hypot(*m)**(-5 / 6) for m in lines()}
    s = rms / math.sqrt(0.5 * sum(a[m]**2 for m in lines(HALF)))
    return {m: s * v for m, v in a.items()}


def phases(seed=SEED):
    """{m: phase in degrees at x = y = z = 0, t = 0}"""
    rng = np.random.default_rng(seed)
    return {m: 360 * rng.random() for m in lines()}


def vector(m):
    """k/2 pi of the critical wave towards m"""
    kt = np.array(m) / mp.L
    return np.array([math.hypot(*kt) / math.tan(math.radians(sw.critical_angle(PAR, azimuth(m)))), *kt])


def write(path, ms, seed=SEED):
    a, phase = amplitudes(), phases(seed)
    with open(path, 'w') as f:
        f.write(f'# {len(ms)} critical fast waves (critical.py, seed {seed})\n# family (1 fast), k/2 pi along x, y, z, a, phase in degrees\n')
        for m in ms:
            f.write('1 ' + ' '.join(f'{v:.17g}' for v in (*vector(m), a[m], phase[m])) + '\n')
    return math.sqrt(0.5 * sum(a[m]**2 for m in ms))


def main():
    for name, half in (('fan', HALF), ('all', 180.0)):
        rms = write(os.path.join(mp.HERE, f'critical_{name}.txt'), lines(half))
        print(f'critical_{name}.txt: {len(lines(half))} waves, rms {rms:.6f}')


if __name__ == '__main__':
    main()
