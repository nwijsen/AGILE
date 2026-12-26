"""The runs seven and alone against the model that their expectations are from
(expect.seven), ripple against ripple: not only how large it is, but also
where its crests are.

    python check_seven.py [RUN ...]             # default: seven and alone, as far as they have ended

Per line, over F.SPAN: k_y |zeta| over 0.01, the rms of the seven waves, and the
share of the linear ripple for what arrives, of the run and of the model; the
rms of the difference between the two ripples over that of the model; and by
how many degrees the run is late. Then the shares of the lines 2 to 4 and 5 to
8 together, by windows of time, against the frozen ones of the model.
"""

import os
import sys
import tempfile

import numpy as np

import fronts as F
import make_runs as mp
from expect import NH, TMAX, c, share

WHICH = dict(seven=range(7), alone=[6])


def model(name):
    """What expect.seven does, but with the phases of the ripple: the lines, and at the times t the function that gives
    the ripple k_y zeta/0.01 (lines, t) in the shock's frame, with the trapped wave steepening and without"""
    which = WHICH[name]
    with tempfile.TemporaryDirectory() as d:
        par = os.path.join(d, 'run.par')
        with open(par, 'w') as f:
            f.write(mp.par_text('seven', which))
        lin = c.Linear(par, TMAX, cells=64, **(dict(per_period=60, grid=256, first=int(mp.LINES[0])) if len(which) > 1 else dict(per_period=30)))
    z = c.evolve(c.Front(lin, nq=1), own=False, nh=NH if len(which) > 1 else 20)[0]
    orders = sorted(lin.start)

    def at(t):
        turn = [m * lin.ky * lin.amp / 0.01 * np.exp(-1j * m * lin.inter.omega_n * t) for m in orders]
        return (np.array([a * (np.interp(t, lin.t, v[m].real) + 1j * np.interp(t, lin.t, v[m].imag)) for a, m in zip(turn, orders)])
                for v in (z, lin.z))
    return mp.LINES[list(which)], at


def main():
    row = lambda name, v, form='7.3f': print(f'  {name:42s}' + ' '.join(format(x, form) for x in v))                  # noqa: E731
    print('The runs with critical waves against the model of expectations.txt. The phases of the seven were chosen (README.md): with\n'
          'random ones the model has the share 0.77 (0.70 to 0.84) on lines 5 to 8 and 0.91 (0.78 to 1.02) on lines 2 to 4.')
    for name in sys.argv[1:] or [r for r in WHICH if os.path.exists(os.path.join(F.OUTDIR, r, f'{r}_front.dat'))]:
        f = F.Fronts(os.path.join(F.OUTDIR, name))
        if f.t[-1] < F.SPAN[1]:
            continue
        lines, at = model(name)
        x, y = at(f.t)
        k = lines - 1
        run, lin = (f.ky[k, None] * v[k] / 0.01 for v in (f.z, f.lin))
        on = (f.t >= F.SPAN[0]) & (f.t <= F.SPAN[1])
        print(f'\n{name}, t = {F.SPAN[0]} to {F.SPAN[1]}\n')
        row('line k_y L/2 pi', lines, '7d')
        row('ripple k_y |zeta|/0.01, run', F.size(f.t, run))
        row('   model', F.size(f.t, x))
        row('share of the linear one, run', F.size(f.t, run) / F.size(f.t, lin))
        row('   model', F.size(f.t, x) / F.size(f.t, y))
        row('rms of run - model over the model', F.size(f.t, run - x) / F.size(f.t, x))
        row('the run is late by (degrees)', np.degrees(np.angle(np.sum(run * x.conj() * on, axis=1))), '7.1f')
        if len(lines) == 7:
            print('\n  shares of lines 5 to 8 and 2 to 4 together      run            model')
            for span in (F.SPAN, *F.WINDOWS):
                a, b = share(f.t, run, lin, span)[7:], share(f.t, x, y, span)[7:]
                print(f'     t = {span[0]} to {span[1]:<6}' + ' ' * 23 + f'{a[0]:.3f} {a[1]:.3f}    {b[0]:.3f} {b[1]:.3f}')


if __name__ == '__main__':
    main()
