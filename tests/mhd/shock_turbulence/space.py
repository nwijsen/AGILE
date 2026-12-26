"""The ripple that a wave of each kind in space makes, run against linear theory
(README.md, "In space, and with other waves"), from the run space of
make_runs.py: eight weak waves in a small 3D box, each with its own (k_y, k_z).

    python space.py [RUNDIR] > space.txt

prints per wave the ripple k_t |zeta| over its amplitude, by the theory
(fronts.Theory) for the amplitude with which it arrives, fronts.D cells ahead of
the front, and in the run over that, as rms over t = 0.1 to 0.4. The ripple of the
run is the mass deficit from there to CLEAR cells behind the front, less what the
theory has in the waves there; it should not depend on CLEAR, so there are three.
"""

import math
import os
import sys

import numpy as np

import fronts as F
from fronts import em, sw

CLEAR = 6, 8, 10
START = 0.1
DT = 0.000625


def main():
    rundir = sys.argv[1] if len(sys.argv) > 1 else os.path.join(F.OUTDIR, 'space')
    par = sw.read_par([os.path.join(rundir, 'run.par')])
    sol = sw.ShockSolution(par)
    rec = F.Record(rundir, par, sol)
    t, d = rec.t, F.D * rec.dx
    fine = np.arange(int(1.3 * t[-1] / DT)) * DT
    spec = em.Spectrum(fine, 3000.0)
    on = t >= START - 1e-9
    rms = lambda v: math.sqrt(np.mean(np.abs(v[on])**2))                    # noqa: E731
    print(f'{rundir}: t = {START} to {t[-1]:.2f}, {1 / rec.dx:.0f} cells per unit length\n')
    print('             lines   angle to   cells per     ripple,   run over theory, read to\n'
          '  wave      y    z     normal  wavelength      theory   '
          + '  '.join(f'{n:2d}' for n in CLEAR) + ' cells behind the front')
    for i in range(sw.n_waves(par)):
        w = sw.IncidentWave(sol, sw.one_wave(par, i))
        k, kt = np.linalg.norm(w.kvec), w.kvec[1:3]
        rec.q = [rec.f[:, 0], rec.component(kt)]
        om, kx = w.omega + w.kvec @ np.asarray(sol.V), w.kvec[0]
        a = w.dq * np.exp(1j * (w.phi0 + kx * sol.x_start))
        out, behind, z = F.Theory(sol, kt, spec).solve(spec.om, (1j / (spec.om - om))[:, None] * a)
        at = lambda f: em.resample(fine, spec.back(f)[:, None], t)[:, 0]    # noqa: E731
        exact = a * np.exp(-1j * (kx * d + om * t))[:, None]
        arrives = np.sum(exact.conj() * rec.at(rec.q[1], -d), axis=1) / np.sum(np.abs(exact)**2, axis=1)
        ahead = a[0] * np.exp(-1j * om * t) * (1 - np.exp(-1j * kx * d)) / (1j * kx)
        z, run = at(z) * arrives, []
        for b in np.array(CLEAR) * rec.dx:
            mass = ahead + at(np.sum(behind[..., 0] * (np.exp(1j * out * b) - 1) / (1j * out), axis=1))
            run.append(rec.deficit(b) - rec.deficit(-d) + mass * arrives / (sol.rho2 - sol.rho1))
        unit = np.linalg.norm(kt) / w.amp
        size = np.array([rms(v) for v in run]) * unit
        print(f'  {w.mode:7s} {kt[0] * w.ly / 2 / math.pi:3.0f}  {kt[1] * w.lz / 2 / math.pi:3.0f}   {math.degrees(math.acos(kx / k)):8.1f}'
              f'  {2 * math.pi / k / rec.dx:10.0f}  {rms(z) * unit:10.4f}   '
              + (' '.join(f'{v:.3f}' for v in size / rms(z) / unit) if rms(z) * unit > 1e-6 else
                 ' '.join(f'{v:.4f}' for v in size) + ', not over the theory'))


if __name__ == '__main__':
    main()
