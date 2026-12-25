"""The upstream plasma of a run against the exact sum of the waves that its
inflow carries (README.md, "The inflow").

For every snapshot, between the inflow and the front:

  - in windows of x: the rms of the sum, of the difference from it, and the
    amplitude of the run's waves over the exact one in bands of |k|, a least
    squares fit of the bands' own fields to the run's, in all variables;
  - per line k_y = m/L: the energy of the run, of the exact sum, and of the
    spectrum that was asked for;
  - div B, by central differences of fourth order, of the run and of the exact
    sum on the same cells, and the GLM variable psi.

    python inflow.py RUNDIR [--window W]
"""

import argparse
import glob
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'shock_wall'))
import plot_waves as pw  # noqa: E402
import shock_waves as sw  # noqa: E402
from shock_rh import ShockSolution  # noqa: E402

NBANDS = 6


class Explicit(sw.Turbulence):
    """The waves of a run that gives them one by one (wave_mode), as a
    Turbulence"""

    def __init__(self, sol, par):
        waves = [sw.IncidentWave(sol, par, n) for n in range(sw.n_waves(par))]
        self.q0, self.gamma, self.params = sol.upstream(), sol.gamma, {}
        self.family = [w.mode for w in waves]
        self.k = np.array([w.kvec for w in waves]) / (2 * math.pi)
        self.dq = np.array([w.dq for w in waves])
        self.amp, self.omega, self.vgx = (np.array([getattr(w, k) for w in waves]) for k in ('amp', 'omega', 'vgx'))
        self.phase = np.degrees([w.phi0 for w in waves])
        self.vph = np.array([w.c for w in waves])


def waves_of(rundir):
    """The parameters of a run, its shock and the waves of its inflow"""
    par = sw.read_par([os.path.join(rundir, 'run.par')])
    sol = ShockSolution(par)
    if par['usr_list'].get('turb_nmodes', 0):
        name = par['filelist']['base_filename']
        return par, sol, sw.Turbulence(os.path.join(rundir, f'{name}_turb.txt'))
    return par, sol, Explicit(sol, par)


def scales(sol):
    """What the variables are measured in, so that their squares add up to the
    energy of a wave: rho v^2/2 + dp^2/(2 gamma p) + dB^2/2; rho is left out"""
    return np.array([np.inf, *[1 / math.sqrt(sol.rho1)] * 3, math.sqrt(sol.gamma * sol.p1), 1, 1, 1])


def bands(waves, n=NBANDS):
    """Edges of n equal steps of ln |k|/2 pi over the waves, and the band of each"""
    k = np.linalg.norm(waves.k, axis=1)
    lo, hi = (waves.params.get(key, f(k)) for key, f in (('turb_kmin', np.min), ('turb_kmax', np.max)))
    edges = lo * (hi / lo)**(np.arange(n + 1) / n) if hi > 1.001 * lo else np.array([lo, hi])
    return edges, np.clip(np.searchsorted(edges, k, side='right') - 1, 0, len(edges) - 2)


def band_fields(waves, band, nb, x, y, t):
    """The exact field of each band of waves as a complex one, (nb, nx, ny, 8):
    the band is its real part"""
    out = np.zeros((nb, len(x), len(y), 8), dtype=complex)
    a = waves.dq * np.exp(1j * (np.radians(waves.phase) - waves.omega * t))[:, None]
    for b in range(nb):
        for ky in np.unique(waves.k[band == b, 1]):
            i = np.nonzero((band == b) & (waves.k[:, 1] == ky))[0]
            ax = np.exp(2j * math.pi * np.outer(x, waves.k[i, 0])) @ a[i]
            out[b] += ax[:, None] * np.exp(2j * math.pi * ky * y)[None, :, None]
    return out


def fit(field, bands_field):
    """The complex amplitude of each band in the field, by least squares"""
    a = bands_field.reshape(len(bands_field), -1)
    a = np.concatenate([a.real, -a.imag])
    c = np.linalg.solve(a @ a.T, a @ field.ravel())
    return c[:len(c) // 2] + 1j * c[len(c) // 2:]


def divergence(b, dx, dy):
    """div B of (nx, ny, 3) by fourth order central differences, without the
    first and last two cells in x; y is periodic"""
    dbx = (8 * (b[3:-1, :, 0] - b[1:-3, :, 0]) - (b[4:, :, 0] - b[:-4, :, 0])) / (12 * dx)
    r = lambda n: np.roll(b[2:-2, :, 1], -n, axis=1)            # noqa: E731
    return dbx + (8 * (r(1) - r(-1)) - (r(2) - r(-2))) / (12 * dy)


def requested(par, m, ly, n=4000):
    """The share of the waves' sum of a**2 that the isotropic spectrum asked
    for puts on the lines +-m, as the draw does it: the strip around each,
    cut off at turb_kmax"""
    u = par['usr_list']
    lo, hi, p = u['turb_kmin'], u['turb_kmax'], u.get('turb_slope', -5 / 3)
    k = lo * (hi / lo)**((np.arange(n) + 0.5) / n)
    w = k**(p + 1)
    # of a ring |k|, the part with |k_y| below e
    below = lambda e: 2 / math.pi * np.arcsin(np.clip(e / k, 0, 1))     # noqa: E731
    lines = np.arange(int(hi * ly) + 1)
    part = [np.sum(w * (below((j + 0.5) / ly) - (below((j - 0.5) / ly) if j else 0))) for j in lines]
    part[-1] += np.sum(w * (1 - below((lines[-1] + 0.5) / ly)))
    return float(part[m] / np.sum(w)) if m < len(part) else 0.0


def report(rundir, window):
    par, sol, waves = waves_of(rundir)
    name, scale = par['filelist']['base_filename'], scales(sol)
    edges, band = bands(waves)
    nb = len(edges) - 1
    turb = bool(waves.params)
    print(f'{name}: {len(waves)} waves, rms amplitude {math.sqrt(np.sum(waves.amp**2) / 2):.4g}')
    for f in sorted(glob.glob(os.path.join(rundir, f'{name}[0-9]*.dat'))):
        cube = pw.read_cube(f, sol.gamma)
        x, y, t = cube['x'], cube['y'], cube['t']
        dx, dy = x[1] - x[0], y[1] - y[0]
        flat = np.abs(cube['q'] - cube['q'][:, :, :1]).max()
        up = x < sol.shock_position(t) - 12 * dx
        x, q, psi = x[up], cube['q'][up][:, :, 0] - waves.q0, cube['psi'][up][:, :, 0]
        exact = band_fields(waves, band, nb, x, y, t)
        total = exact.real.sum(axis=0)
        rms = lambda v: math.sqrt(np.mean(np.sum((v / scale)**2, axis=-1)))          # noqa: E731
        print(f'\nt = {t:.3f}, x from 0 to {x[-1] + dx / 2:.3f}, {len(x)} x {len(y)} cells (largest variation along z {flat:.0e})')
        print(f'  all: rms of the difference over that of the sum {rms(q - total) / rms(total):.2e}, largest difference of a cell over the '
              f'rms {np.abs((q - total) / scale).max() / rms(total):.2e}; rms of the density {np.std(q[..., 0]):.3e}, of the sum {np.std(total[..., 0]):.3e}')
        print('  |k|/2 pi of the bands ' + ' '.join(f'{lo:5.2f}-{hi:<5.2f}' for lo, hi in zip(edges, edges[1:])))
        print('  x window      difference   amplitude over the exact one, and phase lead (degrees), per band')
        n = max(1, int(round(x[-1] / window)))
        for w in np.array_split(np.arange(len(x)), n):
            c = fit(q[w] / scale, exact[:, w] / scale)
            print(f'  {x[w[0]] - dx / 2:5.3f}-{x[w[-1]] + dx / 2:5.3f}   {rms(q[w] - total[w]) / rms(total[w]):8.2e}     '
                  + ' '.join(f'{abs(v):6.4f}{np.degrees(np.angle(v)):+5.1f}' for v in c))
        c = fit(q / scale, exact / scale)
        e = np.array([np.sum(waves.amp[band == b]**2) for b in range(nb)]) / np.sum(waves.amp**2)
        print('  whole region               ' + ' '.join(f'{abs(v):6.4f}{np.degrees(np.angle(v)):+5.1f}' for v in c))
        if turb:
            p = waves.params['turb_slope'] + 1
            want = np.diff(edges**p if p else np.log(edges))
            print('  share of the amplitude squared in the band, run  ' + ' '.join(f'{v:6.4f}' for v in np.abs(c)**2 * e))
            print('                                          asked for ' + ' '.join(f'{v:6.4f}' for v in want / want.sum()))
            print(f'  turb_amp of the run {math.sqrt(np.sum(np.abs(c)**2 * e) * np.sum(waves.amp**2) / 2):.6g}, asked for {waves.params["turb_amp"]:g}')
        # per line: the energy, and what the draw gives the lines
        ly = float(par['meshlist']['xprobmax2'])
        lines = np.arange(int(round(np.abs(waves.k[:, 1]).max() * ly)) + 1)
        spec = lambda v: np.array([np.sum(np.abs(np.fft.fft(v / scale, axis=1)[:, sorted({m, -m % len(y)})])**2) for m in lines])     # noqa: E731
        er, ee = spec(q), spec(total)
        print('  line k_y L                ' + ' '.join(f'{m:7d}' for m in lines))
        print('  energy, run/exact         ' + ' '.join(f'{v:7.4f}' for v in er / np.maximum(ee, 1e-300)))
        if turb:
            on = np.array([np.sum(waves.amp[np.abs(np.abs(waves.k[:, 1]) * ly - m) < 0.5]**2) for m in lines]) / np.sum(waves.amp**2)
            print('  its share of a**2, drawn  ' + ' '.join(f'{v:7.4f}' for v in on))
            print('                 asked for  ' + ' '.join(f'{requested(par, m, ly):7.4f}' for m in lines))
        kb = 2 * math.pi * math.sqrt(np.sum((np.linalg.norm(waves.k, axis=1) * np.linalg.norm(waves.dq[:, 5:], axis=1))**2) / 2)
        size = lambda v: float(np.sqrt(np.mean(v**2)))                  # noqa: E731
        d, de = divergence(q[..., 5:7], dx, dy), divergence(total[..., 5:7], dx, dy)
        print(f'  div B over the rms of |k||dB| ({kb:.3g}): run rms {size(d) / kb:.2e}, largest {np.abs(d).max() / kb:.2e}; exact sum on the same '
              f'cells rms {size(de) / kb:.2e}; psi over the rms of |dB| {size(psi) / size(np.linalg.norm(q[..., 5:], axis=-1)):.2e}', flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('rundir')
    ap.add_argument('--window', type=float, default=0.15, help='length of the windows in x')
    args = ap.parse_args()
    report(args.rundir, args.window)


if __name__ == '__main__':
    main()
