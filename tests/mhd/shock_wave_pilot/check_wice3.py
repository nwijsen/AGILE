"""The strongly driven runs of wice3 (README.md, "What the driven fronts of
the third batch showed") against their frozen predictions, by the rule frozen
with them (points 1, 5 and 6 of wice3_predictions.txt); and, made after the
runs, why the frozen model levels off too low.

The frozen model (second_order.steepen) has the front's quadratic terms as
steady coefficients: gamma per pair of harmonics, c+ and c- for the incident
wave. They have in them the field that every pair of waves behind the front
makes, and so the emitted wave's own steepening, the field of the pair of that
wave with itself. split() leaves that out, everywhere or only of the terms that
act back on a lower harmonic (the pairs n1, -n2, and c-). Those are what takes
too much off the ripple; the sums n1 + n2 need it for the second harmonic.
ceiling.py follows the same steepening in time.

    python check_wice3.py [--workers N]     # wice3_driven.txt in OUTDIR
"""
import argparse
import json
import os
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import ceiling as c
import ceiling_age
import emission as e
import off_critical as o
import predict_wice3 as p
import second_order
import shocklets as sh

sw, OUTDIR = c.sw, c.OUTDIR
RUNS = {0.01: ('wice_em_e001_n128', 'wice_em_e001_n64'), 0.003: ('wice_em_e0003_n128', 'wice_em_e0003_n64')}
AGES = (1.0, 1.5, 2.0, 2.5)
NMAX = 16


def row(v, w='6.2f'):
    return p.f(v, w)


def predictions():
    with open(os.path.join(OUTDIR, 'wice3_predictions.json')) as f:
        return json.load(f)


def reading(name):
    """Points 1 and 5 on a run: lines, and whether point 5 holds"""
    d, twice = predictions(), 2 if name.endswith('_n64') else 1
    pr, number = d['runs'][name], lambda v: complex(*v) if isinstance(v, list) else v
    err = {int(k): dict(delta=number(v['total']), factor=number(v['driven'])) for k, v in d['scheme']['4.0'].items() if 'driven' in v}
    r = e.driven_run(p.record(name), err)
    t, tt, ky = r['t'], np.array(pr['t']), abs(r['inter'].kt[0])
    slope, second = np.abs(r['run'][1]) * ky, 2 * np.abs(r['run'][2]) / np.maximum(np.abs(r['run'][1]), 1e-12)
    s, two, kink = p.at(t, slope, tt), p.at(t, second, tt), p.kink(t, second)
    big = slope[t <= t[-1] - 0.15].max()
    out = [f'{name}: at t =               {row(tt)}', f'   |zeta| k_y/eps               {row(s)}   largest {big:.2f}; kink at {kink:.2f}',
           f'   over the linear theory       {row(s / pr["linear"])}']
    for lab in ('theory', 'scheme'):
        when, q = pr['kink ' + lab], np.array(pr['two ' + lab])
        m = (tt >= 0.2) & (tt <= when + 0.4)
        met = (np.all(np.abs(s / pr[lab] - 1) <= twice * np.where(tt <= when, 0.06, 0.12)),
               np.all(np.abs(two - q)[m] <= twice * np.maximum(0.25 * q, 0.01)[m]), abs(kink / when - 1) <= 0.25 * twice)
        out.append(f'   over the prediction, {lab}  {row(s / pr[lab])}   largest {big / pr["largest " + lab][0]:.2f}, kink {kink / when:.2f}; '
                   + ', '.join(f'{k} {"met" if v else "missed"}' for k, v in zip(('slope', '2:1', 'kink'), met)))
    five = s[-1] / pr['linear'][-1] < 0.6, abs(big / pr['largest scheme'][0] - 1) <= 0.12, abs(kink / pr['kink scheme'] - 1) <= 0.25
    out.append('   point 5: below 0.6 of the linear theory at the end, the largest slope within 12%, the kink within 25%: '
               + ', '.join('met' if v else 'missed' for v in five))
    return out, all(five)


def shocklets(eps):
    """Point 6 for one amplitude: lines, the bins met and counted"""
    sh.XN, sh.EDGES = o.XN, np.arange(0.02, 0.4201, 0.02)
    pr = np.array(predictions()['shocklets'][f'{eps:g}']['scheme'])
    seen = o.forms(*(sh.Run(n, keep=False) for n in RUNS[eps]))[1]
    tol, last = (0.15, 0.85) if eps == 0.01 else (0.3, 1.85)
    counted = (o.XN >= p.NEAREST - 1e-9) & ~(pr > last)
    ok = np.where(np.isfinite(pr), np.abs(seen - pr) <= tol, ~np.isfinite(seen)) & counted
    return ([f'shocklets by two resolutions, eps = {eps:g}: at x_N = {row(o.XN, "6.3f")}', f'   run                                         {row(seen)}',
             f'   predicted, scheme                           {row(pr)}   met {ok.sum()} of {counted.sum()} counted'], ok.sum(), counted.sum())


def split(front, em):
    """Side.pair without the emitted wave's own steepening: what a pair of that wave with itself drives of its harmonic"""
    whole, down = second_order.Side.pair, np.asarray(em.down.q0)
    ke = em.kx[int(np.argmin(np.abs(em.kx - front.kc)))]

    def pair(self, a, b):
        (na, ka, va, wa), (nb, kb, vb, wb) = a, b
        n, kap = na + nb, ka + kb
        if n == 0 or not np.allclose(self.q0, down) or max(abs(ka / na - ke), abs(kb / nb - ke)) > 1 or abs(kap / n - ke) > c.NEAR:
            return whole(self, a, b)
        s = -1j * (self.advects(va, [kb, nb * self.ky, 0]) @ vb + self.advects(vb, [ka, na * self.ky, 0]) @ va)
        w, r = np.linalg.eig(sw.matrix(self.q0, self.gamma, [kap, n * self.ky, 0]))
        x = np.linalg.solve(r, 0.5 * s if a is b else s)
        j = int(np.argmin(np.abs(w - front.omega(np.array([kap]), n)[0])))
        off = np.arange(8) != j
        x[j] = 0
        x[off] /= 1j * (w - wa - wb)[off]
        return kap, r @ x, 0 * s
    return pair


def models(job):
    """One model of a run, at the times at which the run reaches AGES: the slope over the ceiling rule and the second
    harmonic of it over the first; then the times and the rule, or gamma and c- of steepen"""
    name, what = job
    par = os.path.join(OUTDIR, name, 'run.par')
    pp = sw.read_par([par])
    tmax, run = float(pp['stoplist']['time_max']), c.read(os.path.join(OUTDIR, name))
    r = c.rule(par, tmax)
    at = np.interp(AGES, ceiling_age.integral(run['t'], run['a']) / r['unit'], run['t'])

    def seen(t, z, ky):
        one, two = c.smooth(t, np.abs(z[1]), 2 * r['period']), c.smooth(t, np.abs(z[2]), r['period'])
        return np.interp(at, t, one) * ky / r['slope'], np.interp(at, t, 2 * two / np.maximum(one, 1e-12))
    if what == 'run':
        d = e.driven_run(p.record(name), {128: dict(delta=0j, factor=1.0)})
        return np.interp(at, run['t'], run['slope']) / r['slope'], seen(d['t'], d['run'], 1.0)[1], (at, r['slope'])
    if what in ('both', 'own', 'linear'):
        lin = c.Linear(par, tmax, 128)
        return *seen(lin.t, lin.z if what == 'linear' else c.evolve(c.Front(lin), breaking=what == 'both')[0], lin.ky), None
    t = p.grid(tmax)
    th = e.DrivenTheory(pp, t, p.arrivals(pp, t), nmax=NMAX)
    if what != 'steepen':
        lin, whole = c.Linear(par, 0.1, steepens=False), second_order.Side.pair
        try:
            second_order.Side.pair = split(lin, th.so)
            kernel, shifts = th.so.kernel(NMAX), th.so.shifts(th.wave, NMAX)
        finally:
            second_order.Side.pair = whole
        if what == 'back':
            n1 = np.arange(-NMAX, NMAX + 1)
            back = (n1 < 0) | (np.arange(NMAX + 1)[:, None] - n1 < 0)
            kernel, shifts = np.where(back, kernel, th.kernel), np.array([th.push[1][0], shifts[1]])
        th.kernel, th.push = kernel, (th.push[0], shifts)
    return *seen(t, th.steepen(), th.ky), (th.kernel[1, NMAX + 2], th.push[1][1, 2])


LABELS = {'run': 'run', 'linear': 'linear theory, for what arrives', 'both': 'ceiling.py, both effects', 'own': "ceiling.py, the front's own terms alone",
          'steepen': 'the frozen model (steepen), theory', 'back': "without the wave's steepening in n1 - n2, c-",
          'split': "without the wave's steepening anywhere"}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--workers', type=int, default=1)
    args = ap.parse_args()
    warnings.filterwarnings('ignore')
    jobs = [(RUNS[eps][0], what) for eps in RUNS for what in LABELS]
    with ProcessPoolExecutor(args.workers) as ex:
        later, bins = ex.map(models, jobs), ex.map(shocklets, RUNS)
        read, bins, later = list(ex.map(reading, [n for v in RUNS.values() for n in v])), list(bins), dict(zip(jobs, later))
    out = ['The strongly driven runs of wice3 by the frozen reading rule', '']
    for lines, _ in read:
        out += lines + ['']
    met, counted = sum(b[1] for b in bins), sum(b[2] for b in bins)
    out += [v for b in bins for v in b[0]]
    five = read[0][1] and read[2][1]
    out += ['', f'Point 5 {"holds" if five else "fails"}. Point 6: {met} of {counted} bins met, {"holds" if counted - met <= counted / 4 else "fails"}.',
            '', 'MADE AFTER THE RUNS: at the times at which the run reaches the age sigma_tr, the slope over the ceiling rule and the 2:1 ratio', '']
    for eps, (name, _) in RUNS.items():
        at, rule = later[name, 'run'][2]
        out += [f'   eps = {eps:g}, rule {rule:.2f}; sigma_tr =                  {row(AGES)}      {row(AGES)}', f'      {"t":<44s} {row(at)}']
        out += [f'      {LABELS[k]:<44s} {row(later[name, k][0])}      {row(later[name, k][1])}' for k in LABELS]
    name = RUNS[0.01][0]
    out += ['   on harmonic 1 from 2: gamma of the pair (2, -1) and c-: ' + '; '.join(
        f'{later[name, k][2][0]:.2f} and {later[name, k][2][1]:.2f} {v}' for k, v in (('steepen', 'as frozen'), ('back', "without the wave's steepening")))]
    text = '\n'.join(out)
    print(text)
    with open(os.path.join(OUTDIR, 'wice3_driven.txt'), 'w') as f:
        f.write(text + '\n')


if __name__ == '__main__':
    main()
