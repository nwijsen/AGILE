"""The ripple against the steepening age of the wave behind the front
(README.md, "The fourth batch"): an analysis made after the runs of wice4 and
the strongly driven ones of wice3. It leaves their verdicts by the frozen
reading rules (ceiling.py, check_wice3.py) as they are.

The age is sigma_tr, the integral over time of the trapped wave's measured
amplitude |a_tr| over the amplitude at which it breaks after its t_b: 1 when
it breaks. The slope k_y |zeta| is over the ceiling rule, the linear theory's
slope at sigma_tr = 1, and the linear theory (ceiling.rule's, for an incident
wave that keeps its shape) is taken at the same times as the run. The last
ceiling.LAST periods of a run are left out.

Runs with a record of the front are read from it (ceiling.read), the others
from their snapshots (harmonics.npz). On wall_ac_hlld_blend_t12, which has
both, the snapshots give ages 4-8% and slopes up to 4% lower.

    python ceiling_age.py [--workers N]     # ceiling_age.txt and ceiling_age.png in OUTDIR
"""
import argparse
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import ceiling as c
import harmonics as h

OUTDIR = c.OUTDIR
KNOWN = 'wall_ac_hlld_blend_t12'
SHOCKS = {KNOWN: '45°, M_A 3 (64 cells)', 'wice_ac_m41_n128': '45°, M_A 4.1', 'wice_ac_m475_n128': '45°, M_A 4.75',
          'wice_ac_m8_n128': '45°, M_A 8', 'wice_ac_th80_n128': '80°, M_A 3'}
EMITTING = {'wice_em_e001_n128': 'emitting: 45°, M_A 4', 'wice_em_e0003_n128': 'the same, ε = 0.003'}     # driven at omega_e
AMPLITUDES = {'wice_ac_e00025_t3_n128': 'ε = 0.0025 (128 cells)', 'wall_ac_hlld_blend_e0005_t15': 'ε = 0.005',
              KNOWN: 'ε = 0.01', 'wall_ac_hlld_blend_e002_t06': 'ε = 0.02'}
AGES = (1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0)
COLOURS = {KNOWN: '#257de0', 'wice_ac_m41_n128': '#f47230', 'wice_ac_m475_n128': '#00b894', 'wice_ac_m8_n128': '#f2a600',
           'wice_ac_th80_n128': '#ee7fac', 'wice_em_e001_n128': '#008a17', 'wice_em_e0003_n128': '#6a4ce2'}
RAMP = {'wice_ac_e00025_t3_n128': '#84b9f3', 'wall_ac_hlld_blend_e0005_t15': '#4f9bea', KNOWN: '#1f66b8',
        'wall_ac_hlld_blend_e002_t06': '#0f3566'}


def integral(t, a):
    return np.r_[0, np.cumsum(0.5 * (a[1:] + a[:-1]) * np.diff(t))]


def read(name):
    """A run: age, slope and linear theory over the rule, up to its last periods, and the largest slope over the rule"""
    rundir = os.path.join(OUTDIR, name)
    par = os.path.join(rundir, 'run.par')
    if os.path.exists(os.path.join(rundir, f'{name}_front.dat')):
        run, record = c.read(rundir), True
    else:
        run, record = c.snapshots(name), False
    t = run['t']
    lin = c.Linear(par, t[-1], steepens=False, per_period=60)
    a = integral(lin.t, lin.strip()) / lin.unit
    linear = lin.slope(lin.z[1])
    rule = float(np.interp(np.interp(1, a, lin.t), lin.t, linear))
    if record:
        age = integral(t, run['a']) / lin.unit
    else:
        d = np.load(os.path.join(rundir, 'harmonics.npz'))
        age = np.interp(t, d['t'], d['sigma_tr'])
    keep = t <= t[-1] - c.LAST * lin.period
    return dict(age=age[keep], slope=run['slope'][keep] / rule, linear=np.interp(t, lin.t, linear)[keep] / rule, rule=rule,
                record=record)


def report(runs):
    out = ['The slope of the ripple over the ceiling rule against the steepening age sigma_tr of the wave behind the front.',
           'Made after the runs. Running means over two periods; the last two periods are left out.', '',
           f'   {"":<30s} rule ' + ''.join(f'{v:6.1f}' for v in AGES) + '   end of the run     read from']
    for name, r in runs.items():
        for label, key in ((name, 'slope'), ('   linear theory', 'linear')):
            row = ''.join(f'{np.interp(v, r["age"], r[key]):6.2f}' if v <= r['age'][-1] else '     -' for v in AGES)
            head = f'{r["rule"]:.2f} ' if key == 'slope' else '     '
            tail = 'record' if r['record'] else 'snapshots'
            out.append(f'   {label:<30s} {head}{row}   {r[key][-1]:.2f} at {r["age"][-1]:.1f}' + (f'        {tail}' if key == 'slope' else ''))
    return '\n'.join(out)


def figure(runs, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 5.6), sharey=True)
    for ax, names, colours, title in ((axes[0], {**SHOCKS, **EMITTING}, COLOURS, 'Six shocks, ε = 0.01 unless said'),
                                      (axes[1], AMPLITUDES, RAMP, 'The 45°, M_A 3 shock at four amplitudes')):
        ax.axhspan(0.85, 1.15, color=h.INK2, alpha=0.08, lw=0)
        ax.axhline(1, color=h.INK2, lw=0.8)
        ax.axvline(1, color=h.INK2, lw=0.8, ls=':')
        ax.annotate('the wave breaks', (1, 0.04), xytext=(4, 0), textcoords='offset points', fontsize=8.5, color=h.INK2)
        for name, label in names.items():
            r = runs[name]
            m = r['age'] > 0.05
            ax.plot(r['age'][m], r['linear'][m], color=colours[name], lw=1.1, ls=(0, (5, 3)))
            ax.plot(r['age'][m], r['slope'][m], color=colours[name], lw=2, solid_capstyle='round', label=label)
        ax.plot([], [], color=h.INK2, lw=1.1, ls=(0, (5, 3)), label='linear theory at the same times')
        ax.set_title(title, loc='left', fontsize=10, color=h.INK)
        ax.set_xlabel('steepening age σ_tr of the wave behind the front', color=h.INK, fontsize=9.5)
        ax.set(xlim=(0, 4.7), ylim=(0, 2.7))
        ax.grid(color=h.GRID, lw=0.6)
        ax.set_axisbelow(True)
        for side in ('top', 'right'):
            ax.spines[side].set_visible(False)
        for side in ('left', 'bottom'):
            ax.spines[side].set_color(h.GRID)
        ax.tick_params(colors=h.INK2, labelsize=8.5)
        ax.legend(loc='upper left', facecolor='white', edgecolor='none', framealpha=1, fontsize=8.5, labelcolor=h.INK)
    axes[0].set_ylabel('slope k_y|ζ| / ceiling rule', color=h.INK, fontsize=9.5)
    axes[0].annotate('within 15% of the rule', (4.65, 0.87), ha='right', fontsize=8.5, color=h.INK2)
    fig.suptitle('The fast growth of the ripple ends when the wave behind the front breaks', x=0.01,
                 ha='left', fontsize=11.5, color=h.INK)
    fig.text(0.01, 0.925, 'An analysis made after the runs, not one of their frozen predictions', fontsize=9, color=h.INK2)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(path, dpi=160, facecolor='white')


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--workers', type=int, default=1)
    args = ap.parse_args()
    names = list(dict.fromkeys([*SHOCKS, *EMITTING, *AMPLITUDES]))
    with ProcessPoolExecutor(args.workers) as ex:
        runs = dict(zip(names, ex.map(read, names)))
    text = report(runs)
    print(text)
    with open(os.path.join(OUTDIR, 'ceiling_age.txt'), 'w') as f:
        f.write(text + '\n')
    figure(runs, os.path.join(OUTDIR, 'ceiling_age.png'))


if __name__ == '__main__':
    main()
