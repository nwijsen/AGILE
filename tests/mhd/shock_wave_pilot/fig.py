"""Figures of the shock-wave pilot, from <outdir>/<run>/analysis.npz
(analyse.py) and the last snapshot of each run, written to <outdir>:
ripple.png (the ripple against time), transmitted.png (the family fit
against time), field.png (the transmitted field at the last snapshot) and
divb.png.

    python fig.py [OUTDIR] [ripple|field|divb|transmitted ...]
"""

import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from analyse import snapshots  # noqa: E402
from make_pars import OUTDIR  # noqa: E402
import plot_waves as pw  # noqa: E402
import shock_waves as sw  # noqa: E402

INK, INK2, GRID = '#191919', '#666666', '#e6e6e6'
RUNS = {  # label, colour, marker
    'wall_{a}_hlld_blend': ('wall, hlld_blend', '#257de0', 'o'),
    'frame_{a}_hlld_blend': ('shock_frame, hlld_blend', '#f47230', 's'),
    'wall_{a}_hlld': ('wall, hlld', '#00b894', '^'),
    'wall_{a}_hlld_blend_e00025': ('wall, hlld_blend, ε = 0.0025', '#6a4ce2', 'D'),
}
ANGLES = [('a53', '53.13°'), ('a75', '75°'), ('ac', 'θ_c = 79.36°')]


def style(ax):
    ax.grid(color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors=INK2, labelsize=8)


def load(outdir, a):
    out = {}
    for pat, meta in RUNS.items():
        name = pat.format(a=a)
        f = os.path.join(outdir, name, 'analysis.npz')
        if os.path.exists(f):
            out[name] = (dict(np.load(f)), meta)
    return out


def fig_ripple(outdir):
    fig, axes = plt.subplots(2, 3, figsize=(13, 6.2), sharex='col')
    for col, (a, title) in enumerate(ANGLES):
        runs = load(outdir, a)
        if not runs:
            continue
        d0 = next(iter(runs.values()))[0]
        xi = complex(d0['xi'])
        s = abs(xi)
        for row, part in enumerate((np.real, np.imag)):
            ax = axes[row, col]
            ax.plot(d0['tt'], part(d0['ctr']) / s, color=INK, lw=1.4, label='linear theory, switch-on')
            ax.axhline(part(xi) / s, color=INK, lw=0.9, ls='--', label='linear theory, steady')
            for name, (d, (lab, colr, mk)) in runs.items():
                si = abs(complex(d['xi']))          # each run by its own steady ripple
                ax.plot(d['t'][1:], part(d['cs'][1:]) / si, mk, ms=4.5, color=colr, label=lab,
                        mec='white', mew=0.6)
                if name == f'wall_{a}_hlld_blend':
                    ax.plot(d['t'][1:], part(d['c'][1:]) / si, 'x', ms=4, color=INK2, mew=0.9,
                            label='wall, hlld_blend, steady downstream in the locator')
            style(ax)
            if col == 0:
                ax.set_ylabel(('Re' if row == 0 else 'Im') + ' ripple envelope / |ξ_steady|',
                              color=INK, fontsize=9)
        axes[0, col].set_title(f'incidence {title}:  |ξ_steady| = {s / d0["eps"]:.3g} ε = '
                               f'{s / d0["dx"]:.3f} cells', fontsize=9.5, color=INK, loc='left')
        axes[1, col].set_xlabel('t (code units)', color=INK, fontsize=9)
    h, l = [], []
    for ax in axes[0]:
        for hh, ll in zip(*ax.get_legend_handles_labels()):
            if ll not in l:
                h.append(hh)
                l.append(ll)
    axes[0, 2].legend(h, l, frameon=False, fontsize=7.5, loc='upper left',
                      bbox_to_anchor=(0.0, 0.93))
    fig.suptitle('Shock ripple: run against linear theory (fast wave, ε = 0.01, θ_Bn = 45°, '
                 'M_A = 3; NIF phase convention; runs from the locator with the switch-on '
                 'downstream)', x=0.01, ha='left', fontsize=11, color=INK)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, 'ripple.png'), dpi=130)


def steady_field(inter, xn, t):
    """the steady six-mode field (envelope), each mode only where it has
    arrived (x_N < v_gx t)"""
    out = np.zeros((len(xn), 8), dtype=complex)
    for m, mode in enumerate(inter.modes):
        f = inter.amps[m] * mode['r'][None, :] * np.exp(1j * mode['kx'] * xn)[:, None]
        if mode['vgx'] is not None:
            f = f * (xn < mode['vgx'] * t)[:, None]
        out += f
    return out


def fig_field(outdir, varnames=('rho', 'v1', 'p', 'b2')):
    iv = [sw.NAMES.index(v) for v in varnames]
    labels = {'rho': 'δρ/ρ₂', 'v1': 'δv_x/u₁', 'v2': 'δv_y/u₁', 'p': 'δp/p₂',
              'b1': 'δB_x/|B₁|', 'b2': 'δB_y/|B₁|'}
    fig, axes = plt.subplots(len(iv), 3, figsize=(13, 2.0 * len(iv) + 1.2), sharex='col')
    for col, (a, title) in enumerate(ANGLES):
        first = True
        for pat, meta in RUNS.items():
            rundir = os.path.join(outdir, pat.format(a=a))
            files = snapshots(rundir) if os.path.isdir(rundir) else []
            if not files:
                continue
            sol, wave, inter = sw.from_files([os.path.join(rundir, 'run.par')])
            cube = pw.read_cube(files[-1], sol.gamma)
            t = cube['t']
            dx = cube['x'][1] - cube['x'][0]
            xn = cube['x'] - sol.shock_position(t)
            x_end = sol.sponge_start if sol.frame == 'shock' else sol.xmax
            sel = (xn > 8 * dx) & (xn < min(t, x_end - sol.shock_position(t) - 8 * dx))
            scale = pw.scales(sol) * wave.amp
            run = pw.run_envelope(cube, inter)[sel] / scale
            if first:
                swon = sw.SwitchOn(inter, t)
                xx = np.linspace(xn[sel][0], xn[sel][-1], 500)
                th = swon.field([t], xx)[0] / scale
                st = steady_field(inter, xx, t) / scale
                for r, i in enumerate(iv):
                    axes[r, col].plot(xx, th[:, i].real, color=INK, lw=1.3,
                                      label='linear theory, switch-on')
                    axes[r, col].plot(xx, st[:, i].real, color=INK2, lw=0.9, ls='--',
                                      label='linear theory, steady')
                first = False
            for r, i in enumerate(iv):
                axes[r, col].plot(xn[sel], run[:, i].real, color=meta[1], lw=1.2, alpha=0.9,
                                  label=meta[0])
        for r, i in enumerate(iv):
            style(axes[r, col])
            if col == 0:
                axes[r, col].set_ylabel(labels[sw.NAMES[i]] + ' / ε', color=INK, fontsize=9)
        if not first:
            axes[0, col].set_title(f'incidence {title}, t = {t:.2f}', fontsize=9.5, color=INK,
                                   loc='left')
        axes[-1, col].set_xlabel('distance behind the shock x_N (code units)', color=INK, fontsize=9)
    h, l = axes[0, 1].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, fontsize=8.5, loc='lower center', ncol=5)
    fig.suptitle('Transmitted waves at the last snapshot: Re of the component at the wave\'s k_t '
                 '(NIF phase), run against linear theory', x=0.01, ha='left', fontsize=11, color=INK)
    fig.tight_layout(rect=(0, 0.035, 1, 1))
    fig.savefig(os.path.join(outdir, 'field.png'), dpi=130)


def fig_divb(outdir):
    fig, axes = plt.subplots(2, 3, figsize=(13, 6.4), sharey='row', sharex='col')
    for col, (a, title) in enumerate(ANGLES):
        for name, (d, (lab, colr, mk)) in load(outdir, a).items():
            t = d['t'][1:]
            m = d['divb_max'][1:]
            axes[0, col].semilogy(t, m[:, 1], color=colr, lw=1.5, label=lab)
            axes[1, col].semilogy(t, m[:, 2], color=colr, lw=1.5, label=f'{lab}: downstream')
            edge = 'wall (last 0.1)' if name.startswith('wall') else 'sponge layer'
            axes[1, col].semilogy(t, m[:, 3], color=colr, lw=1.1, ls='--', label=f'{lab}: {edge}')
            if name.startswith('wall') and name.endswith('blend'):
                axes[1, col].semilogy(t, m[:, 0], color=INK2, lw=0.9, ls=':',
                                      label='upstream (the diagnostic\'s floor)')
        for row in range(2):
            style(axes[row, col])
        axes[1, col].set_ylim(1e-6, 5e-3)
        axes[0, col].set_title(f'incidence {title}', fontsize=9.5, color=INK, loc='left')
        axes[1, col].set_xlabel('t (code units)', color=INK, fontsize=9)
    axes[0, 0].set_ylabel('shock zone (±6 cells)\nmax |∇·B| Δx / |B|', color=INK, fontsize=9)
    axes[1, 0].set_ylabel('downstream and boundary\nmax |∇·B| Δx / |B|', color=INK, fontsize=9)
    axes[0, 1].legend(frameon=False, fontsize=7.5, loc='upper right')
    proxies = [Line2D([], [], color=INK, lw=1.5), Line2D([], [], color=INK, lw=1.1, ls='--'),
               Line2D([], [], color=INK2, lw=0.9, ls=':')]
    axes[1, 0].legend(proxies, ['interior downstream', 'wall (last 0.1) or sponge layer',
                                'upstream, wall run (the diagnostic\'s floor)'],
                      frameon=False, fontsize=7.5, loc='upper left')
    fig.suptitle('∇·B (central differences of the cell-centred field): shock zone, interior downstream, '
                 'the boundary region, and upstream', x=0.01, ha='left', fontsize=10.5, color=INK)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, 'divb.png'), dpi=130)


def fig_transmitted(outdir):
    """the fit of each family's switch-on field to the run, against time"""
    fam_col = {'fast': '#257de0', 'slow-': '#f47230', 'slow+': '#00b894', 'entropy': '#f2a600'}
    run_ls = {'wall_{a}_hlld_blend': '-', 'frame_{a}_hlld_blend': '--', 'wall_{a}_hlld': ':',
              'wall_{a}_hlld_blend_e00025': '-.'}
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.9), sharey=True)
    for col, (a, title) in enumerate(ANGLES):
        ax = axes[col]
        runs = load(outdir, a)
        for pat, ls in run_ls.items():
            name = pat.format(a=a)
            if name not in runs:
                continue
            fa = runs[name][0]['fam_amp']
            for i, f in enumerate(sw.FAMILIES):
                if f not in fam_col or np.all(np.isnan(fa[:, i])):
                    continue
                ax.plot(runs[name][0]['t'], np.abs(fa[:, i]), color=fam_col[f], ls=ls, lw=1.4,
                        label=f if pat == 'wall_{a}_hlld_blend' else None)
        ax.axhline(1.0, color=INK, lw=0.8)
        style(ax)
        ax.set_ylim(0.4, 1.3)
        ax.set_title(f'incidence {title}', fontsize=9.5, color=INK, loc='left')
        ax.set_xlabel('t (code units)', color=INK, fontsize=9)
    axes[0].set_ylabel('transmitted amplitude, run / switch-on theory', color=INK, fontsize=9)
    axes[0].legend(frameon=False, fontsize=8, loc='lower left', title='mode (solid: wall, dashed: shock_frame,\n'
                   'dotted: wall with hlld, dash-dot: wall at ε = 0.0025)', title_fontsize=7.5)
    fig.suptitle('Transmitted waves: least-squares amplitude of each family\'s switch-on field in the '
                 'run (families carrying at least 2% of the field)', x=0.01, ha='left', fontsize=10.5,
                 color=INK)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, 'transmitted.png'), dpi=130)


if __name__ == '__main__':
    args = sys.argv[1:]
    outdir = args.pop(0) if args and os.path.isdir(args[0]) else OUTDIR
    for w in args or ['ripple', 'field', 'divb', 'transmitted']:
        globals()['fig_' + w](outdir)
        print('wrote', os.path.join(outdir, w + '.png'))
