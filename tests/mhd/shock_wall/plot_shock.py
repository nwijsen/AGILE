"""Profiles along the shock normal of shock_wall and shock_frame runs, with the exact solution.

Reads AGILE .dat files (uniform or AMR) directly and plots the primitive
variables along x, either averaged over y and z (the default, the mean
profile of a rippled shock too) or along one row (--cut Y Z). The exact
Rankine-Hugoniot solution for the par files is drawn dashed, and on an AMR
run a bottom panel shows the refinement level. Give each par file the run
used with its own -i (-i agile.par -i more.par). The frame of the run
(shock_wall's downstream rest frame or shock_frame's shock frame) is read
from the par files; --frame overrides it.

    python plot_shock.py -i agile.par output/shock_wall0007.dat
    python plot_shock.py -i agile.par output/shock_wall000[1357].dat --physical
    python plot_shock.py -i agile.par output/shock_wall*.dat --xt rho
    python plot_shock.py -i agile.par output/shock_wall0007.dat --save prof.png

--xt VAR draws an x-t diagram of VAR from all the files given, with the
exact shock path on top: the view to follow waves through the shock.

Variables: rho v1 v2 v3 p b1 b2 b3, and the derived T (= p/rho), B (|B|),
v (|v|), beta. Needs numpy, matplotlib and f90nml (uv sync --extra
analysis), and the .dat reader in $AGILE_DIR/tools/python.
"""

import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(
    os.environ.get('AGILE_DIR', os.path.join(HERE, '..', '..', '..')),
    'tools', 'python'))

from amrvac_pytools.datfiles.reading import datfile_utilities as dfu  # noqa: E402
from shock_rh import ShockSolution  # noqa: E402

PRIM = ['rho', 'v1', 'v2', 'v3', 'p', 'b1', 'b2', 'b3']
DERIVED = ['T', 'B', 'v', 'beta']

# sequential blue ramp (light to dark) for snapshots ordered in time
RAMP = ['#84b9f3', '#6aabf1', '#519ced', '#338ced', '#257de0', '#2370cd',
        '#1b64be', '#1757ac', '#0f4a96', '#0e3d7e']
INK, INK2, GRID = '#191919', '#666666', '#e6e6e6'


def read_profile(fname, gamma, cut=None):
    """Primitive variables along x from one .dat file, on the finest level's
    x grid: averaged over y and z, or along the row through cut = (y, z).
    Coarser cells are repeated (piecewise constant), so the profile shows
    what the solver had. Returns dict(t, x, q[nx, 8], level[nx])."""
    with open(fname, 'rb') as f:
        h = dfu.get_header(f)
        lvls, ixs, offsets, nghost, fbytes = dfu.get_tree_info(f)
        if h['ndim'] != 3:
            raise ValueError(f'{fname}: expected a 3D file')
        xmin, xmax = h['xmin'], h['xmax']
        bnx, dnx, levmax = h['block_nx'], h['domain_nx'], h['levmax']
        nfine = dnx[0] * 2**(levmax - 1)
        iw = {name: h['w_names'].index(name)
              for name in ['rho', 'm1', 'm2', 'm3', 'e', 'b1', 'b2', 'b3']}
        acc = np.zeros((nfine, len(PRIM)))
        weight = np.zeros(nfine)
        level = np.zeros(nfine, dtype=int)
        size_real = h.get('size_real', dfu.SIZE_DOUBLE)

        for ileaf, (lvl, ix) in enumerate(zip(lvls, ixs)):
            shape = dfu.block_shape_with_ghost(h, nghost[ileaf])
            if h['compression'] == 'zfp':
                w = dfu.get_single_block_data_zfp(f, offsets[ileaf],
                                                  fbytes[ileaf], shape)
            else:
                w = dfu.get_single_block_data(f, offsets[ileaf], shape,
                                              size_real)
            w = dfu.strip_ghost(w, h, nghost[ileaf])
            dx = (xmax - xmin) / (dnx * 2**(lvl - 1))
            q = to_primitive(w, iw, gamma)               # (nx, ny, nz, 8)

            if cut is None:
                prof = q.sum(axis=(1, 2)) * dx[1] * dx[2]
                wgt = q.shape[1] * q.shape[2] * dx[1] * dx[2]
            else:
                j = int(np.floor((cut[0] - xmin[1]) / dx[1])) - (ix[1] - 1) * bnx[1]
                k = int(np.floor((cut[1] - xmin[2]) / dx[2])) - (ix[2] - 1) * bnx[2]
                if not (0 <= j < bnx[1] and 0 <= k < bnx[2]):
                    continue
                prof, wgt = q[:, j, k, :], 1.0

            fac = 2**(levmax - lvl)
            i0 = (ix[0] - 1) * bnx[0] * fac
            sl = slice(i0, i0 + bnx[0] * fac)
            acc[sl] += np.repeat(prof, fac, axis=0)
            weight[sl] += wgt
            level[sl] = np.maximum(level[sl], lvl)

    if np.any(weight == 0):
        raise ValueError(f'{fname}: the blocks read do not cover x '
                         '(is --cut inside the domain?)')
    xf = xmin[0] + (np.arange(nfine) + 0.5) * (xmax[0] - xmin[0]) / nfine
    return dict(t=h['time'], x=xf, q=acc / weight[:, None], level=level)


def to_primitive(w, iw, gamma):
    rho = w[..., iw['rho']]
    v = np.stack([w[..., iw[m]] for m in ('m1', 'm2', 'm3')], axis=-1) / rho[..., None]
    b = np.stack([w[..., iw[m]] for m in ('b1', 'b2', 'b3')], axis=-1)
    p = (gamma - 1) * (w[..., iw['e']] - 0.5 * rho * (v**2).sum(-1)
                       - 0.5 * (b**2).sum(-1))
    return np.concatenate([rho[..., None], v, p[..., None], b], axis=-1)


def variable(q, name):
    """One variable from primitive rows q[..., 8], in code units"""
    if name in PRIM:
        return q[..., PRIM.index(name)]
    if name == 'T':
        return q[..., 4] / q[..., 0]
    if name == 'B':
        return np.sqrt((q[..., 5:8]**2).sum(-1))
    if name == 'v':
        return np.sqrt((q[..., 1:4]**2).sum(-1))
    if name == 'beta':
        return 2 * q[..., 4] / (q[..., 5:8]**2).sum(-1)
    raise ValueError(f'unknown variable {name}')


def scaling(sol, physical):
    """(x factor, x label, {var: (factor, label)})"""
    u = sol.units
    if not physical:
        lab = dict(rho='ρ', v1='v_x', v2='v_y', v3='v_z', p='p', b1='B_x',
                   b2='B_y', b3='B_z', T='T = p/ρ', B='|B|', v='|v|',
                   beta='β')
        return 1.0, 'x (code units)', {k: (1.0, v) for k, v in lab.items()}
    kms, nT = u.velocity * 1e-5, u.magneticfield * 1e5
    fac = dict(rho=(u.numberdensity, 'n (cm⁻³)'), p=(u.pressure * 1e8, 'p (nPa)'),
               T=(u.temperature, 'T (K)'), B=(nT, '|B| (nT)'),
               v=(kms, '|v| (km/s)'), beta=(1.0, 'β'))
    for i, c in enumerate('xyz', 1):
        fac[f'v{i}'] = (kms, f'v_{c} (km/s)')
        fac[f'b{i}'] = (nT, f'B_{c} (nT)')
    return u.length * 1e-5, 'x (km)', fac


def style(ax):
    ax.grid(color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    for side in ('left', 'bottom'):
        ax.spines[side].set_color('#9c9c9c')
    ax.tick_params(colors=INK2, labelsize=9)


def shock_measured(prof, sol):
    """Where rho first exceeds the mean of rho1 and rho2, from the left"""
    above = np.nonzero(prof['q'][:, 0] > 0.5 * (sol.rho1 + sol.rho2))[0]
    return prof['x'][above[0]] if above.size else np.nan


def downstream_noise(prof, sol, ncut):
    """Largest deviations from the exact downstream state more than ncut
    finest cells behind the exact shock (and before a sponge layer): the
    start-up defect, slow waves and whatever else the plateau carries.
    Returns (drho/rho2, |dv|/u1, |dB|/|B1|, dp/p2) and the x of the density
    maximum."""
    x, q = prof['x'], prof['q']
    m = ((x > sol.shock_position(prof['t']) + ncut * (x[1] - x[0]))
         & (x < sol.sponge_start))
    if not m.any():
        return None
    ex = sol.downstream()
    drho = np.abs(q[m, 0] / ex[0] - 1)
    v = np.sqrt(((q[m, 1:4] - ex[1:4])**2).sum(1)) / sol.u1
    db = np.sqrt(((q[m, 5:8] - ex[5:8])**2).sum(1)) / sol.bmag
    dp = np.abs(q[m, 4] / ex[4] - 1)
    return (drho.max(), v.max(), db.max(), dp.max()), x[m][drho.argmax()]


def plot_profiles(profs, sol, varnames, physical, exact):
    import matplotlib.pyplot as plt
    xs, xlabel, fac = scaling(sol, physical)
    amr = any(p['level'].max() > 1 for p in profs)
    nrow = len(varnames) + (1 if amr else 0)
    fig, axes = plt.subplots(nrow, 1, sharex=True,
                             figsize=(8, 1.7 * nrow + 0.8), squeeze=False)
    axes = axes[:, 0]
    colors = (RAMP[-1:] if len(profs) == 1 else
              [RAMP[int(round(i))] for i in
               np.linspace(0, len(RAMP) - 1, len(profs))])
    for prof, c in zip(profs, colors):
        lab = f't = {prof["t"]:.4g}'
        for ax, name in zip(axes, varnames):
            f = fac[name][0]
            ax.plot(prof['x'] * xs, variable(prof['q'], name) * f, color=c,
                    lw=1.5, label=lab)
            if exact:
                ex = sol.exact(prof['x'], prof['t'])
                ax.plot(prof['x'] * xs, variable(ex, name) * f, color=INK2,
                        lw=1.0, ls='--', label='exact' if c == colors[-1] else None)
        if amr:
            axes[-1].step(prof['x'] * xs, prof['level'], where='mid', color=c,
                          lw=1.5)
    for ax, name in zip(axes, varnames):
        ax.set_ylabel(fac[name][1], color=INK)
        style(ax)
    if amr:
        axes[-1].set_ylabel('AMR level', color=INK)
        axes[-1].set_yticks(range(1, max(p['level'].max() for p in profs) + 1))
        style(axes[-1])
    axes[-1].set_xlabel(xlabel, color=INK)
    axes[0].legend(frameon=False, fontsize=8, ncol=min(len(profs) + 1, 5),
                   loc='lower left', bbox_to_anchor=(0, 1.02))
    if sol.sponge_start < sol.xmax:
        for ax in axes[:len(varnames)]:
            ax.axvspan(sol.sponge_start * xs, sol.xmax * xs, color=GRID, lw=0,
                       zorder=0)
    case = 'shock_wall' if sol.frame == 'wall' else 'shock_frame'
    fig.suptitle(f'{case}: θ_Bn = {sol.theta:g}°, M_A = {sol.mach_a:g}, '
                 f'β = {sol.beta:.3g}' + ('  (shaded: sponge layer)'
                                          if sol.sponge_start < sol.xmax else ''),
                 x=0.01, ha='left', fontsize=11, color=INK)
    fig.tight_layout()
    return fig


def plot_xt(profs, sol, name, physical):
    import matplotlib.pyplot as plt
    profs = sorted(profs, key=lambda p: p['t'])
    xs, xlabel, fac = scaling(sol, physical)
    nx = max(p['x'].size for p in profs)
    img = np.array([np.repeat(variable(p['q'], name), nx // p['x'].size)
                    for p in profs]) * fac[name][0]
    t = np.array([p['t'] for p in profs])
    tu, tlab = ((sol.units.time, 't (s)') if physical else (1.0, 't (code units)'))
    x = profs[np.argmax([p['x'].size for p in profs])]['x']
    xe = np.concatenate([[sol.xmin], 0.5 * (x[1:] + x[:-1]), [sol.xmax]]) * xs
    te = (np.concatenate([[t[0] - 0.5 * (t[1] - t[0])], 0.5 * (t[1:] + t[:-1]),
                          [t[-1] + 0.5 * (t[-1] - t[-2])]])
          if t.size > 1 else np.array([t[0] - 0.5, t[0] + 0.5])) * tu
    fig, ax = plt.subplots(figsize=(8, 5))
    mesh = ax.pcolormesh(xe, te, img, cmap='Blues', shading='flat')
    tt = np.linspace(te[0], te[-1], 200) / tu
    ax.plot(sol.shock_position(tt) * xs, tt * tu, color='#f47230', lw=1.5,
            ls='--', label='exact shock')
    ax.set_xlim(xe[0], xe[-1])
    ax.set_ylim(te[0], te[-1])
    ax.set_xlabel(xlabel, color=INK)
    ax.set_ylabel(tlab, color=INK)
    ax.legend(frameon=False, fontsize=9, loc='upper right')
    fig.colorbar(mesh, ax=ax, label=fac[name][1])
    ax.set_title(f'{fac[name][1]}, θ_Bn = {sol.theta:g}°, M_A = '
                 f'{sol.mach_a:g}', loc='left', fontsize=11, color=INK)
    style(ax)
    fig.tight_layout()
    return fig


def main():
    ap = argparse.ArgumentParser(
        description=__doc__.split('\n\n')[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__.split('\n\n', 1)[1])
    ap.add_argument('files', nargs='+', help='.dat files')
    ap.add_argument('-i', action='append', required=True, metavar='PAR',
                    help='a par file of the run; repeat -i for each file '
                    'given to agile -i, in the same order')
    ap.add_argument('--vars', nargs='+', default=['rho', 'v1', 'v2', 'p', 'b2'],
                    help='variables to plot (default: rho v1 v2 p b2)')
    ap.add_argument('--cut', nargs=2, type=float, metavar=('Y', 'Z'),
                    help='profile along the row through (y, z) instead of the '
                    'average over y and z')
    ap.add_argument('--physical', action='store_true',
                    help='km, km/s, cm^-3, nT, nPa, K instead of code units')
    ap.add_argument('--xt', metavar='VAR', help='x-t diagram of VAR')
    ap.add_argument('--ncut', type=int, default=25, metavar='N',
                    help='the printed downstream deviations leave out the N '
                    'finest cells behind the shock (default 25)')
    ap.add_argument('--no-exact', action='store_true',
                    help='leave out the exact solution')
    ap.add_argument('--save', metavar='PATH', help='write the figure here '
                    'instead of showing it')
    ap.add_argument('--frame', choices=['wall', 'shock'],
                    help='override the frame read from the par files')
    args = ap.parse_args()

    if args.save:
        import matplotlib
        matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    sol = ShockSolution.from_files(args.i, args.frame)
    profs = [read_profile(f, sol.gamma, args.cut) for f in args.files]
    for f, p in zip(args.files, profs):
        print(f'{os.path.basename(f)}: t = {p["t"]:.6g}, shock at x = '
              f'{shock_measured(p, sol):.6g} (exact {sol.shock_position(p["t"]):.6g}),'
              f' levels {p["level"].min()}-{p["level"].max()}')
        noise = downstream_noise(p, sol, args.ncut)
        if noise:
            (drho, v, db, dp), xr = noise
            print(f'    more than {args.ncut} cells behind it, largest deviation '
                  f'from the exact state: rho {drho:.2e} (at x = {xr:.4g}), '
                  f'|dv|/u1 {v:.2e}, |dB|/|B1| {db:.2e}, p {dp:.2e}')

    if args.xt:
        fig = plot_xt(profs, sol, args.xt, args.physical)
    else:
        profs.sort(key=lambda p: p['t'])
        fig = plot_profiles(profs, sol, args.vars, args.physical,
                            not args.no_exact)
    if args.save:
        fig.savefig(args.save, dpi=130)
        print(f'wrote {args.save}')
    else:
        plt.show()


if __name__ == '__main__':
    main()
