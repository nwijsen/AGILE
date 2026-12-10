"""A wave through the shock_wall or shock_frame shock: the run against theory.

For a run whose inflow carries a wave (&usr_list wave_mode), reads .dat
snapshots (uniform or AMR) and compares them with the linear response of
the shock from shock_waves.py, in the frame of the run (read from the par
files, --frame overrides it):

  * the shock surface: per row of cells along x, a mass-deficit estimate
    of where the jump is (see shock_surface). Its Fourier component at the
    wave's (k_y, k_z) is the ripple, a complex amplitude to set against the
    theory's xi; for a normally incident wave (k_y = k_z = 0) the mean
    displacement instead, which needs several snapshots to show the
    oscillation;
  * the downstream perturbation, in a window behind the shock: a least
    squares fit of the six downstream modes (their k_x and eigenvectors from
    the theory, their complex amplitudes free) gives each mode's amplitude
    and phase in the run, next to the theory's. With --reflected (the
    default for shock_frame runs) the fit also has the incoming backward fast
    wave, which only a reflection at the outflow (or the wall) can make, and
    prints its amplitude.

With several snapshots it also prints the mean and spread of each ratio and
phase over those at t >= --tmin: in a shock_frame run, the time after which
the downstream is periodic.

    python plot_waves.py -i agile.par -i wave.par output/wave0010.dat
    python plot_waves.py -i agile.par -i wave.par output/wave00*.dat --save w.png

The figure shows the perturbation along x on the row through --cut (y, z)
for the last snapshot, run against theory, the shock surface along the
transverse direction the wave varies in, and, with several snapshots, the
shock displacement in time. Give each par file
of the run with its own -i, in order. Needs numpy, matplotlib, f90nml and
the .dat reader in $AGILE_DIR/tools/python.
"""

import argparse
import contextlib
import io
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(
    os.environ.get('AGILE_DIR', os.path.join(HERE, '..', '..', '..')),
    'tools', 'python'))

from amrvac_pytools.datfiles.reading import datfile_utilities as dfu  # noqa: E402
from plot_shock import INK, INK2, style, to_primitive  # noqa: E402
import shock_waves  # noqa: E402

LABELS = ['δρ/ρ₂', 'δv_x/u₁', 'δv_y/u₁', 'δv_z/u₁', 'δp/p₂', 'δB_x/|B₁|',
          'δB_y/|B₁|', 'δB_z/|B₁|']
RUN, THEORY = '#2a78d6', '#191919'


def read_cube(fname, gamma):
    """Primitive variables of one .dat file on the finest level's grid
    (coarser cells repeated). Returns dict(t, x, y, z, q[nx, ny, nz, 8])."""
    with open(fname, 'rb') as f:
        h = dfu.get_header(f)
        lvls, ixs, offsets, nghost, fbytes = dfu.get_tree_info(f)
        bnx, dnx, levmax = (np.asarray(h['block_nx']), np.asarray(h['domain_nx']),
                            h['levmax'])
        nf = dnx * 2**(levmax - 1)
        iw = {name: h['w_names'].index(name)
              for name in ['rho', 'm1', 'm2', 'm3', 'e', 'b1', 'b2', 'b3']}
        q = np.zeros((*nf, 8))
        size_real = h.get('size_real', dfu.SIZE_DOUBLE)
        for ileaf, (lvl, ix) in enumerate(zip(lvls, ixs)):
            shape = dfu.block_shape_with_ghost(h, nghost[ileaf])
            if h['compression'] == 'zfp':
                w = dfu.get_single_block_data_zfp(f, offsets[ileaf], fbytes[ileaf], shape)
            else:
                w = dfu.get_single_block_data(f, offsets[ileaf], shape, size_real)
            w = dfu.strip_ghost(w, h, nghost[ileaf])
            qb = to_primitive(w, iw, gamma)
            fac = 2**(levmax - lvl)
            for ax in range(3):
                qb = np.repeat(qb, fac, axis=ax)
            i0 = (np.asarray(ix) - 1) * bnx * fac
            q[i0[0]:i0[0] + qb.shape[0], i0[1]:i0[1] + qb.shape[1],
              i0[2]:i0[2] + qb.shape[2]] = qb
    xmin, xmax = np.asarray(h['xmin']), np.asarray(h['xmax'])
    c = [xmin[d] + (np.arange(nf[d]) + 0.5) * (xmax[d] - xmin[d]) / nf[d]
         for d in range(3)]
    return dict(t=h['time'], x=c[0], y=c[1], z=c[2], q=q)


def shock_surface(cube, inter, half=6):
    """Shock position per (y, z) row, shape (ny, nz): the mass-deficit
    estimate x_a + integral of (rho_d - rho)/(rho_d - rho_u) over x_a..x_b,
    within half cells of where rho crosses (rho1 + rho2)/2. rho_u and rho_d
    are the exact incident wave and the theory's downstream field, so it is
    exact for a sharp jump between them, and a wave in the density near the
    shock does not move it, as it does the crossing itself (by about
    drho/(drho/dx), as much as the ripple at eps = 0.01)."""
    sol, t = inter.sol, cube['t']
    rho, x = cube['q'][..., 0], cube['x']
    dx = x[1] - x[0]
    mid = 0.5 * (sol.rho1 + sol.rho2)
    i = np.argmax(rho > mid, axis=0)               # first cell above, per row
    xs = np.empty(i.shape)
    for j in range(i.shape[0]):
        for k in range(i.shape[1]):
            lo, hi = max(i[j, k] - half, 0), min(i[j, k] + half, x.size)
            xx = x[lo:hi]
            ru = inter.wave.state(xx, cube['y'][j], cube['z'][k], t)[:, 0]
            rd = sol.rho2 + inter.downstream(xx, cube['y'][j], cube['z'][k], t)[:, 0]
            xs[j, k] = (xx[0] - 0.5 * dx
                        + np.sum((rd - rho[lo:hi, j, k]) / (rd - ru)) * dx)
    return xs


def ripple(cube, inter, xs):
    """Complex amplitude of the shock displacement at the wave's (k_y, k_z),
    in the convention of Interaction.xi: xs - mean = Re(c exp(i(k_t.x_tN -
    omega_N t))). For k_t = 0 the mean displacement from the unperturbed
    shock instead (real)."""
    t = cube['t']
    if not np.any(inter.kt):
        return np.mean(xs) - inter.sol.shock_position(t)
    _, yn, zn = inter.nif_coords(0.0, cube['y'][:, None], cube['z'][None, :], t)
    ph = inter.kt[0] * yn + inter.kt[1] * zn - inter.omega_n * t
    return 2 * np.mean((xs - xs.mean()) * np.exp(-1j * ph))


def fit_oscillation(cubes, surfaces, inter):
    """Normal incidence: fit the mean shock displacement of the snapshots
    with c0 + Re(C exp(-i omega_N t)); C compares with inter.xi, c0 is the
    offset the start-up left. Returns (c0, C)."""
    ts = np.array([c['t'] for c in cubes])
    d = np.array([ripple(c, inter, s) for c, s in zip(cubes, surfaces)])
    e = np.exp(-1j * inter.omega_n * ts)
    a = np.stack([np.ones_like(ts), e.real, -e.imag], axis=1)
    coef, *_ = np.linalg.lstsq(a, d, rcond=None)
    return coef[0], coef[1] + 1j * coef[2]


def default_window(cube, inter, wave):
    """x_N range behind the shock where all six transmitted modes have
    arrived and nothing else has: past the smeared shock, short of the
    slowest mode's front, of the start-up defect where the shock began (at
    x_N = u2 t, carried by the downstream flow) and of the sponge layer"""
    sol, t = inter.sol, cube['t']
    dx = cube['x'][1] - cube['x'][0]
    t_arr = inter.arrival_time()
    speeds = [m['vgx'] for m in inter.modes if m['vgx'] is not None]
    lo = 8 * dx + 2 * abs(inter.xi)
    hi = min(min(speeds) * max(t - t_arr, 0.0), sol.u2 * t - 8 * dx,
             sol.sponge_start - sol.shock_position(t) - 8 * dx)
    return lo, hi


def fit_modes(cube, inter, window, reflected=False):
    """Least-squares complex amplitudes of the six downstream modes in the
    window (x_N range behind the shock), all rows together, and with
    reflected those of inter.incoming too. Returns the amplitudes
    (comparable with inter.amps), those of the incoming modes (empty without
    reflected), the relative misfit and the number of cells."""
    sol, t = inter.sol, cube['t']
    xn = cube['x'] - sol.shock_position(t)
    sel = (xn >= window[0]) & (xn <= window[1])
    if sel.sum() < 4:
        raise ValueError(f'window {window} holds {sel.sum()} cells along x')
    X, Y, Z = np.meshgrid(cube['x'][sel], cube['y'], cube['z'], indexing='ij')
    scale = np.array([sol.rho2, sol.u1, sol.u1, sol.u1, sol.p2, sol.bmag,
                      sol.bmag, sol.bmag])
    dq = (cube['q'][sel] - sol.downstream()) / scale
    shapes = [inter.mode_shape(m, X, Y, Z, t) for m in range(6)]
    if reflected:
        shapes += [inter.incoming_shape(j, X, Y, Z, t)
                   for j in range(len(inter.incoming))]
    cols = []
    for f in shapes:
        f = f / scale
        cols += [f.real.ravel(), -f.imag.ravel()]
    a = np.stack(cols, axis=1)
    coef, *_ = np.linalg.lstsq(a, dq.ravel(), rcond=None)
    amps = coef[0::2] + 1j * coef[1::2]
    misfit = np.linalg.norm(a @ coef - dq.ravel()) / np.linalg.norm(dq)
    return amps[:6], amps[6:], misfit, int(sel.sum())


def fit_incident(cube, inter, length):
    """Complex amplitude, relative to the exact wave, of the incident wave
    over the `length` before the shock (8 cells clear of it): what the scheme
    delivers to the shock after damping and dispersing it on the way in"""
    sol, wave, t = inter.sol, inter.wave, cube['t']
    dx = cube['x'][1] - cube['x'][0]
    xn = cube['x'] - sol.shock_position(t)
    sel = (xn <= -8 * dx) & (xn >= -8 * dx - length)
    X, Y, Z = np.meshgrid(cube['x'][sel], cube['y'], cube['z'], indexing='ij')
    q0 = sol.upstream()
    env = 0.5 * (1 - np.tanh((X - wave.x0 - wave.vgx * t) / wave.width))
    ph = wave.kvec[0] * X + wave.kvec[1] * Y + wave.kvec[2] * Z - wave.omega * t + wave.phi0
    f = (env * np.exp(1j * ph))[..., None] * wave.dq
    scale = np.array([sol.rho1, sol.u1, sol.u1, sol.u1, sol.p1, sol.bmag, sol.bmag, sol.bmag])
    d = ((cube['q'][sel] - q0) / scale).ravel()
    f = (f / scale).reshape(-1)
    a = np.stack([f.real, -f.imag], axis=1)
    (cr, ci), *_ = np.linalg.lstsq(a, d, rcond=None)
    return cr + 1j * ci


def report(cube, inter, wave, window, reflected=False):
    """Print run against theory for one snapshot. Returns the shock surface
    and a dict of what was measured: ripple (complex, or the mean
    displacement for normal incidence), and if the window allowed a mode
    fit, amps, amps_in (incoming modes) and cin (incident wave arriving)."""
    sol, t = inter.sol, cube['t']
    xs = shock_surface(cube, inter)
    c = ripple(cube, inter, xs)
    res = dict(t=t, ripple=c)
    print(f't = {t:.5g}: shock at x = {xs.mean():.6g} (unperturbed '
          f'{sol.shock_position(t):.6g})')
    if np.any(inter.kt):
        print(f'    ripple |xi|: run {abs(c):.4e}, theory {abs(inter.xi):.4e} '
              f'(ratio {abs(c) / abs(inter.xi):.3f}); phase run - theory '
              f'{math.degrees(np.angle(c / inter.xi)):+.1f} deg')
    else:
        th = (inter.xi * np.exp(-1j * inter.omega_n * t)).real
        print(f'    mean displacement: run {c:+.4e}, theory {th:+.4e} '
              '(the run adds a constant offset from the start-up)')
    lo, hi = window if window else default_window(cube, inter, wave)
    dx = cube['x'][1] - cube['x'][0]
    if (hi - lo < 0.25 * 2 * math.pi / max(abs(m['kx'].real) for m in inter.modes)
            or hi - lo < 8 * dx):
        print(f'    window x_N in [{lo:.4g}, {hi:.4g}] too short for a mode fit')
        return xs, res
    amps, amps_in, misfit, n = fit_modes(cube, inter, (lo, hi), reflected)
    cin = fit_incident(cube, inter, min(hi - lo, sol.shock_position(t) - sol.xmin
                                        - 10 * (cube['x'][1] - cube['x'][0])))
    res.update(amps=amps, amps_in=amps_in, cin=cin)
    print(f'    incident wave arriving at the shock: {abs(cin):.3f} of the exact '
          f'amplitude, phase {math.degrees(np.angle(cin)):+.1f} deg (the '
          'scheme\'s damping on the way in)')
    print(f'    mode fit over x_N in [{lo:.4g}, {hi:.4g}] ({n} cells along x), '
          f'misfit {misfit:.3f}')
    print(f'    {"mode":<26s}{"|a| run":>11s}{"|a| theory":>11s}{"ratio":>8s}'
          f'{"/arriving":>10s}{"phase diff":>12s}{"cells/λ":>9s}  (|a|: largest of '
          'drho/rho2, |dv|/u1, dp/p2, |dB|/|B1|, per wave_amp)')
    dx = cube['x'][1] - cube['x'][0]
    for m, mode in enumerate(inter.modes):
        ar = inter.mode_amplitudes(m, amps).max()
        at = inter.mode_amplitudes(m).max()
        ph = math.degrees(np.angle(amps[m] / inter.amps[m])) if at > 1e-8 else float('nan')
        ratio = ar / at if at > 1e-8 else float('nan')
        cells = 2 * math.pi / np.linalg.norm([mode['kx'].real, *inter.kt]) / dx
        print(f'    {mode["label"]:<26s}{ar:>11.4g}{at:>11.4g}{ratio:>8.3f}'
              f'{ratio / abs(cin):>10.3f}{ph:>+11.1f}°{cells:>9.1f}')
    for j, mode in enumerate(inter.incoming[:len(amps_in)]):
        ar = inter.mode_amplitudes(j, amps_in, inter.incoming).max()
        cells = 2 * math.pi / np.linalg.norm([mode['kx'].real, *inter.kt]) / dx
        print(f'    {mode["label"] + " (incoming)":<26s}{ar:>11.4g}{"0":>11s}'
              f'{"":>30s}{cells:>9.1f}   <- reflected')
    return xs, res


def summarize(results, inter, tmin):
    """Over the snapshots at t >= tmin: the coherent mean of the ripple and
    of each mode's complex amplitude, against the theory. In the NIF phase
    convention these are constant in a periodic state, so the mean keeps
    them and averages out what oscillates at another frequency: the noise a
    moving shock makes as it crosses cells, or a shock at rest in a limit
    cycle. The mean of |a| (in brackets) keeps that noise, which biases it
    up."""
    rs = [r for r in results if r['t'] >= tmin]
    if len(rs) < 2:
        return
    print(f'over {len(rs)} snapshots, t in [{rs[0]["t"]:.4g}, {rs[-1]["t"]:.4g}], '
          'coherent mean (mean of |a| in brackets):')
    deg = lambda z: math.degrees(np.angle(z))          # noqa: E731
    if np.any(inter.kt):
        c = np.array([r['ripple'] for r in rs]) / inter.xi
        print(f'    ripple: ratio {abs(c.mean()):.3f} ({np.mean(abs(c)):.3f}), phase '
              f'run - theory {deg(c.mean()):+.1f} deg')
    fits = [r for r in rs if 'amps' in r]
    if not fits:
        return
    cin = np.array([r['cin'] for r in fits])
    print(f'    incident wave arriving: {abs(cin.mean()):.3f} ({np.mean(abs(cin)):.3f}) '
          f'of the exact, phase {deg(cin.mean()):+.1f} deg')
    print(f'    {"mode":<26s}{"ratio":>16s}{"/arriving":>11s}{"phase diff":>12s}')
    for m, mode in enumerate(inter.modes):
        if inter.mode_amplitudes(m).max() <= 1e-8:
            continue
        a = np.array([r['amps'][m] for r in fits]) / inter.amps[m]
        print(f'    {mode["label"]:<26s}{abs(a.mean()):>8.3f} ({np.mean(abs(a)):.3f})'
              f'{abs(a.mean()) / abs(cin.mean()):>10.3f}{deg(a.mean()):>+11.1f}°')
    for j, mode in enumerate(inter.incoming):
        if not all(len(r['amps_in']) > j for r in fits):
            continue
        a = np.array([r['amps_in'][j] for r in fits])
        coh = inter.mode_amplitudes(j, [a.mean()], inter.incoming).max()
        inc = np.mean([inter.mode_amplitudes(j, [x], inter.incoming).max() for x in a])
        print(f'    {mode["label"] + " (incoming)":<26s}{coh:>8.2g} ({inc:.2g})'
              '  per wave_amp: reflected')


def plot(cubes, surfaces, inter, cut, varnames):
    import matplotlib.pyplot as plt
    sol = inter.sol
    last = cubes[-1]
    t = last['t']
    iv = [shock_waves.NAMES.index(v) for v in varnames]
    ncol = 2 if len(cubes) > 1 else 1
    rippled = bool(np.any(inter.kt))
    nrow = len(iv) + (1 if rippled else 0)
    fig = plt.figure(figsize=(12 if ncol == 2 else 8, 1.5 * nrow + 1.2))
    gs = fig.add_gridspec(nrow, ncol, height_ratios=[1] * len(iv) + ([1.3] if rippled else []))
    j = int(np.argmin(abs(last['y'] - cut[0])))
    k = int(np.argmin(abs(last['z'] - cut[1])))
    x = last['x']
    xs_t = sol.shock_position(t)
    up = x < xs_t
    scale = np.array([sol.rho2, sol.u1, sol.u1, sol.u1, sol.p2, sol.bmag,
                      sol.bmag, sol.bmag])
    q_up = sol.upstream()
    q_down = sol.downstream()
    th = np.where(up[:, None],
                  inter.wave.state(x, last['y'][j], last['z'][k], t) - q_up,
                  inter.downstream(x, last['y'][j], last['z'][k], t))
    base = np.where(up[:, None], q_up, q_down)
    run = last['q'][:, j, k, :] - base
    near = abs(x - xs_t) < 4 * (x[1] - x[0])      # the smeared shock itself
    run[near], th[near] = np.nan, np.nan
    ax0 = None
    for r, i in enumerate(iv):
        ax = fig.add_subplot(gs[r, 0], sharex=ax0)
        ax0 = ax0 or ax
        ax.plot(x, run[:, i] / scale[i] / inter.wave.amp, color=RUN, lw=1.4,
                label='run')
        ax.plot(x, th[:, i] / scale[i] / inter.wave.amp, color=THEORY, lw=1.0,
                ls='--', label='linear theory')
        ax.axvline(xs_t, color=INK2, lw=0.6)
        ax.set_ylabel(LABELS[i] + ' / ε', color=INK, fontsize=9)
        style(ax)
        if r < len(iv) - 1:
            ax.tick_params(labelbottom=False)
    ax0.legend(frameon=False, fontsize=8, ncol=2, loc='lower left',
               bbox_to_anchor=(0, 1.02))
    ax.set_xlabel('x (code units)', color=INK)
    ax0.set_title(f'row y = {last["y"][j]:.4g}, z = {last["z"][k]:.4g}, '
                  f't = {t:.4g}', loc='right', fontsize=9, color=INK2)

    # the shock surface along y at the last time
    xs = surfaces[-1]
    if rippled:
        # along the transverse direction the wave varies most in
        ax = fig.add_subplot(gs[-1, 0])
        if abs(inter.kt[0]) >= abs(inter.kt[1]):
            coord, name, run_xs = last['y'], 'y', xs[:, k]
            th_xs = lambda c: inter.shock_displacement(c, last['z'][k], t)  # noqa: E731
        else:
            coord, name, run_xs = last['z'], 'z', xs[j, :]
            th_xs = lambda c: inter.shock_displacement(last['y'][j], c, t)  # noqa: E731
        ax.plot(coord, (run_xs - xs.mean()) / inter.wave.amp, 'o', ms=3,
                color=RUN, label='run')
        cc = np.linspace(coord[0], coord[-1], 400)
        ax.plot(cc, th_xs(cc) / inter.wave.amp, color=THEORY, lw=1.0, ls='--',
                label='linear theory')
        ax.set_xlabel(f'{name} (code units)', color=INK)
        ax.set_ylabel('shock ξ / ε', color=INK, fontsize=9)
        style(ax)
        ax.legend(frameon=False, fontsize=8)

    if len(cubes) > 1:
        ts = np.array([c['t'] for c in cubes])
        ax = fig.add_subplot(gs[:, 1])
        tt = np.linspace(ts.min(), ts.max(), 600)
        if np.any(inter.kt):
            cs = np.array([ripple(c, inter, s) for c, s in zip(cubes, surfaces)])
            ax.plot(ts, cs.real / inter.wave.amp, 'o', color=RUN, ms=4, label='run, Re')
            ax.plot(ts, cs.imag / inter.wave.amp, 's', color='#eb6834', ms=4, label='run, Im')
            ax.axhline(inter.xi.real / inter.wave.amp, color=RUN, lw=1, ls='--',
                       label='theory, Re')
            ax.axhline(inter.xi.imag / inter.wave.amp, color='#eb6834', lw=1, ls='--',
                       label='theory, Im')
            ax.set_ylabel('ripple amplitude ξ̂ / ε (NIF phase)', color=INK)
        else:
            ds = np.array([ripple(c, inter, s) for c, s in zip(cubes, surfaces)])
            c0 = fit_oscillation(cubes, surfaces, inter)[0] if len(cubes) >= 4 else 0.0
            ax.plot(ts, (ds - c0) / inter.wave.amp, 'o', color=RUN, ms=4,
                    label='run' + (' (fitted offset removed)' if len(cubes) >= 4 else ''))
            ax.plot(tt, (inter.xi * np.exp(-1j * inter.omega_n * tt)).real
                    / inter.wave.amp, color=THEORY, lw=1, ls='--', label='linear theory')
            ax.set_ylabel('mean shock displacement / ε', color=INK)
        ax.set_xlabel('t (code units)', color=INK)
        style(ax)
        ax.legend(frameon=False, fontsize=8)
    w = inter.wave
    fig.suptitle(f'{w.mode} wave, k/2π = ({", ".join(f"{v:g}" for v in w.kvec / (2 * math.pi))}), '
                 f'ε = {w.amp:g}, into a θ_Bn = {sol.theta:g}°, M_A = {sol.mach_a:g} shock',
                 x=0.01, ha='left', fontsize=11, color=INK)
    fig.tight_layout()
    return fig


def main():
    ap = argparse.ArgumentParser(
        description=__doc__.split('\n\n')[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__.split('\n\n', 1)[1])
    ap.add_argument('files', nargs='+', help='.dat files')
    ap.add_argument('-i', action='append', required=True, metavar='PAR',
                    help='a par file of the run; repeat -i for each, in order')
    ap.add_argument('--window', nargs=2, type=float, metavar=('LO', 'HI'),
                    help='distance behind the shock to fit the modes over '
                    '(default: where all six have arrived)')
    ap.add_argument('--cut', nargs=2, type=float, default=[0.0, 0.0],
                    metavar=('Y', 'Z'), help='row to plot (default: the first)')
    ap.add_argument('--vars', nargs='+', default=['rho', 'v1', 'v2', 'p', 'b2'],
                    help='variables to plot (default: rho v1 v2 p b2)')
    ap.add_argument('--save', metavar='PATH', help='write the figure here')
    ap.add_argument('--no-plot', action='store_true', help='only print')
    ap.add_argument('--frame', choices=['wall', 'shock'],
                    help='override the frame of the run read from the par files')
    ap.add_argument('--reflected', choices=['yes', 'no'],
                    help='fit the incoming (reflected) modes too (default: yes '
                    'for a shock_frame run, no for shock_wall)')
    ap.add_argument('--tmin', type=float, default=0.0,
                    help='the summary over snapshots, and the oscillation fit '
                    'for normal incidence, use those at t >= TMIN')
    ap.add_argument('--quiet', action='store_true',
                    help='print only the theory and the summary over snapshots, '
                    'not each snapshot')
    args = ap.parse_args()

    if args.save:
        import matplotlib
        matplotlib.use('Agg')
    sol, wave, inter = shock_waves.from_files(args.i, args.frame)
    reflected = (args.reflected == 'yes' if args.reflected
                 else sol.frame == 'shock')
    print(sol.summary().split('\n')[0])
    print(inter.summary())
    cubes = sorted((read_cube(f, sol.gamma) for f in args.files), key=lambda c: c['t'])
    surfaces, results = [], []
    for c in cubes:
        with contextlib.redirect_stdout(io.StringIO() if args.quiet else sys.stdout):
            xs, res = report(c, inter, wave, args.window, reflected)
        surfaces.append(xs)
        results.append(res)
    summarize(results, inter, args.tmin)
    late = [i for i, c in enumerate(cubes) if c['t'] >= args.tmin]
    if not np.any(inter.kt) and len(late) >= 4:
        c0, amp = fit_oscillation([cubes[i] for i in late], [surfaces[i] for i in late],
                                  inter)
        print(f'shock oscillation over {len(late)} snapshots: |xi| run '
              f'{abs(amp):.4e}, theory {abs(inter.xi):.4e} (ratio '
              f'{abs(amp) / abs(inter.xi):.3f}), phase run - theory '
              f'{math.degrees(np.angle(amp / inter.xi)):+.1f} deg; offset {c0:+.3e}')
    if args.no_plot:
        return
    import matplotlib.pyplot as plt
    fig = plot(cubes, surfaces, inter, args.cut, args.vars)
    if args.save:
        fig.savefig(args.save, dpi=130)
        print(f'wrote {args.save}')
    else:
        plt.show()


if __name__ == '__main__':
    main()
