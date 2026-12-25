"""A wave through the shock_wall or shock_frame shock: the run against theory.

For a run whose inflow carries a wave (&usr_list wave_mode), reads .dat
snapshots (uniform or AMR) and compares them with the linear response of
the shock from shock_waves.py, in the frame of the run (read from the par
files, --frame overrides it). When the wave fills the upstream at t = 0 and
ripples the shock, the shock is hit everywhere at once from the start, and
the theory is the response to that (shock_waves.SwitchOn); otherwise, or
with --steady, it is the steady response, which the switch-on one tends to
(slowly near the critical angle of the transmitted fast wave). Per snapshot:

  * the shock surface: per row of cells along x, a mass-deficit estimate
    of where the jump is (see shock_surface). Its Fourier component at the
    wave's (k_y, k_z) is the ripple, a complex amplitude to set against the
    theory's; for a normally incident wave (k_y = k_z = 0) the mean
    displacement instead, which needs several snapshots to show the
    oscillation;
  * the downstream perturbation, in a window behind the shock. Against the
    switch-on theory, its component at the wave's (k_y, k_z) is fitted with
    each family of downstream modes (entropy, fast, slow+-, Alfven+-) as
    the theory has it, fronts included, one complex factor per family (1 =
    theory). Against the steady theory, a least squares fit of the six
    downstream modes (their k_x and eigenvectors from the theory, their
    complex amplitudes free) gives each mode's amplitude and phase in the
    run, next to the theory's. With --reflected (the default for
    shock_frame runs) either fit also has the incoming backward fast wave,
    which only a reflection at the outflow (or the wall) can make, and
    prints its amplitude;
  * div B, on uniform grids: the largest |div B| dx/|B| (central
    differences of the cell-centred field) upstream, at the shock,
    downstream and at the wall or in the sponge layer, and of |psi|.

With several snapshots it also prints the mean of each ratio and phase
over those at t >= --tmin: in a shock_frame run compared with the steady
theory, the time after which the downstream is periodic.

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
REGIONS = ('up', 'shock', 'down', 'edge')     # of divb_stats


def deg(z):
    return math.degrees(np.angle(z))


def scales(sol):
    """What each primitive perturbation is measured in: rho2, u1, u1, u1,
    p2, |B1|, |B1|, |B1|"""
    return np.array([sol.rho2, sol.u1, sol.u1, sol.u1, sol.p2, sol.bmag,
                     sol.bmag, sol.bmag])


def read_cube(fname, gamma):
    """Primitive variables of one .dat file on the finest level's grid
    (coarser cells repeated), and psi where the file has it. Returns
    dict(t, x, y, z, q[nx, ny, nz, 8], psi[nx, ny, nz] or None, levmax)."""
    with open(fname, 'rb') as f:
        h = dfu.get_header(f)
        lvls, ixs, offsets, nghost, fbytes = dfu.get_tree_info(f)
        bnx, dnx, levmax = (np.asarray(h['block_nx']), np.asarray(h['domain_nx']),
                            h['levmax'])
        nf = dnx * 2**(levmax - 1)
        iw = {name: h['w_names'].index(name)
              for name in ['rho', 'm1', 'm2', 'm3', 'e', 'b1', 'b2', 'b3']}
        ipsi = h['w_names'].index('psi') if 'psi' in h['w_names'] else None
        q = np.zeros((*nf, 8))
        psi = None if ipsi is None else np.zeros(tuple(nf))
        size_real = h.get('size_real', dfu.SIZE_DOUBLE)
        for ileaf, (lvl, ix) in enumerate(zip(lvls, ixs)):
            shape = dfu.block_shape_with_ghost(h, nghost[ileaf])
            if h['compression'] == 'zfp':
                w = dfu.get_single_block_data_zfp(f, offsets[ileaf], fbytes[ileaf], shape)
            else:
                w = dfu.get_single_block_data(f, offsets[ileaf], shape, size_real)
            w = dfu.strip_ghost(w, h, nghost[ileaf])
            qb = to_primitive(w, iw, gamma)
            pb = None if ipsi is None else w[..., ipsi]
            fac = 2**(levmax - lvl)
            for ax in range(3):
                qb = np.repeat(qb, fac, axis=ax)
                if pb is not None:
                    pb = np.repeat(pb, fac, axis=ax)
            i0 = (np.asarray(ix) - 1) * bnx * fac
            sl = tuple(slice(i0[d], i0[d] + qb.shape[d]) for d in range(3))
            q[sl] = qb
            if pb is not None:
                psi[sl] = pb
    xmin, xmax = np.asarray(h['xmin']), np.asarray(h['xmax'])
    c = [xmin[d] + (np.arange(nf[d]) + 0.5) * (xmax[d] - xmin[d]) / nf[d]
         for d in range(3)]
    return dict(t=h['time'], x=c[0], y=c[1], z=c[2], q=q, psi=psi, levmax=levmax)


def switch_on_applies(inter):
    """Whether shock_waves.SwitchOn describes the run: a wave that fills the
    upstream at t = 0 and ripples the shock"""
    return bool(np.any(inter.kt)) and inter.wave.x0 >= inter.sol.x_start


def shock_surface(cube, inter, half=6, theory=None):
    """Shock position per (y, z) row, shape (ny, nz): the mass-deficit
    estimate x_a + integral of (rho_d - rho)/(rho_d - rho_u) over x_a..x_b,
    within half cells of where rho crosses (rho1 + rho2)/2. rho_u is the
    exact incident wave and rho_d the theory's downstream field: the steady
    one of inter, or that of theory, a shock_waves.SwitchOn, which is right
    while the downstream is still settling. So it is exact for a sharp jump
    between them, and a wave in the density near the shock does not move
    it, as it does the crossing itself (by about drho/(drho/dx), as much as
    the ripple at eps = 0.01)."""
    theory = theory or inter
    sol, t = inter.sol, cube['t']
    rho, x = cube['q'][..., 0], cube['x']
    dx = x[1] - x[0]
    mid = 0.5 * (sol.rho1 + sol.rho2)
    i = np.argmax(rho > mid, axis=0)               # first cell above, per row
    a, b = max(int(i.min()) - half, 0), min(int(i.max()) + half, x.size)
    X, Y, Z = np.meshgrid(x[a:b], cube['y'], cube['z'], indexing='ij')
    ru = inter.wave.state(X, Y, Z, t)[..., 0]
    rd = sol.rho2 + theory.downstream(X, Y, Z, t)[..., 0]
    xs = np.empty(i.shape)
    for j in range(i.shape[0]):
        for k in range(i.shape[1]):
            lo, hi = max(i[j, k] - half, 0), min(i[j, k] + half, x.size)
            u, d = ru[lo - a:hi - a, j, k], rd[lo - a:hi - a, j, k]
            xs[j, k] = (x[lo] - 0.5 * dx
                        + np.sum((d - rho[lo:hi, j, k]) / (d - u)) * dx)
    return xs


def steepest_rise(cube):
    """Shock position per (y, z) row from no theory at all: where the
    density rises fastest, from a parabola through the density differences
    across the steepest face and its two neighbours. Noisier than
    shock_surface."""
    rho, x = cube['q'][..., 0], cube['x']
    dx = x[1] - x[0]
    d = np.diff(rho, axis=0)                       # at faces x_i + dx/2
    i = np.clip(np.argmax(d, axis=0), 1, d.shape[0] - 2)
    jj, kk = np.meshgrid(np.arange(d.shape[1]), np.arange(d.shape[2]), indexing='ij')
    dm, d0, dp = d[i - 1, jj, kk], d[i, jj, kk], d[i + 1, jj, kk]
    den = dm - 2 * d0 + dp
    off = np.where(den != 0, 0.5 * (dm - dp) / np.where(den != 0, den, 1), 0.0)
    return x[i] + 0.5 * dx + off * dx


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


def reach(inter, swon):
    """The displacement of the shock that the windows keep clear of: the
    steady |xi|, or the largest of the switch-on theory up to its tmax where
    the steady one is far above it: near the emission speed (SwitchOn) the
    ripple grows without a steady state in sight"""
    c = np.abs(swon.ripple(np.linspace(0.0, swon.tmax, 41))).max()
    return abs(inter.xi) if abs(inter.xi) < 10 * c else c


def switch_on_window(cube, inter, swon):
    """x_N range behind the shock to compare with the switch-on theory: past
    the smeared shock, short of the start-up defect (at x_N = u2 t) and of
    the wall or the sponge layer. The theory has the modes' fronts in it, so
    no mode has to have arrived."""
    sol, t = inter.sol, cube['t']
    dx = cube['x'][1] - cube['x'][0]
    x_end = sol.sponge_start if sol.frame == 'shock' else sol.xmax
    return (8 * dx + 2 * reach(inter, swon),
            min(sol.u2 * t, x_end - sol.shock_position(t)) - 8 * dx)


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
    scale = scales(sol)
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


def run_envelope(cube, inter):
    """The run's perturbation from the downstream state as the switch-on
    theory has it: its Fourier component at the wave's k_t times exp(i
    omega_N t), per cell along x; shape (nx, 8)"""
    sol, t = inter.sol, cube['t']
    dq = cube['q'] - sol.downstream()
    _, yn, zn = inter.nif_coords(0.0, cube['y'][:, None], cube['z'][None, :], t)
    ph = np.exp(-1j * (inter.kt[0] * yn + inter.kt[1] * zn - inter.omega_n * t))
    return 2 * np.einsum('xyzv,yz->xv', dq, ph) / ph.size


def fit_families(cube, inter, swon, window, reflected=False, min_share=0.02):
    """Fit the switch-on field of each family of downstream modes
    (shock_waves.FAMILIES) to run_envelope over the window (x_N range), one
    complex factor per family, 1 where the run is the theory. Families with
    less than min_share of the theory's field there are left out. With
    reflected the incoming modes (inter.incoming) are fitted too, with free
    complex amplitudes as in fit_modes. Returns dict(amps={family: factor},
    share={family: its share}, amps_in, misfit, n), or None if the window
    holds fewer than 4 cells along x."""
    sol, t = inter.sol, cube['t']
    xn = cube['x'] - sol.shock_position(t)
    sel = (xn >= window[0]) & (xn <= window[1])
    if sel.sum() < 4:
        return None
    scale = scales(sol)
    run = (run_envelope(cube, inter)[sel] / scale).ravel()
    fields = {f: (swon.field([t], xn[sel], f)[0] / scale).ravel()
              for f in shock_waves.FAMILIES}
    tot = np.linalg.norm(sum(fields.values()))
    share = {f: np.linalg.norm(v) / tot for f, v in fields.items()}
    keep = [f for f in shock_waves.FAMILIES if share[f] >= min_share]
    cols = [fields[f] for f in keep]
    if reflected:
        cols += [(np.exp(1j * m['kx'] * xn[sel])[:, None] * m['r'] / scale).ravel()
                 for m in inter.incoming]
    a = np.stack(cols, axis=1)
    coef, *_ = np.linalg.lstsq(a, run, rcond=None)
    misfit = np.linalg.norm(a @ coef - run) / np.linalg.norm(run)
    return dict(amps=dict(zip(keep, coef)), share=share, amps_in=coef[len(keep):],
                misfit=misfit, n=int(sel.sum()))


def project_field(cube, inter, swon, window):
    """run_envelope against the switch-on field over the window, all
    variables together in the units of scales(): the complex projection of
    the run on the theory (amplitude ratio and phase), the relative misfit,
    and per variable (projection, misfit) where the theory has more than
    1e-3 of the field. None if the window holds fewer than 4 cells."""
    sol, t = inter.sol, cube['t']
    xn = cube['x'] - sol.shock_position(t)
    sel = (xn >= window[0]) & (xn <= window[1])
    if sel.sum() < 4:
        return None
    scale = scales(sol)
    run = run_envelope(cube, inter)[sel] / scale
    th = swon.field([t], xn[sel])[0] / scale
    per = {}
    for v, name in enumerate(shock_waves.NAMES):
        nt = np.linalg.norm(th[:, v])
        if nt > 1e-3 * np.linalg.norm(th):
            per[name] = (np.vdot(th[:, v], run[:, v]) / nt**2,
                         np.linalg.norm(run[:, v] - th[:, v]) / nt)
    return dict(proj=np.vdot(th, run) / np.vdot(th, th),
                misfit=np.linalg.norm(run - th) / np.linalg.norm(th), per=per,
                n=int(sel.sum()))


def boundary_start(sol, dx):
    """Where divb_stats' boundary region begins: the sponge layer of a
    shock_frame run, or 64 cells (at most a tenth of the domain) before the
    wall. The wall makes div B of its own: its mirror of B_x is not
    div-free once B_y varies along it."""
    if sol.frame == 'shock':
        return sol.sponge_start
    return sol.xmax - min(64 * dx, 0.1 * (sol.xmax - sol.xmin))


def divb_stats(cube, x_shock, x_end):
    """div B from central differences of the cell-centred field (periodic
    in y and z; uniform grids) in four regions: upstream ('up', clear of
    the inflow boundary), the shock zone ('shock', within 6 cells of
    x_shock), downstream ('down', up to x_end) and the boundary region
    beyond ('edge'). Per region: the largest and the rms |div B| dx/|B|,
    the relative divergence rms(div B)/rms(|dBx/dx| + |dBy/dy| + |dBz/dz|)
    and the largest |psi| (NaN without psi)."""
    q, x = cube['q'], cube['x']
    dx, dy, dz = (x[1] - x[0], cube['y'][1] - cube['y'][0], cube['z'][1] - cube['z'][0])
    bx, by, bz = q[..., 5], q[..., 6], q[..., 7]
    dbx = np.gradient(bx, dx, axis=0)
    dby = (np.roll(by, -1, 1) - np.roll(by, 1, 1)) / (2 * dy)
    dbz = (np.roll(bz, -1, 2) - np.roll(bz, 1, 2)) / (2 * dz)
    div = dbx + dby + dbz
    ndiv = np.abs(div) * dx / np.sqrt(bx**2 + by**2 + bz**2)
    terms = np.abs(dbx) + np.abs(dby) + np.abs(dbz)
    regions = dict(up=(x > x[0] + 4 * dx) & (x < x_shock - 6 * dx),
                   shock=np.abs(x - x_shock) <= 6 * dx,
                   down=(x > x_shock + 6 * dx) & (x < x_end),
                   edge=x >= x_end)
    out = {}
    for name, sel in regions.items():
        if not sel.any():
            continue
        nd, dv, tm = ndiv[sel], div[sel], terms[sel]
        out[name] = dict(
            max=float(nd.max()), rms=float(np.sqrt((nd**2).mean())),
            rel=float(np.sqrt((dv**2).mean()) / max(np.sqrt((tm**2).mean()), 1e-300)),
            psi=float(np.abs(cube['psi'][sel]).max()) if cube['psi'] is not None else np.nan)
    return out


def region_names(sol):
    return dict(up='upstream', shock='shock', down='downstream',
                edge='wall' if sol.frame == 'wall' else 'sponge')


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


def report(cube, inter, wave, window, reflected=False, theory=None):
    """Print run against theory for one snapshot: against the steady
    Interaction, or against theory if that is a shock_waves.SwitchOn.
    Returns the shock surface and a dict of what was measured: ripple
    (complex, or the mean displacement for normal incidence), ripple_th
    (the theory's), divb (divb_stats, uniform grids); if the window allowed
    a mode fit amps, amps_in (incoming modes) and cin (incident wave
    arriving), or against the switch-on theory families (fit_families) and
    proj (project_field)."""
    sol, t = inter.sol, cube['t']
    dx = cube['x'][1] - cube['x'][0]
    swon = theory if isinstance(theory, shock_waves.SwitchOn) else None
    if swon is not None and t <= 0:
        swon = None                  # the flat shock the switch-on starts from
    xs = shock_surface(cube, inter, theory=swon)
    c = ripple(cube, inter, xs)
    c_th = inter.xi if swon is None else swon.ripple([t])[0]
    res = dict(t=t, ripple=c, ripple_th=c_th)
    print(f't = {t:.5g}: shock at x = {xs.mean():.6g} (unperturbed '
          f'{sol.shock_position(t):.6g})')
    if swon is not None:
        print(f'    ripple |xi|: run {abs(c):.4e}, switch-on theory {abs(c_th):.4e} '
              f'(ratio {abs(c / c_th):.3f}); phase run - theory {deg(c / c_th):+.1f} deg; '
              f'steady theory {abs(inter.xi):.4e}')
    elif np.any(inter.kt):
        print(f'    ripple |xi|: run {abs(c):.4e}, theory {abs(inter.xi):.4e} '
              f'(ratio {abs(c) / abs(inter.xi):.3f}); phase run - theory '
              f'{math.degrees(np.angle(c / inter.xi)):+.1f} deg')
    else:
        th = (inter.xi * np.exp(-1j * inter.omega_n * t)).real
        print(f'    mean displacement: run {c:+.4e}, theory {th:+.4e} '
              '(the run adds a constant offset from the start-up)')
    if cube['levmax'] == 1:
        res['divb'] = divb_stats(cube, xs.mean(), boundary_start(sol, dx))
        names = region_names(sol)
        psi = max(d['psi'] for d in res['divb'].values())
        print('    max |div B| dx/|B|: ' + ', '.join(
            f'{names[k]} {d["max"]:.1e}' for k, d in res['divb'].items())
            + ('' if np.isnan(psi) else f'; max |psi| {psi:.1e}'))
    if swon is not None:
        return xs, report_families(cube, inter, swon, window, reflected, res)
    lo, hi = window if window else default_window(cube, inter, wave)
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


def report_families(cube, inter, swon, window, reflected, res):
    """The downstream part of report against the switch-on theory"""
    dx = cube['x'][1] - cube['x'][0]
    lo, hi = window if window else switch_on_window(cube, inter, swon)
    fit = fit_families(cube, inter, swon, (lo, hi), reflected) if hi - lo >= 8 * dx else None
    if fit is None:
        print(f'    window x_N in [{lo:.4g}, {hi:.4g}] too short for a fit')
        return res
    proj = project_field(cube, inter, swon, (lo, hi))
    sol = inter.sol
    cin = fit_incident(cube, inter, min(hi - lo, sol.shock_position(cube['t']) - sol.xmin
                                        - 10 * dx))
    res.update(families=fit['amps'], share=fit['share'], amps_in=fit['amps_in'],
               proj=proj['proj'], cin=cin)
    print(f'    incident wave arriving at the shock: {abs(cin):.3f} of the exact '
          f'amplitude, phase {deg(cin):+.1f} deg')
    print(f'    downstream over x_N in [{lo:.4g}, {hi:.4g}] ({fit["n"]} cells along x), '
          f'its k_t component against the switch-on theory: projection '
          f'{abs(proj["proj"]):.3f}, phase {deg(proj["proj"]):+.1f} deg, misfit '
          f'{proj["misfit"]:.3f}; fit by family, misfit {fit["misfit"]:.3f}:')
    print(f'    {"family":<26s}{"share":>8s}{"run/theory":>12s}{"phase":>9s}{"cells/λ":>9s}')
    steady = shock_waves.families(inter)
    for f, a in fit['amps'].items():
        m = steady.get(f, (None,))[0]
        cells = ('' if m is None else
                 f'{2 * math.pi / np.linalg.norm([inter.modes[m]["kx"].real, *inter.kt]) / dx:.1f}')
        print(f'    {f:<26s}{fit["share"][f]:>8.2f}{abs(a):>12.3f}{deg(a):>+8.1f}°{cells:>9s}')
    for j, mode in enumerate(inter.incoming[:len(fit['amps_in'])]):
        ar = inter.mode_amplitudes(j, fit['amps_in'], inter.incoming).max()
        print(f'    {mode["label"] + " (incoming)":<26s}{ar:>8.2g} per wave_amp   <- reflected')
    return res


def summarize(results, inter, tmin):
    """Over the snapshots at t >= tmin: the coherent mean of the ripple and
    of each mode's complex amplitude, against the theory. In the NIF phase
    convention these are constant in a periodic state, so the mean keeps
    them and averages out what oscillates at another frequency: the noise a
    moving shock makes as it crosses cells, or a shock at rest in a limit
    cycle. The mean of |a| (in brackets) keeps that noise, which biases it
    up. Against the switch-on theory the ripple is the projection of the
    run's on the theory's over the snapshots (the coherent mean of the
    ratio, weighted by |theory|^2) and the relative misfit, and each
    family's factor its coherent mean."""
    rs = [r for r in results if r['t'] >= tmin]
    if len(rs) < 2:
        return
    print(f'over {len(rs)} snapshots, t in [{rs[0]["t"]:.4g}, {rs[-1]["t"]:.4g}], '
          'coherent mean (mean of |a| in brackets):')
    divs = [r['divb'] for r in rs if 'divb' in r]
    if divs:
        names = region_names(inter.sol)
        print('    max |div B| dx/|B|: ' + ', '.join(
            f'{names[k]} {max(d[k]["max"] for d in divs if k in d):.1e}'
            for k in REGIONS if any(k in d for d in divs)))
    fam = [r for r in rs if 'families' in r]
    if fam:
        summarize_families(rs, fam, inter)
        return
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
    summarize_incoming(fits, inter)


def summarize_families(rs, fam, inter):
    """The part of summarize against the switch-on theory"""
    rs = [r for r in rs if r['t'] > 0]
    c = np.array([r['ripple'] for r in rs])
    th = np.array([r['ripple_th'] for r in rs])
    p = np.vdot(th, c) / np.vdot(th, th)
    print(f'    ripple against the switch-on theory: projection {abs(p):.3f}, phase '
          f'{deg(p):+.1f} deg, misfit {np.linalg.norm(c - th) / np.linalg.norm(th):.3f}')
    cin = np.array([r['cin'] for r in fam])
    print(f'    incident wave arriving: {abs(cin.mean()):.3f} ({np.mean(abs(cin)):.3f}) '
          f'of the exact, phase {deg(cin.mean()):+.1f} deg')
    pr = np.array([r['proj'] for r in fam])
    print(f'    downstream k_t component: projection {abs(pr.mean()):.3f} '
          f'({np.mean(abs(pr)):.3f}), phase {deg(pr.mean()):+.1f} deg')
    keys = [f for f in shock_waves.FAMILIES if all(f in r['families'] for r in fam)]
    print(f'    {"family":<26s}{"run/theory":>18s}{"phase":>9s}')
    for f in keys:
        a = np.array([r['families'][f] for r in fam])
        print(f'    {f:<26s}{abs(a.mean()):>10.3f} ({np.mean(abs(a)):.3f}){deg(a.mean()):>+8.1f}°')
    summarize_incoming(fam, inter)


def summarize_incoming(fits, inter):
    for j, mode in enumerate(inter.incoming):
        if not all(len(r['amps_in']) > j for r in fits):
            continue
        a = np.array([r['amps_in'][j] for r in fits])
        coh = inter.mode_amplitudes(j, [a.mean()], inter.incoming).max()
        inc = np.mean([inter.mode_amplitudes(j, [x], inter.incoming).max() for x in a])
        print(f'    {mode["label"] + " (incoming)":<26s}{coh:>8.2g} ({inc:.2g})'
              '  per wave_amp: reflected')


def plot(cubes, surfaces, inter, cut, varnames, theory=None):
    import matplotlib.pyplot as plt
    theory = theory or inter
    swon = isinstance(theory, shock_waves.SwitchOn)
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
    scale = scales(sol)
    q_up = sol.upstream()
    q_down = sol.downstream()
    th = np.where(up[:, None],
                  inter.wave.state(x, last['y'][j], last['z'][k], t) - q_up,
                  theory.downstream(x, last['y'][j], last['z'][k], t))
    base = np.where(up[:, None], q_up, q_down)
    run = last['q'][:, j, k, :] - base
    near = abs(x - xs_t) < 4 * (x[1] - x[0])      # the smeared shock itself
    run[near], th[near] = np.nan, np.nan
    label = 'switch-on theory' if swon else 'linear theory'
    ax0 = None
    for r, i in enumerate(iv):
        ax = fig.add_subplot(gs[r, 0], sharex=ax0)
        ax0 = ax0 or ax
        ax.plot(x, run[:, i] / scale[i] / inter.wave.amp, color=RUN, lw=1.4,
                label='run')
        ax.plot(x, th[:, i] / scale[i] / inter.wave.amp, color=THEORY, lw=1.0,
                ls='--', label=label)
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
        # along the transverse direction the wave varies in most
        ax = fig.add_subplot(gs[-1, 0])
        if abs(inter.kt[0]) >= abs(inter.kt[1]):
            coord, name, run_xs = last['y'], 'y', xs[:, k]
            th_xs = lambda c: theory.shock_displacement(c, last['z'][k], t)  # noqa: E731
        else:
            coord, name, run_xs = last['z'], 'z', xs[j, :]
            th_xs = lambda c: theory.shock_displacement(last['y'][j], c, t)  # noqa: E731
        ax.plot(coord, (run_xs - xs.mean()) / inter.wave.amp, 'o', ms=3,
                color=RUN, label='run')
        cc = np.linspace(coord[0], coord[-1], 400)
        ax.plot(cc, th_xs(cc) / inter.wave.amp, color=THEORY, lw=1.0, ls='--',
                label=label)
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
            if swon:
                ct = theory.ripple(tt)
                ax.plot(tt, ct.real / inter.wave.amp, color=RUN, lw=1, ls='--',
                        label='switch-on theory, Re')
                ax.plot(tt, ct.imag / inter.wave.amp, color='#eb6834', lw=1, ls='--',
                        label='switch-on theory, Im')
            ax.axhline(inter.xi.real / inter.wave.amp, color=RUN, lw=1,
                       ls=':' if swon else '--', label='steady theory, Re')
            ax.axhline(inter.xi.imag / inter.wave.amp, color='#eb6834', lw=1,
                       ls=':' if swon else '--', label='steady theory, Im')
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
                    '(default: from the smeared shock to where the theory '
                    'stops holding)')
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
    ap.add_argument('--steady', action='store_true',
                    help='compare with the steady theory where the switch-on '
                    'one applies too (cheaper over long times)')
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
    par = shock_waves.read_par(args.i)
    n = shock_waves.n_waves(par)
    more = 'turbulence' if par.get('usr_list', {}).get('turb_nmodes') else f'{n} waves' if n > 1 else ''
    if more:
        raise SystemExit(f'the inflow of this run carries {more}; plot_waves.py compares a run with one wave')
    sol, wave, inter = shock_waves.from_files(args.i, args.frame)
    reflected = (args.reflected == 'yes' if args.reflected
                 else sol.frame == 'shock')
    print(sol.summary().split('\n')[0])
    print(inter.summary())
    cubes = sorted((read_cube(f, sol.gamma) for f in args.files), key=lambda c: c['t'])
    theory = inter
    if not args.steady and switch_on_applies(inter):
        theory = shock_waves.SwitchOn(inter, max(cubes[-1]['t'], 1e-3))
        print('the wave fills the upstream at t = 0: against the switch-on '
              'theory (--steady for the steady one)')
    surfaces, results = [], []
    for c in cubes:
        with contextlib.redirect_stdout(io.StringIO() if args.quiet else sys.stdout):
            xs, res = report(c, inter, wave, args.window, reflected, theory)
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
    fig = plot(cubes, surfaces, inter, args.cut, args.vars, theory)
    if args.save:
        fig.savefig(args.save, dpi=130)
        print(f'wrote {args.save}')
    else:
        plt.show()


if __name__ == '__main__':
    main()
