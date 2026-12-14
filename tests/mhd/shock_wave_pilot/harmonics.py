"""What caps the ripple at the critical angle in the pilot's eps = 0.01
runs, from the second harmonic (README.md, "The second harmonic").

The incident wave steepens on its way to the shock, so a harmonic 2 k_1
arrives with it. Ideal MHD has no length scale, so that harmonic meets the
shock at its own critical angle and ripples it at 2 k_y with the full
amplification of the cusp, as eps^2. Per snapshot of a run, in the NIF
phase convention of plot_waves.py:

  1. the incident wave arriving at the shock: the Fourier components of
     the primitive variables at m k_y (m = 1, 2, 3) over the UP_CELLS cells
     that end 8 dx + 2 max|xi| before the shock, the incident carrier
     exp(i m (k_x x - omega t)) removed, projected on the forward fast
     mode: A_m(t) per wave_amp. Against the inviscid simple wave (Fubini)
     at the wave's age there (t, or the time since the inflow injected
     it), and at 0.01 against the wave_damping run of the same state and
     resolution at that age;
  2. the ripple, from the mass-deficit estimate of plot_waves.shock_surface
     over the same cells for every row (locate()), with the upstream
     density rebuilt from the run's own harmonics and the downstream one
     the families of the driven theory (4.) fitted to the run's field at k_t
     and 2 k_t over the FRONT_CELLS behind the window's start: its Fourier
     modes at k_y and 2 k_y. A single factor on each harmonic's density
     instead of the families gives the systematic error; the pilot's
     locator, whose upstream lacks the harmonics and whose downstream is
     the linear theory's, is kept for comparison;
  3. the downstream field over analyse.py's window: its components at k_t
     and 2 k_t, fitted family by family;
  4. the linear theory driven by the measured arrival, Duhamel's
     superposition of switch-on responses (driven()): at k_t by A_1(t), at
     2 k_t by A_2(t) as an incident wave 2 k_1 at the same angle, damped as
     the scheme damps waves at 64 and 32 cells per wavelength
     (shock_waves.SwitchOn nu: NU_1K, NU_2K);
  5. measured against driven: the fundamental's shortfall, at eps = 0.01
     against 0.0025 as a ratio of ratios (the scheme's share cancels); the
     2 k_y ripple and 2 k_t field made at the shock, and how they scale
     with eps;
  6. the trapped transmitted fast wave's own steepening: sigma_tr(t), the
     integral of its amplitude at the front over the amplitude at which it
     breaks after its t_b (that of wave_damping's trans runs), against its
     harmonic 2 k_t / k_t at the front;
  7. the phase of the fundamental ripple against the driven theory and
     the mean shock position, against a ripple capped by a detuned cusp
     or by a damped response (capped()): what amplitude each leaves with
     what phase.

    python harmonics.py [RUN ...]       # analyse (default: RUNS), then report
    python harmonics.py --replot        # report from the caches

writes <run>/harmonics.npz per run, and OUTDIR/harmonics.txt (also
printed) and OUTDIR/harmonics.png.
"""

import argparse
import copy
import datetime
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, '..', 'shock_wall'))
from analyse import snapshots, theory  # noqa: E402
import plot_waves as pw  # noqa: E402
import shock_waves as sw  # noqa: E402
from plot_waves import deg  # noqa: E402
sys.path.insert(0, os.path.join(HERE, '..', 'wave_damping'))
from damping import inviscid  # noqa: E402  (before anything imports this directory's make_pars)

OUTDIR = os.path.join(HERE, '..', 'output', 'shock_wave_pilot')
DAMPING = os.path.join(HERE, '..', 'output', 'wave_damping')
RUNS = ['wall_ac_hlld_blend', 'frame_ac_hlld_blend', 'wall_ac_hlld',
        'wall_ac_hlld_blend_e00025', 'wall_a53_hlld_blend', 'frame_a53_hlld_blend',
        'wall_a75_hlld_blend', 'frame_a75_hlld_blend']
UP_CELLS = 16           # the upstream window
FRONT_CELLS = 16        # the downstream fit behind the window's start, for locate()
NU_1K = (0.0, 0.08)     # the scheme's damping at 64 cells per wavelength (wave_damping)
NU_2K = (0.0, 0.55)     # and at 32, the 2 k modes: a bracket
EPS_TRANS = 0.01        # wave_damping's transmitted wave: amplitude
FAMS = sw.FAMILIES
INK, INK2, GRID = '#191919', '#666666', '#e6e6e6'
COLOURS = {'wall_ac_hlld_blend': '#257de0', 'frame_ac_hlld_blend': '#f47230',
           'wall_ac_hlld': '#00b894', 'wall_ac_hlld_blend_e00025': '#6a4ce2'}


# ---------------------------------------------------------------------------
# the incident wave and the inviscid simple wave
# ---------------------------------------------------------------------------

def left_eigvec(q0, gamma, k, omega, r):
    """Left eigenvector of the mode of shock_waves.matrix(q0, k) whose
    frequency is nearest omega, scaled to give 1 on r"""
    w, vr = np.linalg.eig(sw.matrix(q0, gamma, k))
    lv = np.linalg.inv(vr)[int(np.argmin(np.abs(w - omega)))]
    return lv / (lv @ r)


def breaking_time(q0, gamma, k, dq, omega):
    """t_b = 1/(|k| d_lambda): d_lambda the amplitude of the characteristic
    speed omega/|k| of the mode at k nearest omega over the perturbation dq,
    as damping.breaking_time"""
    kn = np.linalg.norm(k)

    def speed(q):
        w = np.linalg.eigvals(sw.matrix(q, gamma, k))
        return w[np.argmin(np.abs(w - omega))].real / kn

    h = 1e-3
    return 2 * h / (kn * abs(speed(q0 + h * dq) - speed(q0 - h * dq)))


def simple_wave(sigma, n):
    """harmonic n of the inviscid simple wave at sigma = t/t_b, per the
    initial amplitude (damping.inviscid: Fubini, then Blackstock)"""
    return np.array([inviscid(max(s, 1e-9), n) for s in np.atleast_1d(sigma)])


def damping_reference(name):
    """A wave_damping run: t and the complex amplitudes of its harmonics 1,
    2, 3 per the initial fundamental, projected as here (carrier removed)"""
    rundir = os.path.join(DAMPING, name)
    par = sw.read_par([os.path.join(rundir, 'run.par')])
    usr = par['usr_list']
    q0, dq = np.array(usr['q0'], dtype=float), np.array(usr['dq'], dtype=float)
    k = 2 * math.pi * np.array(usr['wave_k'], dtype=float)
    gamma = float(par['mhd_list']['mhd_gamma'])
    d = np.loadtxt(os.path.join(rundir, f'{name}_fourier.txt'), ndmin=2)
    nv = 9
    F = [d[:, 1 + 2 * nv * (n + 1):1 + 2 * nv * (n + 1) + nv][:, :8]
         + 1j * d[:, 1 + 2 * nv * (n + 1) + nv:1 + 2 * nv * (n + 2)][:, :8] for n in range(3)]
    kn = np.linalg.norm(k)
    _, cf2, _ = sw.fast_slow_speeds(q0[0], q0[4], q0[5:8], gamma, k / kn)
    om = k @ q0[1:4] + math.sqrt(cf2) * kn            # the forward fast wave it runs
    lv = left_eigvec(q0, gamma, k, om, dq)
    t = d[:, 0]
    a = np.array([(F[n] @ lv) * np.exp(1j * (n + 1) * om * t) for n in range(3)])
    return t, a / a[0, 0]


def arrival(cube, inter, xs_mean, ripple_max, ms=(1, 2, 3)):
    """The incident wave over the UP_CELLS cells that end 8 dx + 2 ripple_max
    before the shock at xs_mean: A_m per wave_amp for the harmonics ms
    (complex, carrier removed, projected on the forward fast mode), the
    window's centre, and the density there for locate(): its mean and its
    carrier-free components at m k_y"""
    wave, sol, t = inter.wave, inter.sol, cube['t']
    x = cube['x']
    dx = x[1] - x[0]
    end = xs_mean - 8 * dx - 2 * ripple_max
    sel = (x <= end) & (x > end - UP_CELLS * dx)
    q = cube['q'][sel]
    e = np.exp(-1j * np.outer(ms, wave.kvec[1] * cube['y']))          # (nm, ny)
    F = 2 * np.einsum('xyzv,my->mxv', q, e) / (q.shape[1] * q.shape[2])
    ph = wave.kvec[0] * x[sel] - wave.omega * t + wave.phi0
    G = (F * np.exp(-1j * np.outer(ms, ph))[..., None]).mean(axis=1)    # (nm, 8)
    lv = left_eigvec(sol.upstream(), sol.gamma, wave.kvec, wave.omega, wave.dq)
    return dict(A=G @ lv, xc=x[sel].mean(), rho0=q[..., 0].mean(), rho_m=G[:, 0])


def age(inter, x, t):
    """How long the incident wave at x has steepened at t: since t = 0, or
    since the inflow at xmin injected it"""
    return np.minimum(t, (x - inter.sol.xmin) / inter.wave.vgx)


# ---------------------------------------------------------------------------
# the shock
# ---------------------------------------------------------------------------

def ripple_modes(xs, y, z, t, inter, ms=(1, 2, 3)):
    """Fourier modes of the shock surface at m k_t, in the NIF convention
    of plot_waves.ripple (m = 1 is plot_waves.ripple, m = 2 that of the
    interaction with the incident wave 2 k_1)"""
    _, yn, zn = inter.nif_coords(0.0, y[:, None], z[None, :], t)
    ph = inter.kt[0] * yn + inter.kt[1] * zn - inter.omega_n * t
    d = xs - xs.mean()
    return np.array([2 * np.mean(d * np.exp(-1j * m * ph)) for m in ms])


def locate(rho, x, y, z, sol, ru, rd, half=6):
    """The mass-deficit shock position of plot_waves.shock_surface per (y,
    z) row, with the upstream and downstream densities ru(X, Y, Z), rd(X,
    Y, Z) given, over the same cells for every row: from half cells before
    the first crossing of (rho1 + rho2)/2 to half after the last. rho on x
    is a slab across the shock."""
    dx = x[1] - x[0]
    i = np.argmax(rho > 0.5 * (sol.rho1 + sol.rho2), axis=0)
    a, b = max(int(i.min()) - half, 0), min(int(i.max()) + half, x.size)
    X, Y, Z = np.meshgrid(x[a:b], y, z, indexing='ij')
    u, d = ru(X, Y, Z), rd(X, Y, Z)
    return x[a] - 0.5 * dx + np.sum((d - rho[a:b]) / (d - u), axis=0) * dx


def upstream_density(inter, arr, t):
    """ru for locate(): the run's upstream density from arrival(), its mean
    and its harmonics carried by the incident wave's phase"""
    w = inter.wave

    def ru(X, Y, Z):
        out = np.full(X.shape, arr['rho0'])
        for m, g in enumerate(arr['rho_m'], start=1):
            ph = w.kvec[0] * X + w.kvec[1] * Y + w.kvec[2] * Z - w.omega * t + w.phi0
            out = out + (g * np.exp(1j * m * ph)).real
        return out
    return ru


def downstream_density(inter, t, envs):
    """rd for locate(): rho2 plus, per (m, env) of envs, the density at m
    k_t, Re(env(x_N) exp(i m (k_t.y_N - omega_N t))), taken at the shock
    for x_N < 0"""
    def rd(X, Y, Z):
        xn, yn, zn = inter.nif_coords(X, Y, Z, t)
        u, inv = np.unique(np.maximum(xn, 0.0), return_inverse=True)
        ph = inter.kt[0] * yn + inter.kt[1] * zn - inter.omega_n * t
        out = np.full(X.shape, inter.sol.rho2)
        for m, env in envs:
            if env is not None:
                out = out + (env(u)[inv.reshape(xn.shape)] * np.exp(1j * m * ph)).real
        return out
    return rd


# ---------------------------------------------------------------------------
# the linear theory driven by the measured arrival
# ---------------------------------------------------------------------------

def driven(swon, t, a):
    """swon (a shock_waves.SwitchOn) driven by the incident envelope a(t)
    per wave_amp, piecewise linear between the samples t and held after the
    last, instead of by the step H(t): Duhamel's superposition of
    switch-on responses, done in frequency by replacing the step's Laplace
    transform i/s with the envelope's,
    i a(0)/s + sum_j slope_j (exp(i s t_j+1) - exp(i s t_j))/s^2"""
    s = swon.n * swon.dw + 1j * swon.sigma
    t, a = np.asarray(t, dtype=float), np.asarray(a, dtype=complex)
    e = np.exp(1j * np.outer(s, t))
    out = copy.copy(swon)
    out.f = 1j * a[0] * e[:, 0] / s + (e[:, 1:] - e[:, :-1]) @ (np.diff(a) / np.diff(t)) / s**2
    return out


def harmonic_interaction(rundir, m):
    """The interaction with the incident wave m k_1 (same angle and
    amplitude, phase m phi_0)"""
    par = os.path.join(rundir, 'run.par')
    usr = sw.read_par([par])['usr_list']
    k = np.atleast_1d(np.asarray(usr['wave_k'], dtype=float))
    phase = float(usr.get('wave_phase', 0.0))
    return sw.from_files([par], wave_k=list(m * k), wave_phase=m * phase)[2]


def family_fields(th, t, xn):
    """{family: field (len(xn), 8)} of the theory th at t; they sum to
    th.field"""
    return {f: th.field([t], xn, f)[0] for f in FAMS}


def fit(run, fields, scale, min_share=0.02):
    """plot_waves.fit_families on an envelope: run (n, 8) against fields
    {family: (n, 8)}, in the units of scale. The family factors (1 =
    theory), the misfit, the complex projection of run on the families'
    sum and its misfit, and the rms of run, of the sum and of run minus the
    sum"""
    r = (run / scale).ravel()
    tot = (sum(fields.values()) / scale).ravel()
    share = {f: np.linalg.norm((v / scale).ravel()) / np.linalg.norm(tot) for f, v in fields.items()}
    keep = [f for f in FAMS if share[f] >= min_share]
    a = np.stack([(fields[f] / scale).ravel() for f in keep], axis=1)
    coef = np.linalg.lstsq(a, r, rcond=None)[0]
    rms = lambda v: float(np.sqrt(np.mean(np.abs(v)**2)))     # noqa: E731
    return dict(amps=dict(zip(keep, coef)), share=share,
                misfit=np.linalg.norm(a @ coef - r) / np.linalg.norm(r),
                proj=np.vdot(tot, r) / np.vdot(tot, tot),
                pmisfit=np.linalg.norm(r - tot) / np.linalg.norm(tot),
                rms_run=rms(r), rms_th=rms(tot), rms_res=rms(r - tot))


def density_envelope(th, t, coefs):
    """env(x_N) for downstream_density: the density of th's families times
    coefs ({family: factor}, or {None: factor} for th's whole field)"""
    def env(xq):
        return sum(c * th.field([t], xq, f)[0][:, 0] for f, c in coefs.items())
    return env


def trapped_mode(inter):
    """The transmitted fast wave: its NIF wave vector, the left eigenvector
    that gives its amplitude in wave_amp's normalisation (|dv| = c), and
    the time after which it breaks at EPS_TRANS"""
    m, _ = sw.families(inter)['fast']
    q2, g = inter.q2, inter.sol.gamma
    k = np.array([inter.modes[m]['kx'].real, *inter.kt])
    s = 1 if inter.omega_n - k @ q2[1:4] > 0 else -1
    _, r = sw.eigenmode(q2[0], q2[4], q2[5:8], g, k, 'fast', s)
    return (k, left_eigvec(q2, g, k, inter.omega_n, r),
            breaking_time(q2, g, k, EPS_TRANS * r, inter.omega_n))


# ---------------------------------------------------------------------------
# one run
# ---------------------------------------------------------------------------

def process(name, quiet=False):
    """Everything per snapshot of run name; returns a dict of arrays, also
    written to <run>/harmonics.npz"""
    rundir = os.path.join(OUTDIR, name)
    files = snapshots(rundir)
    sol, wave, inter, swon = theory(rundir)
    tmax = float(sw.read_par([os.path.join(rundir, 'run.par')])['stoplist']['time_max'])
    inter2 = harmonic_interaction(rundir, 2)
    scale = pw.scales(sol)
    x_end = sol.sponge_start if sol.frame == 'shock' else sol.xmax
    k_tr, l_tr, tb_tr = trapped_mode(inter)
    # pass 1: what the snapshots give without the driven theory
    snaps = []
    for fname in files:
        cube = pw.read_cube(fname, sol.gamma)
        t, x, y, z = cube['t'], cube['x'], cube['y'], cube['z']
        xs0 = pw.shock_surface(cube, inter, theory=swon if t > 0 else None)
        rmax = float(np.abs(xs0 - xs0.mean()).max())
        rho = cube['q'][..., 0]
        i = np.argmax(rho > 0.5 * (sol.rho1 + sol.rho2), axis=0)
        a, b = int(i.min()) - 12, int(i.max()) + 12
        snaps.append(dict(t=t, arr=arrival(cube, inter, xs0.mean(), rmax),
                          c_pilot=ripple_modes(xs0, y, z, t, inter), rmax=rmax,
                          E1=pw.run_envelope(cube, inter), E2=pw.run_envelope(cube, inter2),
                          slab=rho[a:b].copy(), xslab=x[a:b].copy()))
        if not quiet:
            print(f'{name} t = {t:.3f}: read', flush=True)
    dx = x[1] - x[0]                # the grid is the same in every snapshot
    ts = np.array([s['t'] for s in snaps])
    A = np.array([s['arr']['A'] for s in snaps])                    # (nt, 3)
    th1 = {nu: driven(sw.SwitchOn(inter, tmax, nu=nu) if nu else swon, ts, A[:, 0])
           for nu in NU_1K}
    th2 = {nu: driven(sw.SwitchOn(inter2, tmax, nu=nu), ts, A[:, 1]) for nu in NU_2K}
    nt, nan = len(ts), np.nan + 0j
    out = dict(name=name, frame=sol.frame, eps=wave.amp, dx=dx, t=ts, A=A,
               angle=math.degrees(math.atan2(wave.kvec[1], wave.kvec[0])),
               xc=np.array([s['arr']['xc'] for s in snaps]),
               c_pilot=np.array([s['c_pilot'] for s in snaps]),
               rmax=np.array([s['rmax'] for s in snaps]),
               t_b=breaking_time(sol.upstream(), sol.gamma, wave.kvec, wave.dq, wave.omega),
               tb_tr=tb_tr, xi_steady=inter.xi, nu1=np.array(NU_1K), nu2=np.array(NU_2K),
               c_nom=swon.ripple(ts), c_4a=np.array([th1[nu].ripple(ts) for nu in NU_1K]),
               c_4b=np.array([th2[nu].ripple(ts) for nu in NU_2K]),
               c=np.full((nt, 3), nan), c_single=np.full((nt, 3), nan), offset=np.full(nt, np.nan),
               f1=np.full((nt, len(FAMS)), nan), f1_proj=np.full(nt, nan), f1_mis=np.full(nt, np.nan),
               f1_share=np.full((nt, len(FAMS)), np.nan),
               f2=np.full((len(NU_2K), nt, len(FAMS)), nan),
               f2_proj=np.full((len(NU_2K), nt), nan), f2_mis=np.full((len(NU_2K), nt), np.nan),
               f2_rms=np.full((len(NU_2K), nt, 3), np.nan),
               tr1=np.full(nt, nan), tr2=np.full((len(NU_2K), nt), nan),
               tr2_drv=np.full((len(NU_2K), nt), nan))
    out['age'] = age(inter, out['xc'], ts)
    # pass 2: against the driven theory
    for j, s in enumerate(snaps):
        t = s['t']
        xn = x - sol.shock_position(t)
        lo = 8 * dx + 2 * abs(inter.xi)
        hi = min(t, x_end - sol.shock_position(t) - 8 * dx)
        win = (xn >= lo) & (xn <= hi)
        envs = envs_single = []
        if t > 0 and win.sum() >= 4:
            front = xn[win] <= lo + FRONT_CELLS * dx
            F1 = family_fields(th1[0.0], t, xn[win])
            r1 = fit(s['E1'][win], F1, scale)
            out['f1'][j] = [r1['amps'].get(f, nan) for f in FAMS]
            out['f1_share'][j] = [r1['share'][f] for f in FAMS]
            out['f1_proj'][j], out['f1_mis'][j] = r1['proj'], r1['misfit']
            fast1 = np.mean(F1['fast'][front] @ l_tr)
            out['tr1'][j] = r1['amps'].get('fast', nan) * fast1
            fronts = {}
            for i_nu, nu in enumerate(NU_2K):
                F2 = family_fields(th2[nu], t, xn[win])
                r2 = fit(s['E2'][win], F2, scale)
                out['f2'][i_nu, j] = [r2['amps'].get(f, nan) for f in FAMS]
                out['f2_proj'][i_nu, j], out['f2_mis'][i_nu, j] = r2['proj'], r2['misfit']
                out['f2_rms'][i_nu, j] = r2['rms_run'], r2['rms_th'], r2['rms_res']
                fast2 = np.mean(F2['fast'][front] @ l_tr)
                out['tr2'][i_nu, j] = r2['amps'].get('fast', nan) * fast2
                out['tr2_drv'][i_nu, j] = fast2
                fronts[nu] = {f: v[front] for f, v in F2.items()}
            # the downstream density near the shock for locate(), fitted
            # over the front: the families, and a single factor
            envs, envs_single = [], []
            for m, E, fl, th in ((1, s['E1'], {f: v[front] for f, v in F1.items()}, th1[0.0]),
                                 (2, s['E2'], fronts[0.0], th2[0.0])):
                run = E[win][front]
                envs.append((m, density_envelope(th, t, fit(run, fl, scale)['amps'])))
                tot = sum(fl.values())[:, 0]
                envs_single.append((m, density_envelope(
                    th, t, {None: np.vdot(tot, run[:, 0]) / np.vdot(tot, tot)})))
        ru = upstream_density(inter, s['arr'], t)
        xs = locate(s['slab'], s['xslab'], y, z, sol, ru, downstream_density(inter, t, envs))
        out['c'][j] = ripple_modes(xs, y, z, t, inter)
        out['offset'][j] = xs.mean() - sol.shock_position(t)
        if envs_single:
            xs1 = locate(s['slab'], s['xslab'], y, z, sol, ru,
                         downstream_density(inter, t, envs_single))
            out['c_single'][j] = ripple_modes(xs1, y, z, t, inter)
        if not quiet:
            c, c4a, c4b = out['c'][j], out['c_4a'][0, j], out['c_4b'][:, j]
            print(f'{name} t = {t:.3f}: |A1| {abs(A[j, 0]):.4f} |A2| {abs(A[j, 1]):.4f}; ripple/dx '
                  f'k {abs(c[0]) / dx:.4f} (4a {abs(c4a) / dx:.4f}), 2k {abs(c[1]) / dx:.4f} '
                  f'(4b {abs(c4b[0]) / dx:.4f}, {abs(c4b[-1]) / dx:.4f})', flush=True)
    # the trapped wave's own steepening: sigma_tr = int |A_tr| dt / (eps_tr t_b,tr)
    a_tr = np.nan_to_num(np.abs(out['tr1']))
    out['sigma_tr'] = np.concatenate([[0.0], np.cumsum(0.5 * (a_tr[1:] + a_tr[:-1]) * np.diff(ts))]) \
        / (EPS_TRANS * tb_tr)
    np.savez(os.path.join(rundir, 'harmonics.npz'), **out)
    return out


def load(name):
    d = np.load(os.path.join(OUTDIR, name, 'harmonics.npz'))
    return {k: (d[k].item() if d[k].ndim == 0 else d[k]) for k in d.files}


# ---------------------------------------------------------------------------
# the report
# ---------------------------------------------------------------------------

def proj(run, th):
    """complex projection of run on th over snapshots, as analyse.py"""
    ok = np.isfinite(run) & np.isfinite(th)
    return np.vdot(th[ok], run[ok]) / np.vdot(th[ok], th[ok])


def rows_at(t, step):
    return [j for j, tt in enumerate(t) if tt > 0 and abs(tt / step - round(tt / step)) < 1e-6]


def at(r, key, t, nu=None):
    """r[key] at the snapshot nearest t"""
    v = r[key] if nu is None else r[key][nu]
    return v[int(np.argmin(np.abs(r['t'] - t)))]


def label(r):
    ang = 'θ_c' if r['angle'] > 79 else f'{r["angle"]:.0f}°'
    scheme = 'hlld' if r['name'].endswith('hlld') else 'hlld_blend'
    setup = 'wall' if r['frame'] == 'wall' else 'shock_frame'
    return f'{setup}, {scheme}, {ang}, ε = {r["eps"]:g}'


def capped(dws, nus, ts):
    """Two ways to cap the switch-on ripple of wall_ac_hlld_blend, as
    (amplitude, phase in degrees) over the uncapped one at the times ts: a
    cusp detuned by d_omega (the incident frequency at omega_N + d_omega
    relative to it, in the convention of the incident frequency), and a
    response damped at nu (SwitchOn nu), as breaking would damp it"""
    _, _, inter, swon = theory(os.path.join(OUTDIR, 'wall_ac_hlld_blend'))
    tt = np.linspace(0.0, 1.0, 401)
    c0 = swon.ripple(ts)
    out = {}
    for dw in dws:
        c = driven(swon, tt, np.exp(-1j * dw * tt)).ripple(ts) * np.exp(1j * dw * ts)
        out[('detuned', dw)] = (np.abs(c / c0), np.degrees(np.angle(c / c0)))
    for nu in nus:
        c = sw.SwitchOn(inter, 1.0, nu=nu).ripple(ts)
        out[('damped', nu)] = (np.abs(c / c0), np.degrees(np.angle(c / c0)))
    return out, inter.omega_n


def reference(r, ages):
    """What the scheme makes of the incident wave at the ages: at 0.01 the
    wave_damping run up_n64 (|A_1|, |A_2|, |A_3|), at other amplitudes the
    simple wave's B_1 times |A_1| of up_n64_e00001 (the scheme alone; NaN
    for the harmonics)"""
    sig = np.asarray(ages) / r['t_b']
    if abs(r['eps'] - 0.01) < 1e-12:
        t, a = damping_reference('up_n64')
        return [np.interp(ages, t, np.abs(a[m])) for m in range(3)]
    t, a = damping_reference('up_n64_e00001')
    return [simple_wave(sig, 1) * np.interp(ages, t, np.abs(a[0])),
            np.full(np.shape(ages), np.nan), np.full(np.shape(ages), np.nan)]


def run_report(r):
    t, dx, eps = r['t'], r['dx'], r['eps']
    step = 0.1 if t[-1] > 0.5 else 0.05
    rows = rows_at(t, step)
    sig = r['age'] / r['t_b']
    ref = reference(r, r['age'])
    out = [f'== {r["name"]}: {label(r)} (incidence {r["angle"]:.4f} deg), dx = {dx:.6g}; the '
           f'incident wave breaks after t_b = {r["t_b"]:.3f}, the transmitted fast wave at 0.01 '
           f'after {r["tb_tr"]:.3f}',
           '  1. arriving at the shock, per wave_amp: |A_m| against the inviscid simple wave B_m at '
           'sigma = age/t_b and what the scheme makes of it at that age (ref: '
           + ('the wave_damping run up_n64' if abs(eps - 0.01) < 1e-12 else
              'B_1 times |A_1| of wave_damping\'s up_n64_e00001') + '); arg(A_2/A_1^2) (the simple '
           'wave: +-90)',
           '        t    age  sigma   |A1|    B1   ref1   |A2|    B2   ref2  arg    |A3|    B3   ref3']
    for j in rows:
        bm = [simple_wave(sig[j], m)[0] for m in (1, 2, 3)]
        rf = [ref[m][j] for m in range(3)]
        a = r['A'][j]
        out.append(f'    {t[j]:5.3f}  {r["age"][j]:5.3f}  {sig[j]:5.3f}  {abs(a[0]):5.3f}  {bm[0]:5.3f}  '
                   f'{rf[0]:5.3f}  {abs(a[1]):5.3f}  {bm[1]:5.3f}  {rf[1]:5.3f}  {deg(a[1] / a[0]**2):+4.0f}  '
                   f'{abs(a[2]):6.4f}  {bm[2]:6.4f}  {rf[2]:6.4f}')
    out += ['  2, 4. ripple in cells: measured (with a single factor on the downstream density; the '
            "pilot's locator), the switch-on response (nominal), driven by A_1 (4a; nu = 0, 0.08) and "
            'at 2 k_y by A_2 (4b; nu = 0, 0.55); phases in degrees',
            '        t   |c1|  single  pilot nominal    4a  4a.08  |c1/4a|  arg    |c2| single  pilot'
            '      4b   4b.55  |c2/4b| arg  |c2-4b| |c2-4b.55|']
    for j in rows:
        c, cs, cp = r['c'][j], r['c_single'][j], r['c_pilot'][j]
        a4, b4 = r['c_4a'][:, j], r['c_4b'][:, j]
        out.append(f'    {t[j]:5.3f}  {abs(c[0]) / dx:5.3f}  {abs(cs[0]) / dx:5.3f}  {abs(cp[0]) / dx:5.3f}  '
                   f'{abs(r["c_nom"][j]) / dx:5.3f}  {abs(a4[0]) / dx:5.3f}  {abs(a4[1]) / dx:5.3f}  '
                   f'{abs(c[0] / a4[0]):6.3f}  {deg(c[0] / a4[0]):+4.0f}  {abs(c[1]) / dx:6.4f} '
                   f'{abs(cs[1]) / dx:6.4f} {abs(cp[1]) / dx:6.4f}  {abs(b4[0]) / dx:6.4f} '
                   f'{abs(b4[1]) / dx:6.4f}  {abs(c[1] / b4[0]):6.3f}  {deg(c[1] / b4[0]):+4.0f}  '
                   f'{abs(c[1] - b4[0]) / dx:6.4f}  {abs(c[1] - b4[1]) / dx:6.4f}')
    out += ['  3. downstream field (8 dx + 2|xi| to min(t, end) behind the shock, units of '
            'plot_waves.scales): at k_t its projection on the driven theory 4a, the fast family\'s '
            'factor and the family fit\'s misfit; at 2 k_t the same on 4b (nu = 0, 0.55) and the rms '
            'of run, theory and run - theory per eps^2',
            '        t   k: proj  arg   fast  misfit | 2k, nu=0: proj  arg   fast  misfit   run    4b   '
            'res | nu=0.55: proj   4b   res']
    for j in rows:
        f1, f2 = r['f1'][j], r['f2'][:, j]
        rm = r['f2_rms'][:, j] / eps**2
        out.append(f'    {t[j]:5.3f}  {abs(r["f1_proj"][j]):6.3f}  {deg(r["f1_proj"][j]):+4.0f}  '
                   f'{abs(f1[1]):5.3f}  {r["f1_mis"][j]:5.3f} |          {abs(r["f2_proj"][0, j]):5.3f}  '
                   f'{deg(r["f2_proj"][0, j]):+4.0f}  {abs(f2[0, 1]):5.3f}  {r["f2_mis"][0, j]:5.3f}  '
                   f'{rm[0, 0]:5.1f} {rm[0, 1]:5.1f} {rm[0, 2]:5.1f} |         {abs(r["f2_proj"][1, j]):5.3f} '
                   f'{rm[1, 1]:5.1f} {rm[1, 2]:5.1f}')
    out += ['  6. the transmitted fast wave at the front: |A_tr|/eps, sigma_tr = int |A_tr| dt / (0.01 '
            't_b,tr); its harmonic 2 k_t / k_t, measured, driven by the incident 2 k_1 (4b; nu = 0, '
            '0.55) and the rest, made at the shock; the inviscid simple wave\'s B_2/B_1 at sigma_tr, '
            'and sigma_tr/2',
            '        t  |A_tr|/eps  sigma_tr   2k/k   driven  dr.55   rest  rest.55  B2/B1  sigma_tr/2']
    for j in rows:
        k1 = r['tr1'][j]
        st = r['sigma_tr'][j]
        out.append(f'    {t[j]:5.3f}  {abs(k1) / eps:9.3f}  {st:8.3f}  {abs(r["tr2"][0, j] / k1):6.3f}  '
                   f'{abs(r["tr2_drv"][0, j] / k1):6.3f} {abs(r["tr2_drv"][1, j] / k1):6.3f}  '
                   f'{abs((r["tr2"][0, j] - r["tr2_drv"][0, j]) / k1):6.3f}  '
                   f'{abs((r["tr2"][1, j] - r["tr2_drv"][1, j]) / k1):6.3f}  '
                   f'{simple_wave(st, 2)[0] / simple_wave(st, 1)[0]:6.3f}  {st / 2:6.3f}')
    out += ['  7. phase of the fundamental ripple against 4a (deg), and the mean shock position minus '
            'the unperturbed one (cells)',
            '        t  ' + '  '.join(f'{t[j]:6.3f}' for j in rows),
            '    phase  ' + '  '.join(f'{deg(r["c"][j, 0] / r["c_4a"][0, j]):+6.1f}' for j in rows),
            '   offset  ' + '  '.join(f'{r["offset"][j] / dx:+6.3f}' for j in rows)]
    return '\n'.join(out)


def summary(res):
    out = ['', 'Summary', '']
    tmin = {n: 0.5 * r['t'][-1] for n, r in res.items()}
    out.append('fundamental ripple, coherent projection over t >= half the run (as analyse.py) on the '
               'switch-on response (nominal) and on the theory driven by the measured A_1 (4a), |.| and '
               'phase; this locator, with a single downstream factor, and the pilot\'s:')
    out.append(f'   {"run":<28s}{"on nominal":>16s}{"on 4a":>16s}{"on 4a.08":>16s}{"single, 4a":>13s}'
               f'{"pilot, nominal":>16s}')
    P = {}
    for n, r in res.items():
        late = r['t'] >= tmin[n]
        c, cs, cp = r['c'][late, 0], r['c_single'][late, 0], r['c_pilot'][late, 0]
        nom, a4, a8 = r['c_nom'][late], r['c_4a'][0, late], r['c_4a'][1, late]
        P[n] = dict(nom=proj(c, nom), a4=proj(c, a4), a8=proj(c, a8), s4=proj(cs, a4),
                    pn=proj(cp, nom))
        out.append(f'   {n:<28s}' + ''.join(f'{abs(P[n][k]):8.3f} ({deg(P[n][k]):+4.0f})'
                                            for k in ('nom', 'a4', 'a8'))
                   + f'{abs(P[n]["s4"]):13.3f}{abs(P[n]["pn"]):11.3f} ({deg(P[n]["pn"]):+3.0f})')
    lo = 'wall_ac_hlld_blend_e00025'
    if lo in res:
        out.append('')
        out.append('ratio of ratios, each eps = 0.01 run at theta_c over wall eps = 0.0025 (the scheme '
                   'cancels), on the switch-on response RR_nom and on the driven theory RR_4a, and the '
                   'part of the shortfall the measured arrival (B) explains, (RR_4a - RR_nom)/(1 - '
                   'RR_nom); per locator:')

        def rr(n, key, th):
            late = [res[m]['t'] >= tmin[m] for m in (n, lo)]
            ths = [res[m]['c_nom'] if th == 'nom' else res[m]['c_4a'][0] for m in (n, lo)]
            return (abs(proj(res[n][key][late[0], 0], ths[0][late[0]]))
                    / abs(proj(res[lo][key][late[1], 0], ths[1][late[1]])))

        for n in ('wall_ac_hlld_blend', 'frame_ac_hlld_blend', 'wall_ac_hlld'):
            if n not in res:
                continue
            parts = []
            for lab, key in (('this', 'c'), ('single factor', 'c_single'), ("pilot's", 'c_pilot')):
                rn, ra = rr(n, key, 'nom'), rr(n, key, '4a')
                parts.append(f'{lab} {rn:.3f} -> {ra:.3f} (B {100 * (ra - rn) / (1 - rn):.0f}%, '
                             f'{100 * (1 - ra):.0f}% missing)')
            out.append(f'   {n:<26s} ' + '; '.join(parts))
        out.append('   per snapshot, |c1/c1_4a| at eps = 0.01 (wall), 0.0025, and their ratio:')
        hi = res['wall_ac_hlld_blend']
        for tt in (0.25, 0.4, 0.5, 0.75, 1.0):
            a = abs(at(hi, 'c', tt)[0] / at(hi, 'c_4a', tt, 0))
            b = abs(at(res[lo], 'c', tt)[0] / at(res[lo], 'c_4a', tt, 0))
            out.append(f'      t = {tt:4.2f}: {a:.3f}, {b:.3f}, {a / b:.3f}')
    # the second harmonic
    out.append('')
    out.append('2 k_y ripple made at the shock, |c2 - c2_4b| in cells (nu = 0 / 0.55), and the 2 k_t field '
               'residual, rms(run - 4b) (nu = 0 / 0.55, units of plot_waves.scales), at eps = 0.01 and '
               '0.0025 (wall, hlld_blend) and their ratio (eps^2: 16):')
    for tt in (0.1, 0.25, 0.5, 0.75, 1.0):
        vals = {}
        for n in ('wall_ac_hlld_blend', lo):
            if n not in res:
                continue
            r = res[n]
            c2, b4 = at(r, 'c', tt)[1], r['c_4b'][:, int(np.argmin(np.abs(r['t'] - tt)))]
            rm = r['f2_rms'][:, int(np.argmin(np.abs(r['t'] - tt))), 2]
            vals[n] = (np.abs(c2 - b4) / r['dx'], rm, abs(c2) / r['dx'])
        if len(vals) == 2:
            h_, l_ = vals['wall_ac_hlld_blend'], vals[lo]
            out.append(f'   t = {tt:4.2f}: ripple {h_[0][0]:.4f}/{h_[0][1]:.4f} and {l_[0][0]:.5f}/'
                       f'{l_[0][1]:.5f}, ratio {h_[0][0] / l_[0][0]:5.1f}/{h_[0][1] / l_[0][1]:5.1f} '
                       f'(measured |c2| {h_[2]:.4f}, {l_[2]:.5f}: {h_[2] / l_[2]:5.1f}); field '
                       f'{h_[1][0]:.2e}/{h_[1][1]:.2e} and {l_[1][0]:.2e}/{l_[1][1]:.2e}, ratio '
                       f'{h_[1][0] / l_[1][0]:5.1f}/{h_[1][1] / l_[1][1]:5.1f}')
    out.append('   the controls, over t > 0.05: |c2 - c2_4b| / |c2| (nu = 0), |c2| in cells, and the 2 k_t '
               'field projected on 4b (nu = 0):')
    for n, r in res.items():
        if r['angle'] > 79:
            continue
        sel = r['t'] > 0.05
        c2, b4 = r['c'][sel, 1], r['c_4b'][0, sel]
        out.append(f'      {n:<24s} {np.mean(np.abs(c2 - b4)) / np.mean(np.abs(c2)):.3f}, '
                   f'{np.mean(np.abs(c2)) / r["dx"]:.4f} cells, field {abs(np.mean(r["f2_proj"][0, sel])):.3f} '
                   f'({deg(np.mean(r["f2_proj"][0, sel])):+.0f} deg)')
    # (A) and (C)
    out.append('')
    out.append('(A), the transmitted fast wave at theta_c breaking: when sigma_tr reaches 1, and when the '
               'run leaves the driven theory (|c1/c1_4a| and the k_t field projection below 0.95 for good):')
    for n, r in res.items():
        if r['angle'] < 79:
            continue
        t = r['t']
        tb1 = np.interp(1.0, r['sigma_tr'], t) if r['sigma_tr'][-1] > 1 else np.nan
        rat = np.abs(r['c'][:, 0] / r['c_4a'][0])
        below = lambda v: next((t[j] for j in range(len(t)) if t[j] > 0.05 and np.all(v[j:] < 0.95)),  # noqa: E731
                               np.nan)
        out.append(f'   {n:<28s} sigma_tr = 1 at t = {tb1:.3f}; ripple below 0.95 from t = '
                   f'{below(rat):.3f}, field from t = {below(np.abs(r["f1_proj"])):.3f}; |A_tr|/eps at '
                   f't = 0.5, 1: {abs(at(r, "tr1", 0.5)) / r["eps"]:.2f}, {abs(at(r, "tr1", 1.0)) / r["eps"]:.2f}')
    out.append('')
    out.append('(C), detuning: the drift of arg(c1/c1_4a) over t >= 0.5 (deg per unit time), at theta_c:')
    for n, r in res.items():
        if r['angle'] < 79:
            continue
        late = r['t'] >= 0.5
        ph = np.degrees(np.unwrap(np.angle(r['c'][late, 0] / r['c_4a'][0, late])))
        out.append(f'   {n:<28s} {np.polyfit(r["t"][late], ph, 1)[0]:+6.1f} (mean {ph.mean():+5.1f}); '
                   f'mean shock offset {np.nanmean(r["offset"][late]) / r["dx"]:+.3f} cells')
    if lo in res and 'wall_ac_hlld_blend' in res:
        hi = res['wall_ac_hlld_blend']
        out.append('   eps = 0.01 over 0.0025 (wall), ripple against 4a: |ratio| and phase difference')
        for tt in (0.5, 0.75, 1.0):
            a, b = at(hi, 'c', tt)[0] / at(hi, 'c_4a', tt, 0), at(res[lo], 'c', tt)[0] / at(res[lo], 'c_4a', tt, 0)
            out.append(f'      t = {tt:4.2f}: {abs(a / b):.3f} ({deg(a / b):+5.1f} deg)')
    dws, nus = [-8.0, -4.0, -2.0, 2.0, 4.0, 8.0], [0.5, 1.0, 1.5, 2.0, 3.0]
    cap, om = capped(dws, nus, np.array([0.5, 0.75, 1.0]))
    out.append(f'   the switch-on ripple capped, over the uncapped one (|.|, phase) at t = 0.5, 0.75, 1: by a '
               f'cusp detuned by d_omega (omega_N = {om:.1f}), or by damping the response at nu:')
    for key, (a, p) in cap.items():
        out.append(f'      {key[0]:>8s} {key[1]:+5.1f}: ' + ', '.join(
            f'{a[i]:.3f} ({p[i]:+5.1f} deg)' for i in range(3)))
    return '\n'.join(out)


def report(res):
    head = [f'The second harmonic in the shock-wave pilot (harmonics.py), '
            f'{datetime.datetime.now():%Y-%m-%d %H:%M}', '']
    return '\n'.join(head + ['\n\n'.join(run_report(r) for r in res.values())]) + '\n' + summary(res)


# ---------------------------------------------------------------------------
# the figure
# ---------------------------------------------------------------------------

def figure(res, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    names = list(res)
    fig, axes = plt.subplots(len(names), 4, figsize=(14.5, 2.15 * len(names) + 1.7),
                             squeeze=False)
    lo, hi = res.get('wall_ac_hlld_blend_e00025'), res.get('wall_ac_hlld_blend')
    for row, n in zip(axes, names):
        r = res[n]
        t, dx, eps = r['t'], r['dx'], r['eps']
        col = COLOURS.get(n, '#257de0' if r['frame'] == 'wall' else '#f47230')
        ok = t > 0
        tt = np.linspace(0, t[-1], 200)
        ages = np.interp(tt, t, r['age'])
        sig = ages / r['t_b']
        # arrival: what the fundamental lost, and the harmonic
        ax = row[0]
        ref = reference(r, ages)
        ax.semilogy(tt, 1 - simple_wave(sig, 1), color=INK, lw=1.0)
        ax.semilogy(tt, simple_wave(sig, 2), color=INK, lw=1.0, ls='--')
        ax.semilogy(tt, 1 - ref[0], color=INK2, lw=1.0, ls=':')
        ax.semilogy(tt, ref[1], color=INK2, lw=1.0, ls=':')
        ax.semilogy(t[ok], 1 - np.abs(r['A'][ok, 0]), 'o', ms=3.2, color=col)
        ax.semilogy(t[ok], np.abs(r['A'][ok, 1]), 's', ms=3.4, mfc='none', mew=1.0, color=col)
        ax.set_ylim(3e-4, 0.6)
        ax.set_title(label(r), loc='left', fontsize=9.5, color=INK)
        # the ripple
        ax = row[1]
        ax.semilogy(t[ok], np.abs(r['c_nom'][ok]) / dx, color=INK2, lw=0.9)
        ax.semilogy(t[ok], np.abs(r['c_4a'][0, ok]) / dx, color=INK, lw=1.3)
        ax.fill_between(t[ok], np.abs(r['c_4b'][1, ok]) / dx, np.abs(r['c_4b'][0, ok]) / dx,
                        color=INK2, alpha=0.3, lw=0)
        ax.semilogy(t[ok], np.abs(r['c_4b'][0, ok]) / dx, color=INK, lw=1.0, ls='--')
        ax.semilogy(t[ok], np.abs(r['c'][ok, 0]) / dx, 'o', ms=3.2, color=col)
        ax.semilogy(t[ok], np.abs(r['c'][ok, 1]) / dx, 's', ms=3.4, mfc='none', mew=1.0, color=col)
        # the fundamental against the driven theory
        ax = row[2]
        ax.axhline(1.0, color=INK2, lw=0.8)
        if lo is not None and r['angle'] > 79 and r is not lo:
            ok2 = lo['t'] > 0
            ax.plot(lo['t'][ok2], np.abs(lo['c'][ok2, 0] / lo['c_4a'][0, ok2]), color=INK2, lw=1.0)
        ax.plot(t[ok], np.abs(r['f1_proj'][ok]), 'D', ms=2.8, mfc='none', mew=0.9, color=col)
        ax.plot(t[ok], np.abs(r['c'][ok, 0] / r['c_4a'][0, ok]), 'o-', ms=3.2, lw=0.8, color=col)
        ax.set_ylim(0.55, 1.25)
        # the second harmonic made at the shock, per (eps/0.01)^2
        ax = row[3]
        ax.set_yscale('log')
        other = hi if r is lo else lo
        if other is not None and r['angle'] > 79 and abs(other['eps'] - eps) > 1e-12:
            ok2 = other['t'] > 0
            ax.plot(other['t'][ok2], np.abs(other['c'][ok2, 1] - other['c_4b'][0, ok2]) / other['dx']
                    / (other['eps'] / 0.01)**2, color=INK2, lw=1.0)
        s2 = (eps / 0.01)**2
        made = [np.abs(r['c'][ok, 1] - r['c_4b'][i, ok]) / dx / s2 for i in (0, 1)]
        ax.fill_between(t[ok], made[0], made[1], color=col, alpha=0.3, lw=0)
        ax.plot(t[ok], made[0], 's', ms=3.4, mfc='none', mew=1.0, color=col)
        ax.set_ylim(1e-4, 0.3)
        for ax in row:
            ax.grid(color=GRID, lw=0.6)
            ax.set_axisbelow(True)
            for side in ('top', 'right'):
                ax.spines[side].set_visible(False)
            ax.tick_params(colors=INK2, labelsize=8)
            ax.set_xlim(0, t[-1])
    for ax in axes[-1]:
        ax.set_xlabel('t', color=INK, fontsize=9)
    heads = ['arriving incident wave, per ε', 'ripple (cells)',
             'fundamental over the theory driven by A₁ (4a)',
             '2k_y ripple made at the shock, |c₂ − 4b|,\ncells per (ε/0.01)²']
    for ax, hd in zip(axes[0], heads):
        ax.annotate(hd, (0.0, 1.32), xycoords='axes fraction', fontsize=9.5, color=INK, va='bottom')
    k = dict(color=INK, lw=1.0)
    mk = lambda m, **kw: Line2D([], [], marker=m, ls='none', ms=3.5, color=INK2, **kw)  # noqa: E731
    legends = [
        ([mk('o'), mk('s', mfc='none'), Line2D([], [], **k), Line2D([], [], ls='--', **k),
          Line2D([], [], color=INK2, lw=1.0, ls=':')],
         ['1 − |A₁|', '|A₂|', 'simple wave: 1 − B₁', 'B₂', 'scheme (wave_damping)']),
        ([mk('o'), mk('s', mfc='none'), Line2D([], [], color=INK2, lw=0.9),
          Line2D([], [], color=INK, lw=1.3), Line2D([], [], ls='--', **k)],
         ['k_y', '2k_y', 'switch-on', 'driven by A₁ (4a)', 'by A₂ (4b, ν = 0–0.55)']),
        ([Line2D([], [], marker='o', lw=0.8, ms=3.5, color=INK2), mk('D', mfc='none'),
          Line2D([], [], color=INK2, lw=1.0)],
         ['ripple', 'field at k_t', 'ripple, ε = 0.0025']),
        ([mk('s', mfc='none'), Line2D([], [], color=INK2, lw=1.0)],
         ['measured − 4b, ν = 0–0.55', 'the other ε, θ_c'])]
    fig.suptitle('The second harmonic in the shock-wave pilot: what arrives, the ripple at k_y and 2k_y, '
                 'and what the arrival does not explain', x=0.01, ha='left', fontsize=11.5, color=INK)
    fig.tight_layout(rect=(0, 0.055, 1, 0.985), h_pad=1.6)
    for ax, (h, lab) in zip(axes[-1], legends):
        fig.legend(h, lab, loc='upper left', bbox_to_anchor=(ax.get_position().x0 - 0.02, 0.038),
                   ncol=2 if len(h) > 3 else 1, fontsize=7.5, frameon=False, labelcolor=INK,
                   columnspacing=1.0, handlelength=1.8)
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('runs', nargs='*', default=RUNS, help='runs to analyse (default: RUNS)')
    ap.add_argument('--replot', action='store_true', help='only the report, from the caches')
    args = ap.parse_args()
    if not args.replot:
        for name in args.runs:
            process(name)
    res = {n: load(n) for n in RUNS if os.path.exists(os.path.join(OUTDIR, n, 'harmonics.npz'))}
    text = report(res)
    print(text)
    with open(os.path.join(OUTDIR, 'harmonics.txt'), 'w') as f:
        f.write(text + '\n')
    figure(res, os.path.join(OUTDIR, 'harmonics.png'))
    print(f'wrote {os.path.join(OUTDIR, "harmonics.txt")} and harmonics.png')


if __name__ == '__main__':
    main()
