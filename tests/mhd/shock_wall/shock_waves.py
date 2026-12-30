"""Linear theory of a small wave hitting the shock_wall or shock_frame shock.

The inflow of a shock_wall or shock_frame run can carry linear eigenmodes
of the upstream plasma toward the shock (&usr_list wave_mode, see
mod_usr.fpp). In
the linear limit the shock answers with a displacement, a ripple when the
wave has a wave vector along the shock surface, and sends six modes into
the downstream plasma: entropy, the two Alfven waves, the two slow waves and
the fast wave running away from the shock. Some of them can be evanescent
(complex k_x), confined to the shock. The upstream plasma, super-fast in the
shock frame, carries nothing back. Several waves add up, so each is taken on
its own (one_wave).

This script reproduces the incident wave exactly as mod_usr.fpp injects it,
finds the downstream modes from the dispersion relation at the frequency
and tangential wave vector the shock imposes, and solves the linearised
Rankine-Hugoniot conditions for their amplitudes and the shock
displacement:

    python shock_waves.py -i agile.par -i wave.par

That is the steady response. A run whose wave fills the upstream at t = 0
starts from a flat shock that the wave hits everywhere at once; SwitchOn is
the linear response to that, which tends to the steady one, slowly near the
angle of incidence where the transmitted fast wave turns evanescent.
--switch-on T prints its ripple up to t = T, and when it settles:

    python shock_waves.py -i agile.par -i wave.par --switch-on 2

Everything is computed in the normal incidence frame of the shock and
returned in the frame of the run: the wall (downstream rest) frame of
shock_wall or the shock frame of shock_frame, which shock_rh.py reads from
the par files (--frame overrides it). Needs numpy and f90nml.

Turbulence rebuilds the turbulence in the inflow of a shock_wall run with
turb_nmodes > 0 from the list of its waves, which leaves out those of
wave_mode; each of them has the same response.
"""

import argparse
import math

import numpy as np

from shock_rh import ShockSolution, read_par

NAMES = ['rho', 'v1', 'v2', 'v3', 'p', 'b1', 'b2', 'b3']
WAVE_DEFAULTS = dict(wave_mode='none', wave_amp=1.0e-2, wave_k=[4.0, 0.0, 0.0],
                     wave_dir=1, wave_phase=0.0, wave_front=1.0e30,
                     wave_width=0.0)
MODES = ('fast', 'alfven', 'slow', 'entropy')


def n_waves(par):
    """How many waves the inflow of a run with these parameters carries"""
    modes = np.atleast_1d(par.get('usr_list', {}).get('wave_mode', 'none'))
    return next((i for i, m in enumerate(modes) if str(m).strip().lower() in ('none', '')), len(modes))


def one_wave(par, n=0):
    """The parameters of a run with only wave n (from 0) of those its inflow
    carries: the wave_* of &usr_list hold one value per wave, wave_k three"""
    usr = dict(par.get('usr_list', {}))
    for key, default in WAVE_DEFAULTS.items():
        m = np.size(default)
        v = np.ravel(usr.get(key, default))[m * n:m * (n + 1)].tolist()
        v += np.ravel(default).tolist()[len(v):]
        usr[key] = v if m > 1 else v[0]
    return dict(par, usr_list=usr)


# ---------------------------------------------------------------------------
# linearised ideal MHD
# ---------------------------------------------------------------------------

def matrix(q, gamma, k):
    """A(k), with omega dq = A(k) dq for a perturbation dq exp(i(k.x -
    omega t)) of the uniform state q = (rho, v1, v2, v3, p, b1, b2, b3):
    ideal MHD in primitive variables, Powell form, B^2/2 the magnetic
    pressure (AGILE's code units)."""
    rho, v, p, b = q[0], np.asarray(q[1:4]), q[4], np.asarray(q[5:8])
    k = np.asarray(k, dtype=complex)
    kb, kv = k @ b, k @ v
    a = kv * np.eye(8, dtype=complex)
    a[0, 1:4] += rho * k
    a[1:4, 4] += k / rho
    a[1:4, 5:8] += (np.outer(k, b) - kb * np.eye(3)) / rho
    a[4, 1:4] += gamma * p * k
    a[5:8, 1:4] += np.outer(b, k) - kb * np.eye(3)
    return a


def flux(q, gamma, d):
    """Flux of (rho, m1, m2, m3, e, b1, b2, b3) along direction d (0, 1, 2),
    from primitive q; complex-safe, for complex-step derivatives"""
    rho, v, p, b = q[0], q[1:4], q[4], q[5:8]
    pt = p + 0.5 * (b @ b)
    e = p / (gamma - 1) + 0.5 * rho * (v @ v) + 0.5 * (b @ b)
    f = np.zeros(8, dtype=complex)
    f[0] = rho * v[d]
    f[1:4] = rho * v[d] * v - b[d] * b
    f[1 + d] += pt
    f[4] = (e + pt) * v[d] - b[d] * (v @ b)
    f[5:8] = v[d] * b - b[d] * v
    return f


def conserved(q, gamma):
    rho, v, p, b = q[0], q[1:4], q[4], q[5:8]
    e = p / (gamma - 1) + 0.5 * rho * (v @ v) + 0.5 * (b @ b)
    return np.concatenate([[rho], rho * v, [e], b]).astype(complex)


def flux_jacobian(q, gamma, d, h=1e-30):
    """d flux / d primitive, by complex step (exact to round-off)"""
    q = np.asarray(q, dtype=complex)
    jac = np.zeros((8, 8))
    for j in range(8):
        dq = q.copy()
        dq[j] += 1j * h
        jac[:, j] = flux(dq, gamma, d).imag / h
    return jac


def jump_terms(q1, q2, gamma):
    """What the linearised jump conditions are made of: the x flux
    Jacobians upstream and downstream, and the jumps of the y and z fluxes
    and of the conserved variables across the unperturbed shock"""
    jump = lambda f: f(q2) - f(q1)               # noqa: E731
    return (flux_jacobian(q1, gamma, 0), flux_jacobian(q2, gamma, 0),
            jump(lambda q: flux(q.astype(complex), gamma, 1)).real,
            jump(lambda q: flux(q.astype(complex), gamma, 2)).real,
            jump(lambda q: conserved(q, gamma)).real)


def fast_slow_speeds(rho, p, b, gamma, n):
    """Sound speed squared, fast and slow phase speeds squared along unit n"""
    a2 = gamma * p / rho
    ca2 = (b @ b) / rho
    can2 = (b @ n)**2 / rho
    d = math.sqrt(max((a2 + ca2)**2 - 4 * a2 * can2, 0.0))
    return a2, 0.5 * (a2 + ca2 + d), max(0.5 * (a2 + ca2 - d), 0.0)


def eigenmode(rho, p, b, gamma, kv, mode, s):
    """Phase speed c >= 0 in the plasma frame and the eigenvector (drho, dv,
    dp, dB) of a mode with wave vector kv, its phase moving along s*kv
    (s = +-1), normalised to |dv| = c (drho = rho for the entropy mode): the
    same as checked_eigenmode in mod_usr.fpp"""
    c, dq, along_b = closed_form(rho, p, b, gamma, kv, mode, s)
    if along_b and mode in ('fast', 'slow'):
        # their weights come from round-off here
        q, om = np.array([rho, 0, 0, 0, p, *b], dtype=float), s * c * np.linalg.norm(kv)
        r = matrix(q, gamma, kv) @ dq - om * dq
        if np.abs(r).max() > 1e-10 * abs(om) * np.abs(dq).max():
            c, dq, _ = closed_form(rho, p, b, gamma, kv, mode, s, pure_along_b=True)
    return c, dq


def closed_form(rho, p, b, gamma, kv, mode, s, pure_along_b=False):
    """c and dq by the formulas of upstream_eigenmode in mod_usr.fpp, and
    whether k is along B. pure_along_b: the faster of the pure sound and
    Alfven waves along B is then the fast wave"""
    b = np.asarray(b, dtype=float)
    kv = np.asarray(kv, dtype=float)
    n = kv / np.linalg.norm(kv)
    bn = b @ n
    bt = b - bn * n
    along_b = not np.linalg.norm(bt) > 1e-12 * max(np.linalg.norm(b), 1e-300)
    if not along_b:
        et = bt / np.linalg.norm(bt)
    else:
        # k along B: the transverse polarisation is free; take the part of
        # y normal to k (z if k is along y)
        et = np.array([0.0, 1.0, 0.0]) - n[1] * n
        if np.linalg.norm(et) < 1e-6:
            et = np.array([0.0, 0.0, 1.0]) - n[2] * n
        et /= np.linalg.norm(et)
    eg = np.cross(n, et)
    a2, cf2, cs2 = fast_slow_speeds(rho, p, b, gamma, n)
    if cf2 - cs2 > 1e-12 * cf2:
        af = math.sqrt(max(a2 - cs2, 0.0) / (cf2 - cs2))
        als = math.sqrt(max(cf2 - a2, 0.0) / (cf2 - cs2))
    else:
        af, als = 1.0, 0.0
    if along_b and pure_along_b:
        # equal speeds: the sound wave, whatever the round-off
        ca2 = (b @ b) / rho
        af, als, cf2, cs2 = (1.0, 0.0, a2, ca2) if a2 >= ca2 * (1 - 1e-9) else (0.0, 1.0, ca2, a2)
    sg = 1.0 if bn >= 0 else -1.0
    sr = math.sqrt(rho)
    dq = np.zeros(8)
    if mode == 'fast':
        c = math.sqrt(cf2)
        dq[0] = rho * af
        dq[1:4] = s * (af * c * n - als * math.sqrt(cs2) * sg * et)
        dq[4] = rho * a2 * af
        dq[5:8] = als * math.sqrt(a2) * sr * et
    elif mode == 'slow':
        c = math.sqrt(cs2)
        dq[0] = rho * als
        dq[1:4] = s * (als * c * n + af * math.sqrt(cf2) * sg * et)
        dq[4] = rho * a2 * als
        dq[5:8] = -af * math.sqrt(a2) * sr * et
    elif mode == 'alfven':
        c = abs(bn) / sr
        dq[1:4] = -s * sg * eg
        dq[5:8] = sr * eg
    elif mode == 'entropy':
        return 0.0, np.array([rho, 0, 0, 0, 0, 0, 0, 0], dtype=float), along_b
    else:
        raise ValueError(mode)
    vnorm = np.linalg.norm(dq[1:4])
    if c < 1e-8 * math.sqrt(cf2) or vnorm == 0:
        raise ValueError(f'the {mode} mode does not propagate along this k '
                         '(k normal to B?)')
    return c, dq * (c / vnorm), along_b


# ---------------------------------------------------------------------------
# the incident wave
# ---------------------------------------------------------------------------

class IncidentWave:
    """The wave the inflow carries (its wave n, from 0), in the frame of the
    run: dq(x, t) = dq0 cos(k.x - omega t + phi0) times the front envelope."""

    def __init__(self, sol, par, n=0):
        usr = one_wave(par, n)['usr_list']
        mesh = par.get('meshlist', {})
        self.mode = str(usr['wave_mode']).strip().lower()
        if self.mode not in MODES:
            raise ValueError(f"wave_mode = '{self.mode}': nothing to analyse" + (
                ' (the inflow carries turbulence: see Turbulence)' if usr.get('turb_nmodes') else ''))
        self.amp = float(usr['wave_amp'])
        self.s = int(usr['wave_dir'])
        self.ly = (float(mesh.get('xprobmax2', 1.0)) - float(mesh.get('xprobmin2', 0.0)))
        self.lz = (float(mesh.get('xprobmax3', 1.0)) - float(mesh.get('xprobmin3', 0.0)))
        self.kvec = 2 * math.pi * np.array(usr['wave_k'], dtype=float)
        self.phi0 = math.radians(float(usr['wave_phase']))
        self.rho, self.p = sol.rho1, sol.p1
        self.b = np.array([sol.bx, sol.by1, 0.0])
        self.u = sol.upstream()[1:4]            # inflow velocity in the run's frame
        self.u1, self.frame = sol.u1, sol.frame
        self.gamma = sol.gamma
        self.c, dq = eigenmode(self.rho, self.p, self.b, self.gamma, self.kvec,
                               self.mode, self.s)
        self.dq = self.amp * dq
        self.omega = self.kvec @ self.u + self.s * self.c * np.linalg.norm(self.kvec)
        self.vgx = self.group_velocity_x()
        self.x0 = float(usr['wave_front'])
        w = float(usr['wave_width'])
        self.width = w if w > 0 else 2 * math.pi / np.linalg.norm(self.kvec)

    def omega_of(self, kv):
        c, _ = eigenmode(self.rho, self.p, self.b, self.gamma, kv, self.mode, self.s)
        return kv @ self.u + self.s * c * np.linalg.norm(kv)

    def group_velocity_x(self):
        h = 1e-5 * np.linalg.norm(self.kvec)
        e = np.array([h, 0.0, 0.0])
        return (self.omega_of(self.kvec + e) - self.omega_of(self.kvec - e)) / (2 * h)

    def state(self, x, y, z, t):
        """Primitive upstream state at points (x, y, z) and time t, shape
        (..., 8): the uniform inflow plus the wave"""
        q0 = np.array([self.rho, *self.u, self.p, *self.b])
        x, y, z = np.broadcast_arrays(x, y, z)
        ph = self.kvec[0] * x + self.kvec[1] * y + self.kvec[2] * z - self.omega * t + self.phi0
        env = 0.5 * (1 - np.tanh((x - self.x0 - self.vgx * t) / self.width))
        return q0 + (env * np.cos(ph))[..., None] * self.dq

    def summary(self):
        k = self.kvec
        kn = np.linalg.norm(k)
        bmag = np.linalg.norm(self.b)
        rows = [
            ('mode', f"{self.mode}, {'+' if self.s > 0 else '-'}k"),
            ('wave vector / 2 pi', ' '.join(f'{v:.6g}' for v in k / (2 * math.pi))),
            ('wavelength', f'{2 * math.pi / kn:.6g}'),
            ('angle of k to the shock normal (deg)',
             f'{math.degrees(math.acos(abs(k[0]) / kn)):.4g}'),
            ('angle of k to B1 (deg)',
             f'{math.degrees(math.acos(np.clip(k @ self.b / (kn * bmag), -1, 1))):.4g}'),
            ('phase speed, plasma frame', f'{self.c:.6g}'),
            (f'frequency, {self.frame} frame', f'{self.omega:.6g}'),
            (f'group velocity along x, {self.frame} frame', f'{self.vgx:.6g}'),
            ('drho/rho1', f'{abs(self.dq[0]) / self.rho:.4e}'),
            ('|dv|/u1', f'{np.linalg.norm(self.dq[1:4]) / self.u1:.4e}'),
            ('dp/p1', f'{abs(self.dq[4]) / self.p:.4e}'),
            ('|dB|/|B1|', f'{np.linalg.norm(self.dq[5:8]) / bmag:.4e}'),
        ]
        return '\n'.join(f'{a:>36s}  {b}' for a, b in rows)


class Turbulence:
    """The waves of a shock_wall run with turb_nmodes > 0, from the list the
    run writes, <base_filename>_turb.txt. Wave n is dq[n] cos(2 pi k[n].x -
    omega[n] t + phase[n]) in the wall frame, phase in degrees.

    One entry per wave: family (one of MODES), k (n, 3), amp, phase, vph,
    vgx, omega and dq (n, 8). q0 is the uniform upstream state, params the
    parameters of the draw."""

    def __init__(self, path):
        with open(path) as f:
            head = [line[1:].split() for line in f if line.startswith('#')]
        self.params = {k: int(v) for k, v in zip(head[1][::2], head[1][1::2])}
        v = [float(a) for a in head[2][5:]]
        self.params.update(zip(head[2][:4], v), turb_mix=v[4:])
        v = [float(a) for a in head[3][1:]]
        self.q0, self.gamma = np.array(v[:8]), v[8]
        t = np.loadtxt(path, ndmin=2)
        self.family = [MODES[int(f) - 1] for f in t[:, 0]]
        self.k, self.dq = t[:, 1:4], t[:, 9:17]
        self.amp, self.phase, self.vph, self.vgx, self.omega = t[:, 4:9].T

    def __len__(self):
        return len(self.amp)

    def state(self, x, y, z, t):
        """The uniform upstream state plus the turbulence, in primitive
        variables, at points (x, y, z) and time t, shape (..., 8)"""
        x, y, z = np.broadcast_arrays(x, y, z)
        q = np.broadcast_to(self.q0, x.shape + (8,)).copy()
        for k, om, ph, dq in zip(self.k, self.omega, self.phase, self.dq):
            arg = 2 * math.pi * (k[0] * x + k[1] * y + k[2] * z) - om * t + math.radians(ph)
            q += np.cos(arg)[..., None] * dq
        return q

    def lines(self, x, t):
        """The distinct (k_y, k_z)/2 pi, shape (l, 2), and the complex
        amplitude at each x of the waves on them, (l, len(x), 8): the
        perturbation is the real part of their sum over l times exp(2 pi i
        (k_y y + k_z z))"""
        x = np.atleast_1d(np.asarray(x, dtype=float))
        kt, line = np.unique(self.k[:, 1:], axis=0, return_inverse=True)
        a = self.dq * np.exp(1j * (np.radians(self.phase) - self.omega * t))[:, None]
        out = np.zeros((len(kt), len(x), 8), dtype=complex)
        for n, i in enumerate(line.ravel()):
            out[i] += np.exp(2j * math.pi * self.k[n, 0] * x)[:, None] * a[n]
        return kt, out

    def on_grid(self, x, y, z, t):
        """state on the grid of the 1D arrays x, y and z, (nx, ny, nz, 8)"""
        kt, a = self.lines(x, t)
        q = np.zeros((len(x), len(y), len(z), 8))
        for (ky, kz), al in zip(kt, a):
            e = np.exp(2j * math.pi * (ky * np.asarray(y)[:, None] + kz * np.asarray(z)))
            q += (al[:, None, None, :] * e[None, :, :, None]).real
        return q + self.q0

    def wave(self, n, sol, par):
        """Wave n as the IncidentWave of the shock sol of a run with the
        parameters par"""
        usr = dict(par.get('usr_list', {}), wave_mode=self.family[n], wave_dir=1,
                   wave_amp=self.amp[n], wave_k=self.k[n].tolist(),
                   wave_phase=self.phase[n], wave_front=1.0e30)
        return IncidentWave(sol, dict(par, usr_list=usr))


# ---------------------------------------------------------------------------
# the linear response of the shock
# ---------------------------------------------------------------------------

class Front:
    """The unperturbed shock in its normal incidence frame (NIF): x_N = 0,
    the upstream state q1 flowing in at (u1, 0, 0), the downstream q2 out at
    (u2, vy2, 0), and the wave vector kt = (k_y, k_z) of a perturbation
    along it. V is the velocity of the run's frame in the NIF."""

    def __init__(self, sol, kt):
        self.sol = sol
        self.q1 = np.array([sol.rho1, sol.u1, 0, 0, sol.p1, sol.bx, sol.by1, 0.0])
        self.q2 = np.array([sol.rho2, sol.u2, sol.vy2, 0, sol.p2, sol.bx, sol.by2, 0.0])
        self.V = np.asarray(sol.V, dtype=float)
        self.kt = np.asarray(kt, dtype=float)

    def nif_coords(self, x, y, z, t):
        return x - self.sol.shock_position(t), y + self.V[1] * t, z


class Interaction(Front):
    """Linear interaction of the incident wave with the shock.

    Works in the normal incidence frame (NIF), where the shock sits at
    x_N = 0, the upstream flows in at (u1, 0, 0) and the downstream out at
    (u2, vy2, 0). The frame of the run moves at V relative to it ((u2, vy2,
    0) for shock_wall, zero for shock_frame): x_N = x - xs(t), y_N = y +
    V_y t, z_N = z, and a wave keeps its k while its frequency becomes
    omega_N = omega + k.V. The shock imposes omega_N and (k_y, k_z) on
    everything it emits; each downstream mode m has its own k_x from the
    dispersion relation, and is kept if it carries energy away from the
    shock (real k_x, group velocity > 0 in the NIF) or decays away from it
    (Im k_x > 0). For a fast shock there are six, which with the shock
    displacement xi are the seven unknowns of the seven linearised jump
    conditions (mass, momentum, energy, tangential E). The two roots left
    over (besides div B) run toward the shock or grow away from it: nothing
    the shock emits, but what a wall or an outflow boundary reflects
    (`incoming`, the backward fast wave in a propagating case).
    """

    def __init__(self, sol, wave):
        k = wave.kvec
        super().__init__(sol, k[1:3])
        self.wave = wave
        self.omega_n = wave.omega + k @ self.V
        # complex amplitude of the incident wave at x_N = 0, y_N = z_N = 0,
        # t = 0: its phase k.x - omega t + phi0 at x = x_start
        self.inc = wave.dq * np.exp(1j * (wave.phi0 + k[0] * sol.x_start))
        self._modes()
        self._solve()

    # -- the downstream modes ------------------------------------------------
    def _modes(self):
        g, q2, om = self.sol.gamma, self.q2, self.omega_n
        ky, kz = self.kt
        ax = matrix(q2, g, [1, 0, 0])
        kt = matrix(q2, g, [0, ky, kz])
        roots, vecs = np.linalg.eig(np.linalg.solve(ax, om * np.eye(8) - kt))
        # the entropy mode and Powell's div B mode share the root
        # k_x = (omega_N - k_t.v_t)/u2; keep one, as pure density
        ke = (om - ky * q2[2] - kz * q2[3]) / q2[1]
        order = np.argsort(np.abs(roots - ke))
        modes = [dict(kx=complex(ke), r=np.eye(8)[0].astype(complex), label='entropy',
                      vgx=q2[1])]
        incoming = []
        knorm = math.hypot(abs(ke), math.hypot(ky, kz)) or 1.0
        for j in order[2:]:
            kx = complex(roots[j])
            r = vecs[:, j]
            r = r / r[np.argmax(np.abs(r))]
            m = dict(kx=kx, r=r)
            if abs(kx.imag) > 1e-9 * max(abs(kx), knorm):
                m['vgx'] = None
                keep = kx.imag > 0
            else:
                m['kx'] = complex(kx.real, 0.0)
                m['vgx'] = self._group_velocity(kx.real)
                keep = m['vgx'] > 0
            m['label'] = self._label(m['kx'], m.get('vgx'))
            (modes if keep else incoming).append(m)
        if len(modes) != 6:
            raise RuntimeError(f'found {len(modes)} outgoing downstream modes, '
                               'expected 6 (is this a fast shock?)')
        self.modes = modes
        self.incoming = incoming

    def _group_velocity(self, kx):
        g, q2, om = self.sol.gamma, self.q2, self.omega_n
        h = 1e-6 * max(abs(kx), np.linalg.norm(self.kt), 1.0)

        def omega_at(k):
            ev = np.linalg.eigvals(matrix(q2, g, [k, *self.kt]))
            return ev[np.argmin(np.abs(ev - om))].real

        return (omega_at(kx + h) - omega_at(kx - h)) / (2 * h)

    def _label(self, kx, vgx):
        """alfven or fast/slow from which factor of the dispersion relation
        the root satisfies; real roots get fast/slow from the phase speed and
        a sign: + if the group velocity relative to the downstream plasma
        points away from the shock"""
        q2, g = self.q2, self.sol.gamma
        k = np.array([kx, *self.kt], dtype=complex)
        rho, v, p, b = q2[0], q2[1:4], q2[4], q2[5:8]
        w = self.omega_n - k @ v
        k2, kb = k @ k, k @ b
        a2, ca2 = g * p / rho, (b @ b) / rho
        tiny = 1e-300
        res_a = abs(w**2 - kb**2 / rho) / (abs(w**2 + kb**2 / rho) + tiny)
        ms = w**4 - w**2 * k2 * (a2 + ca2) + a2 * k2 * kb**2 / rho
        res_m = abs(ms) / (abs(w**4) + abs(w**2 * k2 * (a2 + ca2)) + tiny)
        if vgx is None:
            return 'alfven (evanescent)' if res_a < res_m else 'magnetosonic (evanescent)'
        sign = '+' if vgx - v[0] > 0 else '-'
        if res_a < res_m:
            return 'alfven' + sign
        n = k.real / np.linalg.norm(k.real)
        _, cf2, cs2 = fast_slow_speeds(rho, p, b, g, n)
        vph = abs(w.real) / np.linalg.norm(k.real)
        kind = 'fast' if abs(vph**2 - cf2) < abs(vph**2 - cs2) else 'slow'
        return kind + sign

    # -- the jump conditions -------------------------------------------------
    def _solve(self):
        rows = [0, 1, 2, 3, 4, 6, 7]       # mass, momentum, energy, B_y, B_z
        j1, j2, dG, dH, dU = jump_terms(self.q1, self.q2, self.sol.gamma)
        ky, kz = self.kt
        om = self.omega_n
        cxi = -1j * ky * dG - 1j * kz * dH + 1j * om * dU
        mat = np.zeros((8, 7), dtype=complex)
        for m, mode in enumerate(self.modes):
            mat[:, m] = j2 @ mode['r']
        mat[:, 6] = cxi
        rhs = j1 @ self.inc
        sol = np.linalg.solve(mat[rows], rhs[rows])
        self.amps = sol[:6]
        self.xi = sol[6]
        # The B_x jump condition is empty at first order (its x flux vanishes
        # and [E_t] = 0), and [n.B] = 0 must follow from the others with
        # div B = 0 on both sides: check it
        bx2 = sum(a * m['r'][5] for a, m in zip(self.amps, self.modes))
        dbn = (bx2 - self.inc[5] - 1j * self.xi * (ky * (self.q2[6] - self.q1[6])
                                                     + kz * (self.q2[7] - self.q1[7])))
        self.residual_bn = abs(dbn) / max(np.abs(self.inc[5:8]).max(),
                                          abs(self.xi) * np.linalg.norm(self.kt)
                                          * self.sol.bmag, 1e-300)
        if not self.residual_bn < 1e-6:
            # e.g. k normal to B downstream: entropy, slow and Alfven roots
            # coincide and their eigenvectors no longer span the space
            raise RuntimeError(f'[n.B] residual {self.residual_bn:.2g}: the '
                               'downstream modes are degenerate (k normal to '
                               'the downstream field?), no unique solution')

    # -- fields in the frame of the run -------------------------------------
    def shock_displacement(self, y, z, t):
        """xi(y, z, t): where the shock is, minus where the unperturbed one is"""
        _, yn, zn = self.nif_coords(0.0, y, z, t)
        ph = self.kt[0] * yn + self.kt[1] * zn - self.omega_n * t
        return (self.xi * np.exp(1j * ph)).real

    def _shape(self, mode, x, y, z, t):
        xn, yn, zn = self.nif_coords(x, y, z, t)
        ph = mode['kx'] * xn + self.kt[0] * yn + self.kt[1] * zn - self.omega_n * t
        return np.exp(1j * ph)[..., None] * mode['r']

    def mode_shape(self, m, x, y, z, t):
        """complex field of downstream mode m at unit amplitude, (..., 8)"""
        return self._shape(self.modes[m], x, y, z, t)

    def incoming_shape(self, j, x, y, z, t):
        """complex field of incoming mode j at unit amplitude, (..., 8)"""
        return self._shape(self.incoming[j], x, y, z, t)

    def mode_field(self, m, x, y, z, t):
        """complex field of downstream mode m, shape (..., 8); the physical
        perturbation is its real part"""
        return self.amps[m] * self.mode_shape(m, x, y, z, t)

    def arrival_time(self):
        """When the front of the wave train reaches the shock (0 when the wave
        fills the upstream at t = 0), plus three front widths"""
        w, s = self.wave, self.sol
        if w.x0 >= s.x_start:
            return 0.0
        return (s.x_start - w.x0 + 3 * w.width) / (w.vgx + self.V[0])

    def downstream(self, x, y, z, t, fronts=True):
        """Perturbation of the primitive variables behind the shock, (..., 8).
        With fronts, each propagating mode only where it has arrived since
        the wave reached the shock: x_N < v_gx,NIF (t - arrival)."""
        x, y, z = np.broadcast_arrays(*(np.asarray(a, dtype=float) for a in (x, y, z)))
        xn = x - self.sol.shock_position(t)
        dt = max(t - self.arrival_time(), 0.0)
        out = np.zeros(x.shape + (8,))
        for m, mode in enumerate(self.modes):
            f = self.mode_field(m, x, y, z, t).real
            if fronts and mode['vgx'] is not None:
                f = f * (xn < mode['vgx'] * dt)[..., None]
            out += f
        return out

    def mode_amplitudes(self, m, amps=None, modes=None):
        """|drho|/rho2, |dv|/u1, |dp|/p2, |dB|/|B1| of mode m (or of given
        complex amplitudes; of self.incoming with modes=self.incoming)
        relative to wave_amp"""
        modes = self.modes if modes is None else modes
        a = (self.amps if amps is None else amps)[m]
        r = a * modes[m]['r']
        s = self.sol
        return np.array([abs(r[0]) / s.rho2, np.linalg.norm(r[1:4]) / s.u1,
                         abs(r[4]) / s.p2, np.linalg.norm(r[5:8]) / s.bmag]) / self.wave.amp

    def summary(self):
        s, w = self.sol, self.wave
        out = [f'{"frequency, shock (NIF) frame":>36s}  {self.omega_n:.6g}',
               f'{"shock displacement |xi|":>36s}  {abs(self.xi):.4e}'
               f'  ({abs(self.xi) / w.amp:.4g} wave_amp, phase '
               f'{math.degrees(np.angle(self.xi)):.1f} deg)',
               f'{"|xi| k_t (ripple slope)":>36s}  '
               f'{abs(self.xi) * np.linalg.norm(self.kt):.4e}',
               f'{"[n.B] residual (should be ~0)":>36s}  {self.residual_bn:.1e}',
               '', '  downstream modes, amplitudes relative to wave_amp:',
               f'  {"mode":<26s}{"k_x":>22s}{"v_gx,NIF":>10s}'
               f'{"drho/rho2":>11s}{"|dv|/u1":>10s}{"dp/p2":>10s}{"|dB|/B1":>10s}'
               f'{"wavelength":>12s}']
        for m, mode in enumerate(self.modes):
            kx = mode['kx']
            kxs = (f'{kx.real:.5g}' if kx.imag == 0 else
                   f'{kx.real:.4g}{kx.imag:+.4g}i')
            vg = '' if mode['vgx'] is None else f'{mode["vgx"]:.4g}'
            a = self.mode_amplitudes(m)
            lam = 2 * math.pi / np.linalg.norm([kx.real, *self.kt])
            out.append(f'  {mode["label"]:<26s}{kxs:>22s}{vg:>10s}'
                       + ''.join(f'{v:>10.4g} ' for v in a) + f'{lam:>11.4g}')
        for mode in self.incoming:
            kx = mode['kx']
            kxs = (f'{kx.real:.5g}' if kx.imag == 0 else
                   f'{kx.real:.4g}{kx.imag:+.4g}i')
            vg = '' if mode['vgx'] is None else f'{mode["vgx"]:.4g}'
            lam = 2 * math.pi / np.linalg.norm([kx.real, *self.kt])
            out.append(f'  {"(" + mode["label"] + ", incoming)":<26s}{kxs:>22s}'
                       f'{vg:>10s}{"":>44s}{lam:>11.4g}')
        return '\n'.join(out)


# fixed order and colours of the downstream modes in the sweep figure. Only
# one fast mode leaves the shock; at grazing incidence it is the one running
# backward relative to the downstream plasma (fast-), still carried away
FAMILIES = ['entropy', 'fast', 'slow+', 'slow-', 'alfven+', 'alfven-']
COLORS = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17']


def families(inter):
    """{family: (mode index, evanescent)} for the six downstream modes; an
    evanescent mode takes the place of the propagating one it replaces"""
    out, ev = {}, []
    for m, mode in enumerate(inter.modes):
        if mode['vgx'] is None:
            ev.append((m, 'alfven' if mode['label'].startswith('alfven') else 'ms'))
        else:
            label = 'fast' if mode['label'].startswith('fast') else mode['label']
            out[label] = (m, False)
    for m, kind in ev:
        cands = (['alfven+', 'alfven-'] if kind == 'alfven' else
                 ['fast', 'slow+', 'slow-'])
        free = [c for c in cands if c not in out]
        out[free[0] if free else f'evanescent {m}'] = (m, True)
    return out


# ---------------------------------------------------------------------------
# the response to a wave switched on at t = 0
# ---------------------------------------------------------------------------

def root_family(front, om, kx):
    """FAMILIES index of the downstream roots kx at complex frequencies om
    (arrays of one shape): which factor of the dispersion relation a root
    satisfies (Alfven or magnetosonic), which magnetosonic phase speed w/k
    it is closer to (fast or slow) and the sign of Re(w sqrt(rho)/k.B)
    (+/-), with w = om - k.v.

    For complex k the fast and slow branches meet at branch points. Near
    one, a fast and a slow root sit on the same branch and take the same
    family, leaving the other one empty at that frequency. That is wanted:
    their amplitudes there partly cancel, and split between two families
    they would put that part into both."""
    q2, g = front.q2, front.sol.gamma
    ky, kz = front.kt
    rho, v, p, b = q2[0], q2[1:4], q2[4], q2[5:8]
    w = om - (kx * v[0] + ky * v[1] + kz * v[2])
    k2, kb = kx**2 + ky**2 + kz**2, kx * b[0] + ky * b[1] + kz * b[2]
    a2, ca2 = g * p / rho, (b @ b) / rho
    res_a = abs(w**2 - kb**2 / rho) / (abs(w)**2 + abs(kb)**2 / rho)
    v2 = w**2 / k2
    # the magnetosonic phase speeds squared for this (complex) k
    cos2 = kb**2 / (k2 * (b @ b))
    disc = np.sqrt((a2 + ca2)**2 - 4 * a2 * ca2 * cos2)
    vf2, vs2 = 0.5 * (a2 + ca2 + disc), 0.5 * (a2 + ca2 - disc)
    vf2, vs2 = (np.where(abs(vf2) < abs(vs2), *u) for u in ((vs2, vf2), (vf2, vs2)))
    res_m = np.minimum(abs(v2 - vf2), abs(v2 - vs2)) / abs(vf2)
    plus = (w * math.sqrt(rho) / kb).real > 0
    pick = lambda name: np.where(plus, FAMILIES.index(name + '+'),      # noqa: E731
                                 FAMILIES.index(name + '-'))
    return np.where(res_a < res_m, pick('alfven'),
                    np.where(abs(v2 - vf2) < abs(v2 - vs2), FAMILIES.index('fast'),
                             pick('slow')))


class Response:
    """The linear response of a shock (Front) at complex NIF frequencies
    omega, Im omega > 0: the jump conditions of Interaction, with the six
    downstream modes that decay away from the shock (Im k_x > 0, the causal
    ones), and a right-hand side that solve takes: incident() is the one of
    an incident wave.

    Interaction drops the B_x row, which is empty, and checks [n.B] = 0
    after the solve: [E_t] = 0 makes d[n.B]/dt vanish. That fixes [n.B] for
    omega /= 0 only. At omega = 0 the seven rows admit a static ripple with
    [n.B] /= 0, a pole of the response that a div-free run cannot excite. So
    [n.B] = 0 is an eighth row here (scaled by u1 to the size of the flux
    rows), and the consistent 8 x 7 system is solved by least squares."""

    ROWS = [0, 1, 2, 3, 4, 6, 7]       # mass, momentum, energy, B_y, B_z

    def __init__(self, front):
        self.front = front
        g, q1, q2 = front.sol.gamma, front.q1, front.q2
        self.ax = matrix(q2, g, [1, 0, 0])
        self.at = matrix(q2, g, [0, *front.kt])
        self.j1, self.j2, self.dG, self.dH, self.dU = jump_terms(q1, q2, g)
        self.u1 = front.sol.u1
        self.dbt = q2[6:8] - q1[6:8]

    def rows(self, flux, bx):
        """The eight rows of a flux (..., 8) and a normal field bx (...)"""
        return np.concatenate([np.asarray(flux)[..., self.ROWS],
                               self.u1 * np.asarray(bx)[..., None]], axis=-1)

    def incident(self, dq):
        """The right-hand side of an incident wave of complex amplitude dq"""
        return self.rows(self.j1 @ dq, dq[5])

    def modes(self, om):
        """The six modes that decay away from the shock at the frequencies om
        (n,): k_x (n, 6), the entropy mode first, and their fields (n, 6, 8)"""
        n, i = len(om), np.arange(len(om))[:, None]
        ky, kz = self.front.kt
        q2 = self.front.q2
        roots, vecs = np.linalg.eig(np.linalg.solve(
            self.ax, om[:, None, None] * np.eye(8) - self.at))
        # entropy and div B share a root, as in Interaction._modes
        ke = (om - ky * q2[2] - kz * q2[3]) / q2[1]
        rest = np.argsort(np.abs(roots - ke[:, None]), axis=1)[:, 2:]
        keep = roots[i, rest].imag > 0
        if not np.all(keep.sum(axis=1) == 5):
            bad = np.nonzero(keep.sum(axis=1) != 5)[0][0]
            raise RuntimeError(f'{keep[bad].sum() + 1} downstream modes decay away from '
                               f'the shock at omega = {om[bad]}, expected 6')
        rest = rest[keep].reshape(n, 5)
        kx = np.concatenate([ke[:, None], roots[i, rest]], axis=1)
        vec = np.zeros((n, 6, 8), dtype=complex)
        vec[:, 0, 0] = 1.0
        vec[:, 1:] = np.swapaxes(vecs, 1, 2)[i, rest]
        return kx, vec

    def solve(self, om, rhs):
        """At the frequencies om (n,), for the right-hand side rhs, (8,) or
        (n, 8): the k_x of modes(), their fields times their amplitudes, and
        the shock displacement (n,)"""
        om = np.asarray(om, dtype=complex)
        n = len(om)
        ky, kz = self.front.kt
        kx, vec = self.modes(om)
        a = np.zeros((n, 8, 7), dtype=complex)
        a[:, :, :6] = np.swapaxes(self.rows(vec @ self.j2.T, vec[..., 5]), 1, 2)
        a[:, :, 6] = self.rows(-1j * ky * self.dG - 1j * kz * self.dH
                               + 1j * om[:, None] * self.dU,
                               np.full(n, -1j * (ky * self.dbt[0] + kz * self.dbt[1])))
        q, r = np.linalg.qr(a)
        x = np.linalg.solve(r, np.swapaxes(q, 1, 2).conj()
                            @ np.broadcast_to(rhs, (n, 8))[..., None])[..., 0]
        return kx, vec * x[:, :6, None], x[:, 6]


class SwitchOn:
    """The linear response when the incident wave starts hitting the flat
    shock at t = 0, as in a run whose wave fills the upstream at t = 0.

    In the NIF phase convention of plot_waves.py the shock displacement is
    Re(c(t) exp(i(k_t.x_tN - omega_N t))) and the downstream perturbation
    Re(q(t, x_N) exp(i(k_t.x_tN - omega_N t))). c tends to Interaction.xi
    and q to the six-mode field as t grows, where there is a steady state;
    q also holds each mode's front. There is none for a wave that runs along
    the shock at its emission frequency (FreeRipple): the dispersion
    function vanishes at omega_N, and c grows as t.

    The forcing exp(-i omega_N t) H(t) has the Laplace transform i/(omega -
    omega_N); the response is the Bromwich integral of that times Response,
    on Im omega = sigma, sampled uniformly in Re omega over omega_N +- span
    |omega_N|, or +- span k_t if that is more: a wave can be almost at rest
    in the NIF, and the response has the frequencies of all waves with k_t
    (velocities of order one, as rho1 = p1 = 1). The sampling makes the
    result periodic in t with period 2.5 tmax, and sigma = alias/period damps
    the periodic copies by exp(-alias): use it up to t = tmax.

    nu > 0 damps the shock's response at the rate nu, as a scheme damps the
    waves it carries: the response at omega is the undamped one at omega +
    i nu, D(Omega + i nu/k_t) at the trace speed Omega = omega/k_t, while
    the forcing stays at omega. The modes the shock emits then decay at nu
    in time; the incident wave, the input, is not damped."""

    def __init__(self, inter, tmax, span=60.0, alias=14.0, nu=0.0):
        self.inter = inter
        self.tmax = tmax
        self.nu = nu
        period = 2.5 * tmax
        self.dw = 2 * math.pi / period
        self.sigma = alias / period
        m = int(math.ceil(span * max(abs(inter.omega_n), np.linalg.norm(inter.kt)) / self.dw))
        self.n = np.arange(-m, m + 1)
        om = inter.omega_n + self.n * self.dw + 1j * (self.sigma + nu)
        resp = Response(inter)
        # k_x (nw, 6), the modes' fields (nw, 6, 8), the displacement (nw,)
        self.kx, self.vec, self.xi = resp.solve(om, resp.incident(inter.inc))
        self.fam = root_family(inter, om[:, None], self.kx)
        self.fam[:, 0] = 0                                  # the entropy mode
        # the forcing, times exp(i omega_N t) for the envelope
        self.f = 1j / (self.n * self.dw + 1j * self.sigma)

    def _invert(self, ts, g):
        ts = np.asarray(ts, dtype=float)
        ph = np.exp(-1j * np.outer(ts, self.n * self.dw))
        return ((np.exp(self.sigma * ts) / (2 * math.pi) * self.dw)[:, None]
                * (ph @ g.reshape(len(self.n), -1)))

    def ripple(self, ts):
        """c(t) at the times ts"""
        return self._invert(ts, self.f * self.xi)[:, 0]

    def field(self, ts, xn, family=None, taper=0.25, chunk=256):
        """q(t, x_N) at the times ts and distances xn >= 0 behind the shock,
        shape (len(ts), len(xn), 8); with family (a FAMILIES name) only that
        family's modes. A Gaussian taper of width taper times the range of
        frequencies removes the Gibbs ripples of the truncated integral at
        the mode fronts, smoothing them over a time of order one over that
        width, far below a wave period."""
        ts = np.atleast_1d(np.asarray(ts, dtype=float))
        xn = np.atleast_1d(np.asarray(xn, dtype=float))
        w = self.f * np.exp(-(self.n / (taper * self.n.max()))**2) * self.dw / (2 * math.pi)
        coef = np.exp(self.sigma * ts)[:, None] * np.exp(-1j * np.outer(ts, self.n * self.dw)) * w
        # the roots to sum over, (frequency, mode) pairs
        iw, im = np.nonzero(self.fam >= 0 if family is None
                            else self.fam == FAMILIES.index(family))
        kx, vec, coef = self.kx[iw, im], self.vec[iw, im], coef[:, iw]
        out = np.empty((len(ts), len(xn), 8), dtype=complex)
        for i in range(0, len(xn), chunk):
            e = np.exp(1j * kx[:, None] * xn[None, i:i + chunk])
            for j, c in enumerate(coef):
                out[j, i:i + chunk] = (c[:, None] * e).T @ vec
        return out

    def downstream(self, x, y, z, t):
        """Perturbation of the primitive variables behind the shock at time
        t, (..., 8), as Interaction.downstream; where x_N < 0 the value at
        the shock"""
        x, y, z = np.broadcast_arrays(*(np.asarray(a, dtype=float) for a in (x, y, z)))
        xn, yn, zn = self.inter.nif_coords(x, y, z, t)
        u, inv = np.unique(np.maximum(xn, 0.0), return_inverse=True)
        q = self.field([t], u)[0][inv.reshape(xn.shape)]
        kt = self.inter.kt
        ph = np.exp(1j * (kt[0] * yn + kt[1] * zn - self.inter.omega_n * t))
        return (q * ph[..., None]).real

    def shock_displacement(self, y, z, t):
        """xi(y, z, t), as Interaction.shock_displacement"""
        _, yn, zn = self.inter.nif_coords(0.0, y, z, t)
        ph = self.inter.kt[0] * yn + self.inter.kt[1] * zn - self.inter.omega_n * t
        return (self.ripple([t])[0] * np.exp(1j * ph)).real


class FreeRipple(SwitchOn):
    """The linear evolution of a shock displaced by cos(k_y y) at t = 0 (per
    unit displacement), with nothing coming from upstream: a run with
    ripple_amp.

    The displacement is Re(c(t) exp(i k_y y_N)), c(0) = 1, k_y > 0, and the
    downstream perturbation Re(q(t, x_N) exp(i k_y y_N)). c holds waves
    running both ways along the shock: exp(-i omega t) with omega > 0 runs
    toward +y, along B_1t (azimuth 0), and with omega < 0 toward -y (azimuth
    180). azimuths() separates them. Where the shock emits (its dispersion
    function has a zero at a real omega_e above the critical omega_c) that
    part of c tends to a ringing of constant amplitude at omega_e
    (ringing()); elsewhere it dies as t^(-3/2) exp(-i omega_c t).

    The Laplace problem is that of SwitchOn with another right-hand side.
    The shock's velocity transforms to -i omega xi - 1, so its own column
    [[U]] takes the place of the incident wave. Alone it would break
    [n.B] = 0, as a tilted front needs a bent field behind it: the run's is
    [[B_t]] (i k, |k|) exp(-|k| x_N), current-free, and carried along by the
    downstream plasma. Its transform has the pole omega = k_y vy2 + i |k| u2
    above the contour, where the modes' sum cancels it; on the contour it
    only adds to the right-hand side, and the sum over the modes is the
    whole field at t > 0."""

    def __init__(self, sol, ky, tmax, span=40.0, alias=14.0):
        front = Front(sol, [ky, 0.0])
        front.omega_n = 0.0                       # no carrier: c is not an envelope
        self.inter, self.nu = front, 0.0
        self.scale = abs(ky) * sol.u2             # a frequency of the ripple's order
        period = 2.5 * tmax
        self.dw, self.sigma = 2 * math.pi / period, alias / period
        m = int(math.ceil(span * self.scale / self.dw))
        self.n = np.arange(-m, m + 1)
        om = self.n * self.dw + 1j * self.sigma
        self.resp = Response(front)
        self.kx, self.vec, self.xi = self.resp.solve(om, self._rhs(om))
        self.fam = root_family(front, om[:, None], self.kx)
        self.fam[:, 0] = 0
        self.f = np.ones(len(om), dtype=complex)

    def _rhs(self, om):
        ky, sol = self.inter.kt[0], self.inter.sol
        q0 = np.zeros(8, dtype=complex)
        q0[5:7] = (sol.by2 - sol.by1) * np.array([1j * ky, abs(ky)])
        bent = q0 / (-1j * (om - 1j * abs(ky) * sol.u2 - ky * sol.vy2))[:, None]
        return self.resp.rows(-self.resp.dU - bent @ self.resp.j2.T, -bent[:, 5])

    def ripple(self, ts):
        """c(t). The transform starts as i/omega + c2/omega^2 at large omega;
        a function with these terms and a known inverse is taken out"""
        ts = np.asarray(ts, dtype=float)
        om, a = self.n * self.dw + 1j * self.sigma, self.scale
        ends = np.array([0, -1])
        c2 = np.mean(om[ends]**2 * (self.xi[ends] - 1j / om[ends]))
        ref = 1j / (om + 1j * a) + (c2 - a) / (om + 1j * a)**2
        return (np.exp(-a * ts) * (1 - (c2 - a) * ts)
                + self._invert(ts, self.xi - ref)[:, 0])

    def ringing(self, omega, h=0.05):
        """The real zero of the shock's dispersion function near omega (either
        sign, in the NIF) and the amplitude a of the ringing a exp(-i omega_e
        t) it leaves in c(t), from 1/xi over a half circle of radius h times
        the distance to the critical frequency, a branch point of xi"""
        for _ in range(4):
            rad = h * abs(omega - self.critical(omega))
            z = np.exp(1j * np.pi * (np.arange(9) + 0.5) / 9)
            om = omega + rad * z
            poly = np.polyfit(z, 1 / self.resp.solve(om, self._rhs(om))[2], 4)
            roots = np.roots(poly)
            z0 = roots[np.argmin(np.abs(roots))]
            omega = omega + rad * z0
            slope = np.polyval(np.polyder(poly), z0) / rad
            omega = omega.real
        return omega, -1j / slope

    def critical(self, omega):
        """omega_c on the side of omega's sign: the least |omega| at which the
        fast wave the shock emits propagates, the extremum over k_x of the
        fast branch"""
        return math.copysign(critical_frequency(self.inter, 1 if omega > 0 else -1), omega)


def critical_frequency(front, sign=1):
    """|omega| at which the fast wave behind the shock has zero group velocity
    along the normal in the NIF, for waves running along sign*kt: above it
    the shock emits a propagating fast wave, below it the wave is bound"""
    q2, g = front.q2, front.sol.gamma
    kt = sign * front.kt
    kn = np.linalg.norm(kt)

    def omega(kx):
        k = np.array([kx, *kt])
        n = k / np.linalg.norm(k)
        cf2 = fast_slow_speeds(q2[0], q2[4], q2[5:8], g, n)[1]
        return k @ q2[1:4] + math.sqrt(cf2) * np.linalg.norm(k)

    lo, hi = -20 * kn, 20 * kn                   # golden section: one minimum
    ratio = 0.5 * (math.sqrt(5) - 1)
    a, b = hi - ratio * (hi - lo), lo + ratio * (hi - lo)
    while hi - lo > 1e-9 * kn:
        if omega(a) < omega(b):
            hi, b = b, a
            a = hi - ratio * (hi - lo)
        else:
            lo, a = a, b
            b = lo + ratio * (hi - lo)
    return omega(0.5 * (lo + hi))


def azimuths(ts, c, width):
    """The parts (c+, c-) of a displacement c(t), sampled at the times ts,
    that run toward +y (exp(-i omega t), omega > 0) and toward -y: c times
    (1 +- tanh(omega/width))/2 in frequency. In time that is a kernel
    1/sinh(pi width t/2), so the ends of the record (c = 0 beyond them) are
    felt over a few times 1/width only. A run and its theory must be
    compared with this same split, over the same times."""
    n = len(ts)
    dt = (ts[-1] - ts[0]) / (n - 1)
    if not np.allclose(np.diff(ts), dt, rtol=1e-6):
        raise ValueError('azimuths needs evenly spaced times')
    m = 4 * n
    om = -2 * np.pi * np.fft.fftfreq(m, dt)      # exp(-i omega t)
    spec = np.fft.fft(c, m)
    plus = np.fft.ifft(spec * 0.5 * (1 + np.tanh(om / width)))[:n]
    return plus, np.asarray(c) - plus


def switch_on_summary(inter, tmax, n=10, tol=0.1):
    """The ripple of SwitchOn against the steady xi up to tmax, as text"""
    swon = SwitchOn(inter, tmax)
    ts = tmax * np.arange(1, n + 1) / n
    c = swon.ripple(ts) / inter.xi
    out = ['  ripple c(t) of a wave that starts hitting the flat shock at t = 0, '
           'against the steady xi:',
           f'  {"t":>10s}{"|c/xi|":>9s}{"phase":>9s}']
    out += [f'  {t:>10.4g}{abs(v):>9.3f}{math.degrees(np.angle(v)):>+8.1f}°'
            for t, v in zip(ts, c)]
    tt = tmax * np.arange(1, 401) / 400
    off = np.abs(swon.ripple(tt) / inter.xi - 1) > tol
    if off[-1]:
        out.append(f'  |c/xi - 1| > {tol:g} still at t = {tmax:g}')
    else:
        settled = tt[np.nonzero(off)[0][-1] + 1] if off.any() else 0.0
        out.append(f'  |c/xi - 1| < {tol:g} from t = {settled:.3g} on')
    return '\n'.join(out)


def along(azimuth):
    """The unit vector (y, z) along the shock at an azimuth in degrees: 0 is
    +y, the direction of the field along the shock, 90 is +z"""
    a = math.radians(azimuth)
    return round(math.cos(a), 15), round(math.sin(a), 15)


def critical_angle(par, azimuth=0.0, step=0.25, iterations=50):
    """The angle of incidence of a fast wave (degrees, k along the shock at
    the azimuth) above which a mode the shock transmits is evanescent: the
    transmitted fast wave's group velocity along the normal has gone to zero.
    The first such angle in steps of step from 60 degrees, then bisection;
    returns the last angle at which every transmitted mode still
    propagates."""
    sol = ShockSolution(par)
    ey, ez = along(azimuth)

    def evanescent(ang):
        a = math.radians(ang)
        usr = dict(par.get('usr_list', {}), wave_mode='fast', wave_dir=1,
                   wave_k=[math.cos(a), math.sin(a) * ey, math.sin(a) * ez])
        inter = Interaction(sol, IncidentWave(sol, dict(par, usr_list=usr)))
        return any(m['vgx'] is None for m in inter.modes)

    hi = next(a for a in np.arange(60.0, 180.0, step) if evanescent(a))
    lo = hi - step
    for _ in range(iterations):
        mid = 0.5 * (lo + hi)
        try:
            beyond = evanescent(mid)
        except RuntimeError:            # the angle itself, to round-off: two of the modes are one
            break
        lo, hi = (lo, mid) if beyond else (mid, hi)
    return lo


def sweep(files, mode, plane='xy', s=1, nang=179):
    """Theory against the angle of incidence (k in the x-y or x-z plane,
    from -89 to 89 degrees to the normal). The response does not depend on
    |k| beyond xi ~ 1/|k|, so it returns |xi| |k| / wave_amp and, per
    family, the largest of drho/rho2, |dv|/u1, dp/p2, |dB|/|B1| per
    wave_amp, NaN where the mode is not there."""
    par = read_par(files)
    angles = np.linspace(-89.0, 89.0, nang)
    ripple = np.full(nang, np.nan)
    amps = {f: np.full(nang, np.nan) for f in FAMILIES}
    evan = {f: np.zeros(nang, bool) for f in FAMILIES}
    sol = ShockSolution(par)
    for i, ang in enumerate(angles):
        a = math.radians(ang)
        k = [math.cos(a), math.sin(a), 0.0] if plane == 'xy' else [math.cos(a), 0.0, math.sin(a)]
        usr = dict(par.get('usr_list', {}), wave_mode=mode, wave_k=k, wave_dir=s)
        try:
            wave = IncidentWave(sol, dict(par, usr_list=usr))
            inter = Interaction(sol, wave)
        except (ValueError, RuntimeError):
            continue
        ripple[i] = abs(inter.xi) * np.linalg.norm(wave.kvec) / wave.amp
        for fam, (m, ev) in families(inter).items():
            if fam in amps:
                amps[fam][i] = inter.mode_amplitudes(m).max()
                evan[fam][i] = ev
    return sol, angles, ripple, amps, evan


def plot_sweep(sol, angles, ripple, amps, evan, mode, plane):
    import matplotlib.pyplot as plt
    ink, ink2, grid = '#191919', '#666666', '#e6e6e6'
    fig, (ax0, ax1) = plt.subplots(2, 1, sharex=True, figsize=(8, 7),
                                   height_ratios=[1, 2])
    ax0.plot(angles, ripple, color=ink, lw=1.6)
    ax0.set_ylabel('ripple |ξ| |k| / ε', color=ink)
    for fam, col in zip(FAMILIES, COLORS):
        y = amps[fam]
        if np.all(np.isnan(y)) or np.nanmax(y) < 1e-8:      # decoupled
            continue
        prop = np.where(evan[fam], np.nan, y)
        ax1.plot(angles, prop, color=col, lw=1.8, label=fam)
        if evan[fam].any():
            ax1.plot(angles, np.where(evan[fam], y, np.nan), color=col, lw=1.4,
                     ls=':')
        j = np.nanargmax(np.where(evan[fam], np.nan, y)) if np.any(~np.isnan(prop)) else None
        if j is not None:
            ax1.annotate(fam, (angles[j], prop[j]), textcoords='offset points',
                         xytext=(4, 4), fontsize=8, color=ink)
    ax1.set_ylabel('transmitted amplitude / ε\n(largest of δρ/ρ₂, |δv|/u₁, δp/p₂, |δB|/|B₁|)',
                   color=ink, fontsize=9)
    ax1.set_xlabel(f'angle of incidence, k in the {plane[0]}-{plane[1]} plane (deg)',
                   color=ink)
    ax1.legend(frameon=False, fontsize=8, ncol=2, loc='upper left')
    for ax in (ax0, ax1):
        ax.grid(color=grid, lw=0.6)
        ax.set_axisbelow(True)
        for side in ('top', 'right'):
            ax.spines[side].set_visible(False)
        ax.tick_params(colors=ink2, labelsize=9)
    fig.suptitle(f'incident {mode} wave on the θ_Bn = {sol.theta:g}°, M_A = '
                 f'{sol.mach_a:g}, β = {sol.beta:.3g} shock (dotted: evanescent)',
                 x=0.01, ha='left', fontsize=11, color=ink)
    fig.tight_layout()
    return fig


def from_files(files, frame=None, n=0, **override):
    """The shock of a run, its wave n (from 0) and the response to that.
    override: other values for some of &usr_list, of that wave for wave_*"""
    par = one_wave(read_par(files), n)
    par['usr_list'].update(override)
    sol = ShockSolution(par, frame)
    wave = IncidentWave(sol, par)
    return sol, wave, Interaction(sol, wave)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('-i', action='append', required=True, metavar='PAR',
                    help='a par file of the run; repeat -i for each')
    ap.add_argument('--wave', type=int, metavar='N',
                    help='only wave N (from 1) of a run with several')
    ap.add_argument('--mode', choices=MODES, help='override wave_mode')
    ap.add_argument('--k', nargs=3, type=float, metavar=('KX', 'KY', 'KZ'),
                    help='override wave_k (wave vector / 2 pi)')
    ap.add_argument('--dir', type=int, choices=[1, -1], help='override wave_dir')
    ap.add_argument('--theta', type=float, help='override theta_bn (deg)')
    ap.add_argument('--mach', type=float, help='override mach_a')
    ap.add_argument('--sweep', choices=['xy', 'xz'],
                    help='instead: plot the response against the angle of '
                    'incidence, k in this plane, for --mode (or the par file\'s)')
    ap.add_argument('--save', metavar='PATH', help='--sweep: write the figure here')
    ap.add_argument('--frame', choices=['wall', 'shock'],
                    help='override the frame of the run read from the par files')
    ap.add_argument('--switch-on', type=float, metavar='T',
                    help='also print the ripple of a wave that starts hitting '
                    'the flat shock at t = 0, up to t = T')
    args = ap.parse_args()
    override = {}
    for key, name in (('mode', 'wave_mode'), ('k', 'wave_k'), ('dir', 'wave_dir'),
                      ('theta', 'theta_bn'), ('mach', 'mach_a')):
        if getattr(args, key) is not None:
            override[name] = getattr(args, key)
    if args.sweep:
        if args.save:
            import matplotlib
            matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        files = args.i
        par = read_par(files)
        mode = args.mode or one_wave(par, (args.wave or 1) - 1)['usr_list']['wave_mode']
        if 'theta_bn' in override or 'mach_a' in override:
            raise SystemExit('--sweep: set theta_bn and mach_a in a par file')
        res = sweep(files, mode, args.sweep, args.dir or 1)
        fig = plot_sweep(*res, mode, args.sweep)
        if args.save:
            fig.savefig(args.save, dpi=130)
            print(f'wrote {args.save}')
        else:
            plt.show()
        return
    nw = max(n_waves(read_par(args.i)), 1)
    if args.wave and not 1 <= args.wave <= nw:
        raise SystemExit(f'--wave {args.wave}: the inflow carries {nw}')
    if nw > 1 and not args.wave and set(override) & set(WAVE_DEFAULTS):
        raise SystemExit(f'the inflow carries {nw} waves: --mode, --k and --dir need --wave')
    for n in [args.wave - 1] if args.wave else range(nw):
        sol, wave, inter = from_files(args.i, args.frame, n, **override)
        if n == 0 or args.wave:
            print(sol.summary())
        print('  ---- incident wave' + (f' {n + 1} of {nw}' if nw > 1 else '') + ' ----')
        print(wave.summary())
        print('  ---- linear response of the shock ----')
        print(inter.summary())
        if args.switch_on:
            print()
            print(switch_on_summary(inter, args.switch_on))


if __name__ == '__main__':
    main()
