"""Spontaneous emission from the front of the theta_Bn = 45, M_A = 4 shock
(README.md, "Spontaneous emission").

At azimuth 180 (k_y < 0) the dispersion function of that shock has a real
zero Omega_e just above the critical speed Omega_c: a ripple running that
way at Omega_e feeds a propagating fast wave behind the shock and keeps its
amplitude. At azimuth 0, and at both azimuths on the M_A = 2.6 shock, there
is none, and a ripple dies out. Two kinds of runs show it
(make_pars.EMIT), read here from the records of their front,
<run>/<run>_front.dat (shock_wall, front_dt):

  free    a front displaced by zeta_0 cos(k_y y) at t = 0, no wave, against
          shock_waves.FreeRipple. Its displacement holds waves running both
          ways; shock_waves.azimuths separates them, in the run and in the
          theory alike;
  driven  a fast wave at azimuth 180 that runs along the front at Omega_e or
          near it, against shock_waves.SwitchOn: at Omega_e the ripple
          grows as t.

The displacement is the mass deficit of the k_y component of the density
around the front, less the density of the waves behind it. These hold as
much of it as the ripple, so they are carried back to the front exactly
(decompose): at each frequency the field over FIT_LAMBDA behind the front is
split into the four modes of the dispersion relation, which is all of the
theory that enters.

    python emission.py --theory          # the theory's numbers, against linear_solver.py
    python emission.py [RUN ...]         # the runs (default: make_pars.EMIT, _TREND, _REF): emission.txt, emission.png
"""

import argparse
import copy
import math
import os

import numpy as np

import harmonics
import second_order
from make_wice import OUTDIR, ShockSolution, mp

sw = mp.sw

K = 2 * math.pi * 10                # k_y of the ripple: wavelength 0.1
WIDTH = 0.15                        # of the split into azimuths, in k_y u2
CLEAR = 8                           # cells behind the front left out of the fit of the waves
FIT_LAMBDA = 0.5                    # and how far behind them it reaches, in wavelengths of the ripple
DT = 0.0025                         # of the evenly spaced times
BAND = 500.0                        # |omega| kept: the runs cannot carry faster waves
IN_PLANE = [0, 1, 2, 4, 5, 6]       # rho, v1, v2, p, b1, b2: the rest is zero
WAVES = ('entropy', 'fast', 'slow+', 'slow-')
# the scheme's damping of the waves behind the front, by cells per wavelength (wave_damping: a young
# wave's); harmonics.HARMONIC gives that of their harmonics
NU = {32: 0.54, 64: 0.063, 128: 0.0072, 256: 0.0072 * 2**-harmonics.POWER}


# ---------------------------------------------------------------------------
# the record of the front
# ---------------------------------------------------------------------------

class Record:
    """<run>_front.dat: at the times t, the components q[m] at m k_t, m = 1,
    2, of the primitive variables, (nt, nx, 8), on the cells at x_N = xn (nt,
    nx) from the unperturbed front, in the NIF phase convention Re(q[m]
    exp(i m k_t.x_tN)), and the mean over y and z, q[0]. k_t = (k_y, k_z) is
    that of the free ripple or of the inflow's wave n (from 0), which par then
    holds alone; component(k) gives the others that the run recorded"""

    def __init__(self, rundir, n=0):
        self.name = os.path.basename(os.path.normpath(rundir))
        self.par = par = sw.read_par([os.path.join(rundir, 'run.par')])
        if sw.n_waves(par) > 1:
            self.par = sw.one_wave(par, n)
        self.sol = ShockSolution(self.par)
        raw = np.fromfile(os.path.join(rundir, f'{self.name}_front.dat'))
        if raw[0] > 0:                          # one k_t along y, and its double
            (self.nup, nwin, nv), (self.dx, ky, xs, u2, xmin) = (int(v) for v in raw[:3]), raw[3:8]
            self.k, rec = np.array([[ky, 0.0], [2 * ky, 0.0]]), raw[9:]
            self.kt = self.k[0]
        else:
            nk = int(-raw[0])
            (self.nup, nwin, nv), (self.dx, xs, u2, xmin) = (int(v) for v in raw[1:4]), raw[4:8]
            self.k, rec = raw[9:9 + 2 * nk].reshape(nk, 2), raw[9 + 2 * nk:]
            self.kt = 2 * math.pi * np.array(self.par['usr_list']['wave_k'][1:], dtype=float)
        self.ky = self.kt[0]
        self.cells = int(round(2 * math.pi / np.linalg.norm(self.kt) / self.dx))
        self.amp = float(self.par['usr_list'].get('wave_amp', 0.0))         # of the wave; 0 for a free ripple
        size = 2 + (1 + 2 * len(self.k)) * nv * nwin
        rec = rec[:rec.size // size * size].reshape(-1, size)
        self.t = rec[:, 0]
        self.f = rec[:, 2:].reshape(-1, 1 + 2 * len(self.k), nwin, nv)
        self.xn = (xmin + (rec[:, 1:2] + np.arange(nwin) + 0.5) * self.dx - (xs - u2 * self.t[:, None]))
        self.q = [self.f[:, 0], self.component(self.kt), self.component(2 * self.kt)]

    def component(self, k):
        """The component at k = (k_y, k_z), of which the run may have recorded that at -k"""
        for sign in (1, -1):
            j = np.nonzero(np.all(np.abs(sign * self.k - k) < 1e-6 * np.linalg.norm(k), axis=1))[0]
            if j.size:
                re, im = self.f[:, 2 * j[0] + 1], self.f[:, 2 * j[0] + 2]
                return (re + sign * 1j * im) * np.exp(-1j * k[0] * self.sol.V[1] * self.t)[:, None, None]
        raise ValueError(f'{self.name} has no component at (k_y, k_z) = {k}')

    def deficit(self, to, m=1):
        """The m k_y component of the mass deficit from the start of the
        record to x_N = to, over rho2 - rho1 (the displacement, but for the
        waves): the cells' sum, cubic between their faces"""
        cum = -np.cumsum(self.q[m][..., 0], axis=1) * self.dx / (self.sol.rho2 - self.sol.rho1)
        return self.at(cum, to - 0.5 * self.dx)       # cum[i] belongs to the upper face of cell i

    def incident(self, wave, m=1):
        """The incident wave's harmonic m at the front, per the amplitude it
        starts with (carrier exp(-i m omega_N t) removed), from the density of
        the first half of the cells before the front, and its share of the
        mass deficit"""
        kx, n = m * wave.kvec[0], self.nup // 2
        om = wave.omega + wave.kvec @ self.sol.V
        carrier = np.exp(1j * (m * wave.phi0 + kx * (self.xn[:, :n] + self.sol.x_start)))
        a = np.mean(self.q[m][:, :n, 0] / carrier, axis=1) / wave.dq[0]
        start = self.xn[:, 0] - 0.5 * self.dx
        ph = np.exp(1j * (m * wave.phi0 + kx * self.sol.x_start))
        share = -a * wave.dq[0] * ph * (1 - np.exp(1j * kx * start)) / (1j * kx) / (self.sol.rho2 - self.sol.rho1)
        return a * np.exp(1j * m * om * self.t), share

    def at(self, f, x):
        """f (nt, nx, ...) at the fixed distances x behind the front, cubic"""
        s = (np.atleast_1d(x) - self.xn[:, :1]) / self.dx
        i = np.clip(np.floor(s).astype(int) - 1, 0, self.xn.shape[1] - 4)
        s = s - i
        w = [-(s - 1) * (s - 2) * (s - 3) / 6, s * (s - 2) * (s - 3) / 2,
             -s * (s - 1) * (s - 3) / 2, s * (s - 1) * (s - 2) / 6]
        row = np.arange(len(s))[:, None]
        extra = (None,) * (f.ndim - 2)
        out = sum(wk[(...,) + extra] * f[row, i + k] for k, wk in enumerate(w))
        return out if np.ndim(x) else out[:, 0]

    def initial(self):
        """The displacement at t = 0"""
        return self.deficit(CLEAR * self.dx)[0].real


def resample(t, y, tu):
    """y(t) (nt, ...) at the times tu, cubic"""
    i = np.clip(np.searchsorted(t, tu) - 2, 0, len(t) - 4)
    tj = t[i[:, None] + np.arange(4)]
    out = 0
    for k in range(4):
        w = np.ones(len(tu))
        for m in range(4):
            if m != k:
                w *= (tu - tj[:, m]) / (tj[:, k] - tj[:, m])
        out = out + w[(...,) + (None,) * (y.ndim - 1)] * y[i + k]
    return out


class Spectrum:
    """Laplace transforms on Im omega = sigma of signals sampled at the times
    t (from 0, evenly spaced), and back, both cut off smoothly at band"""

    def __init__(self, t, band=BAND):
        self.t, n = t, len(t)
        self.dt = t[1] - t[0]
        self.m = 4 * n
        self.sigma = 3.0 / t[-1]
        om = -2 * np.pi * np.fft.fftfreq(self.m, self.dt)
        self.keep = np.nonzero(np.abs(om) < 1.25 * band)[0]
        self.om = om[self.keep] + 1j * self.sigma
        self.cut = np.exp(-(self.om.real / band)**8)

    def __call__(self, y):
        """(n, ...) to (frequencies, ...)"""
        w = np.exp(-self.sigma * self.t) * self.dt
        w[[0, -1]] *= 0.5
        return np.fft.fft(y * w[(...,) + (None,) * (y.ndim - 1)], self.m, axis=0)[self.keep]

    def back(self, z):
        """(frequencies, ...) to (n, ...)"""
        full = np.zeros((self.m,) + z.shape[1:], dtype=complex)
        full[self.keep] = z * self.cut[(...,) + (None,) * (z.ndim - 1)]
        return (np.fft.ifft(full, axis=0)[:len(self.t)] / self.dt
                * np.exp(self.sigma * self.t)[(...,) + (None,) * (z.ndim - 1)])


def modes(front, om):
    """The four in-plane modes the front sends behind it at the complex
    frequencies om: k_x (n, 4), their fields (n, 4, 8) in units of dp or, for
    the entropy mode, drho, and their WAVES index. Near a branch point of
    the dispersion relation two of them share one"""
    kx, vec = sw.Response(front).modes(om)
    fam = sw.root_family(front, om[:, None], kx)
    fam[:, 0] = 0
    alf = np.isin(fam, [sw.FAMILIES.index('alfven+'), sw.FAMILIES.index('alfven-')])
    if not np.all(alf.sum(axis=1) == 2):
        raise RuntimeError('modes: not two Alfven waves at some frequency')
    keep = np.nonzero(~alf)[1].reshape(len(om), 4)
    i = np.arange(len(om))[:, None]
    return kx[i, keep], vec[i, keep], np.array([WAVES.index(sw.FAMILIES[f]) if sw.FAMILIES[f] in WAVES else -1
                                                for f in fam[i, keep].ravel()]).reshape(len(om), 4)


def decompose(rec, t, m=1, share=None):
    """The complex displacement of the front at m k_y at the times t, and the
    waves behind it: dict with z (nt,), their density rho (nt,) at the front,
    and per frequency of spec the modes' k_x, fields r and amplitudes a at
    the front, and the misfit of the fit. share: the incident wave's part of
    the mass deficit"""
    sol, dx, ky = rec.sol, rec.dx, m * rec.ky
    front = sw.Front(sol, [ky, 0.0])
    spec = Spectrum(t)
    b = CLEAR * dx
    x = b + np.arange(int(round(FIT_LAMBDA * 2 * math.pi / abs(ky) / dx)) + 1) * dx
    q = spec(resample(rec.t, rec.at(rec.q[m][..., IN_PLANE], x), t))              # (nw, nx, 6)
    d = spec(resample(rec.t, rec.deficit(b, m) - (0 if share is None else share), t))
    kx, r, fam = modes(front, spec.om)
    scale = np.array([sol.rho2, sol.u1, sol.u1, sol.p2, sol.bmag, sol.bmag])
    a = np.exp(1j * kx[:, None, :] * x[:, None])[:, :, None, :] * np.swapaxes(r[..., IN_PLANE] / scale, 1, 2)[:, None]
    a = a.reshape(len(spec.om), -1, 4)
    y = (q / scale).reshape(len(spec.om), -1)
    amp = np.linalg.solve(np.swapaxes(a, 1, 2).conj() @ a, np.swapaxes(a, 1, 2).conj() @ y[..., None])[..., 0]
    misfit = np.linalg.norm((a @ amp[..., None])[..., 0] - y, axis=1) / np.linalg.norm(y, axis=1)
    waves = np.sum(amp * r[..., 0] * (np.exp(1j * kx * b) - 1) / (1j * kx), axis=1)
    z = d + waves / (sol.rho2 - sol.rho1)
    return dict(z=spec.back(z), rho=spec.back(np.sum(amp * r[..., 0], axis=1)), t=t, spec=spec, kx=kx, r=r, fam=fam,
                a=amp, misfit=misfit, x=x)


# ---------------------------------------------------------------------------
# the free ripple
# ---------------------------------------------------------------------------

def free_run(rec):
    """The displacement of a free ripple, run and theory, per the
    displacement at t = 0, and its parts at the azimuths 0 (+) and 180 (-)"""
    t = np.arange(int(rec.t[-1] / DT + 1e-6) + 1) * DT
    fr = sw.FreeRipple(rec.sol, rec.ky, float(rec.par['stoplist']['time_max']))
    dec = decompose(rec, t)
    spec, zeta0 = dec['spec'], rec.initial()
    width = WIDTH * rec.ky * rec.sol.u2
    out = dict(t=t, dec=dec, theory=spec.back(spec(fr.ripple(t))), run=dec['z'] / zeta0, fr=fr, zeta0=zeta0,
               width=width)
    for k in ('run', 'theory'):
        out[k + '+'], out[k + '-'] = sw.azimuths(t, out[k], width)
    return out


# ---------------------------------------------------------------------------
# what the scheme makes of the emission
# ---------------------------------------------------------------------------

def shifted(th, free, delta):
    """th (a FreeRipple or a SwitchOn) with the response of a front whose
    1/zeta_hat is off by delta: D + N delta for D, where zeta_hat = N/D is
    the free ripple's transform, given by free (a FreeRipple of the same
    k_y)"""
    out = copy.copy(th)
    om = th.inter.omega_n + th.n * th.dw + 1j * (th.sigma + th.nu)
    zeta = th.xi if th is free else free.resp.solve(om, free._rhs(om))[2]
    out.xi = th.xi / (1 + delta * zeta)
    if hasattr(out, 'vec'):
        out.vec = None                          # the waves behind the front are not shifted with it
    return out


def pole(free, delta):
    """The zero of 1/zeta_hat + delta at azimuth 180 in |omega|: its real
    part and its growth rate. 1/zeta_hat is smooth in s = sqrt(|omega| -
    omega_c); s with a negative real part would be on the other sheet: no
    emission"""
    wc = abs(free.critical(-1.0))
    r, ph = np.meshgrid(np.linspace(0.2, 1.6, 8), np.pi * np.linspace(0.05, 0.45, 9))
    s = (r * np.exp(1j * ph)).ravel()
    om = wc + s**2
    p = np.polyfit(s, 1 / free.resp.solve(-om.conj(), free._rhs(-om.conj()))[2].conj(), 5)
    p[-1] += np.conj(delta)
    root = np.roots(p)
    s0 = root[np.argmin(np.abs(root))]
    return (wc + s0**2).real, (s0**2).imag, s0


def scheme_shift(res, start=0.3, stop=None, side='-', nu=0.0):
    """delta of the free ripple's part at azimuth 180 (side -) or 0 (+), from
    start to stop (or the end of the record): c of the run = f times c of the
    shifted theory, both complex. Near omega_e delta varies slowly, and only
    these frequencies are left at late times. nu: the damping of the waves
    behind the front, taken out of the run first; what is left is the front's
    own part. Returns dict(delta, factor, misfit)"""
    from scipy.optimize import least_squares
    t, fr = res['t'], res['fr']
    m = (t >= start) & (t <= (t[-1] - 0.15 if stop is None else stop))
    y, spec, i = (res['run' + side] * np.exp(nu * t))[m], res['dec']['spec'], '+-'.index(side)

    def part(d):
        c = shifted(fr, fr, d[0] + 1j * d[1]).ripple(t)
        c = sw.azimuths(t, spec.back(spec(c)), res['width'])[i][m]
        return c * (np.vdot(c, y) / np.vdot(c, c)), np.vdot(c, y) / np.vdot(c, c)
    fit = least_squares(lambda d: (lambda v: np.r_[v.real, v.imag])(part(d)[0] - y) / np.linalg.norm(y), [0.0, 0.0])
    return dict(delta=complex(*fit.x), factor=part(fit.x)[1], misfit=np.linalg.norm(part(fit.x)[0] - y) / np.linalg.norm(y))


def free_theory(sol, ky, t, slope=0.0, cells=None, delta=(0.0, 0.0), nmax=16):
    """The parts of a free ripple at the azimuths 0 (+) and 180 (-) per zeta_0
    at the evenly spaced times t. With cells the waves behind the front are
    damped at NU and its response is off by the front's own part of delta
    (scheme_shift with nu; at 0, at 180). Where the shock emits, - has what a
    ripple of the slope k_y zeta_0 makes of itself. Returns a dict with +, -,
    the linear part of it (-lin), and the second harmonic of its slope over
    the first (2:1)"""
    fr, nu = sw.FreeRipple(sol, ky, t[-1]), NU[cells] if cells else 0.0
    spec, width = Spectrum(t), WIDTH * ky * sol.u2
    part = [sw.azimuths(t, spec.back(spec((shifted(fr, fr, d) if d else fr).ripple(t))), width)[i] * np.exp(-nu * t)
            for i, d in enumerate(delta)]
    out = {'+': part[0], '-': part[1], '-lin': part[1], '2:1': 0 * t}
    if slope and pole(fr, 0.0)[2].real > 0:
        so = second_order.at_emission(sol, -ky)
        n, damp = np.arange(nmax + 1), 0.0007 * np.arange(nmax + 1)**harmonics.HARMONIC
        if cells:                               # the front's part goes as n^2
            w, grow, _ = pole(fr, delta[1])
            damp = nu * n**harmonics.HARMONIC + (1j * (w - so.om) - grow) * n**2
        z0, turn = slope / ky, np.exp(1j * so.om * t)       # the ripple runs with exp(-i n (|k_y| y + omega_e t))
        st = so.steepen(t, np.array([0 * t, part[1].conj() * turn * z0]), damp, nmax) / z0
        out['-'], out['2:1'] = (st[1] / turn).conj(), 2 * np.abs(st[2]) / np.maximum(np.abs(st[1]), 1e-30)
    return out


GROWTH = 0.5, 2.0                   # the times over which the ringing's growth is measured


def growth(res, span=GROWTH):
    """How fast the run's ringing at azimuth 180 grows over the theory's:
    the slope of ln|c_-(run)/c_-(theory)| over the times span, and the larger
    distance from it of the slopes over the two halves"""
    t, y = res['t'], np.log(np.abs(res['run-'] / np.where(res['theory-'] == 0, 1, res['theory-'])).clip(1e-9))
    mid = 0.5 * (span[0] + span[1])
    g, a, b = (np.polyfit(t[m], y[m], 1)[0] for m in [(t >= p - 1e-9) & (t <= q + 1e-9) for p, q in
                                                      (span, (span[0], mid), (mid, span[1]))])
    return g, max(abs(a - g), abs(b - g))


def to_zero(g):
    """The growth at zero cell size from {cells per wavelength: growth}. The
    waves behind the front are damped at NU, which goes as the cell size to
    the power 3.1; the rest, growth + NU, is the front's and of first order.
    That is extrapolated: a line through the two finest, and a parabola
    through the three finest"""
    n = sorted(g, reverse=True)
    x, y = 1.0 / np.array(n, dtype=float), np.array([g[k] + NU[k] for k in n])
    line = np.polyval(np.polyfit(x[:2], y[:2], 1), 0.0)
    return line, np.polyval(np.polyfit(x[:3], y[:3], 2), 0.0) if len(n) > 2 else np.nan


# ---------------------------------------------------------------------------
# the driven ripple
# ---------------------------------------------------------------------------

class DrivenTheory:
    """The ripple of a driven front at the evenly spaced times t, per wave_amp
    and as envelopes over exp(-i omega_N t), in the theory driven by the wave
    whose harmonics arrive at the front with the amplitudes arrives (per
    wave_amp): linear (SwitchOn) and that with the scheme's error, both
    [None, at k_y, at 2 k_y, ...], and with what the front makes of itself
    and of the wave on top (steepen: second_order).

    scheme, {cells per wavelength: dict(delta, factor)}, is the scheme's
    error on this shock: delta of the free ripple (scheme_shift) and the
    factor by which the captured front answers a wave more strongly. The
    waves of m k_y have an m-th of the cells and m times the rates. Without
    a delta it is only the damping NU of the waves behind the front. cells
    None: no error"""

    def __init__(self, par, t, arrives, cells=None, scheme=None, nmax=24):
        scheme, usr = scheme or {}, par['usr_list']
        self.t, self.sol, self.amp, self.nmax, self.cells = t, ShockSolution(par), float(usr['wave_amp']), nmax, cells
        self.wave = sw.IncidentWave(self.sol, par)
        self.inter = sw.Interaction(self.sol, self.wave)
        self.arrives, self.err = arrives, scheme.get(cells, {})
        self.ky, tmax = abs(self.inter.kt[0]), float(par['stoplist']['time_max'])
        ts, late = np.maximum(t, 1e-9), np.arange(0, len(t), 4)
        self.linear, self.scheme = [None], [None]
        for m, a in enumerate(arrives, 1):
            i = self.inter
            if m > 1:
                i = sw.Interaction(self.sol, sw.IncidentWave(self.sol, dict(par, usr_list=dict(
                    usr, wave_k=list(m * np.array(usr['wave_k'], dtype=float))))))
            swon = sch = sw.SwitchOn(i, tmax, span=20.0 / m)
            err = scheme.get(cells // m, {}) if cells else {}
            if 'delta' in err:
                sch = shifted(swon, sw.FreeRipple(self.sol, i.kt[0], tmax, span=4.0), m * np.conj(err['delta']))
            elif cells:
                sch = sw.SwitchOn(i, tmax, span=20.0 / m, nu=NU[cells] * m**harmonics.HARMONIC)
            for out, th in ((self.linear, swon), (self.scheme, sch)):
                out.append(harmonics.driven(th, t[late], a[late]).ripple(ts) / self.amp)
            self.scheme[m] *= err.get('factor', 1.0)
        self.so = second_order.at_emission(self.sol, self.inter.kt[0])
        self.kernel = self.so.kernel(nmax)
        self.push = (self.amp * arrives[0] * self.inter.inc[0] / self.wave.dq[0], self.so.shifts(self.wave, nmax))

    def damping(self):
        """of the ripple's harmonics. Without the scheme: just enough to end
        them, which the level after a kink does not depend on"""
        n = np.arange(self.nmax + 1)
        if not self.cells:
            return 0.0007 * n**harmonics.HARMONIC
        damp = NU[self.cells] * n**harmonics.HARMONIC
        if 'delta' in self.err:                 # the front's part of the error goes as n^2
            w, grow, _ = pole(sw.FreeRipple(self.sol, self.ky, 0.5, span=4.0), self.err['delta'])
            damp = NU[self.cells] * (n**harmonics.HARMONIC - n**2) + (1j * (w - self.so.om) - grow) * n**2
        return damp

    def steepen(self, damp=None):
        """The harmonics (n, nt) of the ripple with the front's own"""
        lin = np.array([0 * self.t] + self.scheme[1:]) * self.amp
        return self.so.steepen(self.t, lin, self.damping() if damp is None else damp, self.nmax,
                               self.so.om - abs(self.inter.omega_n), kernel=self.kernel, wave=self.push,
                               cuts=second_order.IDEAL_CUTS) / self.amp


def driven_run(rec, scheme=None, stop=None):
    """The ripple of a driven front per wave_amp, as an envelope over
    exp(-i omega_N t), at k_y and 2 k_y, in the run and in DrivenTheory with
    the wave that the run brings to the front. Where scheme has no factor
    for these cells this run gives its own, up to stop, which holds for a
    weak wave"""
    scheme, par, sol, amp = scheme or {}, rec.par, rec.sol, rec.amp
    wave = sw.IncidentWave(sol, par)
    inter = sw.Interaction(sol, wave)
    t = np.arange(int(rec.t[-1] / DT + 1e-6) + 1) * DT
    out = dict(t=t, inter=inter, amp=amp, run=[None], incident=[None])
    hann = np.hanning(19)[1:-1] / np.hanning(19)[1:-1].sum()
    arrives = []
    for m in (1, 2):
        a, share = rec.incident(wave, m)
        dec = decompose(rec, t, m, share)
        a, z, carrier = resample(rec.t, a, t), dec['z'], np.exp(1j * m * inter.omega_n * t)
        if m == 1:          # the jump in the waves' density at the front, over that of the shock
            z1 = z
            jump = (dec['rho'] - a * inter.inc[0] / carrier) / (sol.rho2 - sol.rho1)
        else:               # the displaced front adds their product to the mass deficit
            z = z - 0.5 * z1 * jump
        out['run'].append(z * carrier / amp)
        out['incident'].append(a)
        # the envelope to drive with, without the noise at the cells' rate
        arrives.append(np.convolve(np.pad(a, 8, mode='edge'), hann, 'valid'))
    th = DrivenTheory(par, t, arrives, rec.cells, scheme)
    m = (t > 0.15) & (t < (t[-1] - 0.15 if stop is None else stop))
    out['fitted'] = 'factor' not in th.err
    out['factor'] = th.err.get('factor', 1.0)
    damp = th.damping()
    for _ in range(3 if out['fitted'] else 1):
        out['steep'] = st = th.steepen(damp)
        if out['fitted']:
            f = np.vdot(st[1][m], out['run'][1][m]) / np.vdot(st[1][m], st[1][m])
            out['factor'] *= f
            th.scheme[1] = th.scheme[1] * f
    out['misfit'] = np.linalg.norm(st[1][m] - out['run'][1][m]) / np.linalg.norm(out['run'][1][m])
    return dict(out, linear=th.linear, scheme=th.scheme, so=th.so)


# ---------------------------------------------------------------------------
# the fast wave behind the front
# ---------------------------------------------------------------------------

def fast_projection(sol, ky, om):
    """The vector that is 1 on the fast wave the front sends behind it at the
    frequency om and 0 on its other in-plane waves (over IN_PLANE), and the
    group velocity of that wave"""
    front = sw.Front(sol, [ky, 0.0])
    kx, r, fam = modes(front, np.array([om + 1e-9j * abs(om)]))
    j = int(np.nonzero(fam[0] == WAVES.index('fast'))[0][0])
    dk = 1e-3 * abs(ky)

    def omega(k):
        w = np.linalg.eigvals(sw.matrix(front.q2, sol.gamma, [k, ky, 0]))
        return w[np.argmin(np.abs(w - om))].real
    left = np.linalg.pinv(r[0][:, IN_PLANE].T)[j]
    k = kx[0, j].real
    return left, (omega(k + dk) - omega(k - dk)) / (2 * dk)


def fast_wave(rec, res, x):
    """The fast wave of the part at azimuth 180 at the distances x behind the
    front, per zeta_0: run and theory, (nt, nx) each, in units of dp"""
    sol, t, fr = rec.sol, res['t'], res['fr']
    om = -abs(fr.critical(-1.0))
    left, vg = fast_projection(sol, rec.ky, om * 1.0036)
    run = resample(rec.t, rec.at(rec.q[1][..., IN_PLANE], x), t) @ left / res['zeta0']
    th = fr.field(np.maximum(t, 1e-9), x)[..., IN_PLANE] @ left
    return [np.array([sw.azimuths(t, w[:, i], res['width'])[1] for i in range(len(x))]).T for w in (run, th)], vg


# ---------------------------------------------------------------------------
# ringing or decay
# ---------------------------------------------------------------------------

def rates(t, c, span):
    """The ripple c(t) over the times span as b t^-p exp(-i omega t). Returns
    dict(p, omega, res): p and omega fitted, and the residuals over the rms of
    c with p = 0 (a ringing), p = 3/2 (what a ripple that emits nothing ends
    in) and the fitted p, each with its own omega and b"""
    from scipy.optimize import least_squares
    m = (t >= span[0]) & (t <= span[1])
    t, c = t[m], c[m]
    w0 = np.polyfit(t, np.unwrap(np.angle(c)), 1)[0]

    def off(w, p):
        f = (t / t[0])**-p * np.exp(1j * (w0 + w) * t)
        d = (f * (np.vdot(f, c) / np.vdot(f, f)) - c) / np.linalg.norm(c)
        return np.r_[d.real, d.imag]
    fits = [least_squares(lambda v, p=p: off(v[0], p), [0.0]) for p in (0.0, 1.5)]
    fits.append(least_squares(lambda v: off(*v), [0.0, 0.5]))
    return dict(p=fits[2].x[1], omega=-(w0 + fits[2].x[0]), res=[np.linalg.norm(f.fun) for f in fits])


# ---------------------------------------------------------------------------
# the reports
# ---------------------------------------------------------------------------

def deg(z):
    return math.degrees(np.angle(z))


def theory_report():
    """The emission frequency and what a free and a driven ripple make of it,
    against linear_solver.py"""
    import linear_solver as ls
    out = ['Emission of the theta_Bn = 45 shock: shock_waves.py against linear_solver.py (emission.py --theory)', '']
    for mach in (4.0, 2.6):
        sol = ShockSolution(mp.shock_par(mach))
        va = math.hypot(sol.bx, sol.by1) / math.sqrt(sol.rho1)
        sh = ls.shock(45.0, 2 * sol.p1 / (sol.bx**2 + sol.by1**2), MA=mach)
        fr = sw.FreeRipple(sol, K, 3.0)
        for phi, s in ((0, 1), (180, -1)):
            wc, zeros = ls.emission_phase_speed(sh, float(phi))
            line = (f'M_A = {mach:g}, azimuth {phi:3d}: Omega_c = {abs(fr.critical(s)) / K / va:.6f} v_A1 (solver '
                    f'{wc:.6f}); ')
            if not zeros:
                out.append(line + 'no emission')
                continue
            z = zeros[0]
            om, a = fr.ringing(s * 1.0036 * abs(fr.critical(s)))
            # the solver's residue of a front displaced with the field that bends with it
            psi = np.zeros(8, dtype=complex)
            psi[5], psi[7] = 1j * s * (sh.Bz2 - sh.Bz1), sh.Bz2 - sh.Bz1
            b = -sh.dQ - sh.Ax2 @ psi / (-1j * z['s_e'] - sh.U2 + 1j * s * sh.Vz2)
            r = ls.front_response(sh, np.array([z['s_e'] + 0j]), np.array([0.0]), np.array([float(s)]))['R'][0]
            a_ls = -1j * (r @ b) / z['dDds']
            so = second_order.at_emission(sol, s * K)
            out.append(line + f'Omega_e = {abs(om) / K / va:.7f} (solver {z["s_e"]:.7f}), omega_e = {abs(om):.2f} at '
                       f'k_y = {K:.2f}; ringing of a free ripple {abs(a):.5f} zeta_0 (solver {abs(a_ls):.5f}); '
                       f'gamma = {(so.growth(1, 1) / (K * so.om)).real:.4f}')
            for ang in (87.0897, 87.06, 87.12, 87.0, 87.2, 86.9, 87.3):
                th = math.radians(ang)
                usr = dict(mp.shock_par(mach)['usr_list'], wave_mode='fast', wave_dir=1, wave_amp=1.0, x_shock0=0.0,
                           wave_k=[10 * math.cos(th), s * 10 * math.sin(th), 0.0])
                par = dict(mp.shock_par(mach), usr_list=usr)
                sol2 = ShockSolution(par)
                wave = sw.IncidentWave(sol2, par)
                inter = sw.Interaction(sol2, wave)
                kt = abs(inter.kt[0])
                t = np.array([1.0, 2.0, 4.0, 6.0, 8.0])
                c = np.abs(sw.SwitchOn(inter, 8.0, span=20.0).ripple(t)) * kt
                line = (f'   fast wave at {ang:g} deg: omega_N - omega_e = {abs(inter.omega_n) - abs(om) * kt / K:+.4f}; '
                        '|zeta| k_y/eps at t = 1, 2, 4, 6, 8: ' + ' '.join(f'{v:.2f}' for v in c))
                if ang == 87.0897:
                    s_ls = ls.wave_response(sh, 'F', ang, float(phi))['S'][0]
                    line += (f'; its growth towards {abs(so.drive(wave.dq)) * kt:.4f} per unit time (solver '
                             f'{abs(s_ls / z["dDds"]) * kt * wave.c:.4f})')
                out.append(line)
    return '\n'.join(out)


def free_report(rec, r):
    t = r['t']
    last = t[-1] - 0.15
    out = [f'== {rec.name}: M_A = {float(rec.par["usr_list"]["mach_a"]):g}, {rec.cells} cells per wavelength, zeta_0 = '
           f'{r["zeta0"]:.4e} ({r["zeta0"] / rec.dx:.3f} cells, k_y zeta_0 = {r["zeta0"] * rec.ky:.5f}); |c| per zeta_0 and '
           'the phase of run over theory (deg)',
           '        t   azimuth 0: run  theory  ratio  phase   azimuth 180: run  theory  ratio  phase']
    for v in [0.1, 0.2, 0.3, 0.4, 0.5, 0.75] + list(np.arange(1.0, last + 1e-9, 0.25)):
        j = int(round(v / DT))
        if v > last:
            continue
        out.append(f'    {v:5.2f}  ' + '      '.join(
            f'{abs(r["run" + s][j]):12.4f}  {abs(r["theory" + s][j]):.4f}  {abs(r["run" + s][j] / r["theory" + s][j]):5.3f}  '
            f'{deg(r["run" + s][j] / r["theory" + s][j]):+5.0f}' for s in '+-'))
    start = 0.5
    r['shift'] = d = scheme_shift(r, 0.3 if last > 1 else 0.1)
    s0, s = pole(r['fr'], 0.0)[2], pole(r['fr'], d['delta'])[2]
    scheme = (f'   the scheme at azimuth 180: 1/zeta_hat off by delta = {d["delta"]:.2f} (misfit {d["misfit"]:.3f}, factor '
              f'{abs(d["factor"]):.3f}, {deg(d["factor"]):+.0f} deg). Its zero, at s = sqrt(|omega| - omega_c), moves from '
              f'{s0:.3f} to {s:.3f}: ' + (f'emission at omega_c {(s**2).real:+.3f} ({(s0**2).real:+.3f}), growing at '
                                          f'{(s**2).imag:+.3f} per unit time' if s.real > 0 else 'no emission'))
    if last < start + 0.5:
        return '\n'.join(out + [scheme])
    out.append(f'   fits over t = {start:g} to {last:.2f}: the residual of a ringing of constant amplitude, of a decay as '
               't^-3/2 and of t^-p with the p that fits, and its frequency (omega_c = '
               f'{abs(r["fr"].critical(1.0)):.2f} at 0, {abs(r["fr"].critical(-1.0)):.2f} at 180)')
    for s, name in (('+', 'azimuth 0'), ('-', 'azimuth 180')):
        for k in ('run', 'theory'):
            f = rates(t, r[k + s], (start, last))
            out.append(f'     {name:12s} {k:7s} constant {f["res"][0]:.3f}   t^-3/2 {f["res"][1]:.3f}   p = {f["p"]:+.3f} '
                       f'{f["res"][2]:.3f}   omega = {abs(f["omega"]):.3f}')
        q = r['run' + s] / r['theory' + s]
        m = (t >= start) & (t <= last)
        sl = np.polyfit(t[m], np.log(np.abs(q[m])), 1)
        ph = np.polyfit(t[m], np.unwrap(np.angle(q[m])), 1)
        out.append(f'     {name:12s} run over theory: {math.exp(np.polyval(sl, 0.0)):.3f} exp({sl[0]:+.3f} t), phase '
                   f'{math.degrees(np.polyval(ph, 0.0)):+.1f} deg {math.degrees(ph[0]):+.1f} t')
    out.append(scheme)
    x = np.array([0.03, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5])
    x = x[x < rec.xn[0, -1] - 3 * rec.dx]
    (run, th), vg = fast_wave(rec, r, x)
    r['fast'] = (x, run, th, vg)
    emits, q = s0.real > 0, np.abs(r['run-'] / r['theory-'])
    out.append(f'   the fast wave behind the front at azimuth 180 (v_gx = {vg:.3f} at omega = 1.0036 omega_c), dp per '
               'zeta_0: run and run over theory' + (', and in brackets that of the ripple x_N/v_gx earlier, less the '
               "scheme's damping on the way," if emits else '') + ' at x_N = ' + ', '.join(f'{v:g}' for v in x))
    for v in np.arange(0.5, last + 1e-9, 0.5):
        j, line = int(round(v / DT)), f'    {v:5.2f} '
        for i in range(len(x)):
            line += f'  {abs(run[j, i]):6.2f} {abs(run[j, i] / th[j, i]):5.3f}'
            if emits:
                early = v - x[i] / vg
                line += (f' ({q[int(round(early / DT))] * math.exp(-NU[rec.cells] * x[i] / vg):5.3f})' if early > 0.1
                         else ' (  -  )')
        out.append(line)
    return '\n'.join(out)


def trend_report(res):
    """delta of the free ripples against the resolution, over times that the
    runs share. Where the shock emits, the damping NU of the waves behind the
    front makes NU/a of it, a the ringing's amplitude; the rest is the
    front's own"""
    out = []
    for mach in sorted({float(rec.par['usr_list']['mach_a']) for rec, r in res if 'run+' in r}, reverse=True):
        runs = sorted(((rec.cells, r['zeta0'] * rec.ky, r) for rec, r in res
                       if 'run+' in r and float(rec.par['usr_list']['mach_a']) == mach), key=lambda v: v[:2])
        fr = runs[0][2]['fr']
        a = fr.ringing(1.0036 * fr.critical(-1.0))[1] if pole(fr, 0.0)[2].real > 0 else None
        ends = sorted({round(r['t'][-1] - 0.15, 3) for *_, r in runs})
        for stop in ends:
            start = 0.1 if stop < 0.6 else 0.3
            row = [(n, z0, scheme_shift(r, start, stop)['delta']) for n, z0, r in runs if r['t'][-1] - 0.15 > stop - 0.01]
            if len(row) < 2:
                continue
            out.append(f'   M_A = {mach:g}, t = {start:g} to {stop:.2f}')
            for n, z0, d in row:
                _, grow, z = pole(fr, d)
                out.append(f'     {n:3d} cells, k_y zeta_0 = {z0:.3f}: delta = {d:.2f}, zero at s = {z:.3f}, '
                           + (f'growth {grow:+.3f}' if z.real > 0 else 'no emission')
                           + (f'; delta without the damping of the waves {d - NU[n] / a:.2f}' if a else ''))
            if a:
                own, order = [(n, z0, abs(d - NU[n] / a)) for n, z0, d in row], []
                for n, z0, v in own:            # against the next coarser run, of the nearest zeta_0
                    coarser = [w for w in own if w[0] == max((m for m, *_ in own if m < n), default=None)]
                    if coarser:
                        m, _, u = min(coarser, key=lambda w: abs(w[1] - z0))
                        order.append(f'{math.log(u / v) / math.log(n / m):.2f}')
                if order:
                    out[-1] += '; its order ' + ', '.join(order)
    title = '== the scheme at azimuth 180 by cells per wavelength'
    return '\n'.join([title] + out) if out else ''


def driven_report(rec, r):
    t, ky = r['t'], abs(rec.ky)
    c, lin, sch = (r[k][1] * ky for k in ('run', 'linear', 'scheme'))
    c2, st = r['run'][2] * ky, r['steep'] * ky
    out = [f'== {rec.name}: eps = {r["amp"]:g}, {rec.cells} cells per wavelength, omega_N - omega_e = '
           f'{abs(r["inter"].omega_n) - r["so"].om:+.4f}; |zeta| k_y/eps in the run and in the theory driven by the wave as '
           'it arrives (|A_1|, |A_2| per eps): linear; with the scheme\'s error (the free ripple\'s delta, and a front that '
           f'answers the wave {abs(r["factor"]):.3f} times as strongly, {deg(r["factor"]):+.0f} deg, fitted to '
           + ('this run' if r['fitted'] else 'the weaker wave') + '); and with what the front makes of itself and of the '
           'wave. Then the second harmonic of the slope over its first, 2|c_2/c_1|, in the run, driven by A_2 alone, and '
           'with the front\'s own',
           '        t   |A_1|    run  linear  scheme   front  run/linear  run/front  phase  |  |A_2|  2:1 run  A_2 only  '
           'front  phase of c_2, run - front']
    step = 0.1 if t[-1] < 1.45 else 0.2
    for v in np.arange(step, t[-1] - 0.15 + 1e-9, step):
        j = int(round(v / DT))
        out.append(f'    {v:5.2f}  {abs(r["incident"][1][j]):.3f}  {abs(c[j]):5.2f}   {abs(lin[j]):5.2f}   {abs(sch[j]):5.2f}   '
                   f'{abs(st[1, j]):5.2f}   {abs(c[j] / lin[j]):.3f}       {abs(c[j] / st[1, j]):.3f}    '
                   f'{deg(c[j] / st[1, j]):+4.0f}   | '
                   f'{abs(r["incident"][2][j]):.4f}   '
                   f'{2 * abs(c2[j] / c[j]):.3f}     {2 * abs(r["scheme"][2][j] / r["scheme"][1][j]):.3f}   '
                   f'{2 * abs(st[2, j] / st[1, j]):.3f}   {deg(c2[j] / st[2, j]):+4.0f}')
    m = (t > 0.5 * t[-1]) & (t < t[-1] - 0.15)
    grow = [np.polyfit(t[m], np.abs(v[m]), 1)[0] for v in (c, lin, sch, st[1])]
    out.append('   growth d(|zeta| k_y/eps)/dt over the second half: run {:.3f}, linear {:.3f}, with the scheme {:.3f}, with '
               'the front\'s own steepening {:.3f}; misfit of that {:.3f}'.format(*grow, r['misfit']))
    return '\n'.join(out)


# ---------------------------------------------------------------------------
# the figure
# ---------------------------------------------------------------------------

INK, INK2, GRID = '#191919', '#666666', '#e6e6e6'
BLUE, ORANGE = '#257de0', '#f47230'


def figure(res, path):
    """|c| of the free ripples at the two azimuths, and the driven ripples
    with their second harmonics"""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
    res = [(rec, r) for rec, r in res if rec.dx < 0.1 / 60 and r['t'][-1] > 1.0]          # not the coarse and the short ones
    free = [(rec, r) for rec, r in res if 'run+' in r]
    driven = [(rec, r) for rec, r in res if 'linear' in r]
    plt.rcParams.update({'font.size': 9, 'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'text.color': INK,
                         'xtick.color': INK2, 'ytick.color': INK2, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, ax = plt.subplots(2, 2, figsize=(10, 7.4), layout='constrained')
    ax[0, 1].sharey(ax[0, 0])
    dash, plain = (0, (4, 2)), FuncFormatter(lambda v, _: f'{v:g}')
    for a, (rec, r) in zip(ax[0], free):
        m = (r['t'] > 0.05) & (r['t'] < r['t'][-1] - 0.15)
        for s, col, name in (('-', BLUE, 'azimuth 180°'), ('+', ORANGE, 'azimuth 0°')):
            a.loglog(r['t'][m], np.abs(r['theory' + s][m]), color=col, lw=1.2, ls=dash)
            a.loglog(r['t'][m], np.abs(r['run' + s][m]), color=col, lw=2, label=name)
        mach = float(rec.par['usr_list']['mach_a'])
        a.set_title(f'Free ripple, $M_A$ = {mach:g}, ' + ('emits at azimuth 180°' if mach > 3 else 'emits nowhere'),
                    loc='left', fontsize=10)
        a.set_ylabel('ripple |ζ|/ζ₀')
        a.xaxis.set_major_locator(FixedLocator([0.05, 0.1, 0.2, 0.5, 1, 2, 3]))
        a.yaxis.set_major_locator(FixedLocator([0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2]))
        for axis in (a.xaxis, a.yaxis):
            axis.set_major_formatter(plain)
            axis.set_minor_locator(NullLocator())
        a.legend(frameon=False, loc='lower left', title='solid: run, dashed: linear theory', title_fontsize=8, fontsize=8)
    a, b = ax[1]
    for (rec, r), col in zip(driven, (BLUE, ORANGE)):
        m = (r['t'] > 0) & (r['t'] < r['t'][-1] - 0.1)
        t, ky, name = r['t'][m], abs(rec.ky), f'ε = {r["amp"]:g}'
        a.plot(t, np.abs(r['run'][1][m]) * ky, color=col, lw=2, label=name)
        a.plot(t, np.abs(r['steep'][1][m]) * ky, color=col, lw=1.2, ls=dash)
        a.plot(t, np.abs(r['linear'][1][m]) * ky, color=INK2, lw=1, ls=':')
        m &= r['t'] > 0.05
        b.plot(r['t'][m], 2 * np.abs(r['run'][2][m] / r['run'][1][m]), color=col, lw=2, label=name)
        b.plot(r['t'][m], 2 * np.abs(r['steep'][2][m] / r['steep'][1][m]), color=col, lw=1.2, ls=dash)
    a.set_title('Ripple driven at the emission speed', loc='left', fontsize=10)
    a.set_ylabel('ripple |ζ| $k_y$/ε')
    b.set_title('Second harmonic of its slope', loc='left', fontsize=10)
    b.set_ylabel('second over first harmonic')
    b.set_ylim(0, None)
    a.legend(frameon=False, title='solid: run; dashed: second-order theory with\nthe scheme\'s error; dotted: linear theory',
             title_fontsize=8, fontsize=8, alignment='left')
    b.legend(frameon=False, title='solid: run; dashed: second-order theory', title_fontsize=8, fontsize=8, alignment='left')
    for a in ax.ravel():
        a.grid(color=GRID, lw=0.6)
        a.set_axisbelow(True)
        a.set_xlabel('t')
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('runs', nargs='*', help='runs in OUTDIR, or run directories (default: make_pars.EMIT, EMIT_TREND, EMIT_REF)')
    ap.add_argument('--theory', action='store_true', help='the numbers of the theory: emission_theory.txt')
    args = ap.parse_args()
    if args.theory:
        text = theory_report()
        print(text)
        with open(os.path.join(OUTDIR, 'emission_theory.txt'), 'w') as f:
            f.write(text + '\n')
        return
    dirs = [d if os.path.isdir(d) else os.path.join(OUTDIR, d)
            for d in args.runs or [mp.name_of(r) for r in mp.EMIT + mp.EMIT_TREND + mp.EMIT_REF]]
    res, error, out = [], {}, ['Spontaneous emission: the runs against the theory (emission.py)', '']
    recs = []
    for d in dirs:
        if os.path.exists(os.path.join(d, f'{os.path.basename(os.path.normpath(d))}_front.dat')):
            recs.append(Record(d))
        else:
            print(f'no record in {d}')
    # the free ripples first, then the weaker waves and the coarser cells: they give the scheme's error
    recs.sort(key=lambda rec: (rec.amp, rec.cells if rec.amp else 0))
    for rec in recs:
        scheme = error.setdefault(float(rec.par['usr_list']['mach_a']), {})
        if rec.amp:
            r = driven_run(rec, scheme)
            text, found = driven_report(rec, r), dict(factor=r['factor'])
        else:
            r = free_run(rec)
            text = free_report(rec, r)
            found = dict(delta=r['shift']['delta']) if 'shift' in r else {}
        scheme.setdefault(rec.cells, {}).update(found)
        res.append((rec, r))
        out += [text, '']
        print(text + '\n', flush=True)
    out.append(trend_report(res))
    print(out[-1])
    if not args.runs:
        with open(os.path.join(OUTDIR, 'emission.txt'), 'w') as f:
            f.write('\n'.join(out))
        figure(res, os.path.join(OUTDIR, 'emission.png'))


if __name__ == '__main__':
    main()
