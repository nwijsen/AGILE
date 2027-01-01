"""What turbulence would do that has not been run: that of strong (rms 0.01,
the same range of |k|), but with waves in space instead of in the x-y plane, or
of other kinds. By the linear theory, as medians over SETS draws:

  ripple    k_t |zeta| over the rms amplitude, all lines together, over the
            times that fronts.py takes in a run to T = 1.2;
  energy    the same at equal energy, as turb_mix counts it, over that of the
            fast waves in space;
  arrive    the largest sigma of the fast waves that reach the front by the
            time T, over the front and all directions. At 1 a wave breaks;
  trapped   the largest sigma by T of the fast waves that stay behind the front:
            at the group velocity of the critical wave of an azimuth, the
            integral of the gradient of the field at the front, in the amplitude
            of that wave (Trapped.vector). One critical wave breaks at about 2,
            at 1 its gradient has not even doubled (--run seven).

Both sigma are for waves that do not steepen, and grow in proportion to the rms:
below the table is the rms at which the first waves break on their way in, and
that at which the trapped ones get to 2. The front starts as far from the inflow
as a run to T needs.

    python outlook.py [--time T] > outlook.txt      # 10 minutes on 6 cores for T = 1.2
    python outlook.py --run weak strong             # the trapped waves of runs against this theory
    python outlook.py --clock steep3d fan           # sigma of the trapped waves of runs in space, per direction, and of fast ones that arrive
"""

import argparse
import copy
import functools
import math
import multiprocessing
import os
import types

import numpy as np

import expect
import fronts as F
import make_runs as mp
from fronts import em, sw
import harmonics as h  # noqa: E402  (shock_wave_pilot, on the path by fronts)
import plot_waves as pw  # noqa: E402
import shocklets  # noqa: E402

AMP, SETS = 0.01, 20
KINDS = 'fast', 'alfven', 'slow', 'entropy'
WAVES = {2: 500, 3: 2000}
AZIMUTHS = {2: (0, 180), 3: range(0, 360, 6)}
GRID = 48                       # points along y and z for lines up to 8
DEPTHS = np.array([0, 0.02, 0.03, 0.05, 0.1])
DT, KEEP = 0.00125, 4


def even(n, dims):
    """n directions, evenly over the circle or the sphere"""
    i = np.arange(n) + 0.5
    c, a = (np.cos(2 * math.pi * i / n), 0 * i) if dims == 2 else (1 - 2 * i / n, math.pi * (1 + 5**0.5) * i)
    s = np.sin(2 * math.pi * i / n) if dims == 2 else np.sqrt(1 - c**2)
    return np.stack([c, s * np.cos(a), s * np.sin(a)], axis=1)


def draw(sol, kind, dims, seed):
    """Waves by the rules of draw_turbulence in mod_usr.fpp, with other random numbers"""
    rng, n = np.random.default_rng(seed), WAVES[dims]
    lo, hi = mp.TURB['turb_kmin'], mp.TURB['turb_kmax']
    size = lo * (hi / lo)**((np.arange(n) + rng.uniform(size=n)) / n)
    a = rng.uniform(0, 2 * math.pi, n)
    c = np.cos(a) if dims == 2 else rng.uniform(-1, 1, n)
    s = np.sin(a) if dims == 2 else np.sqrt(1 - c**2)
    e = np.stack([np.ones(n), 0 * a] if dims == 2 else [np.cos(a), np.sin(a)], axis=1)
    m = np.round(size[:, None] * s[:, None] * e * mp.L)
    k = np.column_stack([size * c, m / mp.L])
    out = np.linalg.norm(k, axis=1) > hi            # past the shortest wave: to the next line inwards
    k[out, 1:] -= np.sign(k[out, 1:]) * (np.abs(k[out, 1:]) >= np.abs(k[out, 1:]).max(axis=1)[:, None]) / mp.L
    amp = size**(-1.0 / 3.0)
    q = sol.upstream()
    v, dq = zip(*(sw.eigenmode(q[0], q[4], q[5:8], sol.gamma, x, kind, 1) for x in k))
    amp *= AMP / math.sqrt(np.sum(amp**2) / 2)
    speed = np.array(v) if kind != 'entropy' else np.full(n, math.sqrt(sol.gamma * q[4] / q[0]))        # as turb_mix counts energy
    return types.SimpleNamespace(k=k, amp=amp, phase=rng.uniform(0, 360, n), dq=np.array(dq) * amp[:, None],
                                 omega=2 * math.pi * (k @ q[1:4] + np.array(v) * np.linalg.norm(k, axis=1)),
                                 speed=math.sqrt(np.sum((amp * speed)**2) / np.sum(amp**2)))


def on_lines(waves):
    """The lines (m_y, m_z) of the waves"""
    return np.round(waves.k[:, 1:] * mp.L).astype(int)


def field(m, amplitude, grid=GRID):
    """At the points of y and z, the real part of the sum over the lines m of amplitude (lines, ...) exp(i k_t.y)"""
    f = np.zeros((grid * grid, *amplitude.shape[1:]), dtype=complex)
    np.add.at(f, m[:, 0] % grid * grid + m[:, 1] % grid, amplitude)
    return np.fft.ifft2(f.reshape(grid, grid, *amplitude.shape[1:]), axes=(0, 1)).real * grid**2


def arriving(waves, sol, times, directions):
    """sigma just ahead of the front, (times, directions): expect.steepening for rays in space"""
    q, u = sol.upstream(), sol.upstream()[1:4]
    b = q[5:8] / np.linalg.norm(q[5:8])
    angle = np.linspace(0, math.pi, 361)
    speed, rate = np.zeros(361), np.zeros(361)
    for i, a in enumerate(angle):
        n = math.cos(a) * b + math.sin(a) * np.array([-b[1], b[0], 0.0])
        speed[i], dq = sw.eigenmode(q[0], q[4], q[5:8], sol.gamma, n, 'fast', 1)
        rate[i] = 1e3 / h.breaking_time(q, sol.gamma, n, 1e-3 * dq, n @ u + speed[i])
    a = np.arccos(np.clip(directions @ b, -1, 1))
    away = np.cos(a)[:, None] * directions - b
    away /= np.maximum(np.linalg.norm(away, axis=1), 1e-12)[:, None]
    ray = np.interp(a, angle, speed)[:, None] * directions + np.interp(a, angle, np.gradient(speed, angle))[:, None] * away
    k = 2 * math.pi * waves.k
    kn = np.linalg.norm(k, axis=1)
    late = k @ ray.T - (waves.omega - k @ u)[:, None]
    grow = np.interp(np.arccos(np.clip(k @ b / kn, -1, 1)), angle, rate) * kn * waves.amp
    m, out = on_lines(waves), []
    for t in times:
        x = sol.shock_position(t)
        age = np.minimum(t, x / (u[0] + ray[:, 0]))
        with np.errstate(all='ignore'):
            since = np.where(np.abs(late * age) < 1e-6, age, (1 - np.exp(-1j * late * age)) / (1j * late))
        now = -1j * grow * np.exp(1j * (np.radians(waves.phase) + k[:, 0] * x - waves.omega * t))
        out.append(field(m, now[:, None] * since).max(axis=(0, 1)))
    return np.array(out)


class Trapped:
    """The critical fast wave of an azimuth (degrees): its velocity along the front, the vector that takes its amplitude out
    of a field, blind to the other five waves that the front sends out, and its steepening rate per k along the front"""

    def __init__(self, azimuth):
        a = math.radians(azimuth)
        self.along = np.array([math.cos(a), math.sin(a)])
        c, inter = self.critical(azimuth)
        turn = (self.critical(azimuth + 0.5)[0] - self.critical(azimuth - 0.5)[0]) / math.radians(1.0)
        self.v = c * self.along + turn * np.array([-math.sin(a), math.cos(a)])
        self.vector = shocklets.fast_vector(inter, pw.scales(inter.sol))[0]
        self.rate = 1 / (h.EPS_TRANS * h.trapped_mode(inter)[2] * np.linalg.norm(inter.kt))

    @staticmethod
    def critical(azimuth):
        """Its phase speed along the front, and the interaction that sends it out"""
        par = {'usr_list': mp.SHOCK, 'mhd_list': {'mhd_gamma': mp.GAMMA}}
        a, e = math.radians(sw.critical_angle(par, azimuth) - 1e-7), sw.along(azimuth)
        par['usr_list'] = dict(mp.SHOCK, wave_mode='fast', wave_dir=1, wave_k=[math.cos(a), math.sin(a) * e[0], math.sin(a) * e[1]])
        sol = sw.ShockSolution(par)
        inter = sw.Interaction(sol, sw.IncidentWave(sol, par))
        return inter.omega_n / np.linalg.norm(inter.kt), inter

    def steepens(self, lines, t, q, moving=True):
        """The rate at which it steepens in the field q (lines, t, depths, 8), at the points of y and z that move with it"""
        k = 2 * math.pi * lines / mp.L
        return -1j * self.rate * (k @ self.along)[:, None, None] * (q @ self.vector) * np.exp(1j * np.outer(k @ self.v, t * moving))[:, :, None]


trapped = functools.cache(Trapped)


def behind(waves, sol, tmax):
    """The linear theory per line: the lines, the times, the field at DEPTHS behind the front (lines, times, depths, 8) and the
    displacement (lines, times)"""
    fine = np.arange(int(1.25 * tmax / DT)) * DT
    spec, out, zeta = em.Spectrum(fine, 1500.0), [], []
    lines, which = np.unique(on_lines(waves), axis=0, return_inverse=True)
    nt = int(round(tmax / DT)) + 1
    for i, m in enumerate(lines):
        j = np.nonzero(which.ravel() == i)[0]
        k = 2 * math.pi * waves.k[j]
        dq = waves.dq[j] * np.exp(1j * (np.radians(waves.phase[j]) + k[:, 0] * sol.x_start))[:, None]
        if not m.any():
            out.append(np.zeros((len(fine[:nt:KEEP]), len(DEPTHS), 8)))
            zeta.append(np.zeros(len(fine[:nt:KEEP])))
            continue
        resp = sw.Response(sw.Front(sol, 2 * math.pi * m / mp.L))
        q = (1j / (spec.om[:, None] - waves.omega[j] - k @ np.asarray(sol.V))) @ dq
        kx, waves_out, z = resp.solve(spec.om, resp.rows(q @ resp.j1.T, q[:, 5]))
        out.append(spec.back(np.einsum('fmx,fmv->fxv', np.exp(1j * kx[:, :, None] * DEPTHS), waves_out))[:nt:KEEP])
        zeta.append(spec.back(z)[:nt:KEEP])
    return lines, fine[:nt:KEEP], np.array(out), np.array(zeta)


def ripple(lines, t, zeta):
    """k_t |zeta| of all lines together; k_t and -k_t are one line, as in fronts.py"""
    on = (t >= F.SPAN[0] * t[-1] / expect.TMAX) & (t <= F.SPAN[1] * t[-1] / expect.TMAX)
    back = (lines[:, 0] < 0) | ((lines[:, 0] == 0) & (lines[:, 1] < 0))
    m, which = np.unique(np.where(back[:, None], -lines, lines), axis=0, return_inverse=True)
    z = np.zeros((len(m), on.sum()), dtype=complex)
    np.add.at(z, which.ravel(), np.where(back[:, None], zeta.conj(), zeta)[:, on])
    return math.sqrt(np.sum((2 * math.pi / mp.L)**2 * np.sum(m**2, axis=1) * np.mean(np.abs(z)**2, axis=1)))


def one(args):
    """Of one draw: the ripple over the rms, sigma of the waves that arrive and of the trapped ones, and the rms phase speed"""
    kind, d, seed, tmax = args
    sol = copy.copy(expect.shock())
    sol.x_start += sol.u2 * (tmax - expect.TMAX)
    waves = draw(sol, kind, d, seed)
    lines, t, q, zeta = behind(waves, sol, tmax)
    first = (arriving(waves, sol, np.arange(0.05, tmax + 1e-9, 0.025), even(120 if d == 2 else 2500, d)).max()
             if kind == 'fast' else math.nan)
    stay = max(field(lines, np.cumsum(trapped(a).steepens(lines, t, q), axis=1) * (t[1] - t[0])).max() for a in AZIMUTHS[d])
    return ripple(lines, t, zeta) / AMP, first, stay, waves.speed


def table(tmax, workers):
    jobs = [(kind, d, seed, tmax) for kind in KINDS for d in WAVES for seed in range(SETS)]
    with multiprocessing.Pool(workers) as pool:
        v = np.array(pool.map(one, jobs, chunksize=1)).reshape(len(KINDS), len(WAVES), SETS, 4)
    v = np.stack([v[..., 0], v[..., 0] / v[..., 3], v[..., 1], v[..., 2]], axis=-1)
    v[..., 1] /= np.median(v[KINDS.index('fast'), list(WAVES).index(3), :, 1])
    cell = lambda x: f'{np.median(x):5.2f} ({x.min():.2f} to {x.max():.2f})' if np.all(x == x) else ''      # noqa: E731
    print(f'Turbulence of rms {AMP} to t = {tmax}: medians over {SETS} draws (and their range)\n\n  waves' + ' ' * 21
          + ''.join(f'{name:>21s}' for name in ('ripple', 'energy', 'arrive: sigma', 'trapped: sigma')))
    for kind, rows in zip(KINDS, v):
        for d, x in zip(WAVES, rows):
            print(f'  {WAVES[d]:4d} {kind:8s}{"in the plane" if d == 2 else "in space":12s}' + ''.join(f'{cell(c):>21s}' for c in x.T))
    print('\nFast waves: the rms at which the first break on their way in, and at which the trapped ones get to sigma = 2\n')
    for d, x in zip(WAVES, v[KINDS.index('fast')]):
        way, stay = AMP / x[:, 2], 2 * AMP / x[:, 3]
        print(f'  {"in the plane" if d == 2 else "in space":12s}' + ''.join(f'  {np.median(r):.4f} ({r.min():.4f} to {r.max():.4f})' for r in (way, stay))
              + f'   on their way in first in {np.sum(way < stay)} of {SETS} draws')


def against(name):
    """The trapped waves of a run, from the record of its front, against the theory for its waves as they start"""
    rundir = os.path.join(F.OUTDIR, name)
    par, sol, waves = F.waves_of(rundir)
    rec = F.Record(rundir, par, sol)
    if rec.t[-1] < 1.15:
        print(f'\n{name} is left out: its record ends at t = {rec.t[-1]:.3f}')
        return
    lines, t, q, _ = behind(waves, sol, expect.TMAX)
    m = np.round(rec.k * mp.L / 2 / math.pi).astype(int)
    m = np.unique(np.where(((m[:, 0] < 0) | ((m[:, 0] == 0) & (m[:, 1] < 0)))[:, None], -m, m), axis=0)
    run = np.array([em.resample(rec.t, rec.at(rec.component(2 * math.pi * i / mp.L), DEPTHS[1:]).reshape(len(rec.t), -1), t)
                    .reshape(len(t), len(DEPTHS) - 1, 8) for i in m])
    per = AMP / math.sqrt(np.sum(waves.amp**2) / 2)
    which = f'lines {m[0, 0]} to {m[-1, 0]}' if not m[:, 1].any() else f'the {len(m)} lines'
    print(f'\n{name}, {which} of the record, at ' + ' '.join(f'{x:g}' for x in DEPTHS[1:]) + ' behind the front')
    if m[:, 1].any():
        return in_space(m, t, run, lines, q, per)
    if name == 'seven':
        print('  ' + F.CHOSEN)
    for a in AZIMUTHS[2]:
        wave, dt = trapped(a), t[1] - t[0]
        rate, linear = (field(i, wave.steepens(i, t, f, False))[:, 0] for i, f in ((m, run), (lines, q)))          # (y, t, depths)
        clock, own = (field(i, np.cumsum(wave.steepens(i, t, f), axis=1) * dt)[:, 0].max(axis=0) for i, f in ((m, run), (lines, q)))
        on = (t > 0.2) & (t < 1.15)
        row = lambda text, v, form='5.2f': print(f'  {"+" if a == 0 else "-"}y  {text:62s}' + ' '.join(format(x, form) for x in v))   # noqa: E731
        row('gradient of the trapped waves: rms of run - theory over it', np.sqrt(np.mean((rate - linear[..., 1:])[:, on]**2, axis=(0, 1))
                                                                                  / np.mean(linear[:, on, 1:]**2, axis=(0, 1))))
        row(f'sigma by the end of the record, for an rms of {AMP}: run', per * clock[on].max(axis=0))
        row('   theory', per * own[on, 1:].max(axis=0))
        late = (t > 0.8) & (t < 1.15)
        row('their largest gradient over that of the theory, t = 0.8 to 1.15', rate[:, late].max(axis=0).mean(axis=0) / linear[:, late, 1:].max(axis=0).mean(axis=0))
        if own.max() > 1:
            i = int(np.argmax(own[:, 0] >= 1))
            row(f'the largest gradient over the linear one when sigma = 1 (t = {t[i]:.2f})', rate[:, i].max(axis=0) / linear[:, i, 1:].max(axis=0))


def in_space(m, t, run, lines, q, per):
    """against for a run in space: over all directions along the front"""
    on, late, dt, sigma, rate, most = (t > 0.2) & (t < 1.15), (t > 0.8) & (t < 1.15), t[1] - t[0], [], [], []
    for a in AZIMUTHS[3]:
        wave = trapped(a)
        both = [field(i, wave.steepens(i, t, f)) for i, f in ((m, run), (lines, q[:, :, 1:]))]              # (y, z, t, depths)
        rate.append([np.mean((both[0] - both[1])[:, :, on]**2, axis=(0, 1, 2)), np.mean(both[1][:, :, on]**2, axis=(0, 1, 2))])
        sigma.append([(per * np.cumsum(v, axis=2) * dt).max(axis=(0, 1))[on].max(axis=0) for v in both])
        most.append([v.max(axis=(0, 1))[late].mean(axis=0) for v in both])
    rate, sigma, most = np.sum(rate, axis=0), np.array(sigma), np.sum(most, axis=0)
    row = lambda text, v, form='5.2f': print(f'  {text:62s}' + ' '.join(format(x, form) for x in v))         # noqa: E731
    row('gradient of the trapped waves: rms of run - theory over it', np.sqrt(rate[0] / rate[1]))
    for text, v in zip((f'largest sigma by the end of the record, for an rms of {AMP}: run', '   theory'), np.swapaxes(sigma, 0, 1)):
        row(text, v.max(axis=0))
        row('      in the direction (degrees from y)', np.array(AZIMUTHS[3])[v.argmax(axis=0)], '5d')
    row('their largest gradient over that of the theory, t = 0.8 to 1.15', most[0] / most[1])


def clock(name):
    """sigma of the trapped waves at the front, by the linear theory for the waves of a run in space as they start: per direction
    along the front the largest and the rms over the front, each in the direction where it is largest, and at t = 0.9 the rms in
    twelve directions. And of the waves that arrive, if they are fast ones"""
    _, sol, waves = F.waves_of(os.path.join(F.OUTDIR, name))
    lines, t, q, _ = behind(waves, sol, expect.TMAX)
    s = [field(lines, np.cumsum(trapped(a).steepens(lines, t, q[:, :, :1]), axis=1) * (t[1] - t[0]))[..., 0] for a in AZIMUTHS[3]]
    at = [int(np.argmin(np.abs(t - x))) for x in (0.3, 0.5, 0.6, 0.7, 0.9, 1.1, 1.2)]
    print(f'\n{name + ": sigma of the trapped waves at the front, at t =":68s}' + ' '.join(f'{t[i]:5.2f}' for i in at))
    for text, v in (('the largest over the front', [x.max(axis=(0, 1)) for x in s]), ('the rms over the front', [x.std(axis=(0, 1)) for x in s])):
        v = np.array(v)[:, at]
        print(f'  {text + ", in the direction where it is largest":66s}' + ' '.join(f'{x:5.2f}' for x in v.max(axis=0)))
        print(f'  {"      which is (degrees from y)":66s}' + ' '.join(f'{AZIMUTHS[3][i]:5d}' for i in v.argmax(axis=0)))
    some, v = range(0, len(AZIMUTHS[3]), 5), v[:, 4]            # v: the rms of above, at t = 0.9
    print(f'  the rms at t = 0.9 towards (degrees from y)  ' + ' '.join(f'{AZIMUTHS[3][i]:5d}' for i in some) + '\n' + 47 * ' ' + ' '.join(f'{v[i]:5.2f}' for i in some))
    if getattr(waves, 'family', ['fast'])[0] == 'fast':
        way = arriving(waves, sol, t[at], even(2500, 3)).max(axis=1)
        print(f'  {"of the waves that arrive, the largest over the front":66s}' + ' '.join(f'{x:5.2f}' for x in way))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--time', type=float, default=expect.TMAX)
    ap.add_argument('--workers', type=int, default=6)
    ap.add_argument('--run', nargs='+')
    ap.add_argument('--clock', nargs='+')
    args = ap.parse_args()
    if args.run or args.clock:
        for name in args.run or args.clock:
            (against if args.run else clock)(name)
    else:
        table(args.time, args.workers)


if __name__ == '__main__':
    main()
