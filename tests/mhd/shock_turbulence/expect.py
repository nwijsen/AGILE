"""What to expect of the runs with many waves, written down before they run
(expectations.txt, made by this script; the reasons are in README.md).

  phases      the rule by which the phases of the seven waves were chosen;
  seven       the ripple of the seven waves, line by line, with the steepening
              of the waves on their way in and of the trapped wave behind the
              front, against the linear theory for what arrives: ceiling.py of
              the pilot, whose model of two waves takes any number that run the
              same way. Without the front's own quadratic terms, which that
              model cannot carry for so many lines;
  alone       the same for each of the waves by itself;
  random      and for the first SAMPLE sets of random phases, chosen or not;
  turbulence  the waves of a _turb.txt: how far they steepen before the front,
              the linear ripple, and what the steepening of the trapped waves
              behind the front changes (Depth).

sigma is the share of its time to breaking that a wave has behind it. For many
waves it is the compressive gradient of all of them along a ray, each times the
rate at which it steepens, summed up over the way (steepening): where it is 1 a
wave breaks, and up to there the gradient has grown by 1/(1 - sigma).

    python expect.py TURB_TXT_RUNDIR > expectations.txt     # 10 minutes on 3 cores
"""

import math
import os
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import fronts as F
import make_runs as mp
from fronts import em, sw
import ceiling as c  # noqa: E402  (shock_wave_pilot, on the path by fronts)
import harmonics as h  # noqa: E402

TMAX = 1.2                      # the length of the runs
SEED, SETS, SMOOTH = 11, 4000, 0.72     # the rule for the phases, see phases()
SAMPLE = 12
NH = 40                         # harmonics of the base wave in the model of the trapped wave
WORKERS = 3


def shock():
    """The solution of the runs, from the par file of one of them"""
    with tempfile.TemporaryDirectory() as d:
        par = os.path.join(d, 'run.par')
        with open(par, 'w') as f:
            f.write(mp.par_text('weak'))
        return sw.ShockSolution(sw.read_par([par]))


def one_way(sol):
    """For waves along the direction of the seven: sigma per time, slope of the
    waveform and k = 1; and their largest age at the front"""
    k = mp.seven_waves()[0][0]
    n = k / np.linalg.norm(k)
    q = sol.upstream()
    v, dq = sw.eigenmode(q[0], q[4], q[5:8], sol.gamma, n, 'fast', 1)
    rate = 1e3 / h.breaking_time(q, sol.gamma, n, 1e-3 * dq, n @ q[1:4] + v)
    e = 1e-5
    turned = [sw.eigenmode(q[0], q[4], q[5:8], sol.gamma, [n[0] - s * n[1], n[1] + s * n[0], 0.0], 'fast', 1)[0] for s in (e, -e)]
    vgx = q[1] + v * n[0] - (turned[0] - turned[1]) / (2 * e) * n[1]
    return rate, sol.x_start / (vgx + sol.u2)


def sigma_of(phases, sol):
    """sigma of the seven waves with the phases (sets, 7) when the oldest reach the front"""
    k, a = mp.seven_waves()
    kn, (rate, age) = 2 * math.pi * np.linalg.norm(k, axis=1), one_way(sol)
    e = np.exp(1j * np.outer(np.arange(1024) / 1024 * 2 * math.pi, mp.LINES))
    return -rate * age * (e @ (1j * kn * a * np.exp(1j * np.atleast_2d(phases))).T).real.min(axis=0)


def draws():
    return np.random.default_rng(SEED).uniform(0, 2 * math.pi, (SETS, len(mp.LINES)))


def phases():
    """The phases (radians) of the seven waves: the first of SETS random sets
    for which the waves, whose sum is one steepening wave, are no closer to
    breaking when they reach the front than a single wave of amplitude 0.01 and
    wavelength 0.1 (SMOOTH). Its number, the phases, and sigma of all sets"""
    p = draws()
    s = sigma_of(p, shock())
    first = int(np.nonzero(s <= SMOOTH)[0][0])
    return first, p[first], s


def seven(phases, which=range(7)):
    """The model of the pilot for those of the seven waves with the phases
    (radians): lines, times, and k_y |zeta| over the rms of the seven with the
    trapped wave's steepening and by the linear theory for what arrives, (n, t)"""
    mp.PHASES = np.degrees(phases)
    with tempfile.TemporaryDirectory() as d:
        par = os.path.join(d, 'run.par')
        with open(par, 'w') as f:
            f.write(mp.par_text('seven', which))
        # one wave is harmonic 1 of itself
        lin = c.Linear(par, TMAX, cells=64, **(dict(per_period=60, grid=256, first=int(mp.LINES[which[0]])) if len(which) > 1
                                               else dict(per_period=30)))
    z = c.evolve(c.Front(lin, nq=1), own=False, nh=NH if len(which) > 1 else 20)[0]
    return ([int(mp.LINES[i]) for i in which], lin.t,
            *(np.array([m * lin.ky * v[m] for m in sorted(lin.start)]) * lin.amp / 0.01 for v in (z, lin.z)))


def share(t, slope, linear, span=F.SPAN):
    """The rms of the slopes (lines, t) over span over that of the linear ones; of the seven waves, then that of the four
    shortest together and of the three longest"""
    a, b = F.size(t, slope, span), F.size(t, linear, span)
    return [*(a / b), *(np.linalg.norm(a[i]) / np.linalg.norm(b[i]) for i in ((slice(3, 7), slice(0, 3)) if len(a) == 7 else ()))]


# ---------------------------------------------------------------------------
# turbulence
# ---------------------------------------------------------------------------

def steepening(waves, sol, ly, t, ny=192, directions=72):
    """sigma of the waves just ahead of the front, (t, y, directions): the
    compressive gradient of all of them, each times the rate at which a wave of
    its direction steepens, integrated along the ray of a fast wave of that
    direction from where it entered to the front"""
    q, u = sol.upstream(), sol.upstream()[1:4]
    angle = np.linspace(0, 2 * math.pi, 361)
    n = np.stack([np.cos(angle), np.sin(angle), 0 * angle], axis=1)
    speed, rate = np.zeros(361), np.zeros(361)
    for i in range(361):
        speed[i], dq = sw.eigenmode(q[0], q[4], q[5:8], sol.gamma, n[i], 'fast', 1)
        rate[i] = 1e3 / h.breaking_time(q, sol.gamma, n[i], 1e-3 * dq, n[i] @ u + speed[i])
    turn = np.gradient(speed, angle)
    turn[[0, -1]] = 0.5 * (turn[0] + turn[-1])
    ray = speed[:, None] * n + turn[:, None] * np.stack([-n[:, 1], n[:, 0], 0 * angle], axis=1)       # in the plasma
    ray = ray[:-1][::360 // directions]
    k = 2 * math.pi * waves.k
    kn, own = np.linalg.norm(k, axis=1), waves.omega - k @ u
    grow = np.interp(np.arctan2(k[:, 1], k[:, 0]) % (2 * math.pi), angle, rate)
    late, along = k @ ray.T - own[:, None], np.exp(1j * np.outer(np.arange(ny) / ny * ly, k[:, 1]))
    out = np.zeros((len(t), ny, len(ray)))
    for i, v in enumerate(t):
        x = sol.shock_position(v)
        age = np.minimum(v, x / (u[0] + ray[:, 0]))
        with np.errstate(all='ignore'):
            since = np.where(np.abs(late * age) < 1e-6, age, (1 - np.exp(-1j * late * age)) / (1j * late))
        a = -1j * grow * kn * waves.amp * np.exp(1j * (np.radians(waves.phase) + k[:, 0] * x - waves.omega * v))
        out[i] = (along @ (a[:, None] * since)).real
    return out


class Depth(c.Front):
    """The pilot's model of the trapped wave behind the front (ceiling.evolve)
    for any inflow: the trapped wave that runs along the front in the direction
    d (1 or -1), whose linear field, on the lines 1 to nm, is that of all waves
    of the inflow, at the amplitude amp"""

    def __init__(self, waves, sol, ly, nm, d, amp, steps=200, grid=256):
        angle = math.radians(sw.critical_angle({'usr_list': mp.SHOCK, 'mhd_list': {'mhd_gamma': mp.GAMMA}}, 0 if d > 0 else 180))
        ky = 1 / ly
        with tempfile.TemporaryDirectory() as folder:
            par = os.path.join(folder, 'run.par')
            text = mp.par_text('weak').split('   turb_nmodes')
            one = dict(wave_mode='fast', wave_amp=amp, wave_phase=0.0, wave_k=[ky / math.tan(angle), d * ky, 0.0])
            with open(par, 'w') as f:
                f.write(text[0] + ''.join(f'   {k:<12s} = {mp.value(v)}\n' for k, v in one.items()) + ' /' + text[1].split('\n /', 1)[1])
            lin = c.Linear(par, TMAX, cells=64, steepens=False, per_period=steps, grid=grid)
        super().__init__(lin, nq=1)
        t, scale = lin.t, float(np.sqrt(np.sum(waves.amp**2) / 2))
        fine = np.arange(int(1.25 * TMAX / 0.00125)) * 0.00125          # the transform's own times
        spec = em.Spectrum(fine, 1500.0)
        lin.th, lin.A, z = [], [0 * t] * nm, [0j * t]
        for m in range(1, nm + 1):
            line, turn = F.Line(waves, sol, m, ly), np.exp(1j * m * lin.inter.omega_n * t)
            if not len(line.kx):
                lin.th.append(None)
                z.append(0j * t)
                continue
            if d < 0:
                line.dq, line.om = line.dq.conj(), -line.om
            th = F.Theory(sol, d * 2 * math.pi * m * ky, spec)
            q = (1j / (spec.om[:, None] - line.om)) @ line.dq
            kx, field, zeta = th.resp.solve(spec.om, th.resp.rows(q @ th.resp.j1.T, q[:, 5]))
            w = np.einsum('fmx,fm->fx', np.exp(1j * kx[:, :, None] * lin.x), field @ lin.L)
            w, zeta = (em.resample(fine, spec.back(v), np.maximum(t, 1e-9)) for v in (w, zeta))
            lin.th.append([w * (turn[:, None] * amp / scale)])
            z.append(zeta * turn / scale)
        lin.z = np.array(z)
        self.turn_back = np.exp(-1j * np.outer(np.arange(NH + 1), lin.inter.omega_n * t))

    def field(self, th, xn):
        return th[0]

    def sigma(self):
        """The largest sigma of the trapped wave by the times t, over the phase and the depth"""
        lin = self.lin
        w = np.array([v[0] if v else np.zeros((len(lin.t), len(lin.x)), dtype=complex) for v in lin.th]) / lin.amp
        n = np.arange(1, len(w) + 1)
        total = np.cumsum(w, axis=1) * (lin.t[1] - lin.t[0]) / lin.unit
        e = np.exp(1j * np.outer(np.arange(128) / 128 * 2 * math.pi, n))
        near = lin.x < 0.3
        # w is over the carrier of the frame that moves with the critical wave: its phase is theta + n k_c x
        return np.maximum.accumulate(np.array([(e @ (-1j * n[:, None] * total[:, i][:, near])).real.max() for i in range(len(lin.t))]))

    def change(self):
        """What the steepening of the trapped wave adds to the ripple per amp, (NH + 1, t)"""
        z = c.evolve(self, own=False, nh=NH)[0]
        z[:len(self.lin.z)] -= self.lin.z
        return z * self.turn_back


def one_side(args):
    """Of the waves of rundir at turb_amp = 0.01, for the direction d along the front: the times, the largest sigma of the
    trapped wave, and the ripple (lines from 0, t) per rms amplitude, the linear one and what the steepening adds"""
    rundir, d = args
    par, _, waves = F.waves_of(rundir)
    ly = float(par['meshlist']['xprobmax2'])
    front = Depth(waves, shock(), ly, int(mp.LINES[-1]), d, 0.01)
    linear, more = front.lin.z * front.turn_back[:mp.LINES[-1] + 1], front.change()[:mp.LINES[-1] + 1]
    return front.lin.t, front.sigma(), *((v if d > 0 else v.conj()) for v in (linear, more))


def values(v, form='6.3f'):
    return ' '.join(format(x, form) for x in v)


def turbulence(rundir, pool):
    (par, _, waves), sol = F.waves_of(rundir), shock()
    ly, u = float(par['meshlist']['xprobmax2']), waves.params
    t = np.arange(0.05, TMAX + 1e-9, 0.0125)
    s = steepening(waves, sol, ly, t) * 0.01 / math.sqrt(np.sum(waves.amp**2) / 2)
    top, (i, j, k) = s.max(axis=(1, 2)), np.unravel_index(np.argmax(s), s.shape)
    print(f"""
TURBULENCE: {len(waves)} fast waves, turb_seed = {u['turb_seed']}, |k|/2 pi from {u['turb_kmin']:.4f} to {u['turb_kmax']:.4f}, spectrum
|k|^{u['turb_slope']:.4f}; the numbers are for turb_amp = 0.01 (run strong), and sigma is 100 times smaller for run weak

Largest sigma of the waves as they reach the front: {s.max():.2f}, at t = {t[i]:.2f}, in the direction {360 * k // s.shape[2]} degrees from the
normal: the gradient grows by {1 / (1 - s.max()):.1f} there. The first wave would break before the front at turb_amp = {0.01 / s.max():.4f}.
  by t =  """ + ' '.join(f'{v:5.1f}' for v in (0.2, 0.4, 0.6, 0.8, 1.0, 1.2)) + '\n          '
          + values([top[t <= v + 1e-9].max() for v in (0.2, 0.4, 0.6, 0.8, 1.0, 1.2)], '5.2f'))
    (t1, up, z1, more1), (t2, down, z2, more2) = pool.map(one_side, [(rundir, 1), (rundir, -1)])
    z2, more2 = (np.array([np.interp(t1, t2, v.real) + 1j * np.interp(t1, t2, v.imag) for v in w]) for w in (z2, more2))
    print(f"""
Largest sigma of the waves trapped behind the front by t = 1.2: {up[-1]:.2f} for those that run along +y, {down[-1]:.2f} along -y
(over 0 to 0.3 behind the front). At 1 they would break and the ripple would stop following the linear theory.

The ripple, rms over t = {F.SPAN[0]} to {F.SPAN[1]} of k_y |zeta| over turb_amp:
  line k_y L/2 pi                      """ + values(range(1, 9), '6d'))
    ky = 2 * math.pi * np.arange(1, 9) / ly
    lin, all_ = F.size(t1, z1[1:]), F.size(t1, (z1 + more1 + more2)[1:])
    print('  linear theory, waves as they start   ' + values(ky * lin))
    print('  with the trapped waves steepening    ' + values(ky * all_))
    print('  share: the second over the first     ' + values(all_ / lin))
    print('  rms of the difference over the first ' + values(F.size(t1, (more1 + more2)[1:]) / lin))
    print(f'  (the linear ripple by the two halves of the model agrees to {np.abs(z1 - z2)[1:].max() / np.abs(z1).max():.0e})')


def one_set(args):
    p, which = args
    lines, t, a, b = seven(p, which)
    return lines, t, a, b


def main():
    rundir = sys.argv[1]
    sha = lambda f: subprocess.run(['git', 'hash-object', f], capture_output=True, text=True, cwd=mp.HERE).stdout.strip()       # noqa: E731
    print(f"""Expectations for the runs with many waves in front of the shock (README.md), made before the runs:
{time.strftime('%Y-%m-%d %H:%M')}, by expect.py (git blob {sha('expect.py')}), make_runs.py ({sha('make_runs.py')})

theta_Bn = 45, M_A = 3, 2D, 64 cells per 0.1, y extent L = {mp.L}, the front from x = 1.9 to 0.19 at t = 1.2.""")
    first, p, s = phases()
    sol = shock()
    rate, age = one_way(sol)
    k, a = mp.seven_waves()
    print(f"""
SEVEN WAVES, all along k at {mp.critical():.3f} degrees from the normal, the critical angle for +y, k_y = m/L

  line m             """ + values(mp.LINES, '9d') + '\n  amplitude          ' + values(a, '9.6f') + '\n  phase (degrees)    ' + values(np.degrees(p), '9.4f') + f"""

THE PHASES WERE CHOSEN. The seven waves run the same way at the same speed, so their sum is one wave that steepens as a whole,
and for random phases it often breaks before it reaches the shock. The rule: of {SETS} random sets (numpy default_rng({SEED}),
uniform) the first whose sigma at the front is at most {SMOOTH}, that of a single wave of amplitude 0.01 and wavelength 0.1
({rate * age * 0.01 * 20 * math.pi:.3f}), the strong wave of the pilot. That is set {first}, sigma {s[first]:.3f}. No ripple entered the choice.
Of all sets {np.mean(s <= SMOOTH):.1%} pass; sigma has the median {np.median(s):.2f}, 5 to 95% {np.percentile(s, 5):.2f} to {np.percentile(s, 95):.2f}, and {np.mean(s > 1):.0%} break before the front.""", flush=True)
    d = draws()
    with ProcessPoolExecutor(WORKERS) as pool:
        chosen = pool.submit(one_set, (p, range(7)))
        alone = [pool.submit(one_set, (p, [i])) for i in range(7)]
        random = [pool.submit(one_set, (d[i], range(7))) for i in range(SAMPLE)]
        smooth = [pool.submit(one_set, (d[i], range(7))) for i in np.nonzero(s <= SMOOTH)[0][1:SAMPLE + 1]]
        lines, t, x, y = chosen.result()
        one = [q.result() for q in alone]
        print(f"""
The ripple, rms over t = {F.SPAN[0]} to {F.SPAN[1]} of k_y |zeta| over the rms amplitude 0.01:
  line m                               """ + values(lines, '6d') + '    5-8    2-4')
        print('  linear theory for what arrives       ' + values(F.size(t, y)))
        print('  with the trapped wave steepening     ' + values(F.size(t, x)))
        show = lambda name, r: print(f'  {name:37s}' + values(r))                                                          # noqa: E731
        show('share: the second over the first', share(t, x, y))
        for w in F.WINDOWS:
            show(f'   t = {w[0]} to {w[1]}', share(t, x, y, w))
        single = np.array([share(*q[1:])[0] for q in one])
        print('  share of each wave by itself         ' + values(single))
        for name, sets in ((f'the first {SAMPLE} random sets', random), (f'the next {SAMPLE} sets that pass the rule', smooth)):
            r = np.array([share(*q.result()[1:]) for q in sets])
            print(f'\n  Other phases, {name}: the share')
            for what, f in (('median', np.median), ('lowest', np.min), ('highest', np.max)):
                print(f'  {what:37s}' + values(f(r, axis=0)))
        print('  (the model carries waves on that broke before the front with the damping of the scheme)')
        n = len(lines) - 1
        t, x, y = one[n][1:]
        print(f"""
THE CONTROL, line {lines[n]} by itself with the same amplitude and phase: sigma {rate * age * a[n] * 2 * math.pi * np.linalg.norm(k[n]):.2f} at the front, k_y |zeta| over
the rms of the seven {F.size(t, x)[0]:.3f}, linear {F.size(t, y)[0]:.3f}, share {single[n]:.3f}; among the seven {share(*chosen.result()[1:])[n]:.3f}""", flush=True)
        turbulence(rundir, pool)


if __name__ == '__main__':
    main()
