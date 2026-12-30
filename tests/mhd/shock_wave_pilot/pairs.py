"""Two fast waves at once, each at the critical angle of its direction along
the M_A = 3 shock (README.md, "Two waves at once"; make_pars.PAIRS): does a
strong one, eps = 0.01, limit the ripple of a weak one, 0.001?

Of each wave, from the record of the front (Fronts):

  slope    k_t |zeta| over the wave's own eps, zeta the component of the
           front's displacement at its k_t = (k_y, k_z): a running mean over
           two periods of the wave;
  arrives  what of the wave reaches the front, over what it starts with. A
           strong wave takes some of a weak one that runs with it on their way
           in;
  linear   the slope of the linear theory (shock_waves.SwitchOn) for what
           arrives, with the scheme's damping of the waves behind the front;
  share    slope over linear, both as means over SPAN.

The predictions and the rule by which the runs are read (READING) are frozen
before the runs (predict_pairs.py: OUTDIR/pairs_predictions.txt and .json).
With run d comes its weak wave alone (LONE), which has no prediction there.

    python pairs.py [RUN ...]    # the runs against them, all that there are by default: OUTDIR/pairs.txt, pairs.png
    python pairs.py --flat RUN   # run e against the long wave alone (ALONE): do the shocklets stay two-dimensional?
"""
import argparse
import copy
import json
import math
import os
from types import SimpleNamespace

import numpy as np

import ceiling as c
import harmonics as h
from ceiling import OUTDIR, sw
from emission import Record, resample
from make_wice import mp

SPAN = 0.6, 1.1                         # the times that the rule averages over
LIMITED = {'a': 0.55, 'b': 0.85}        # the weak wave is limited if its share is below this times its share in c
FREE = 0.85                             # and not limited, in d and e, if its share is above this
KEPT = 0.10                             # the strong wave keeps its ceiling if its mean slope is within this of the model's
FLAT = 0.05, 0.10, 0.10                 # run e: the most that the strong wave's slope and its second harmonic may differ from
                                        # those of the wave alone, and its sidebands along z over it
CONTROL = {'a': ('c', 1), 'b': ('c', 0)}                # the weak wave of a and b, beside another weak one: run and wave
ALONE = mp.name_of(mp.KNOWN)            # the long strong wave alone
LONE = mp.name_of(mp.LONE)              # the weak wave of d alone
PRED = os.path.join(OUTDIR, 'pairs_predictions.json')
READING = f"""
HOW THE RUNS ARE READ, fixed before them

Of each wave, from the record of the front (pairs.Fronts): its slope k_t |zeta| over its own eps, zeta the component of the
front's displacement at the wave's (k_y, k_z), as a running mean over two periods; what of the wave arrives at the front;
and its share, the mean of the slope over t = {SPAN[0]} to {SPAN[1]} over that of the linear theory for what arrives, with the scheme's
damping of the waves behind the front. A strong wave takes part of a weak one that runs with it on their way in, and at 64
cells the scheme damps the shorter waves behind the front: the share leaves both out.

  A        the strong long wave limits the weak short one if its share is below {LIMITED['a']} of its share in C;
  B        the strong short wave limits the weak long one if its share is below {LIMITED['b']} of its share in C;
  D, E     the strong wave does not limit a weak one of another direction if its share is above {FREE};
  strong   it keeps its own ceiling if the mean of its slope over the same times is within {100 * KEPT:.0f}% of the model's.

A run whose C has not been run at its resolution is held against a share of 1 there. Run E shows whether the shocklets stay
two-dimensional: they do if the strong wave's slope and second harmonic are within {100 * FLAT[0]:.0f} and {100 * FLAT[1]:.0f}% of those of the same wave
alone ({mp.name_of(mp.KNOWN)}) and its sidebands along z, the front's components at the sums and differences with the
sideways wave, stay below {FLAT[2]} of it (means over the same times).

    python pairs.py [RUN ...], python pairs.py --flat RUN
"""
MIXES = (1, 0), (0, 1), (2, 0), (0, 2), (1, 1), (1, -1)      # what of the two waves the record has
HANN = np.hanning(19)[1:-1] / np.hanning(19)[1:-1].sum()


def mean(t, v, span=SPAN):
    m = (t >= span[0] - 1e-9) & (t <= span[1] + 1e-9)
    return float(np.mean(v[m]))


class Fronts:
    """The front of a run with two waves, from its record: at the times t, per wave (0, 1) its complex displacement z over
    wave_amp, its slope, and what of the wave arrives, a. mixed: {combination of the waves (MIXES): its displacement}.
    Of a run with more waves (wice6): its first and the given second one, from its record if that has been read"""

    def __init__(self, rundir, second=1, record=None):
        par = sw.read_par([os.path.join(rundir, 'run.par')])
        rec = record or Record(rundir)
        sol, dt = rec.sol, float(par['usr_list']['front_dt'])
        self.name, self.sol, self.cells, self.record = rec.name, sol, round(0.1 / rec.dx), rec
        self.waves = [sw.IncidentWave(sol, par, n) for n in (0, second)]
        self.inter = [sw.Interaction(sol, w) for w in self.waves]
        self.period = [2 * math.pi / abs(i.omega_n) for i in self.inter]
        end, band = int(rec.t[-1] / dt + 1e-6) + 1, 4 * max(abs(i.omega_n) for i in self.inter)
        box = np.array([par['meshlist'][f'xprobmax{d}'] for d in (2, 3)]) / (2 * math.pi)
        z, jump, self.a = {}, {}, [None, None]
        for mix in MIXES:
            both = SimpleNamespace(dq=[1.0], **{k: sum(m * getattr(w, k) for m, w in zip(mix, self.waves))
                                                for k in ('kvec', 'omega', 'phi0')})
            om = sum(m * i.omega_n for m, i in zip(mix, self.inter))
            r = copy.copy(rec)
            r.kt = both.kvec[1:]
            r.q = [rec.q[0], rec.component(r.kt)]
            c.go_on(r, om)
            t = np.arange(int(r.t[-1] / dt + 1e-6) + 1) * dt
            a, share = r.incident(both)
            zeta, rho = c.displacement(r, t, 1, share, band)
            a = resample(r.t, a, t)
            if sum(map(abs, mix)) == 1:
                self.a[mix[1]] = a[:end] / self.waves[mix[1]].dq[0]
            up = a * np.exp(1j * (both.phi0 + both.kvec[0] * sol.x_start - om * t))
            key = np.round(r.kt * box).astype(int)              # in wavelengths of the box
            for sign, of in ((1, lambda v: v), (-1, np.conj)):
                z[tuple(sign * key)], jump[tuple(sign * key)] = of(zeta), of((rho - up) / (sol.rho2 - sol.rho1))
            if mix == (1, 0):
                self.first = tuple(key)
            elif mix == (0, 1):
                self.second = tuple(key)
            self.t = t[:end]
        # the displaced front adds the product of its displacement and the jump of the waves' density to the mass deficit
        def corrected(key):
            rest = [(k, (key[0] - k[0], key[1] - k[1])) for k in z]
            return (z[key] - 0.5 * sum(z[a] * jump[b] for a, b in rest if b in jump))[:end]
        self.z = [corrected(k) / w.amp for k, w in zip((self.first, self.second), self.waves)]
        self.mixed = {}
        for mix in MIXES:
            key = tuple(int(mix[0] * a + mix[1] * b) for a, b in zip(self.first, self.second))
            self.mixed[mix] = corrected(key) / self.waves[0].amp
        self.double = corrected(tuple(2 * v for v in self.first)) / self.waves[0].amp
        self.slope = [self.smooth(np.abs(v) * np.linalg.norm(i.kt), n) for n, (v, i) in enumerate(zip(self.z, self.inter))]

    def smooth(self, v, n):
        return c.smooth(self.t, v, 2 * self.period[n])

    def linear(self, n, damped=True):
        """The slope of the linear theory for what arrives of the wave n"""
        a = np.convolve(np.pad(self.a[n], len(HANN) // 2, mode='edge'), HANN, 'valid')        # without the cells' noise
        z = linear(self.inter[n], self.t, a, c.damping(self.inter[n], self.cells) if damped else 0.0)
        return self.smooth(np.abs(z) * np.linalg.norm(self.inter[n].kt), n)

    def share(self, n):
        return mean(self.t, self.slope[n]) / mean(self.t, self.linear(n))


def lone(name=LONE):
    """A run with one wave: t, the wave's slope, what of it arrives and the slope of the linear theory for that"""
    rundir = os.path.join(OUTDIR, name)
    rec, r = Record(rundir), c.read(rundir)
    inter, t = sw.Interaction(rec.sol, sw.IncidentWave(rec.sol, rec.par)), r['t']
    a = resample(rec.t, rec.incident(inter.wave)[0], t)
    z = linear(inter, t, np.convolve(np.pad(a, len(HANN) // 2, mode='edge'), HANN, 'valid'), c.damping(inter, 64))
    return dict(t=t, slope=r['slope'], arrives=np.abs(a),
                linear=c.smooth(t, np.abs(z) * np.linalg.norm(inter.kt), 4 * math.pi / abs(inter.omega_n)))


def linear(inter, t, a, nu):
    """The displacement over wave_amp of the linear theory for an incident wave that arrives with a(t), the waves behind the
    front damped at nu"""
    late = slice(None, None, max(1, round(0.01 / (t[1] - t[0]))))
    th = sw.SwitchOn(inter, t[-1], span=30.0, nu=nu)
    return h.driven(th, t[late], a[late]).ripple(np.maximum(t, 1e-9)) / inter.wave.amp


# ---------------------------------------------------------------------------
# the model
# ---------------------------------------------------------------------------

NH = 48                                 # harmonics of the base wave in the model


def together(par):
    """Do the waves of the par file run the same way along the front?"""
    try:
        c.harmonics_of(sw.read_par([par])['usr_list'])
    except ValueError:
        return False
    return True


def model(par, cells, nq=4, nh=NH):
    """The slopes of a run with two waves before it is run: {'t': times, 0: {...}, 1: {...}} with, per wave, arrives, linear
    (for that), breaking (ceiling.py's model of the trapped wave) and both (with the front's own terms). Waves that run the
    same way are harmonics of one base wave there. If they do not, each is alone; the weak one then follows linear"""
    tmax, out = float(sw.read_par([par])['stoplist']['time_max']), {}
    same = together(par)
    for lin in ([c.Linear(par, tmax, cells)] if same else [c.Linear(par, tmax, cells, only=0)]):
        front, z = c.Front(lin, nq), {}
        for key, own in (('breaking', False), ('both', True)):
            z[key] = c.evolve(front, own, nh=nh if same else 20)[0]
        out['t'] = lin.t
        for n, (m, amp) in enumerate(lin.start.items()):
            out[n] = {k: lin.slope(v[m], m) / abs(amp) for k, v in z.items()} | {'arrives': np.abs(lin.A[m - 1] / amp)}
            out[n]['linear'] = weak(par, n, cells, lin.t, lin.A[m - 1] / amp)[0]
    if not same:
        out[1] = dict(zip(('linear', 'arrives'), weak(par, 1, cells, out['t'])))
    return out


def weak(par, n, cells, t, a=None):
    """The linear theory for the wave n of a par file and what of it arrives, a: by default what its own steepening and the
    scheme's damping leave of it"""
    sol, wave, inter = sw.from_files([par], n=n)
    if a is None:
        lam = 2 * math.pi / np.linalg.norm(wave.kvec)
        age = h.age(inter, np.array([sol.shock_position(v) for v in t]) - 0.25 * lam, t)
        a = c.ringing.plane_wave(age, h.breaking_time(sol.upstream(), sol.gamma, wave.kvec, wave.dq, wave.omega),
                                 c.damping_in(lam, cells), 1)[0]
    z = linear(inter, t, a, c.damping(inter, cells))
    return c.smooth(t, np.abs(z) * np.linalg.norm(inter.kt), 4 * math.pi / abs(inter.omega_n)), np.abs(a)


def switch_on(par, n, t):
    """The linear theory for the wave n of a par file as it starts, without the scheme's damping: the theory itself"""
    sol, wave, inter = sw.from_files([par], n=n)
    z = linear(inter, t, np.ones(len(t)), 0.0)
    return c.smooth(t, np.abs(z) * np.linalg.norm(inter.kt), 4 * math.pi / abs(inter.omega_n))


# ---------------------------------------------------------------------------
# the runs against the predictions
# ---------------------------------------------------------------------------

def letter(name):
    return name.split('_pair_')[1][0]


def waves_of(name):
    """What the waves of a run are called: long 0.01, short 0.001"""
    return [f'{n} {e:g}' for n, e in mp.PAIRS[letter(name)]]


def runs_there():
    """The runs with two waves that have a record in OUTDIR, but for the parts of the GPU test"""
    return sorted(n for n in os.listdir(OUTDIR) if '_pair_' in n and '_t01' not in n and 'test' not in n
                  and os.path.exists(os.path.join(OUTDIR, n, f'{n}_front.dat')))


class Pred:
    """The frozen predictions of one run: the model's arrays per wave, and their means and shares"""

    def __init__(self, name):
        with open(PRED) as f:
            every = json.load(f)['runs']
        if name not in every:
            raise SystemExit(f'{PRED} has no prediction for {name}')
        r = every[name]
        self.t, self.cells = np.array(r['t']), r['cells']
        self.waves = [{k: np.array(v) if isinstance(v, list) else v for k, v in w.items()} for w in r['waves']]

    def at(self, n, key, t):
        return np.interp(t, self.t, self.waves[n][key])


def verdict(f, pred, control=None):
    """(line, rule kept) for each wave of the run f, by READING"""
    key, out = letter(f.name), []
    for n in (0, 1):
        strong = f.waves[n].amp > 5e-3
        if strong:
            m, want = mean(f.t, f.slope[n]), pred.waves[n]['mean']['breaking']
            ok = abs(m / want - 1) <= KEPT
            out.append((f'keeps its ceiling: {m:.2f} against {want:.2f}' if ok
                        else f'does not keep its ceiling: {m:.2f} against {want:.2f}', ok))
        elif key in LIMITED:
            run, wave = CONTROL[key]
            other = control[wave] if control else 1.0
            ratio = f.share(n) / other
            ok = ratio < LIMITED[key]
            out.append((f"{'limited' if ok else 'not limited'}: its share is {ratio:.2f} of that in C"
                        + ('' if control else ', taken as 1') + f' (below {LIMITED[key]})', ok))
        elif key in 'de':
            ok = f.share(n) > FREE
            out.append((f"{'not limited' if ok else 'limited'}: its share is {f.share(n):.2f} (above {FREE})", ok))
        else:
            out.append(('the control', True))
    return out


def report(names):
    """(lines, fronts, predictions, the weak wave of d alone) of the runs against the frozen predictions"""
    fronts = {n: Fronts(os.path.join(OUTDIR, n)) for n in names}
    preds = {n: Pred(n) for n in names}
    shares = {letter(n): {i: f.share(i) for i in (0, 1)} for n, f in fronts.items() if letter(n) == 'c'}
    out = ['Two fast waves at once, each at its critical angle, theta_Bn = 45, M_A = 3 (pairs.py), against the predictions',
           'frozen before the runs (pairs_predictions.txt). Slopes k_t |zeta| over the own eps, running means over two periods;',
           f'means over t = {SPAN[0]:g} to {SPAN[1]:g}. The linear theory is that for what arrives, with the scheme\'s damping.', '',
           f'   {"run":<17s} {"wave":<14s} {"arrives":<13s} {"mean slope":<37s} {"share":<13s} by the rule',
           f'   {"":<17s} {"":<14s} {"run":<6s} {"model":<6s} {"run":<6s} {"linear":<7s} {"trapped wave":<13s} {"own terms":<9s} '
           f'{"run":<6s} {"model":<6s}']
    for n, f in fronts.items():
        for i, (line, _) in enumerate(verdict(f, preds[n], shares.get('c') if f.cells == 64 else None)):
            w, pr = preds[n].waves[i], preds[n]
            m = {k: w['mean'].get(k) for k in ('linear', 'breaking', 'both')}
            arrives = mean(f.t, np.abs(f.a[i]))
            out.append(f'   {n if i == 0 else "":<17s} {waves_of(n)[i]:<14s} {arrives:<6.2f} {w["mean"]["arrives"]:<6.2f} '
                       f'{mean(f.t, f.slope[i]):<6.2f} {mean(f.t, f.linear(i)):<7.2f} '
                       + ''.join(f'{m[k]:<{n}.2f} ' if m[k] is not None else f'{"-":<{n}s} ' for k, n in (('breaking', 13), ('both', 9)))
                       + f'{f.share(i):<6.2f} {w["share"]:<6.2f} {line}')
    one = lone() if any(letter(n) == 'd' for n in names) and os.path.exists(os.path.join(OUTDIR, LONE, f'{LONE}_front.dat')) else None
    if one:
        m = {k: mean(one['t'], one[k]) for k in ('arrives', 'slope', 'linear')}
        out += ['', f'The weak wave of d alone ({LONE}): {m["arrives"]:.2f} arrives, mean slope {m["slope"]:.2f}, linear theory '
                f'{m["linear"]:.2f}, share {m["slope"] / m["linear"]:.2f}']
    out += ['', 'In time:', '']
    times = [v for v in np.arange(0.2, 1.11, 0.1)]
    out.append(f'   {"t":<46s}' + ''.join(f'{v:7.2f}' for v in times))
    for n, f in fronts.items():
        for i in (0, 1):
            pr = preds[n]
            out.append(f'   {n}, {waves_of(n)[i]:<{44 - len(n)}s}' + ''.join(f'{v:7.2f}' for v in np.interp(times, f.t, f.slope[i])))
            for k, label in (('linear', 'linear theory'), ('breaking', 'the trapped wave breaks'),
                             ('both', "and the front's own steepening")):
                if k in pr.waves[i]:
                    out.append(f'      {label:<43s}' + ''.join(f'{v:7.2f}' for v in pr.at(i, k, times)))
    if one:
        out.append(f'   {LONE:<46s}' + ''.join(f'{v:7.2f}' for v in np.interp(times, one['t'], one['slope'])))
        out.append(f'      {"linear theory":<43s}' + ''.join(f'{v:7.2f}' for v in np.interp(times, one['t'], one['linear'])))
    return out, fronts, preds, one


def flat(name, ref=ALONE):
    """Run e against the long wave alone: does the strong wave's front stay two-dimensional along z?"""
    f, r = Fronts(os.path.join(OUTDIR, name)), c.read(os.path.join(OUTDIR, ref))
    t = f.t
    slope = f.slope[0] / np.interp(t, r['t'], r['slope'])
    second = f.smooth(2 * np.abs(f.double) / np.maximum(np.abs(f.z[0]), 1e-12), 0) / np.interp(t, r['t'], r['second'])
    side = f.smooth(np.maximum(*(np.abs(f.mixed[k]) for k in ((1, 1), (1, -1)))) / np.maximum(np.abs(f.z[0]), 1e-12), 0)
    m = [mean(t, slope), mean(t, second), mean(t, side)]
    ok = abs(m[0] - 1) <= FLAT[0] and abs(m[1] - 1) <= FLAT[1] and m[2] < FLAT[2]
    times = [v for v in np.arange(0.2, 1.11, 0.1)]
    row = lambda label, v: f'   {label:<46s}' + ''.join(f'{x:7.2f}' for x in np.interp(times, t, v))    # noqa: E731
    return [f'{name}: the strong wave of a front with a sideways one, against the same wave alone ({ref})', '',
            f'   {"t":<46s}' + ''.join(f'{v:7.2f}' for v in times),
            row('its slope over that of the wave alone', slope), row('its second harmonic over that of the wave alone', second),
            row('its sidebands along z over it', side), '',
            f'   means over t = {SPAN[0]:g} to {SPAN[1]:g}: {m[0]:.3f}, {m[1]:.3f} and {m[2]:.3f}. By the rule the shocklets '
            + ('stay two-dimensional' if ok else 'do not stay two-dimensional')]


def apart(heights, gap):
    """The heights of labels moved apart to at least gap, in their order and around their mean"""
    order = np.argsort(heights)
    y = np.array(heights, dtype=float)[order]
    low = np.maximum.accumulate(y - gap * np.arange(len(y))) + gap * np.arange(len(y))
    out = np.empty(len(y))
    out[order] = low - np.mean(low - y)
    return out


def figure(fronts, preds, one, path):
    """The weak wave's slope against time in A, C and D, with the linear theory for what arrives, the model, and in D the
    same wave alone (one, if it has been run)"""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    ink, ink2, grid = h.INK, h.INK2, h.GRID
    panels = [n for k in 'acd' for n in fronts if letter(n) == k and fronts[n].cells == 64]
    titles = {'a': 'A: a strong wave runs with it', 'c': 'C, the control: another weak one runs with it',
              'd': 'D: a strong wave runs the other way'}
    colour, light, model, top = '#257de0', '#84b9f3', "model, with and without the front's own steepening", 5.0
    fig, axes = plt.subplots(1, len(panels), figsize=(4.3 * len(panels), 4.0), sharey=True, squeeze=False)
    for ax, n in zip(axes[0], panels):
        f, pr, key = fronts[n], preds[n], letter(n)
        i = 1
        t = f.t[(f.t >= 0.05) & (f.t <= SPAN[1] + 1e-9)]                   # the running mean needs a period on each side
        lin, run = f.linear(i), f.slope[i]
        ax.plot(t, np.interp(t, f.t, lin), color=ink, lw=1.5, ls=(0, (6, 4)), label='linear theory for what arrives')
        if 'breaking' in pr.waves[i]:
            lo, hi = (pr.at(i, k, t) for k in ('both', 'breaking'))
            ax.fill_between(t, lo, hi, color=ink2, alpha=0.22, lw=0, label=model)
            for v in (lo, hi):
                ax.plot(t, v, color=ink2, lw=0.6, alpha=0.6)
        if key == 'd' and one:
            ax.plot(t, np.interp(t, one['t'], one['slope']), color=light, lw=1.5, label='the weak wave alone, run')
        ax.plot(t, np.interp(t, f.t, run), color=colour, lw=2, solid_capstyle='round', label='run')
        ax.axvspan(*SPAN, color=ink2, alpha=0.06, lw=0, label='the times of the means')
        ax.set_title(titles[key], loc='left', fontsize=10, color=ink)
        ax.set_xlabel('t', color=ink, fontsize=9.5)
        ax.set_xlim(0, f.t[-1])
        ax.set_xticks(np.arange(0, 1.21, 0.2))
        ax.grid(color=grid, lw=0.8)
        ax.set_axisbelow(True)
        for side in ('top', 'right'):
            ax.spines[side].set_visible(False)
        for side in ('left', 'bottom'):
            ax.spines[side].set_color(grid)
        ax.tick_params(colors=ink2, labelsize=8.5)
        ends = {'linear theory': np.interp(t[-1], f.t, lin), 'run': np.interp(t[-1], f.t, run)}
        if key == 'd' and one:
            ends['alone'] = np.interp(t[-1], one['t'], one['slope'])
        for label, v in zip(ends, apart(list(ends.values()), 0.05 * top)):
            ax.annotate(label, (t[-1], v), xytext=(4, 0), textcoords='offset points', va='center', ha='left', fontsize=8.5,
                        color=ink, annotation_clip=False)
    axes[0, 0].set_ylabel('slope of the weak wave, k|ζ| / ε', color=ink, fontsize=9.5)
    axes[0, 0].set_ylim(0, top)
    handles, labels = {}, []
    for ax in axes[0]:
        for hd, lb in zip(*ax.get_legend_handles_labels()):
            handles.setdefault(lb, hd)
    order = ['run', 'the weak wave alone, run', 'linear theory for what arrives', model, 'the times of the means']
    fig.legend([handles[k] for k in order if k in handles], [k for k in order if k in handles], loc='upper left',
               bbox_to_anchor=(0.05, 0.93), ncol=5, frameon=False, fontsize=9, labelcolor=ink)
    fig.suptitle('The ripple of a weak critical wave (ε = 0.001) under a strong one (ε = 0.01)', x=0.01, ha='left',
                 fontsize=11.5, color=ink)
    fig.tight_layout(rect=(0, 0, 0.97, 0.88), w_pad=2.5)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('runs', nargs='*', help='runs in OUTDIR (default: all with two waves that are there)')
    ap.add_argument('--flat', metavar='RUN', help='run e against the long wave alone')
    args = ap.parse_args()
    if args.flat:
        print('\n'.join(flat(args.flat)))
        return
    names = args.runs or runs_there()
    if not names:
        raise SystemExit(f'no run with two waves in {OUTDIR}')
    out, fronts, preds, one = report(names)
    if not args.runs:
        with open(os.path.join(OUTDIR, 'pairs.txt'), 'w') as g:
            g.write('\n'.join(out) + '\n')
        if any(letter(n) in 'acd' and f.cells == 64 for n, f in fronts.items()):
            figure(fronts, preds, one, os.path.join(OUTDIR, 'pairs.png'))
    print('\n'.join(out))


if __name__ == '__main__':
    main()
