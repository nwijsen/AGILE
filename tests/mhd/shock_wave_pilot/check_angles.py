"""The sixth batch (wice6/) against the prediction frozen before it: the share that a weak critical wave keeps beside a
strong one, against the azimuth between them (README.md, "All angles at once"). Each of the six weak waves is read together
with the strong one, as in the runs with two waves (pairs.Fronts).

    python check_angles.py       # OUTDIR/angles.txt and angles.png, 1 minute
"""
import json
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import ceiling as c
import harmonics as h
import make_wice6 as mw
import pairs
from emission import Record
from pairs import OUTDIR, SPAN, mean
from predict_angles import PATH, RUN, WEAK, half

WINDOWS = (0.15, 0.3), (0.3, 0.45), (0.45, 0.6), (0.6, 0.75), (0.75, 0.9), (0.9, 1.1)
MODELS = 'trapped', 'own'               # the trapped waves alone, and with the front's own quadratic terms
RAMP = '#08306b', '#1a4f96', '#2f6fbe', '#4b8edb', '#6da9ea', '#92c1f3'         # azimuth 0 to 33.7 degrees


def read(name):
    """(the strong wave, [the six weak ones]) of a run: t, slope, linear (that of the theory) and what arrives"""
    rundir = os.path.join(OUTDIR, name)
    record = Record(rundir)
    fronts = [pairs.Fronts(rundir, n, record) for n in range(1, mw.NWEAK + 1)]
    wave = lambda f, i: dict(t=f.t, slope=f.slope[i], linear=f.linear(i), arrives=np.abs(f.a[i]))         # noqa: E731
    return wave(fronts[0], 0), [wave(f, 1) for f in fronts]


def share(w, span=SPAN):
    return mean(w['t'], w['slope'], span) / mean(w['t'], w['linear'], span)


def model_share(w, span):
    """The same of a frozen curve"""
    t = np.array(w['t'])
    return mean(t, np.array(w['curve']), span) / mean(t, np.array(w['line']), span)


def report(run, control, pred):
    (strong, weak), (_, alone), model = run, control, pred['runs'][RUN]
    azimuth = pred['azimuth']
    s, q = np.array([share(w) for w in weak]), np.array([share(w) for w in alone])
    out = ['The share that a weak critical wave keeps beside a strong one, against the azimuth between them: the sixth batch',
           '(wice6/) against the prediction frozen before it (wice6/predictions.json).', '',
           f'Means over t = {SPAN[0]} to {SPAN[1]}. slope: |k_t| |zeta| over the own eps; share: the slope over that of the linear theory for what',
           'arrives. model: with the trapped waves alone, in brackets with the front\'s own terms too.', '',
           f'   {"azimuth":<9s} {"arrives":<13s} {"slope":<21s} {"linear theory":<15s} {"share":<21s} {"share in":<10s} share over',
           f'   {"":<9s} {"run":<6s} {"model":<6s} {"run":<6s} {"model":<14s} {"run":<6s} {"model":<8s} {"run":<6s} {"model":<14s} {"control":<10s} the control\'s']
    for i, w in enumerate(weak):
        a, b = (model[i][k] for k in MODELS)
        m = {k: mean(w['t'], w[k]) for k in ('arrives', 'slope', 'linear')}
        both = lambda k: f"{a[k]:.2f} ({b[k]:.2f})"            # noqa: E731
        out.append(f"   {azimuth[i]:<9.1f} {m['arrives']:<6.2f} {a['arrives']:<6.2f} {m['slope']:<6.2f} {both('slope'):<14s} {m['linear']:<6.2f} "
                   f"{a['linear']:<8.2f} {s[i]:<6.3f} {both('share'):<14s} {q[i]:<10.3f} {s[i] / q[i]:.3f}")
    wide = [pred['width'][k][1] for k in MODELS]                # from the same six azimuths
    out += ['', f'The share is halfway between that at 0 and 1 at {half(azimuth, s):.1f} degrees; over the control\'s at {half(azimuth, s / q):.1f}; '
            f'model {wide[0]:.1f} ({wide[1]:.1f}).', '', 'The share in time:', '',
            f'   {"t":<26s}' + ''.join(f'{f"{lo} to {hi}":>13s}' for lo, hi in WINDOWS)]
    for i, w in enumerate(weak):
        rows = [(f'{azimuth[i]:.1f}, run', [share(w, v) for v in WINDOWS])]
        rows += [(f'   model, {k}', [model_share(model[i][k], v) for v in WINDOWS]) for k in MODELS]
        rows += [('   control', [share(alone[i], v) for v in WINDOWS])]
        out += [f'   {k:<26s}' + ''.join(f'{x:13.2f}' for x in v) for k, v in rows]
    out += ['', 'The rms of the slope\'s distance from the model over t = 0.15 to 1.1, over its mean:', '']
    for k in MODELS:
        off = []
        for i, w in enumerate(weak):
            on = (w['t'] >= 0.15) & (w['t'] <= 1.1)
            d = w['slope'] - np.interp(w['t'], model[i][k]['t'], model[i][k]['curve'])
            off.append(np.sqrt(np.mean(d[on]**2)) / np.mean(w['slope'][on]))
        out.append(f'   {k:<10s}' + ''.join(f'{v:7.3f}' for v in off))
    ref, t = c.read(os.path.join(OUTDIR, pairs.ALONE)), strong['t']
    ratio = (strong['slope'] / np.interp(t, ref['t'], ref['slope']))[(t >= 0.2) & (t <= 1.1)]
    out += ['', f'The strong wave: {mean(t, strong["arrives"]):.2f} arrives, slope {mean(t, strong["slope"]):.3f}, linear theory '
            f'{mean(t, strong["linear"]):.2f}. Over the slope of the same wave alone, in 2D', f'({pairs.ALONE}): {ratio.min():.3f} to {ratio.max():.3f} for t = 0.2 to 1.1.']
    return out


def figure(run, control, pred, path):
    """The share against the azimuth, and in time"""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    ink, ink2, grid = h.INK, h.INK2, h.GRID
    azimuth, (_, weak), (_, alone) = pred['azimuth'], run, control
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(10.4, 4.3), sharey=True)
    x, lo = np.array(pred['curve']['own']).T
    hi = np.array(pred['curve']['trapped'])[:, 1]
    ax.fill_between(x, np.minimum(lo, hi), np.maximum(lo, hi), color=ink2, alpha=0.25, lw=0, label="model, with and without the front's own terms")
    ax.plot(azimuth, [share(w) for w in alone], 'o', mfc='white', mec=ink2, mew=1.6, ms=7, label='control: all amplitudes over 30')
    ax.plot(azimuth, [share(w) for w in weak], 'o', color='#257de0', mec='white', mew=1.2, ms=9, label='run')
    ax.axhline(1, color=ink, lw=1.2, ls=(0, (6, 4)))
    ax.set_xlim(-1.5, 45)
    ax.set_xlabel('azimuth between the weak and the strong wave, degrees')
    ax.set_ylabel('ripple of the weak wave over the linear one')
    ax.set_title(f'Mean over t = {SPAN[0]} to {SPAN[1]}', loc='left', fontsize=10, color=ink)
    ax.legend(frameon=False, fontsize=8.5, loc='lower right', labelcolor=ink)
    ends = []
    for w, colour in zip(weak, RAMP):
        on = (w['t'] >= 0.1) & (w['t'] <= SPAN[1] + 1e-9)       # the running means need a period on each side
        v = (w['slope'] / w['linear'])[on]
        bx.plot(w['t'][on], v, color=colour, lw=2, solid_capstyle='round')
        ends.append(v[-1])
    for v, a in zip(pairs.apart(ends, 0.055), azimuth):
        bx.annotate(f'{a:.1f}°' if a else '0°', (SPAN[1], v), xytext=(5, 0), textcoords='offset points', va='center', fontsize=8.5, color=ink)
    bx.axhline(1, color=ink, lw=1.2, ls=(0, (6, 4)))
    bx.set_xlim(0, SPAN[1])
    bx.set_xlabel('t')
    bx.set_title('In time, by azimuth', loc='left', fontsize=10, color=ink)
    ax.set_ylim(0, 1.15)
    for a in (ax, bx):
        a.grid(color=grid, lw=0.8)
        a.set_axisbelow(True)
        a.tick_params(colors=ink2, labelsize=8.5)
        for side in ('top', 'right'):
            a.spines[side].set_visible(False)
        for side in ('left', 'bottom'):
            a.spines[side].set_color(grid)
    fig.suptitle('What a strong critical wave (ε = 0.01) leaves of the ripple of a weak one (3·10⁻⁴)', x=0.01, ha='left', fontsize=11.5, color=ink)
    fig.tight_layout(rect=(0, 0, 0.98, 0.97), w_pad=2.5)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    with open(PATH + '.json') as f:
        pred = json.load(f)
    with ProcessPoolExecutor(2) as pool:
        run, control = pool.map(read, (RUN, WEAK))
    out = report(run, control, pred)
    print('\n'.join(out))
    with open(os.path.join(OUTDIR, 'angles.txt'), 'w') as g:
        g.write('\n'.join(out) + '\n')
    figure(run, control, pred, os.path.join(OUTDIR, 'angles.png'))


if __name__ == '__main__':
    main()
