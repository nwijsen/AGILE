"""One run of the shock-wave pilot against the linear theory.

For every snapshot of a run directory (<rundir>/<name>NNNN.dat), against
the switch-on theory (shock_waves.SwitchOn) and the steady one:
  * the ripple from three shock locators: plot_waves.shock_surface with the
    steady downstream field and with the switch-on one, and the steepest
    density rise (plot_waves.steepest_rise), which uses no theory;
  * the transmitted waves: the downstream k_t component against the
    switch-on field (plot_waves.project_field), fitted family by family
    (plot_waves.fit_families), over x_N from 8 dx + 2|xi| to t, well short
    of the start-up defect at u2 t = 1.43 t; and the steady six-mode fit
    (plot_waves.fit_modes) over its default window, with the incident wave
    arriving at the shock;
  * div B (plot_waves.divb_stats).

    python analyse.py <rundir> [--tmin T] [--quiet]

Writes <rundir>/summary.txt (and prints it), with the means over the
snapshots at t >= T (default: half the last time), and <rundir>/analysis.npz
for fig.py.
"""

import argparse
import glob
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'shock_wall'))
import plot_waves as pw  # noqa: E402
import shock_waves as sw  # noqa: E402
from plot_waves import deg  # noqa: E402


def snapshots(rundir):
    name = os.path.basename(os.path.normpath(rundir))
    return sorted(glob.glob(os.path.join(rundir, f'{name}[0-9][0-9][0-9][0-9].dat')))


def theory(rundir):
    """sol, wave, inter and the switch-on theory up to time_max of a run"""
    par = os.path.join(rundir, 'run.par')
    sol, wave, inter = sw.from_files([par])
    tmax = float(sw.read_par([par])['stoplist']['time_max'])
    return sol, wave, inter, sw.SwitchOn(inter, tmax)


def analyse(rundir, quiet=False):
    """Everything per snapshot; returns sol, wave, inter, the switch-on
    theory and a dict of lists"""
    name = os.path.basename(os.path.normpath(rundir))
    files = snapshots(rundir)
    if not files:
        raise SystemExit(f'no snapshots in {rundir}')
    sol, wave, inter, swon = theory(rundir)
    reflected = sol.frame == 'shock'
    x_end = sol.sponge_start if sol.frame == 'shock' else sol.xmax
    rec = dict(t=[], c=[], cg=[], cs=[], cth=[], xs=[], amps=[], amps_in=[], cin=[],
               misfit=[], window=[], divb=[], field=[], fam=[])
    for fname in files:
        cube = pw.read_cube(fname, sol.gamma)
        t = cube['t']
        dx = cube['x'][1] - cube['x'][0]
        rec['dx'] = dx
        xs = pw.shock_surface(cube, inter)
        c = pw.ripple(cube, inter, xs)
        cg = pw.ripple(cube, inter, pw.steepest_rise(cube))
        cs = pw.ripple(cube, inter, pw.shock_surface(cube, inter, theory=swon)) if t > 0 else c
        for k, v in (('t', t), ('c', c), ('cg', cg), ('cs', cs), ('cth', swon.ripple([t])[0]),
                     ('xs', xs.mean())):
            rec[k].append(v)
        rec['divb'].append(pw.divb_stats(cube, xs.mean(), pw.boundary_start(sol, dx)))
        # the steady six-mode fit over its default window
        amps = amps_in = cin = None
        mis = np.nan
        win = pw.default_window(cube, inter, wave)
        if win[1] - win[0] >= max(8 * dx, 0.25 * 2 * math.pi / max(
                abs(md['kx'].real) for md in inter.modes)):
            amps, amps_in, mis, _ = pw.fit_modes(cube, inter, win, reflected)
            cin = pw.fit_incident(cube, inter, min(win[1] - win[0],
                                                   xs.mean() - sol.xmin - 10 * dx))
        for k, v in (('amps', amps), ('amps_in', amps_in), ('cin', cin), ('misfit', mis),
                     ('window', win)):
            rec[k].append(v)
        # the downstream against the switch-on theory
        lo = 8 * dx + 2 * pw.reach(inter, swon)
        hi = min(t, x_end - sol.shock_position(t) - 8 * dx)
        rec['field'].append(pw.project_field(cube, inter, swon, (lo, hi)) if t > 0 else None)
        rec['fam'].append(pw.fit_families(cube, inter, swon, (lo, hi))
                          if t > 0 and hi - lo > 8 * dx else None)
        if not quiet:
            d, fc = rec['divb'][-1], rec['field'][-1]
            ff = (f'field/switch-on {abs(fc["proj"]):.3f} ({deg(fc["proj"]):+.0f}), '
                  f'misfit {fc["misfit"]:.2f}' if fc else 'no field')
            cth = rec['cth'][-1]
            print(f'{name} t = {t:.4f}: ripple/switch-on {abs(cs / cth) if t > 0 else np.nan:.3f} '
                  f'({deg(cs / cth) if t > 0 else np.nan:+.0f} deg) [/steady {abs(cs / inter.xi):.3f}; '
                  f'steady locator/switch-on {abs(c / cth) if t > 0 else np.nan:.3f}; steepest '
                  f'rise/switch-on {abs(cg / cth) if t > 0 else np.nan:.3f}]; {ff}; '
                  + '; '.join(f'divB {k} {v["max"]:.1e}' for k, v in d.items()))
    return sol, wave, inter, swon, rec


def summary(name, sol, wave, inter, rec, tmin):
    ts = np.array(rec['t'])
    late = ts >= tmin
    dx = rec['dx']
    ang = math.degrees(math.atan2(wave.kvec[1], wave.kvec[0]))
    out = [f'== {name}: {sol.frame} frame, incidence {ang:.4f} deg; steady |xi| = '
           f'{abs(inter.xi) / wave.amp:.4e} eps = {abs(inter.xi) / dx:.3f} cells']

    def proj(run, th):
        """complex projection of run on th, and the relative misfit"""
        return np.vdot(th, run) / np.vdot(th, th), np.linalg.norm(run - th) / np.linalg.norm(th)

    early = (ts > 0) & ~late
    out.append('   ripple, run on the switch-on theory c_th(t): projection (amplitude, phase), '
               'relative misfit |c - c_th|/|c_th| over snapshots:')
    for lab, sel in (('t >= %g' % tmin, late), ('0 < t < %g' % tmin, early)):
        if sel.sum() < 2:
            continue
        c_, cg_, cs_, th_ = (np.array(rec[k])[sel] for k in ('c', 'cg', 'cs', 'cth'))
        p, m = proj(c_, th_)
        pg, mg = proj(cg_, th_)
        ps, ms = proj(cs_, th_)
        out.append(f'      {lab:<12s} mass deficit {abs(p):.3f} ({deg(p):+.1f} deg), misfit {m:.3f}; '
                   f'same with the switch-on downstream {abs(ps):.3f} ({deg(ps):+.1f} deg), misfit {ms:.3f}; '
                   f'steepest rise {abs(pg):.3f} ({deg(pg):+.1f} deg), misfit {mg:.3f}; '
                   f'|c_th| {np.sqrt(np.mean(abs(th_)**2)) / dx:.4f} cells rms, the run '
                   f'off by {np.sqrt(np.mean(abs(c_ - th_)**2)) / dx:.4f} '
                   f'({np.sqrt(np.mean(abs(cs_ - th_)**2)) / dx:.4f} with the switch-on downstream) cells rms')
    out.append(f'      steady theory: |xi| {abs(inter.xi) / dx:.4f} cells; at the last snapshot '
               f'run/steady {abs(rec["c"][-1] / inter.xi):.3f} ({deg(rec["c"][-1] / inter.xi):+.0f} deg), '
               f'switch-on/steady {abs(rec["cth"][-1] / inter.xi):.3f} ({deg(rec["cth"][-1] / inter.xi):+.0f} deg)')
    fl = [f for f, ok in zip(rec['field'], late) if ok and f]
    if fl:
        pr = np.array([f['proj'] for f in fl])
        out.append(f'   downstream field against the switch-on theory (k_t component, x_N from '
                   f'8 dx to min(t, end)): projection {abs(pr.mean()):.3f} ({deg(pr.mean()):+.1f} deg), '
                   f'misfit {np.mean([f["misfit"] for f in fl]):.3f}')
        names = [n for n in sw.NAMES if all(n in f['per'] for f in fl)]
        out.append('      per variable (projection, phase, misfit): ' + ', '.join(
            f'{n} {abs(np.mean([f["per"][n][0] for f in fl])):.2f} '
            f'{deg(np.mean([f["per"][n][0] for f in fl])):+.0f} {np.mean([f["per"][n][1] for f in fl]):.2f}'
            for n in names))
    fam = [f for f, ok in zip(rec['fam'], late) if ok and f]
    if fam:
        keys = [k for k in sw.FAMILIES if all(k in f['amps'] for f in fam)]
        out.append(f'   transmitted modes, fit of the switch-on field of each family (1 = theory), '
                   f'coherent mean over t >= {tmin:g}: misfit {np.mean([f["misfit"] for f in fam]):.3f}')
        out.append('      ' + ', '.join(
            f'{k} {abs(np.mean([f["amps"][k] for f in fam])):.3f} '
            f'({deg(np.mean([f["amps"][k] for f in fam])):+.1f} deg, '
            f'share {np.mean([f["share"][k] for f in fam]):.2f})' for k in keys))
    fits = [i for i, a in enumerate(rec['amps']) if a is not None and late[i]]
    if fits:
        cin = np.array([rec['cin'][i] for i in fits])
        out.append(f'   steady six-mode fit (plot_waves): misfit {np.nanmean([rec["misfit"][i] for i in fits]):.3f} '
                   f'over {len(fits)} snapshots, last window [{rec["window"][fits[-1]][0]:.3f}, '
                   f'{rec["window"][fits[-1]][1]:.3f}]; incident wave arriving {abs(cin.mean()):.3f} '
                   f'({deg(cin.mean()):+.1f} deg)')
        out.append(f'      {"mode":<10s}{"|a| theory":>11s}{"run/theory":>11s}{"phase":>8s}{"cells/λ":>9s}')
        for m, mode in enumerate(inter.modes):
            at = inter.mode_amplitudes(m).max()
            if at < 1e-3:
                continue
            a = np.array([rec['amps'][i][m] for i in fits]) / inter.amps[m]
            lam = 2 * math.pi / np.linalg.norm([mode['kx'].real, *inter.kt])
            out.append(f'      {mode["label"]:<10s}{at:>11.4g}{abs(a.mean()):>11.3f}'
                       f'{deg(a.mean()):>+7.1f}°{lam / dx:>9.1f}')
        if rec['amps_in'][fits[0]] is not None and len(rec['amps_in'][fits[0]]):
            for j, mode in enumerate(inter.incoming):
                a = np.array([rec['amps_in'][i][j] for i in fits])
                coh = inter.mode_amplitudes(j, [a.mean()], inter.incoming).max()
                out.append(f'      {mode["label"] + " in":<10s}  reflected, per wave_amp {coh:.3g}')
    else:
        out.append('   steady six-mode fit: no window (a mode that does not leave the shock)')
    dv = rec['divb']
    for reg in pw.REGIONS:
        mx = [d[reg]['max'] for d in dv[1:] if reg in d]
        rel = [d[reg]['rel'] for d in dv[1:] if reg in d]
        ps = [d[reg]['psi'] for d in dv[1:] if reg in d]
        if mx:
            out.append(f'   div B {reg:>5s} (t > 0): max |divB| dx/|B| {max(mx):.2e} (last {mx[-1]:.2e}); '
                       f'rms divB / rms(sum |dB_i/dx_i|) {max(rel):.2e} (last {rel[-1]:.2e}); '
                       f'max |psi| {max(ps):.2e}')
    return '\n'.join(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('rundir')
    ap.add_argument('--tmin', type=float, default=None,
                    help='coherent means over t >= TMIN (default: half of the last time)')
    ap.add_argument('--quiet', action='store_true', help='print only the summary')
    args = ap.parse_args()
    name = os.path.basename(os.path.normpath(args.rundir))
    sol, wave, inter, swon, rec = analyse(args.rundir, args.quiet)
    ts = np.array(rec['t'])
    tmin = 0.5 * ts.max() if args.tmin is None else args.tmin
    text = summary(name, sol, wave, inter, rec, tmin)
    print(text)
    with open(os.path.join(args.rundir, 'summary.txt'), 'w') as f:
        f.write(text + '\n')
    tt = np.linspace(0, ts.max(), 600)
    nan6 = np.full(6, np.nan + 0j)
    regions = lambda key: np.array([[d.get(r, {}).get(key, np.nan) for r in pw.REGIONS]  # noqa: E731
                                    for d in rec['divb']])
    np.savez(os.path.join(args.rundir, 'analysis.npz'),
             t=ts, c=np.array(rec['c']), cg=np.array(rec['cg']), cs=np.array(rec['cs']),
             cth=np.array(rec['cth']), xs=np.array(rec['xs']), xi=inter.xi, eps=wave.amp,
             tt=tt, ctr=swon.ripple(tt), tmin=tmin, dx=rec['dx'],
             amps=np.array([a if a is not None else nan6 for a in rec['amps']]),
             amps_th=inter.amps, labels=np.array([m['label'] for m in inter.modes]),
             amp_th_max=np.array([inter.mode_amplitudes(m).max() for m in range(6)]),
             cin=np.array([c if c is not None else np.nan + 0j for c in rec['cin']]),
             proj=np.array([f['proj'] if f else np.nan + 0j for f in rec['field']]),
             fmis=np.array([f['misfit'] if f else np.nan for f in rec['field']]),
             divb_max=regions('max'), divb_rel=regions('rel'), psi_max=regions('psi'),
             misfit=np.array(rec['misfit']),
             fam_amp=np.array([[f['amps'].get(k, np.nan + 0j) if f else np.nan + 0j
                                for k in sw.FAMILIES] for f in rec['fam']]),
             fam_mis=np.array([f['misfit'] if f else np.nan for f in rec['fam']]))


if __name__ == '__main__':
    main()
