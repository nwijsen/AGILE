"""Run against run, snapshot by snapshot at equal times: the wall frame
against shock_frame, or hlld_blend against hlld.

Both runs are taken in the NIF phase convention of plot_waves.py (the
component at the wave's k_t times exp(i omega_N t), against x_N), so runs in
different frames line up, and the ripple of each comes from its shock
surface with the switch-on downstream. Prints per snapshot the difference
of the ripples (in cells and relative) and the rms difference of the
downstream k_t component (all variables, scaled as in plot_waves) relative
to its rms; for runs in the same frame on the same grid also the rms
difference of the whole downstream perturbation (planar part included),
per wave_amp.

    python compare.py <run dir A> <run dir B>
"""

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from analyse import snapshots, theory  # noqa: E402
import plot_waves as pw  # noqa: E402


def compare(dir_a, dir_b):
    sa, wa, ia, swa = theory(dir_a)
    sb, wb, ib, swb = theory(dir_b)
    same_frame = sa.frame == sb.frame
    na, nb = (os.path.basename(os.path.normpath(d)) for d in (dir_a, dir_b))
    print(f'== {na} against {nb}')
    rows = []
    for f1, f2 in zip(snapshots(dir_a), snapshots(dir_b)):
        ca, cb = pw.read_cube(f1, sa.gamma), pw.read_cube(f2, sb.gamma)
        t = ca['t']
        if abs(cb['t'] - t) > 1e-9 or t == 0:
            continue
        dx = ca['x'][1] - ca['x'][0]
        ra = pw.ripple(ca, ia, pw.shock_surface(ca, ia, theory=swa))
        rb = pw.ripple(cb, ib, pw.shock_surface(cb, ib, theory=swb))
        # the downstream k_t component on a common x_N window
        xa = ca['x'] - sa.shock_position(t)
        xb = cb['x'] - sb.shock_position(t)
        end_a = (sa.sponge_start if sa.frame == 'shock' else sa.xmax) - sa.shock_position(t)
        end_b = (sb.sponge_start if sb.frame == 'shock' else sb.xmax) - sb.shock_position(t)
        lo, hi = 8 * dx, min(t, end_a - 8 * dx, end_b - 8 * dx)
        scale = pw.scales(sa)
        fka = pw.run_envelope(ca, ia) / scale
        fkb = pw.run_envelope(cb, ib) / scale
        sel_a = (xa >= lo) & (xa <= hi)
        # the grids share dx; x_N differs by a constant: interpolate b onto a
        fkb_on_a = np.stack([np.interp(xa[sel_a], xb, fkb[:, v].real)
                             + 1j * np.interp(xa[sel_a], xb, fkb[:, v].imag)
                             for v in range(8)], axis=1)
        dfield = np.linalg.norm(fka[sel_a] - fkb_on_a) / np.linalg.norm(fka[sel_a])
        row = dict(t=t, ra=ra, rb=rb, dfield=dfield)
        if same_frame and ca['q'].shape == cb['q'].shape:
            down = (ca['x'] > sa.shock_position(t) + 8 * dx) & (ca['x'] < sa.shock_position(t) + hi)
            dq = (ca['q'][down] - cb['q'][down]) / (scale * wa.amp)
            row['dfull'] = float(np.sqrt(np.mean(dq**2)))
            pert = (ca['q'][down] - sa.downstream()) / (scale * wa.amp)
            row['full_rms'] = float(np.sqrt(np.mean(pert**2)))
        rows.append(row)
        extra = (f'; full 3D downstream rms difference {row["dfull"]:.3f} eps-units '
                 f'(perturbation rms {row["full_rms"]:.3f})' if 'dfull' in row else '')
        print(f'   t = {t:.3f}: ripple {abs(ra) / dx:.4f} vs {abs(rb) / dx:.4f} cells, difference '
              f'{abs(ra - rb) / dx:.4f} cells ({abs(ra - rb) / max(abs(ra), 1e-300):.2f} of the first); '
              f'downstream k_t field difference {dfield:.3f} of its rms{extra}')
    if rows:
        r = np.array([[x['ra'], x['rb']] for x in rows])
        late = [x for x in rows if x['t'] >= 0.5 * rows[-1]['t']]
        print(f'   over all snapshots: ripple rms difference '
              f'{np.sqrt(np.mean(abs(r[:, 0] - r[:, 1])**2)) / dx:.4f} cells against an rms ripple '
              f'of {np.sqrt(np.mean(abs(r[:, 0])**2)) / dx:.4f}; downstream k_t field difference, '
              f'mean over the second half {np.mean([x["dfield"] for x in late]):.3f}'
              + (f', full 3D {np.mean([x["dfull"] for x in late]):.3f} of a perturbation rms '
                 f'{np.mean([x["full_rms"] for x in late]):.3f}' if 'dfull' in rows[0] else ''))


if __name__ == '__main__':
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    compare(sys.argv[1], sys.argv[2])
