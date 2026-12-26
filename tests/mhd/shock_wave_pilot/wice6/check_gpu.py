#!/usr/bin/env python3
"""Does the front's record of a run with one strong and several weak waves agree
with that of the same run on a CPU? As wice5/check_gpu.py; the reference
(<run>.ref) is the CPU's record thinned to every 10th time, to the cells within 24
of the front and every 8th of the others, in single precision. Compared per group
of variables: the mean over y and z, over its jump across the shock; the component
at the strong wave's wave number, over its largest value at the same time; and
those at the weak waves' and at the doubles, sums and differences, over the
largest component of the weak waves. TOL is far above what round-off makes of a
record and far below what the ripples are judged by. The run may go on after the
reference ends.

    python3 check_gpu.py <run>_front.dat <run>.ref               # exit status 0 if they agree, 1 if not
    python3 check_gpu.py --write <run>_front.dat <run>.ref [T]   # thin a CPU record, up to the time T

Only the standard library: it runs in the job.
"""
import array
import json
import os
import struct
import sys
import zlib

TOL = 1.0e-6
TOL_WEAK = 1.0e-5              # over the weak waves, 33 times smaller than the strong one
WAVES = 7                       # the strong one first
EVERY, NEAR, FAR = 10, 24, 8
HEAD = ('nup', 'nwin', 'nv', 'dx', 'x_start', 'u2', 'xprobmin1', 'front_dt')
GROUPS = (('density', (0,)), ('velocity', (1, 2, 3)), ('pressure', (4,)), ('field', (5, 6, 7)))


def doubles(f, n):
    a = array.array('d')
    a.frombytes(f.read(8 * n))
    if sys.byteorder == 'big':
        a.byteswap()
    return a


def read(path, pick=None, cells=None, end=None):
    """header (with the components' (k_y, k_z)), times, window positions, and the values at the records pick and the cells
    given (default: the thinned ones, up to the time end), as [record][cell][component][variable]"""
    with open(path, 'rb') as f:
        nfront = -int(doubles(f, 1)[0])
        if nfront < 1:
            raise SystemExit('%s is not a record of several waves' % path)
        head = list(doubles(f, len(HEAD))) + list(doubles(f, 2 * nfront))
        start, nup, nwin, nv = f.tell(), int(head[0]), int(head[1]), int(head[2])
        ncomp = 1 + 2 * nfront
        size = 2 + ncomp * nwin * nv
        n = (os.path.getsize(path) - start) // (8 * size)
        t, i0 = [], []
        for r in range(n):
            f.seek(start + 8 * r * size)
            a = doubles(f, 2)
            if end is not None and a[0] > end + 1e-9:
                break
            t.append(a[0])
            i0.append(a[1])
        if pick is None:
            pick = list(range(0, len(t), EVERY))
            cells = [i for i in range(nwin) if abs(i - nup) <= NEAR or i % FAR == 0]
        out = []
        for r in pick:
            if r >= n:
                break
            f.seek(start + 8 * (r * size + 2))
            a = doubles(f, size - 2)
            out.append([[[a[v + nv * (i + nwin * c)] for v in range(nv)] for c in range(ncomp)] for i in cells])
    return head, t, i0, pick, cells, out


def write(path, ref, end=None):
    head, t, i0, pick, cells, val = read(path, end=float(end) if end else None)
    meta = json.dumps(dict(head=head, t=t, i0=i0, pick=pick, cells=cells)).encode()
    flat = [v for rec in val for cell in rec for comp in cell for v in comp]
    with open(ref, 'wb') as f:
        f.write(zlib.compress(struct.pack('<i', len(meta)) + meta + struct.pack('<%df' % len(flat), *flat), 9))
    print('%s: %d of %d records, %d of %d cells, %d components, %d kB' % (
        ref, len(pick), len(t), len(cells), int(head[1]), len(val[0][0]), os.path.getsize(ref) // 1000))


def check(path, ref):
    with open(ref, 'rb') as f:
        raw = zlib.decompress(f.read())
    m = 4 + struct.unpack('<i', raw[:4])[0]
    want = json.loads(raw[4:m].decode())
    flat = struct.unpack('<%df' % ((len(raw) - m) // 4), raw[m:])
    head, t, i0, pick, cells, got = read(path, want['pick'], want['cells'])
    names = HEAD + tuple('k%d' % j for j in range(len(head) - len(HEAD)))
    bad = ['%s: %r, not %r' % (k, a, b) for k, a, b in zip(names, head, want['head']) if not abs(a - b) <= 1e-12 * max(abs(b), 1e-12)]
    if len(head) != len(want['head']):
        bad.append('%d header values, not %d' % (len(head), len(want['head'])))
    if len(t) < len(want['t']):
        bad.append('%d records, fewer than the reference has, %d' % (len(t), len(want['t'])))
    if any(not abs(a - b) <= 1e-9 for a, b in zip(t, want['t'])) or list(i0[:len(want['i0'])]) != want['i0'][:len(i0)]:
        bad.append('the records are at other times or places')
    if bad:
        return bad
    nv, ncomp, it = int(head[2]), 1 + 2 * ((len(head) - len(HEAD)) // 2), iter(flat)
    ref_val = [[[[next(it) for _ in range(nv)] for _ in range(ncomp)] for _ in cells] for _ in pick]
    strong, weak = (1, 2), tuple(range(3, 1 + 2 * WAVES))
    kinds = (('mean', (0,)), ('strong', strong), ('weak', weak), ('others', tuple(range(1 + 2 * WAVES, ncomp))))
    print('largest difference from the CPU: over the jump (mean), over the strong wave, and over the largest weak one')
    for group, vs in GROUPS:
        jump = max(abs(b[0][v] - rb[0][0][v]) for rb in ref_val for b in rb for v in vs)
        signals = {k: [max(abs(b[c][v]) for b in rb for c in cs for v in vs) for rb in ref_val]
                   for k, cs in (('strong', strong), ('weak', weak))}
        line = '  %-9s' % group
        for k, cs in kinds:
            worst = 0.0
            for ra, rb, signal in zip(got, ref_val, signals.get(k, signals['weak'])):
                for a, b in zip(ra, rb):
                    for c in cs:
                        for v in vs:
                            d = abs(a[c][v] - b[c][v]) / (jump if k == 'mean' else signal)
                            worst = max(worst, d if d == d else float('inf'))
            line += '  %s %.1e' % (k, worst)
            if not worst <= (TOL if k in ('mean', 'strong') else TOL_WEAK):
                bad.append('%s, %s: %.1e' % (group, k, worst))
        print(line + '   (weak %.1e to %.1e)' % (min(signals['weak']), max(signals['weak'])))
    return bad


def main():
    args = [a for a in sys.argv[1:] if a != '--write']
    if '--write' in sys.argv and len(args) in (2, 3):
        return write(*args)
    if '--write' in sys.argv or len(args) != 2:
        raise SystemExit(__doc__)
    bad = check(*args)
    if bad:
        print('DOES NOT AGREE with the CPU: ' + '; '.join(bad))
        raise SystemExit(1)
    print('agrees with the CPU to %g, and to %g of the weak waves' % (TOL, TOL_WEAK))


if __name__ == '__main__':
    main()
