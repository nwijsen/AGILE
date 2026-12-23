#!/usr/bin/env python3
"""Does the front's record of the GPU test agree with that of the same run on a
CPU? The reference (<run>.ref) is the CPU's record thinned to every 20th time,
to the cells within 24 of the front and every 8th of the others, in single
precision. Compared per group of variables: the mean over y, over its jump
across the shock, and the k_y and 2 k_y components, over the largest k_y one of
the same time. TOL is far above what round-off makes of a record (README.txt)
and far below what the ripple is judged by.

    python3 check_gpu.py <run>_front.dat <run>.ref            # exit status 0 if they agree, 1 if not
    python3 check_gpu.py --write <run>_front.dat <run>.ref    # thin a CPU record

Only the standard library: it runs in the job.
"""
import array
import json
import os
import struct
import sys
import zlib

TOL = 1.0e-6
EVERY, NEAR, FAR = 20, 24, 8
HEAD = ('nup', 'nwin', 'nv', 'dx', 'k_y', 'x_start', 'u2', 'xprobmin1', 'front_dt')
GROUPS = (('density', (0,)), ('velocity', (1, 2, 3)), ('pressure', (4,)), ('field', (5, 6, 7)))
KINDS = (('mean', (0,)), ('k_y', (1, 2)), ('2 k_y', (3, 4)))


def doubles(f, n):
    a = array.array('d')
    a.frombytes(f.read(8 * n))
    if sys.byteorder == 'big':
        a.byteswap()
    return a


def read(path, pick=None, cells=None):
    """header, times, window positions, and the values at the records pick and
    the cells given (default: the thinned ones), as [record][cell][component][variable]"""
    with open(path, 'rb') as f:
        head = list(doubles(f, len(HEAD)))
        nup, nwin, nv = (int(v) for v in head[:3])
        size = 2 + 5 * nwin * nv
        n = (os.path.getsize(path) // 8 - len(HEAD)) // size
        t, i0 = [], []
        for r in range(n):
            f.seek(8 * (len(HEAD) + r * size))
            a = doubles(f, 2)
            t.append(a[0])
            i0.append(a[1])
        if pick is None:
            pick = list(range(0, n, EVERY))
            cells = [i for i in range(nwin) if abs(i - nup) <= NEAR or i % FAR == 0]
        out = []
        for r in pick:
            if r >= n:
                break
            f.seek(8 * (len(HEAD) + r * size + 2))
            a = doubles(f, size - 2)
            out.append([[[a[v + nv * (i + nwin * c)] for v in range(nv)] for c in range(5)] for i in cells])
    return head, t, i0, pick, cells, out


def write(path, ref):
    head, t, i0, pick, cells, val = read(path)
    meta = json.dumps(dict(head=head, t=t, i0=i0, pick=pick, cells=cells)).encode()
    flat = [v for rec in val for cell in rec for comp in cell for v in comp]
    with open(ref, 'wb') as f:
        f.write(zlib.compress(struct.pack('<i', len(meta)) + meta + struct.pack('<%df' % len(flat), *flat), 9))
    print('%s: %d of %d records, %d of %d cells, %d kB' % (ref, len(pick), len(t), len(cells), int(head[1]),
                                                           os.path.getsize(ref) // 1000))


def check(path, ref):
    with open(ref, 'rb') as f:
        raw = zlib.decompress(f.read())
    m = 4 + struct.unpack('<i', raw[:4])[0]
    want = json.loads(raw[4:m].decode())
    flat = struct.unpack('<%df' % ((len(raw) - m) // 4), raw[m:])
    head, t, i0, pick, cells, got = read(path, want['pick'], want['cells'])
    bad = ['%s: %r, not %r' % (k, a, b) for k, a, b in zip(HEAD, head, want['head']) if not abs(a - b) <= 1e-12 * abs(b)]
    if len(t) != len(want['t']):
        bad.append('%d records, not %d' % (len(t), len(want['t'])))
    if any(not abs(a - b) <= 1e-9 for a, b in zip(t, want['t'])) or i0 != want['i0'][:len(i0)]:
        bad.append('the records are at other times or places')
    if bad:
        return bad
    nv, it = int(head[2]), iter(flat)
    ref_val = [[[[next(it) for _ in range(nv)] for _ in range(5)] for _ in cells] for _ in pick]
    print('largest difference from the CPU: over the jump (mean) and over the k_y signal of its time')
    for group, vs in GROUPS:
        jump = max(abs(b[0][v] - rb[0][0][v]) for rb in ref_val for b in rb for v in vs)
        line, signals = '  %-9s' % group, [max(abs(b[c][v]) for b in rb for c in (1, 2) for v in vs) for rb in ref_val]
        for k, cs in KINDS:
            worst = 0.0
            for ra, rb, signal in zip(got, ref_val, signals):
                for a, b in zip(ra, rb):
                    for c in cs:
                        for v in vs:
                            d = abs(a[c][v] - b[c][v]) / (jump if k == 'mean' else signal)
                            worst = max(worst, d if d == d else float('inf'))
            line += '  %s %.1e' % (k, worst)
            if not worst <= TOL:
                bad.append('%s, %s: %.1e' % (group, k, worst))
        print(line + '   (signal %.1e to %.1e)' % (min(signals), max(signals)))
    return bad


def main():
    args = [a for a in sys.argv[1:] if a != '--write']
    if len(args) != 2:
        raise SystemExit(__doc__)
    if '--write' in sys.argv:
        return write(*args)
    bad = check(*args)
    if bad:
        print('DOES NOT AGREE with the CPU: ' + '; '.join(bad))
        raise SystemExit(1)
    print('agrees with the CPU to %g' % TOL)


if __name__ == '__main__':
    main()
