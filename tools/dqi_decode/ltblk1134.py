"""Inspect big product blocks: which window-start qubits feed X and Y, and where the products go.

usage: python ltblk1134.py FILE.bin T [MAXBLOCKS]
For each component with exactly T Toffolis: the qubit support of the X span and Y span (window-start qubits
only; product variables reported separately), and the target qubits.
"""
import sys
from ltblocks import load, segment, Span
from ltcomp import components

path, want = sys.argv[1], int(sys.argv[2])
maxb = int(sys.argv[3]) if len(sys.argv) > 3 else 10
nq, nvars, recs = load(path)
qmask = (1 << nq) - 1
shown = 0
for blk in segment(nq, recs):
    for ts in components(nq, recs, blk):
        if len(ts) != want:
            continue
        X, Y = Span(), Span()
        xs, ys = 0, 0
        for t in ts:
            fa, fb = recs[t][5], recs[t][6]
            ca = (X.reduce(fa) != 0) + (Y.reduce(fb) != 0)
            cb = (X.reduce(fb) != 0) + (Y.reduce(fa) != 0)
            l, r = (fa, fb) if ca <= cb else (fb, fa)
            X.add(l); Y.add(r); xs |= l; ys |= r
        def qs(m):
            return [i for i in range(nq) if m >> i & 1]
        xq, yq = qs(xs & qmask), qs(ys & qmask)
        xp, yp = (xs >> (nq + 1)).bit_count(), (ys >> (nq + 1)).bit_count()
        tg = sorted({recs[t][4] for t in ts})
        print(f'op {recs[ts[0]][0]}..{recs[ts[-1]][0]}  T {len(ts)}  dims ({X.dim()},{Y.dim()})')
        print(f'   X qubits {len(xq)} (+{xp} product vars): {xq[:40]}')
        print(f'   Y qubits {len(yq)} (+{yp} product vars): {yq[:60]}')
        print(f'   targets {len(tg)}: {tg[:60]}')
        shown += 1
        if shown >= maxb:
            sys.exit()
