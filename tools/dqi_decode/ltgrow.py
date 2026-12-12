"""Span growth inside one component: at which Toffoli do the X and Y spans gain a dimension.

usage: python ltgrow.py FILE.bin OP0
Prints, for the component whose first Toffoli is at op OP0, the running (index, dimX, dimY) every time either grows,
compressed into runs, plus the dimension of each consecutive 42-Toffoli chunk.
"""
import sys
from ltblocks import load, segment, Span
from ltcomp import components

path, op0 = sys.argv[1], int(sys.argv[2])
nq, nvars, recs = load(path)
for blk in segment(nq, recs):
    for ts in components(nq, recs, blk):
        if recs[ts[0]][0] != op0:
            continue
        X, Y = Span(), Span()
        side = []
        ev = []
        for i, t in enumerate(ts):
            fa, fb = recs[t][5], recs[t][6]
            ca = (X.reduce(fa) != 0) + (Y.reduce(fb) != 0)
            cb = (X.reduce(fb) != 0) + (Y.reduce(fa) != 0)
            l, r = (fa, fb) if ca <= cb else (fb, fa)
            gx, gy = X.add(l), Y.add(r)
            side.append((l, r))
            ev.append(('x' if gx else '.') + ('y' if gy else '.'))
        print(f'component T {len(ts)} dims ({X.dim()},{Y.dim()}) ops {recs[ts[0]][0]}..{recs[ts[-1]][0]}')
        # run-length of growth events
        s = ''.join('X' if e == 'x.' else 'Y' if e == '.y' else 'B' if e == 'xy' else '-' for e in ev)
        out = []; i = 0
        while i < len(s):
            j = i
            while j < len(s) and s[j] == s[i]: j += 1
            out.append(f'{s[i]}{j - i}'); i = j
        print(' '.join(out))
        sys.exit()
print('not found')
