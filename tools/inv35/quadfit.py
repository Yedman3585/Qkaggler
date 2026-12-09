"""For each live wire w at a snapshot: is w = affine(others) (+) qa*qb for some pair of other wires?  (all x)
   quadfit.py snaps.npz SNAPIDX|all [wires]"""
import sys, numpy as np
d = np.load(sys.argv[1]); S = d['snaps']; ops = list(d['ops'])
nq, NW = S.shape[1], S.shape[2]; MAXX = 3133452
valid = np.zeros(NW, np.uint64); nfull = MAXX // 64; valid[:nfull] = ~np.uint64(0)
if MAXX % 64: valid[nfull] = np.uint64((1 << (MAXX % 64)) - 1)
sel = range(len(ops)) if sys.argv[2] == 'all' else [ops.index(int(t)) for t in sys.argv[2].split(',')]
wsel = [int(t) for t in sys.argv[3].split(',')] if len(sys.argv) > 3 else None
def echelon(cols):
    basis = []
    for v in cols:
        v = v.copy()
        for pw, pb, bv in basis:
            if (int(v[pw]) >> pb) & 1: v ^= bv
        nz = np.flatnonzero(v)
        if len(nz) == 0: continue
        pw = int(nz[0]); pb = (int(v[pw]) & -int(v[pw])).bit_length() - 1
        basis.append((pw, pb, v))
    return basis
def inspan(basis, v):
    v = v.copy()
    for pw, pb, bv in basis:
        if (int(v[pw]) >> pb) & 1: v ^= bv
    return not v.any()
for k in sel:
    V = S[k] & valid
    live = [q for q in range(nq) if V[q].any()]
    print(f'=== op {ops[k]}: live {len(live)}', flush=True)
    for w in live:
        if wsel and w not in wsel: continue
        others = [q for q in live if q != w]
        basis = echelon([valid] + [V[q] for q in others])
        if inspan(basis, V[w]): print(f'  q{w}: affine'); continue
        hits = []
        for i, a in enumerate(others):
            for b in others[i + 1:]:
                if inspan(basis, V[w] ^ (V[a] & V[b])): hits.append((a, b))
        if hits: print(f'  q{w}: affine + q{hits[0][0]}*q{hits[0][1]}' + (f'  (+{len(hits)-1} more)' if len(hits) > 1 else ''), flush=True)
