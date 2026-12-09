"""Is wire w in the GF(2) span of {1, other wires, all pairwise products of other wires}? (all x)  Also reports the
number of product terms in the representation found (not necessarily minimal).
   quadspan.py snaps.npz OP [wires]"""
import sys, numpy as np
d = np.load(sys.argv[1]); S = d['snaps']; ops = list(d['ops'])
nq, NW = S.shape[1], S.shape[2]; MAXX = 3133452
valid = np.zeros(NW, np.uint64); nfull = MAXX // 64; valid[:nfull] = ~np.uint64(0)
if MAXX % 64: valid[nfull] = np.uint64((1 << (MAXX % 64)) - 1)
k = ops.index(int(sys.argv[2])); V = S[k] & valid
live = [q for q in range(nq) if V[q].any()]
wsel = [int(t) for t in sys.argv[3].split(',')] if len(sys.argv) > 3 else live
print(f'op {ops[k]}: live {len(live)}', flush=True)
for w in wsel:
    others = [q for q in live if q != w]
    cols = [('1', valid)] + [(f'q{q}', V[q]) for q in others]
    for i, a in enumerate(others):
        for b in others[i + 1:]:
            cols.append((f'q{a}q{b}', V[a] & V[b]))
    # incremental echelon with combination tracking (bitsets over column indices as python ints)
    basis = []
    for j, (nm, v) in enumerate(cols):
        v = v.copy(); comb = 1 << j
        for pw, pb, bv, bc in basis:
            if (int(v[pw]) >> pb) & 1: v ^= bv; comb ^= bc
        nz = np.flatnonzero(v)
        if len(nz) == 0: continue
        pw = int(nz[0]); pb = (int(v[pw]) & -int(v[pw])).bit_length() - 1
        basis.append((pw, pb, v, comb))
    v = V[w].copy(); comb = 0
    for pw, pb, bv, bc in basis:
        if (int(v[pw]) >> pb) & 1: v ^= bv; comb ^= bc
    if v.any():
        print(f'  q{w}: not quadratic (span rank {len(basis)} of {len(cols)})', flush=True)
    else:
        terms = [cols[j][0] for j in range(len(cols)) if comb >> j & 1]
        prods = [t for t in terms if t.count('q') == 2]
        print(f'  q{w}: QUADRATIC, {len(prods)} products: {" ".join(prods[:12])}{" ..." if len(prods) > 12 else ""}', flush=True)
