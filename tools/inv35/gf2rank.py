"""GF(2) affine dependencies among live qubits at each snapshot (all x).  A dependency means a qubit can be cleared by CX."""
import sys, numpy as np
d = np.load(sys.argv[1]); S = d['snaps']; ops = list(d['ops'])
nq, NW = S.shape[1], S.shape[2]; MAXX = 3133452
full = NW * 64
# mask of valid lanes (x = 1..MAXX in lanes 0..MAXX-1)
valid = np.zeros(NW, np.uint64)
nfull = MAXX // 64; valid[:nfull] = np.uint64(~np.uint64(0)); rem = MAXX % 64
if rem: valid[nfull] = np.uint64((1 << rem) - 1)
for k, op in enumerate(ops):
    V = S[k] & valid
    live = [q for q in range(nq) if V[q].any()]
    cols = [valid.copy()] + [V[q].copy() for q in live]     # constant column first
    names = ['1'] + [f'q{q}' for q in live]
    # elimination keeping track of combinations
    basis = []   # (pivot word, pivot bit, vector, combo set)
    deps = []
    for j, v in enumerate(cols):
        v = v.copy(); combo = {j}
        for (pw, pb, bv, bc) in basis:
            if (int(v[pw]) >> pb) & 1:
                v ^= bv; combo ^= bc
        nzw = np.flatnonzero(v)
        if len(nzw) == 0:
            deps.append(sorted(combo)); continue
        pw = int(nzw[0]); pb = (int(v[pw]) & -int(v[pw])).bit_length() - 1
        basis.append((pw, pb, v, combo))
    s = f'op {op}: live {len(live)}, rank {len(basis)} of {len(cols)}'
    for dep in deps: s += ' | dep: ' + ' + '.join(names[j] for j in dep)
    print(s, flush=True)
