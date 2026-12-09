"""Is wire w determined by the other live wires at snapshot op?  usage: detq.py snaps.npz OP:w,w;OP:w"""
import sys, numpy as np
d = np.load(sys.argv[1]); S = d['snaps']; ops = list(d['ops']); nq = S.shape[1]; MAXX = 3133452
for spec in sys.argv[2].split(';'):
    op, ws = spec.split(':'); si = ops.index(int(op))
    B = np.stack([np.unpackbits(S[si, q].view(np.uint8), bitorder='little')[:MAXX].astype(np.uint64) for q in range(nq)])
    key = np.zeros(MAXX, np.uint64)
    for q in range(nq): key |= B[q] << np.uint64(q)
    nall = len(np.unique(key))
    for w in [int(t) for t in ws.split(',')]:
        kk = key & ~np.uint64(1 << w)
        u, inv = np.unique(kk, return_inverse=True)
        # count classes where w takes both values
        s1 = np.bincount(inv, weights=B[w].astype(float)); c = np.bincount(inv)
        amb = int(((s1 > 0) & (s1 < c)).sum())
        print(f'op {op} q{w}: live-states {nall}, without q{w}: {len(u)}; ambiguous classes {amb} -> {"DETERMINED" if amb == 0 else "not determined"}', flush=True)
