"""For CCX pairs on one target with no read between: are the controls equal or complementary across the two gates,
and is a*b ^ c*d in span(1, wires, one product of two parities of {1,a,b,c,d})? (inv_hunt, 26.12)
usage: paircmp.py qdump.bin OP1:a:b OP2:c:d"""
import sys, numpy as np, itertools
g = open(sys.argv[1], 'rb')
mx = int(np.fromfile(g, np.uint64, 1)[0]); nq = int(np.fromfile(g, np.uint32, 1)[0]); n = int(np.fromfile(g, np.uint32, 1)[0])
lst = [int(v) for v in np.fromfile(g, np.uint64, n)]; nwx = (mx + 63) // 64
D = np.fromfile(g, np.uint64, n * nq * nwx).reshape(n, nq, nwx)
def val(op, w): return np.unpackbits(D[lst.index(op), w].view(np.uint8), bitorder='little')[:mx]
o1, a, b = map(int, sys.argv[2].split(':')); o2, c, d = map(int, sys.argv[3].split(':'))
A, B, C, Dd = val(o1, a), val(o1, b), val(o2, c), val(o2, d)
names = {'a': A, 'b': B, 'c': C, 'd': Dd}
for (n1, v1), (n2, v2) in itertools.combinations(names.items(), 2):
    h = int((v1 ^ v2).sum())
    if h == 0 or h == mx: print('relation', n1, n2, 'equal' if h == 0 else 'complement')
# all parities of {1,a,b,c,d}
basis = [np.ones(mx, np.uint8), A, B, C, Dd]
par = []
for m in range(1, 32):
    v = np.zeros(mx, np.uint8)
    for i in range(5):
        if m >> i & 1: v ^= basis[i]
    par.append((m, v))
f = (A & B) ^ (C & Dd)
# rank-1 test: f ^ l1*l2 must be affine in {1,a,b,c,d} (cheap, exact on all x)
aff = [v for m, v in par]
affset = {v.tobytes() for v in aff} | {np.zeros(mx, np.uint8).tobytes()}
best = None
for (m1, v1), (m2, v2) in itertools.combinations(par, 2):
    r = f ^ (v1 & v2)
    if r.tobytes() in affset: best = (m1, m2); break
print('a*b^c*d = l1*l2 + affine:', best)
# also the 4 values' linear rank with 1
M = np.stack(basis, 1)
print('ranks: a,b,c,d,1 distinct patterns', len({tuple(r) for r in M[np.random.default_rng(1).choice(mx, 4000)]}))
