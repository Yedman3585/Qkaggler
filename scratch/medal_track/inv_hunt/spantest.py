"""Is wire T (at a dumped moment) in span(1, other wires) or span(1, wires, pairwise products)? (inv_hunt, 26.12)
usage: spantest.py dump.bin TARGET [quad]   (GF(2) elimination on a random subset of x for speed, then exact check)"""
import sys, numpy as np, itertools
sys.path.insert(0, '/mnt/c/Users/user/Desktop/quantum_kaggle/Qkaggler/scratch/medal_track/inv_hunt')
from stload import load
q = load(sys.argv[1])
T = int(sys.argv[2]); quad = len(sys.argv) > 3
nq, N = q.shape
others = [w for w in range(nq) if w != T and q[w].any()]
cols = [np.ones(N, np.uint8)] + [q[w] for w in others]
names = ['1'] + [f'q{w}' for w in others]
if quad:
    for a, b in itertools.combinations(others, 2):
        cols.append(q[a] & q[b]); names.append(f'q{a}*q{b}')
rng = np.random.default_rng(1)
sub = rng.choice(N, size=min(N, 4 * len(cols) + 512), replace=False)
A = np.stack([c[sub] for c in cols], axis=1).astype(np.uint8)   # rows = samples, cols = features
y = q[T][sub].astype(np.uint8)
# solve A z = y over GF(2) by Gaussian elimination on augmented matrix
M = np.concatenate([A, y[:, None]], axis=1)
nr, nc = M.shape
piv = []
r = 0
for c in range(nc - 1):
    rows = np.nonzero(M[r:, c])[0]
    if len(rows) == 0: continue
    p = r + rows[0]
    if p != r: M[[r, p]] = M[[p, r]]
    nzr = np.nonzero(M[:, c])[0]
    nzr = nzr[nzr != r]
    M[nzr] ^= M[r]
    piv.append(c); r += 1
    if r == nr: break
# consistency
incons = np.any((M[r:, :nc - 1].sum(axis=1) == 0) & (M[r:, nc - 1] == 1))
if incons:
    print('NOT in span (sample)'); sys.exit()
z = np.zeros(nc - 1, np.uint8)
for i, c in enumerate(piv): z[c] = M[i, nc - 1]
sel = [names[i] for i in range(nc - 1) if z[i]]
# exact check
acc = np.zeros(N, np.uint8)
for i in range(nc - 1):
    if z[i]: acc ^= cols[i]
ok = np.array_equal(acc, q[T])
print('in span (sample);', 'EXACT' if ok else 'NOT exact', len(sel), 'terms:', ' + '.join(sel))
