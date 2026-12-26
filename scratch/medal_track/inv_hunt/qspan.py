"""For (wire, op) queries on a qdump file: is the wire's value (before op) in span(1, other wires) [lin] or
span(1, wires, pairwise products of other wires) [quad]?  Sample test, then exact check.  (inv_hunt, 26.12)
usage: qspan.py qdump.bin W1:OP1 W2:OP2 ...  [--quad]"""
import sys, numpy as np, itertools
path = sys.argv[1]; quad = '--quad' in sys.argv
qs = [a for a in sys.argv[2:] if ':' in a]
with open(path, 'rb') as f:
    max_x = int(np.fromfile(f, np.uint64, 1)[0]); nq = int(np.fromfile(f, np.uint32, 1)[0]); n = int(np.fromfile(f, np.uint32, 1)[0])
    lst = [int(v) for v in np.fromfile(f, np.uint64, n)]
    nwx = (max_x + 63) // 64
    data = np.fromfile(f, np.uint64, n * nq * nwx).reshape(n, nq, nwx)
def bits(k):
    b = np.unpackbits(data[k].view(np.uint8), axis=1, bitorder='little')[:, :max_x]
    return b
def gf2_solve(A, y):
    M = np.concatenate([A, y[:, None]], axis=1).astype(np.uint8)
    nr, nc = M.shape; r = 0; piv = []
    for c in range(nc - 1):
        rows = np.nonzero(M[r:, c])[0]
        if len(rows) == 0: continue
        p = r + rows[0]
        if p != r: M[[r, p]] = M[[p, r]]
        nzr = np.nonzero(M[:, c])[0]; nzr = nzr[nzr != r]
        M[nzr] ^= M[r]; piv.append(c); r += 1
        if r == nr: break
    if np.any((M[r:, :nc - 1].sum(axis=1) == 0) & (M[r:, nc - 1] == 1)): return None
    z = np.zeros(nc - 1, np.uint8)
    for i, c in enumerate(piv): z[c] = M[i, nc - 1]
    return z
rng = np.random.default_rng(7)
cache = {}
for qq in qs:
    w, op = map(int, qq.split(':'))
    k = lst.index(op)
    if k not in cache: cache = {k: bits(k)}
    B = cache[k]
    others = [v for v in range(nq) if v != w and B[v].any() and not B[v].all()]
    cols = [np.ones(max_x, np.uint8)] + [B[v] for v in others]; names = ['1'] + [f'q{v}' for v in others]
    if quad:
        for a, b in itertools.combinations(others, 2): cols.append(B[a] & B[b]); names.append(f'q{a}q{b}')
    sub = rng.choice(max_x, size=min(max_x, 3 * len(cols) + 512), replace=False)
    A = np.stack([c[sub] for c in cols], axis=1)
    z = gf2_solve(A, B[w][sub])
    if z is None:
        print(f'q{w}@{op}: NOT in {"quad" if quad else "lin"} span ({len(others)} live others)'); continue
    acc = np.zeros(max_x, np.uint8)
    for i in np.nonzero(z)[0]: acc ^= cols[i]
    ok = np.array_equal(acc, B[w])
    print(f'q{w}@{op}: in span (sample), {"EXACT" if ok else "not exact"}: ' + ' + '.join(names[i] for i in np.nonzero(z)[0]))
