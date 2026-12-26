"""Is wire W before op OPT in span(1, wires before op OPB [, pairwise products])? (inv_hunt, 26.12)
usage: qspan2.py qdump.bin OPB W:OPT ... [--quad]"""
import sys, numpy as np, itertools
path = sys.argv[1]; opb = int(sys.argv[2]); quad = '--quad' in sys.argv
qs = [a for a in sys.argv[3:] if ':' in a]
with open(path, 'rb') as f:
    mx = int(np.fromfile(f, np.uint64, 1)[0]); nq = int(np.fromfile(f, np.uint32, 1)[0]); n = int(np.fromfile(f, np.uint32, 1)[0])
    lst = [int(v) for v in np.fromfile(f, np.uint64, n)]; nwx = (mx + 63) // 64
    data = np.fromfile(f, np.uint64, n * nq * nwx).reshape(n, nq, nwx)
bits = lambda k: np.unpackbits(data[k].view(np.uint8), axis=1, bitorder='little')[:, :mx]
Bb = bits(lst.index(opb))
live = [v for v in range(nq) if Bb[v].any() and not Bb[v].all()]
cols = [np.ones(mx, np.uint8)] + [Bb[v] for v in live]; names = ['1'] + [f'q{v}' for v in live]
if quad:
    for a, b in itertools.combinations(live, 2): cols.append(Bb[a] & Bb[b]); names.append(f'q{a}q{b}')
rng = np.random.default_rng(7); sub = rng.choice(mx, size=min(mx, 3 * len(cols) + 512), replace=False)
A = np.stack([c[sub] for c in cols], axis=1)
def solve(A, y):
    M = np.concatenate([A, y[:, None]], axis=1).astype(np.uint8); nr, nc = M.shape; r = 0; piv = []
    for c in range(nc - 1):
        rows = np.nonzero(M[r:, c])[0]
        if len(rows) == 0: continue
        p = r + rows[0]
        if p != r: M[[r, p]] = M[[p, r]]
        nz = np.nonzero(M[:, c])[0]; nz = nz[nz != r]; M[nz] ^= M[r]; piv.append(c); r += 1
        if r == nr: break
    if np.any((M[r:, :nc - 1].sum(axis=1) == 0) & (M[r:, nc - 1] == 1)): return None
    z = np.zeros(nc - 1, np.uint8)
    for i, c in enumerate(piv): z[c] = M[i, nc - 1]
    return z
for qq in qs:
    w, opt = map(int, qq.split(':')); y = bits(lst.index(opt))[w]
    z = solve(A, y[sub])
    if z is None: print(f'q{w}@{opt}: NOT in {"quad" if quad else "lin"} span of wires@{opb}'); continue
    acc = np.zeros(mx, np.uint8)
    for i in np.nonzero(z)[0]: acc ^= cols[i]
    print(f'q{w}@{opt}: in span (sample), {"EXACT" if np.array_equal(acc, y) else "not exact"}; terms {int(z.sum())}: ' + ' + '.join(names[i] for i in np.nonzero(z)[0])[:300])
