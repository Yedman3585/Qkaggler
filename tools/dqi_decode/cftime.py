"""When does each CF quotient P_k appear? Per snapshot, count stored bits of each P_k (valid shots only)."""
import sys, numpy as np
from model import read_truth, read_snaps
from linfun import solve_linear
import cfmodel as M
ORDER = [0, 0, 1, 1, 13, 13, 11, 11, 10, 10, 15, 15, 7, 7, 8, 8, 9, 9, 6, 6, 14, 14, 12, 12, 16, 16, 4, 4, 5, 5, 3, 3, 2, 2]
pre = sys.argv[1]
nq, snaps = read_snaps(pre + '_snaps.bin')
ops = sorted(snaps) if len(sys.argv) < 3 else [int(v) for v in sys.argv[2].split(',')]
ns = next(iter(snaps.values())).shape[1]
K, PH, POS, VAL, SYN = read_truth(pre + '_truth.bin', ns)
Om, La = M.om_la(K, POS, VAL)
P, V, _, _ = M.cf(La, Om, ORDER)
groups = {}
for k in range(33):
    key = int(V[k].sum()); groups.setdefault(key, []).append(k)
log = open(pre + '_cftime.txt', 'w')
for op in ops:
    Q = snaps[op].T.astype(np.uint8); found = {}
    for key, ks in groups.items():
        sel = V[ks[0]]
        T = np.stack([((w >> bit) & 1).astype(np.uint8) for k in ks for w in P[k] for bit in range(12)], 1)[sel]
        _, _, ok, _ = solve_linear(Q[sel], T)
        for i, k in enumerate(ks): found[k] = int(ok[24 * i:24 * i + 24].sum())
    s = ''.join('#' if found[k] == 24 else ('.' if found[k] == 0 else '+') for k in range(33))
    full = [k for k in range(33) if found[k] == 24]
    print(f'op {op:>11,}: {s}  ({len(full)} full)', flush=True)
    log.write('%d %d %s\n' % (op, len(full), ' '.join(map(str, full)))); log.flush()
