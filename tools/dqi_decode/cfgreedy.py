"""Greedy recovery of the CF slot order: extend the known prefix one slot at a time by the node whose P is stored."""
import sys, numpy as np
from model import read_truth, read_snaps
from linfun import solve_linear
import cfmodel as M
pre, op = sys.argv[1], int(sys.argv[2])
prefix = [int(v) for v in sys.argv[3].split(',')] if len(sys.argv) > 3 and sys.argv[3] else []
nq, snaps = read_snaps(pre + '_snaps.bin')
ns = next(iter(snaps.values())).shape[1]
K, PH, POS, VAL, SYN = read_truth(pre + '_truth.bin', ns)
Om, La = M.om_la(K, POS, VAL)
Q = snaps[op].T.astype(np.uint8)
order = list(prefix)
while len(order) < 34:
    P, V, num, den = M.cf(La, Om, order) if order else (None, [np.ones(ns, bool)], La, Om)
    base = V[-1] if order else np.ones(ns, bool)
    hits = []
    for c in range(17):
        if order.count(c) >= 2: continue
        P1, V1, _, _ = M.cf(num, den, [c])
        sel = base & V1[0]
        if sel.sum() < 1000: continue
        a, b = P1[0]
        T = np.stack([((w >> bit) & 1).astype(np.uint8) for w in (a, b) for bit in range(12)], 1)[sel]
        _, _, ok, _ = solve_linear(Q[sel], T)
        if ok.sum() > 0: hits.append((int(ok.sum()), c, int(sel.sum())))
    hits.sort(reverse=True)
    print(f'slot {len(order)}: hits {hits[:4]}', flush=True)
    if not hits or hits[0][0] < 24: break
    order.append(hits[0][1])
print('order', order)
print('gammas', [M.GAMMAS[i] for i in order])
