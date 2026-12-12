"""Per-slot probe: P_k bits (24) as GF(2)-linear functions of the qubits, over the shots where slot k is well defined."""
import sys, numpy as np
from model import read_truth, read_snaps
from linfun import solve_linear
import cfmodel as M
pre, ops = sys.argv[1], [int(v) for v in sys.argv[2].split(',')]
mode = sys.argv[3]; which = sys.argv[4].split(',') if len(sys.argv) > 4 else None
nq, snaps = read_snaps(pre + '_snaps.bin')
ns = next(iter(snaps.values())).shape[1]
K, PH, POS, VAL, SYN = read_truth(pre + '_truth.bin', ns)
Om, La = M.om_la(K, POS, VAL)
num, den = (La, Om) if mode == 'inv' else (Om, La)
for name, order in M.orders().items():
    if which and name not in which: continue
    P, V, _, _ = M.cf(num, den, order)
    for op in ops:
        Q = snaps[op].T.astype(np.uint8); res = []
        for k, (a, b) in enumerate(P):
            sel = V[k]
            if sel.sum() < 1000: res.append('-'); continue
            T = np.stack([((w >> bit) & 1).astype(np.uint8) for w in (a, b) for bit in range(12)], 1)[sel]
            _, _, ok, rank = solve_linear(Q[sel], T)
            res.append(str(int(ok.sum())))
        print(f'{mode} {name:14s} op {op:>11,}: {" ".join(res)}', flush=True)
