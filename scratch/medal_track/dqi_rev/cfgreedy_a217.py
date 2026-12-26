"""Greedy CF slot-order recovery for a2171054 (DQI reverse engineering, 25.12).

Same method as tools/dqi_decode/cfgreedy.py (extend the slot prefix by the node whose quotient P_k is stored as a
GF(2)-linear function of the qubits at a snapshot), with the a2171054 node set from allnodes.py.

usage: python cfgreedy_a217.py DQI_DECODE_DIR PREFIX OP [prefix,slots] [--scan OP1,OP2,...]
  --scan: only test slot 0 (all nodes) at each listed op and print the best hit counts.
"""
import sys

import numpy as np

sys.path.insert(0, sys.argv[1])
import cfmodel as M  # noqa: E402
from linfun import solve_linear  # noqa: E402
from model import read_snaps, read_truth  # noqa: E402

A217 = [2066, 2126, 2320, 2326, 2048, 2054, 2120, 2392, 2398, 2138, 2378, 2308, 2068, 2380, 2306, 3104, 2140]
M.GAMMAS[:] = A217          # in place: the default arguments of om_la / cf see it too

pre = sys.argv[2]
args = sys.argv[3:]
scan = None
if "--scan" in args:
    i = args.index("--scan")
    scan = [int(v) for v in args[i + 1].split(",")]
    args = args[:i] + args[i + 2:]
op = int(args[0])
prefix = [int(v) for v in args[1].split(",")] if len(args) > 1 and args[1] else []

nq, snaps = read_snaps(pre + "_snaps.bin")
ns = next(iter(snaps.values())).shape[1]
K, PH, POS, VAL, SYN = read_truth(pre + "_truth.bin", ns)
Om, La = M.om_la(K, POS, VAL)


def bits24(a, b):
    return np.stack([((w >> bit) & 1).astype(np.uint8) for w in (a, b) for bit in range(12)], 1)


def probe(Q, num, den, base, cands):
    hits = []
    for c in cands:
        P1, V1, _, _ = M.cf(num, den, [c])
        sel = base & V1[0]
        if sel.sum() < 1000:
            continue
        a, b = P1[0]
        _, _, ok, _ = solve_linear(Q[sel], bits24(a, b)[sel])
        if ok.sum() > 0:
            hits.append((int(ok.sum()), c, int(sel.sum())))
    hits.sort(reverse=True)
    return hits


if scan:
    for o in scan:
        Q = snaps[o].T.astype(np.uint8)
        for mode, (nm, dn) in (("inv", (La, Om)), ("dir", (Om, La))):
            h = probe(Q, nm, dn, np.ones(ns, bool), range(17))
            print(f"op {o:,} {mode}: slot-0 hits {h[:4]}", flush=True)
    sys.exit(0)

order = list(prefix)
while len(order) < 34:
    if order:
        P, V, num, den = M.cf(La, Om, order)
        base = V[-1]
    else:
        num, den, base = La, Om, np.ones(ns, bool)
    Q = snaps[op].T.astype(np.uint8)
    hits = probe(Q, num, den, base, [c for c in range(17) if order.count(c) < 2])
    print(f"slot {len(order)}: hits {hits[:4]}", flush=True)
    if not hits or hits[0][0] < 24:
        break
    order.append(hits[0][1])
print("order", order)
print("gammas", [A217[i] for i in order])
