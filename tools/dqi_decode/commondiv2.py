"""For each snapshot: linear qubits, their functionals, and the common divisor (gcd) of all functionals / x."""
import sys, numpy as np
sys.path.insert(0, sys.argv[1]); from model import *; from linfun import *; from polyk import *
pre = sys.argv[2]; nsample = int(sys.argv[3])
nq, snaps = read_snaps(pre + '_snaps.bin'); ns = next(iter(snaps.values())).shape[1]
K, PH, POS, VAL, SYN = read_truth(pre + '_truth.bin', ns)
SB = np.zeros((ns, 840), np.uint8)
for r in range(70):
    for b in range(12): SB[:, 12 * r + b] = (SYN[:, r] >> b) & 1
dual = dual_basis()
sys.path.insert(0, sys.argv[4]); import opsmm
ops_, _, _, _, _ = opsmm.load(sys.argv[5])
BASE = int(sys.argv[6]); code = np.asarray(ops_["code"][BASE:int(sys.argv[7])]); ct = np.concatenate([[0], np.cumsum(np.isin(code, (2, 5, 7)))])
tof = {}
for op in sorted(snaps):
    bits = snaps[op]
    live = [q for q in range(nq) if bits[q].any() and not bits[q].all()]
    coef, const, ok, rank = solve_linear(SB, bits[live].T.copy())
    lin = [q for q, o in zip(live, ok) if o]
    A = functional_polys(coef[ok], dual)
    rng = np.random.default_rng(0); pick = rng.choice(len(lin), size=min(nsample, len(lin)), replace=False)
    g = None
    for k in pick:
        p = norm([int(c) for c in A[k]])
        g = p if g is None else gcd(g, p)
    g = g or []
    while g and g[0] == 0: g = g[1:]
    # quadratic factors of g of the form x^2+x+k: find t with g(t+theta)=0
    Z = eval_at_nodes(np.array([g + [0] * (71 - len(g))], np.int64))[0] if g else np.zeros(4096, bool)
    ts = sorted(set(int(t) & ~1 for t in np.flatnonzero(Z)))
    print(f'op {op:>11,} T {ct[op - BASE]:6d}: live {len(live):4d} linear {len(lin):4d} nonlinear {len(live) - len(lin):3d} | gcd/x^v degree {deg(g):3d}; x^2+x+k nodes (even t): {ts}')
