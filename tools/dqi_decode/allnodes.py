"""Factor the common divisor of linear-qubit functionals at successive snapshots into quadratic nodes; report the
order in which nodes appear (= order consumed)."""
import sys, numpy as np
sys.path.insert(0, sys.argv[1]); from model import *; from linfun import *; from polyk import *; from nodesplit import *
pre = sys.argv[2]; nsample = int(sys.argv[3])
nq, snaps = read_snaps(pre + '_snaps.bin'); ns = next(iter(snaps.values())).shape[1]
K, PH, POS, VAL, SYN = read_truth(pre + '_truth.bin', ns)
SB = np.zeros((ns, 840), np.uint8)
for r in range(70):
    for b in range(12): SB[:, 12 * r + b] = (SYN[:, r] >> b) & 1
dual = dual_basis(); seen = []; first = {}
for op in sorted(snaps):
    bits = snaps[op]
    live = [q for q in range(nq) if bits[q].any() and not bits[q].all()]
    coef, const, ok, rank = solve_linear(SB, bits[live].T.copy())
    if not ok.any(): print(f'op {op:,}: no linear qubits'); continue
    A = functional_polys(coef[ok], dual)
    rng = np.random.default_rng(0); pick = rng.choice(int(ok.sum()), size=min(nsample, int(ok.sum())), replace=False)
    g = None
    for k in pick:
        p = norm([int(c) for c in A[k]]); g = p if g is None else gcd(g, p)
    while g and g[0] == 0: g = g[1:]
    if deg(g) <= 0: print(f'op {op:,}: gcd trivial'); continue
    # keep only the squarefree quadratic part
    x24 = powmod_x(24, g); x12 = powmod_x(12, g)
    g2 = gcd(g, add(x24, [0, 1])); g1 = gcd(g, add(x12, [0, 1]))
    quad, _ = divmod_(g2, g1) if deg(g1) > 0 else (g2, None)
    facs = [tuple(monic(f)) for f in split_quadratics(quad)] if deg(quad) > 0 else []
    new = [f for f in facs if f not in first]
    for f in new: first[f] = op; seen.append(f)
    print(f'op {op:,}: linear {int(ok.sum())}, gcd deg {deg(g)}, quadratic nodes {len(facs)}, new: {[(f[0], f[1]) for f in new]}')
print('node order (gamma, beta) for x^2 + beta x + gamma:')
for i, f in enumerate(seen): print(i, f[0], f[1], first[f])
np.save(pre + '_nodes.npy', np.array([[f[0], f[1], first[f]] for f in seen], np.int64))
