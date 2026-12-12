import sys, numpy as np
sys.path.insert(0, sys.argv[1]); from model import *; from linfun import *; from polyk import *; from nodesplit import *
pre = sys.argv[2]; op = int(sys.argv[3])
nodes = np.load(pre + '_nodes.npy')
Q = [[int(g), int(b), 1] for g, b, _ in nodes]
nq, snaps = read_snaps(pre + '_snaps.bin'); ns = next(iter(snaps.values())).shape[1]
K, PH, POS, VAL, SYN = read_truth(pre + '_truth.bin', ns)
SB = np.zeros((ns, 840), np.uint8)
for r in range(70):
    for b in range(12): SB[:, 12 * r + b] = (SYN[:, r] >> b) & 1
bits = snaps[op]; live = [q for q in range(nq) if bits[q].any() and not bits[q].all()]
coef, const, ok, rank = solve_linear(SB, bits[live].T.copy()); A = functional_polys(coef[ok], dual_basis())
lin = [q for q, o in zip(live, ok) if o]
print('op', op, 'linear qubits', lin)
for k in range(len(lin)):
    p = norm([int(c) for c in A[k]]); v = 0
    while p and p[0] == 0: p = p[1:]; v += 1
    mults = []
    for qd in Q:
        m = 0; r = p
        while True:
            qq, rr = divmod_(r, qd)
            if rr: break
            r = qq; m += 1
        mults.append(m)
    print(f'qubit {lin[k]}: deg {deg(p)} x^{v}; multiplicities of the 17 nodes: {mults}; leftover deg {deg(r)}')
    if k >= 3: break
