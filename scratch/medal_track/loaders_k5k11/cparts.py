"""Structure of the planted c_j = bit5 ^ bit6 functions (same for every word batch k >= 1).

For each j: separable part alpha_j(l) + beta_j(h) (lb = 3) and the rank-1 part for j = 3, 4; whether beta_j and the
rank-1 factors are in span{1, h bits} and in the high-cache span of a given loader (sched-style simulation).
    python cparts.py submission.npz [K.kmx K]
"""
import sys
import numpy as np
sys.path.insert(0, __file__.rsplit('/', 1)[0])
from moderank import rank_gf2
from sched import Basis, parse

N = 1219
L = 8
H = 153
Hf = N // L


def vec(v):
    return int(''.join('1' if x else '0' for x in np.asarray(v)[::-1]), 2)


with np.load(sys.argv[1]) as z:
    W = np.asarray(z['angle_words'], dtype=np.int64)
addr = np.arange(N)
lin = Basis()
lin.add(vec(np.ones(H, dtype=np.uint8)))
for i in range(3, 11):
    lin.add(vec((np.arange(H) >> (i - 3)) & 1))
cs = []
for j in range(5):
    w = W[:, j]
    c = (((w >> 5) ^ (w >> 6)) & 1).astype(np.uint8)
    cs.append(c)
    F = np.zeros((L, H), dtype=np.uint8)
    for a in range(N):
        F[a % L, a // L] = c[a]
    # separable fit on full rows: beta(h) = F[0][h], alpha(l) = F[l][0] - F[0][0]
    beta = F[0].copy()
    alpha = F[:, 0] ^ F[0, 0]
    R = F[:, :Hf] ^ beta[None, :Hf] ^ alpha[:, None]
    print(f'c_{j}: ones {int(c.sum())}, interaction rank {rank_gf2(R)}; alpha(l) = {alpha.tolist()}; '
          f'beta nonlinear (not in span 1,h bits): {bool(lin.reduce(vec(beta)))}')
    if rank_gf2(R) == 1:
        rows = [l for l in range(L) if R[l].any()]
        v = R[rows[0]]
        u = [int(R[l].any()) for l in range(L)]
        print(f'     rank-1 part u(l) = {u}, v(h) nonlinear: {bool(lin.reduce(vec(np.append(v, 0))))}, |v| = {int(v.sum())}')
    cs[-1] = (c, alpha, beta)
# independence of the betas from each other
b = Basis(); b.piv = dict(lin.piv)
print('betas adding new directions in order:', [b.add(vec(cs[j][2])) for j in range(5)])
if len(sys.argv) > 3:
    regs, ops = parse(sys.argv[2])
    print('loader', sys.argv[2], 'uses bit-6 wires as CCX controls:',
          sum(1 for op, q in ops if op == 'CCX' and any(x in (17, 24, 31, 38, 45) for x in q[:2])),
          'as CCX targets:', sum(1 for op, q in ops if op == 'CCX' and q[2] in (17, 24, 31, 38, 45)),
          'as CX sources:', sum(1 for op, q in ops if op == 'CX' and q[0] in (17, 24, 31, 38, 45)),
          'as CX targets:', sum(1 for op, q in ops if op == 'CX' and q[1] in (17, 24, 31, 38, 45)))
