"""Naive b7 rounding of a continuous fit on a Givens tree, then exact weight re-solve (ALS)."""
import sys, numpy as np
from als import ALS
from givens import angles, reconstruct, mst_tree
z = np.load(sys.argv[1]); U, W = z['U'], z['W']
brot = int(sys.argv[2]) if len(sys.argv) > 2 else 7
R, B, N = U.shape
u = (U / np.linalg.norm(U, axis=2, keepdims=True)).reshape(-1, N)
als = ALS()
K = np.load('K_exchange.npy'); J = np.load('J_coulomb.npy')
trees = {'chain': np.array([(i, i + 1) for i in range(N - 1)]), 'mstK': mst_tree(K + 1e-9), 'mstJ': mst_tree(J - np.diag(np.diag(J)))}
q = 2 ** (brot - 1)
print('continuous', 1e3 * als.error(U, W))
for name, e in trees.items():
    th = angles(u, e)
    wd = np.round(th * q) % (2 * q)
    zero = np.mean(wd == 0); half = np.mean((wd == q // 2) | (wd == 3 * q // 2))
    v = reconstruct(np.where(wd >= q, wd - 2 * q, wd) / q, e).reshape(R, B, N)
    e0 = als.error(v, W)
    W2 = als.sweep(v, W, sweeps=3)
    print(f'{name:6s}: words==0 {zero:.3f}, ==+-pi/2 {half:.3f}; rounded {1e3*e0:.1f} -> ALS {1e3*als.error(v, W2):.1f} mHa', flush=True)
