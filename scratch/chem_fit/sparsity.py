"""How much accuracy hard-thresholding u costs (then exact weight re-solve by ALS sweeps)."""
import sys, numpy as np
from als import ALS
z = np.load(sys.argv[1]); U, W = z['U'], z['W']
als = ALS()
u = U / np.linalg.norm(U, axis=2, keepdims=True)
print('base', 1e3 * als.error(u, W))
for tau in (0.003, 0.01, 0.03, 0.06, 0.1):
    v = np.where(np.abs(u) >= tau, u, 0.0)
    v /= np.linalg.norm(v, axis=2, keepdims=True)
    nnz = (v != 0).sum(2)
    e0 = als.error(v, W)
    W2 = als.sweep(v, W, sweeps=2)
    print(f'tau {tau}: nnz mean {nnz.mean():.1f} med {np.median(nnz):.0f} max {nnz.max()}  error {1e3*e0:.2f} -> ALS {1e3*als.error(v, W2):.2f} mHa', flush=True)
