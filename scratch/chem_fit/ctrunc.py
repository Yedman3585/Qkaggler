"""Truncate copies per group: W_r (B x C) -> best rank-C' factor of M_r = W_r W_r^T (exact for the X(x)X sum)."""
import sys, numpy as np
from als import ALS
z = np.load(sys.argv[1]); U, W = z['U'], z['W']
als = ALS()
print('base', 1e3 * als.error(U, W))
for r in range(W.shape[0]):
    s = np.linalg.svd(W[r], compute_uv=False)
    print(r, 'sv^2 share beyond 30:', round(float(np.sum(s[30:] ** 2) / np.sum(s ** 2)), 4), ' s[0,10,29,44]', np.round(s[[0, 10, 29, 44]], 4))
for Cn in map(int, sys.argv[2:]):
    Wn = np.zeros((W.shape[0], W.shape[1], Cn))
    for r in range(W.shape[0]):
        u_, s, vt = np.linalg.svd(W[r], full_matrices=False)
        Wn[r] = u_[:, :Cn] * s[:Cn]
    print('C', Cn, 'truncated', 1e3 * als.error(U, Wn))
    if len(sys.argv) > 3 or True:
        np.savez(sys.argv[1].replace('.npz', f'_C{Cn}.npz'), U=U, W=Wn)
