"""Error_2 when only one group of a 9x127x45 fit is cut into two 63-vector halves (spectral bisection, the rest intact)."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'chem_fit'))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from als import ALS
from split import bisect

z = np.load(sys.argv[1])
U, W = np.asarray(z['U'], np.float64), np.asarray(z['W'], np.float64)
als = ALS()
R, B, C = W.shape
Ph = als.phi(U)
base = np.einsum('rbc,rbp->rcp', W, Ph)                  # (R,C,P)
rng = np.random.default_rng(0)
print(f'intact: {1e3 * als.error(U, W):.3f} mHa')
for r in range(R):
    u = U[r] / np.linalg.norm(U[r], axis=1, keepdims=True)
    M = W[r] @ W[r].T
    K = (u @ u.T) ** 2
    keep = np.argsort(np.diag(M))[::-1][:B - 1]
    S = M[np.ix_(keep, keep)] ** 2 * (1 + K[np.ix_(keep, keep)] ** 2)
    np.fill_diagonal(S, 0)
    a = bisect(S, rng, 'spectral')
    rows = []
    for t in range(R):
        if t != r:
            rows.append(base[t])
    for side in (1, 0):
        idx = keep[a == side]
        rows.append(np.einsum('bc,bp->cp', W[r][idx], Ph[r][idx]))   # same weights, cross terms dropped
    A = np.concatenate(rows, 0)
    H = A.T @ A - als.T
    # the same group with its own copies kept but the dropped (127th) vector removed only
    idx = keep
    A2 = np.concatenate([base[t] for t in range(R) if t != r] + [np.einsum('bc,bp->cp', W[r][idx], Ph[r][idx])], 0)
    H2 = A2.T @ A2 - als.T
    print(f'group {r}: cut alone -> {1e3 * np.sqrt(np.sum(H * H)):9.3f} mHa   (drop weakest vector only: {1e3 * np.sqrt(np.sum(H2 * H2)):.3f})', flush=True)
