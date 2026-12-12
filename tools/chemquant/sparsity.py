"""How sparse are the public chemistry factor vectors?  Per two-body vector u (unit, 76 dims): the number of
orbital components holding 99 / 99.9 / 99.99 % of |u|^2, and the share of Givens angles on the public tree that
are exactly 0 or pi (no rounding error, constant loader bits).  usage: sparsity.py submission.npz"""
import sys
import numpy as np

z = np.load(sys.argv[1], allow_pickle=False)
U, W, H2, E = z["U"], z["W"], z["H2_I"], z["tree_edges"]
R, B, N = U.shape
print("U", U.shape, "W", W.shape, "H2_I", H2.shape, "edges", E.shape)
V = U.reshape(-1, N).astype(np.float64)
nrm = np.linalg.norm(V, axis=1)
print(f"norms {nrm.min():.6f}..{nrm.max():.6f}")
V = V / nrm[:, None]
p = np.sort(V ** 2, axis=1)[:, ::-1]
cum = np.cumsum(p, axis=1)
for thr in (0.99, 0.999, 0.9999):
    k = (cum < thr).sum(1) + 1
    q = np.percentile(k, [10, 50, 90])
    print(f"components for {thr:.2%} of |u|^2: p10 {q[0]:.0f}  median {q[1]:.0f}  p90 {q[2]:.0f}  (of {N})")
# weight of each vector in the two-body sum (|W| summed over c, scaled by |H2_I|) to see if heavy vectors differ
wt = (np.abs(W) * np.abs(H2)[:, None, :]).sum(2).reshape(-1)
heavy = wt >= np.percentile(wt, 80)
k999 = (cum < 0.999).sum(1) + 1
print(f"99.9% support: heavy 20% of vectors median {np.median(k999[heavy]):.0f}, light 80% median {np.median(k999[~heavy]):.0f}")
# angles on the public tree (inverse of the verifier's decode), b7 grid step pi/64
th = np.zeros((V.shape[0], len(E)))
X = V.copy()
for t in range(len(E) - 1, -1, -1):
    pp, cc = E[t]
    a, b = X[:, pp].copy(), X[:, cc].copy()
    th[:, t] = np.arctan2(b, a)
    X[:, pp] = np.hypot(a, b)
    X[:, cc] = 0
step = np.pi / 64
w = np.round(np.mod(th, 2 * np.pi) / step).astype(int) % 128
off = np.abs(np.mod(th, 2 * np.pi) / step - np.round(np.mod(th, 2 * np.pi) / step))
print(f"angles on the b7 grid (|offset| < 1e-6 step): {np.mean(off < 1e-6):.3%}")
print(f"words 0 or 64 (theta 0 or pi): {np.mean((w == 0) | (w == 64)):.2%};  |sin theta| < 0.05: {np.mean(np.abs(np.sin(th)) < 0.05):.2%}")
print("root residual (should be +-1):", np.round(np.percentile(np.abs(X[:, 0]), [0, 50, 100]), 6))
