"""Matrix ranks of the top eigenvectors of T' (as 76x76 symmetric matrices): how many rank-one terms each needs."""
import numpy as np
z = np.load("tprime_eig.npz")
ev, V, i0, i1 = z["ev"], z["V"].astype(np.float64), z["iu0"], z["iu1"]
order = np.argsort(ev)[::-1]
N = 76
sm = np.where(i0 == i1, 1.0, np.sqrt(2.0))
tot = np.sum(ev[ev > 0] ** 2)
print(f"sum lambda^2 (pos) {tot:.4e}; top-1 share {ev[order[0]]**2/tot:.3f}")
cum = 0.0
for n, k in enumerate(order[:60]):
    v = V[:, k] / sm
    M = np.zeros((N, N)); M[i0, i1] = v; M[i1, i0] = v
    mu = np.linalg.eigvalsh(M); a = np.sort(np.abs(mu))[::-1]
    c = np.cumsum(a ** 2) / np.sum(a ** 2)
    r99 = int(np.searchsorted(c, 0.99)) + 1; r999 = int(np.searchsorted(c, 0.999)) + 1
    tr = np.trace(M) / np.sqrt(N) / np.linalg.norm(M)
    cum += ev[k] ** 2
    if n < 25 or n % 5 == 0:
        print(f"{n:3d} lam {ev[k]:9.4f}  cum {cum/tot:.4f}  rank99 {r99:3d} rank999 {r999:3d}  pos/neg {np.sum(mu>1e-9*a[0]):2d}/{np.sum(mu<-1e-9*a[0]):2d}  <I> {tr:+.3f}")
