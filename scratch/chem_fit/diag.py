"""Structure diagnostics of a fit: u localization, per-group norm, diagonal-pair share."""
import sys
import numpy as np
from target import load
z = load(); i, j, sm, T = z['i'], z['j'], z['sm'], z['Tw']
d = i == j
lam, V = np.linalg.eigh(T); lam = lam[::-1]; V = V[:, ::-1]
for path in sys.argv[1:]:
    f = np.load(path)
    U = f['U']; W = f['W']
    if U.shape[2] != 76:
        U = U[..., :76]
    u = U / np.linalg.norm(U, axis=2, keepdims=True)
    pr = 1 / np.sum(u ** 4, axis=2)
    Ph = u[:, :, i] * u[:, :, j] * sm
    A = np.einsum('rbc,rbp->rcp', W, Ph)
    R = A.shape[0]
    H = A.reshape(-1, A.shape[-1]).T @ A.reshape(-1, A.shape[-1]) - T
    print(f'== {path}: error_2 {1e3*np.linalg.norm(H):.3f} mHa; PR mean {pr.mean():.2f} med {np.median(pr):.2f}; '
          f'share PR<1.5: {(pr<1.5).mean():.2f}')
    for r in range(R):
        Ar = A[r]
        g = np.linalg.norm(Ar.T @ Ar)
        dshare = np.sum(Ar[:, d] ** 2) / np.sum(Ar ** 2)
        # which eigen-leaves of T the group's rows live on: weight of projection onto top-K eigvecs
        proj = np.sum((Ar @ V[:, :405]) ** 2, axis=0)
        idx = np.argsort(proj)[::-1][:5]
        cn = np.sort(np.linalg.norm(Ar, axis=1))[::-1]
        print(f'  group {r}: |G_r| {g:7.3f}  diag share {dshare:.3f}  PR mean {pr[r].mean():.2f}  '
              f'copy norms top {np.round(cn[:3],3)} min {cn[-1]:.4f}  main leaves {idx}')
