"""Per-group orbital coverage: c_rp = sum_b |w_rb| u_rbp^2 normalized; effective number of orbitals per group,
and overlap of coverage between groups."""
import sys, numpy as np
for path in sys.argv[1:]:
    f = np.load(path); U = f['U'][..., :76]; W = f['W']
    u = U / np.linalg.norm(U, axis=2, keepdims=True)
    wn = np.linalg.norm(W, axis=2)                       # (R,B)
    cov = np.einsum('rb,rbp->rp', wn, u ** 2)
    cov /= cov.sum(1, keepdims=True)
    eff = 1 / np.sum(cov ** 2, axis=1)
    print(path, 'effective orbitals per group', np.round(eff, 1))
    top = [np.argsort(c)[::-1][:8] for c in cov]
    for r in range(len(cov)):
        print('  group', r, 'top orbitals', top[r], 'share top8', round(float(np.sort(cov[r])[::-1][:8].sum()), 2))
