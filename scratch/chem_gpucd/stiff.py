"""Which angles are stiff?  First-order GN sensitivity of error_2^2 to each Givens angle:
s = ||dH/dtheta||^2 = 2(|dphi|^2 |g|^2 + (dphi.g)^2),  dphi = d(u u^T)/dtheta (packed),  g = A_r^T w_rb."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'chem_fit'))
from target import load
from givens import angles
z = load(); T = z['Tw']; ii, jj, sm = z['i'], z['j'], z['sm']; P = T.shape[0]; N = 76
f = np.load(sys.argv[1]); U = f['U']; W = np.asarray(f['W'], np.float64)
edges = np.load(sys.argv[2])['edges'] if len(sys.argv) > 2 else f['edges']
R, B, C = W.shape
u = (U / np.linalg.norm(U, axis=2, keepdims=True)).reshape(-1, N)
th = angles(u, edges)
ph = (u[:, ii] * u[:, jj] * sm).reshape(R, B, P)
A = np.einsum('rbc,rbp->rcp', W, ph)                       # (R,C,P)
g = np.einsum('rbc,rcp->rbp', W, A).reshape(-1, P)         # importance vectors
gn = np.linalg.norm(g, axis=1)
# derivative of u wrt each angle by finite differences in the angle (exact enough)
def decode(t):
    a = np.pi * t; v = np.zeros((t.shape[0], N)); v[:, 0] = 1
    co, si = np.cos(a), np.sin(a)
    for k, (p, c) in enumerate(edges):
        pv, cv = v[:, p].copy(), v[:, c].copy()
        v[:, p] = co[:, k] * pv - si[:, k] * cv; v[:, c] = si[:, k] * pv + co[:, k] * cv
    return v
h = 1e-6
S = np.zeros((u.shape[0], 75))
for k in range(75):
    t2 = th.copy(); t2[:, k] += h / np.pi
    du = (decode(t2) - decode(th)) / h
    uu = decode(th)
    dphi = (du[:, ii] * uu[:, jj] + uu[:, ii] * du[:, jj]) * sm
    S[:, k] = 2 * (np.sum(dphi ** 2, 1) * gn ** 2 + np.sum(dphi * g, 1) ** 2)
step2 = (np.pi / 64) ** 2 / 12                            # variance of uniform rounding error
flat = S.ravel(); o = np.argsort(flat)[::-1]
tot = flat.sum()
print(f'expected first-order damage of nearest rounding: {1e6*step2*tot:.0f} mHa^2  (sum of s * var)')
for q in (0.001, 0.01, 0.05, 0.2):
    n = int(q * flat.size); sel = o[:n]
    rows = np.unique(sel // 75)
    print(f'top {100*q:4.1f}% angles ({n}): {flat[sel].sum()/tot:.3f} of the damage, from {len(rows)} vectors')
rows = np.unique(o[:int(0.01 * flat.size)] // 75)
mx = np.abs(u).max(1); pr = 1 / np.sum(u ** 4, 1)
print(f'|g| all: median {np.median(gn):.3f}  p90 {np.percentile(gn,90):.3f}  max {gn.max():.3f}')
print(f'stiff vectors: |g| median {np.median(gn[rows]):.3f}  PR median {np.median(pr[rows]):.2f} (all {np.median(pr):.2f})  max|u| median {np.median(mx[rows]):.3f}')
print('stiff vectors per group', np.bincount(rows // B, minlength=R).tolist())
damage_by_vec = S.sum(1) * step2 * 1e6
oo = np.argsort(damage_by_vec)[::-1]
cs = np.cumsum(damage_by_vec[oo]) / damage_by_vec.sum()
print('vectors carrying 50/80/95% of damage:', [int(np.searchsorted(cs, x)) + 1 for x in (0.5, 0.8, 0.95)])
