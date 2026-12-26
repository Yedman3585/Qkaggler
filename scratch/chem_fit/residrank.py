"""How much of the residual T - A^T A a PSD rank-k addition could remove (ignores the THC basis constraint)."""
import sys, numpy as np
from target import load
z = load(); T = z['Tw']; ii, jj, sm = z['i'], z['j'], z['sm']
f = np.load(sys.argv[1]); U, W = f['U'], f['W']
u = U / np.linalg.norm(U, axis=2, keepdims=True)
ph = u[:, :, ii] * u[:, :, jj] * sm
A = np.einsum('rbc,rbp->rcp', W, ph).reshape(-1, len(ii))
Rm = T - A.T @ A
ev, V = np.linalg.eigh(Rm)
tot = np.sum(ev ** 2)
pos = np.sort(ev[ev > 0])[::-1]
print('error_2', 1e3 * np.sqrt(tot), ' positive eig^2 share', np.sum(pos ** 2) / tot, ' #pos', len(pos))
for k in (10, 45, 90, 135, 200, 400):
    left = tot - np.sum(pos[:k] ** 2)
    print(f'  + PSD rank {k:3d}: error {1e3*np.sqrt(left):.2f} mHa')
# support of top residual eigenvectors over orbitals
top = V[:, np.argsort(ev)[::-1][:45]]
w_orb = np.zeros(76)
for k in range(top.shape[1]):
    v = top[:, k] ** 2
    np.add.at(w_orb, ii, v / 2); np.add.at(w_orb, jj, v / 2)
o = np.argsort(w_orb)[::-1]
print('orbital weight of top-45 missing components:', [(int(x), round(float(w_orb[x] / 45), 3)) for x in o[:16]])
