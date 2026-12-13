"""Where the residual H = A^T A - T lives: pair types and sites."""
import sys, numpy as np
from target import load
z = load(); T = z['Tw']; ii, jj, sm = z['i'], z['j'], z['sm']
f = np.load(sys.argv[1]); U, W = f['U'], f['W']
u = U / np.linalg.norm(U, axis=2, keepdims=True)
ph = u[:, :, ii] * u[:, :, jj] * sm
A = np.einsum('rbc,rbp->rcp', W, ph).reshape(-1, ph.shape[-1])
H = A.T @ A - T
tot = np.sum(H ** 2)
print('error_2', 1e3 * np.sqrt(tot))
# sites: metal shells + ligand clusters (from the exchange analysis)
sites = [[2,3,4,5,6],[16,17,18,19,20],[21,22,23,24,25],[26,27,28,29,30],[44,45,46,47,48],[49,50,51,52,53],[54,55,56,57,58],[68,69,70,71,72],
         [7,12,14],[8,13,15],[9,10,11],[31,32,34],[33,39,40],[41,42,43],[59,60,63],[61,62,66],[64,65,67],[35,36,37,38],[0,1],[73,74,75]]
site = np.full(76, -1)
for s, orbs in enumerate(sites):
    site[orbs] = s
assert (site >= 0).all()
diag = ii == jj
intra = site[ii] == site[jj]
ptype = np.where(diag, 0, np.where(intra, 1, 2))      # 0 diag pair, 1 intra-site off-diag, 2 inter-site off-diag
names = ['pp', 'pq same site', 'pq diff site']
print('share of |H|^2 by pair-type blocks:')
for a in range(3):
    for b in range(a, 3):
        m = np.ix_(ptype == a, ptype == b)
        v = np.sum(H[m] ** 2) * (1 if a == b else 2)
        print(f'  {names[a]:13s} x {names[b]:13s}: {v/tot:.3f}   (T share {np.sum(T[m]**2)*(1 if a==b else 2)/np.sum(T**2):.4f})')
# diag-diag block by same/different site of the two pairs
dd = np.where(diag)[0]
Hd = H[np.ix_(dd, dd)]
same = site[ii[dd]][:, None] == site[ii[dd]][None, :]
print('pp x pp: same-site share', np.sum(Hd[same] ** 2) / tot, ' diff-site', np.sum(Hd[~same] ** 2) / tot)
# per-orbital contribution
po = np.zeros(76)
rowsq = np.sum(H ** 2, axis=1)
np.add.at(po, ii, rowsq / 2); np.add.at(po, jj, rowsq / 2)
print('top orbitals by residual share', [(int(k), round(float(po[k] / tot), 3)) for k in np.argsort(po)[::-1][:12]])
# sign structure of the residual on the inter-site pq block
od = np.where(ptype == 2)[0]
Ho = H[np.ix_(od, od)]
ev = np.linalg.eigvalsh(Ho)
print('pq-diff block: |H|^2', np.sum(Ho**2), ' pos eig^2 share', np.sum(ev[ev > 0]**2) / np.sum(ev**2), ' top eig', ev[-5:], ' bottom', ev[:3])
To = T[np.ix_(od, od)]
Ao = A[:, od]
print('  |A^T A| on block', np.linalg.norm(Ao.T @ Ao), ' |T| on block', np.linalg.norm(To))
# which inter-site pairs carry it
rn = np.sum(Ho ** 2, axis=1)
top = np.argsort(rn)[::-1][:10]
print('  top pairs', [(int(ii[od[k]]), int(jj[od[k]]), round(float(rn[k] / np.sum(Ho**2)), 3)) for k in top])
print('  number of pairs carrying 50% / 90%:', np.searchsorted(np.cumsum(np.sort(rn)[::-1]) / rn.sum(), 0.5), np.searchsorted(np.cumsum(np.sort(rn)[::-1]) / rn.sum(), 0.9), 'of', len(od))
