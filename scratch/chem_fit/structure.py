"""How T' splits over diagonal (pp) and off-diagonal (pq) pairs."""
import numpy as np
from target import load
z = load(); Tw = z['Tw']; i = z['i']; j = z['j']
d = i == j; o = ~d
print('|T|', np.linalg.norm(Tw), ' |T_dd|', np.linalg.norm(Tw[np.ix_(d, d)]), ' |T_do|*sqrt2', np.sqrt(2)*np.linalg.norm(Tw[np.ix_(d, o)]), ' |T_oo|', np.linalg.norm(Tw[np.ix_(o, o)]))
rown = np.linalg.norm(Tw, axis=1)
ro = np.sort(rown[o])[::-1]
print('off-diag pair row norms: top', ro[:10])
for thr in (1e-1, 3e-2, 1e-2, 3e-3, 1e-3, 3e-4):
    print(f'  pairs with row norm > {thr:g}: {(ro > thr).sum()}')
# diag-block eigen
ev = np.linalg.eigvalsh(Tw[np.ix_(d, d)])[::-1]
print('T_dd eig top', ev[:8], ' count>1e-3', (ev > 1e-3).sum())
# how much of the top eigenvectors lives on diagonal pairs
w, V = np.linalg.eigh(Tw); w = w[::-1]; V = V[:, ::-1]
fr = np.sum(V[d] ** 2, axis=0)
for K in (1, 5, 10, 20, 50, 76, 100, 200, 405):
    print(f'eig {K:4d}: lambda {w[K-1]:.4e}  diag-pair weight of vec {fr[K-1]:.3f}  mean over top-K {fr[:K].mean():.3f}')
# orbital locality: |(pp|qq)| vs |(pq|pq)|
J = Tw[np.ix_(d, d)]
print('Coulomb J range', J.min(), J.max())
Kx = np.array([Tw[k, k] for k in np.where(o)[0]]) / 2.0
print('exchange-like (pq|pq) top', np.sort(Kx)[::-1][:10], ' >1e-3:', (Kx > 1e-3).sum(), ' >1e-2:', (Kx > 1e-2).sum())
