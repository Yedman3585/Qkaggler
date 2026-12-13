"""Orbital clusters from the target itself: exchange-like K_pq = (pq|pq) and Coulomb J_pq = (pp|qq)."""
import numpy as np
from target import load
z = load(); T = z['Tw']; i, j, sm = z['i'], z['j'], z['sm']
N = 76
idx = {}
for k, (a, b) in enumerate(zip(i, j)):
    idx[(a, b)] = k; idx[(b, a)] = k
K = np.zeros((N, N)); J = np.zeros((N, N))
for p in range(N):
    for q in range(N):
        kp = idx[(p, q)]
        K[p, q] = T[kp, kp] / (sm[kp] ** 2)
        J[p, q] = T[idx[(p, p)], idx[(q, q)]]
np.fill_diagonal(K, 0)
np.save('K_exchange.npy', K); np.save('J_coulomb.npy', J)
for p in range(N):
    o = np.argsort(K[p])[::-1][:6]
    print(f'{p:2d}: ' + ' '.join(f'{q:2d}({K[p,q]:.3f})' for q in o), f'  J_pp {J[p,p]:.3f}')
