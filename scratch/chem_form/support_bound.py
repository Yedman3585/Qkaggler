"""Lower bound on error_2 if every two-body vector is confined to allowed site unions.

A pair (p,q) whose sites are never together in one vector has X_pq = 0 in every X_rc, so the fit is zero on the
whole row and column of T' at that pair:  err^2 >= 2 sum_{a in NR} |T'_a|^2 - |T'_{NR,NR}|^2.
Site pairs are added greedily by the T' mass they unlock.
"""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'chem_fit'))
from target import load
from fitlib import SITES
z = load(); T = z['Tw']; ii, jj = z['i'], z['j']
N = 76
site = np.full(N, -1)
for s, o in enumerate(SITES):
    site[o] = s
assert (site >= 0).all()
S = len(SITES)
sp = np.stack([np.minimum(site[ii], site[jj]), np.maximum(site[ii], site[jj])], 1)
key = sp[:, 0] * S + sp[:, 1]
row2 = np.sum(T ** 2, axis=1)
def bound(allowed):
    nr = ~np.isin(key, allowed)
    return 1e3 * np.sqrt(max(2 * row2[nr].sum() - np.sum(T[np.ix_(nr, nr)] ** 2), 0))
intra = np.unique(key[sp[:, 0] == sp[:, 1]])
print(f'{S} sites; only intra-site pairs: bound {bound(intra):.1f} mHa')
inter = np.unique(key[sp[:, 0] != sp[:, 1]])
mass = {k: row2[key == k].sum() for k in inter}
order = sorted(inter, key=lambda k: -mass[k])
allowed = list(intra)
for n, k in enumerate(order, 1):
    allowed.append(k)
    if n in (5, 10, 20, 30, 40, 60, 80, 100, 130, 160, 190) or n == len(order):
        print(f'  + top {n:3d} site pairs (of {len(order)}): bound {bound(np.array(allowed)):8.2f} mHa   last pair {divmod(k, S)}')
