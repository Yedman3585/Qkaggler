"""Packed, weighted DF-THC target for FeMoCo76: error_2 = || A'^T A' - T' ||_F.

A'[(r,c), p] = sqrt(m_p) * sum_b w[r,b,c] u[r,b,i_p] u[r,b,j_p],   p = (i_p >= j_p),
m_p = 1 on diagonal pairs, 2 off-diagonal;  T' = diag(sqrt m) T diag(sqrt m) with
T[pq,rs] = tei[p,q,r,s] + S[p,q] d_rs / 2 + d_pq S[r,s] / 2  (the verifier's shifted target).
Built once from the verifier's FCIDUMP and fixed shifts, cached as target.npz (float64).
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
VER = HERE.parents[1] / 'verifiers'
CACHE = HERE / 'target.npz'
N = 76


def build():
    sys.path.insert(0, str(VER))
    from dfthcsos.scoreinfra.reference import load_reference
    ref = load_reference(VER / 'dfthcsos' / 'FeMoCo76o113e.fcidump')
    sh = np.load(VER / 'dfthcsos' / 'FeMoCo76o113e.fixed_shifts.npz')
    S = np.asarray(sh['S'], np.float64)
    tei = np.asarray(ref['tei'], np.float64)
    full = tei.copy()
    d = np.arange(N)
    full[:, :, d, d] += 0.5 * S[:, :, None]
    full[d, d, :, :] += 0.5 * S[None, :, :]
    i, j = np.tril_indices(N)
    T = full[i, j][:, i, j]
    sm = np.sqrt(np.where(i == j, 1.0, 2.0))
    Tw = T * sm[:, None] * sm[None, :]
    Tw = 0.5 * (Tw + Tw.T)
    np.savez(CACHE, Tw=Tw, i=i, j=j, sm=sm, S=S, oei=np.asarray(ref['oei']), beta_1=float(sh['beta_1']))
    return Tw


def load():
    if not CACHE.exists():
        build()
    z = np.load(CACHE)
    return {k: z[k] for k in z.files}


if __name__ == '__main__':
    Tw = build() if not CACHE.exists() else load()['Tw']
    ev = np.linalg.eigvalsh(Tw)[::-1]
    print('|T|_F', np.linalg.norm(Tw), 'neg eig sum sq', np.sum(ev[ev < 0] ** 2) ** 0.5, 'n neg', (ev < 0).sum())
    pos = ev[ev > 0]
    neg2 = np.sum(ev[ev < 0] ** 2)
    for K in (100, 200, 300, 360, 405, 450, 500, 600, 800, 1000):
        tail = np.sum(pos[K:] ** 2) + neg2
        print(f'rank {K:5d}: best PSD error {1e3*np.sqrt(tail):10.3f} mHa   lambda_K {pos[K-1]:.3e}')
    np.save(HERE / 'spectrum.npy', ev)
