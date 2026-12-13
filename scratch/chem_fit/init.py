"""Own seeds for a (R, B, C) DF-THC structure (no public table involved).

Leaves: T' = sum_k lam_k v_k v_k^T (eigh); leaf k as a pair-space row is sqrt(lam_k) v_k.
Groups get leaves by `assign` (rr = round robin over the sorted leaves, blocks = consecutive).
Each group's B bases are chosen from a candidate set by simultaneous OMP on its leaves' rows,
then each copy's weights are the least-squares fit of its leaf on the chosen pair vectors.
cand = eig: eigenvectors of the group's leaves (+ unit vectors);  cand = pairs: unit vectors
plus (e_p +- e_q)/sqrt2 on the strongest off-diagonal pairs.
"""
from __future__ import annotations
import numpy as np
from target import load

N = 76


def leaves(z, K):
    lam, V = np.linalg.eigh(z['Tw'])
    order = np.argsort(lam)[::-1][:K]
    lam = np.clip(lam[order], 0, None)
    return (V[:, order] * np.sqrt(lam)).T          # (K, P) pair-space rows


def unpack(a, z):
    X = np.zeros((N, N)); X[z['i'], z['j']] = a / z['sm']; X[z['j'], z['i']] = a / z['sm']
    return X


def phi(u, z):
    """weighted pair vectors of unit vectors u (K, N) -> (K, P)"""
    return u[:, z['i']] * u[:, z['j']] * z['sm']


def omp(cand, Y, B, z, fixed=None):
    Ph = phi(cand, z)
    nrm = np.linalg.norm(Ph, axis=1)
    keep = nrm > 1e-12
    cand, Ph, nrm = cand[keep], Ph[keep], nrm[keep]
    Pn = Ph / nrm[:, None]
    chosen = list(fixed) if fixed is not None else []
    R = Y.copy()
    if chosen:
        F = Ph[chosen]
        coef, *_ = np.linalg.lstsq(F.T, Y.T, rcond=None)
        R = Y - coef.T @ F
    while len(chosen) < B:
        score = np.sum((R @ Pn.T) ** 2, axis=0)
        score[chosen] = -1
        k = int(np.argmax(score))
        chosen.append(k)
        F = Ph[chosen]
        coef, *_ = np.linalg.lstsq(F.T, Y.T, rcond=None)
        R = Y - coef.T @ F
    return cand[chosen], coef.T, float(np.linalg.norm(R))     # coef.T: (C, B)


def seed(R, B, C, assign='rr', cand='eig', npairs=None, rng=None):
    z = load()
    rng = rng or np.random.default_rng(0)
    L = leaves(z, R * C)
    if assign == 'rr':
        groups = [list(range(r, R * C, R)) for r in range(R)]
    else:
        groups = [list(range(r * C, (r + 1) * C)) for r in range(R)]
    eye = np.eye(N)
    if cand == 'pairs':
        Tw = z['Tw']; i, j = z['i'], z['j']
        off = np.where(i != j)[0]
        rn = np.linalg.norm(Tw[off], axis=1)
        top = off[np.argsort(rn)[::-1][: (npairs or 2000)]]
        pv = []
        for p in top:
            a, b = i[p], j[p]
            pv.append((eye[a] + eye[b]) / np.sqrt(2)); pv.append((eye[a] - eye[b]) / np.sqrt(2))
        pool = np.vstack([eye, np.array(pv)])
    U = np.zeros((R, B, N)); W = np.zeros((R, B, C)); res = []
    for r, g in enumerate(groups):
        Y = L[g]
        if cand == 'eig':
            cs = [eye]
            for a in Y:
                ev, vec = np.linalg.eigh(unpack(a, z))
                o = np.argsort(np.abs(ev))[::-1][:40]
                cs.append(vec[:, o].T)
            pool_r = np.vstack(cs)
        else:
            pool_r = pool
        u, coef, rn = omp(pool_r, Y, B, z, fixed=list(range(N)) if cand == 'pairs' else None)
        U[r] = u; W[r] = coef.T; res.append(rn)
    return U, W, res


if __name__ == '__main__':
    import sys, time
    R, B, C = (int(a) for a in sys.argv[1:4])
    assign, cand, out = sys.argv[4], sys.argv[5], sys.argv[6]
    t = time.time()
    U, W, res = seed(R, B, C, assign, cand)
    np.savez(out, U=U, W=W)
    print('seed', out, 'group residuals', np.round(res, 4), 'time', round(time.time() - t, 1))
