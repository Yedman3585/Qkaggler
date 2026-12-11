"""Probe the converter (synthesis output -> monic locator + Forney preimage) at snapshots.

usage: python convprobe.py PREFIX OPS [KMIN]
Candidates (35 K-coefficients each, 420 bits), tested as GF(2)-affine functions of the qubits on the shots with weight
>= KMIN (default 0):
  La      monic locator prod (x + X_j), coefficients 0..34 (La_K = 1 implicit)
  sig     reversed locator prod (1 + X_j x), coefficients 1..35
  Om      Omega = sum C_j prod_{i != j} (x + X_i), C_j = e_j X_j U(X_j)
  G[a,b]  the interpolant of w_j = e_j X_j^a U(X_j)^b at the X_j (degree < K)
  Gr[a,b] the same in the reversed variable (interpolant at 1/X_j)
"""
import sys
import numpy as np
from model import read_truth, read_snaps, EXP, ORDER, mul, inv
from linfun import solve_linear
import cfmodel as M


def interp(Xs, W, live):
    """Lagrange interpolant of W at Xs over the live columns; returns S x 35 coefficients."""
    S, n = Xs.shape
    out = np.zeros((S, 36), np.int64)
    for j in range(n):
        num = np.zeros((S, 36), np.int64); num[:, 0] = 1
        den = np.ones(S, np.int64)
        for i in range(n):
            if i == j: continue
            on = live[:, i]
            sh = np.zeros_like(num); sh[:, 1:] = num[:, :-1]
            new = sh ^ mul(Xs[:, i][:, None], num)
            num = np.where(on[:, None], new, num)
            den = np.where(on, mul(den, Xs[:, j] ^ Xs[:, i]), den)
        c = mul(W[:, j], inv(den))
        out ^= np.where(live[:, j][:, None], mul(c[:, None], num), 0)
    return out[:, :35]


def bits(coefs):
    return np.stack([((coefs[:, k] >> b) & 1) for k in range(coefs.shape[1]) for b in range(12)], 1).astype(np.uint8)


def main():
    pre = sys.argv[1]
    ops = [int(v) for v in sys.argv[2].split(',')]
    kmin = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    nq, snaps = read_snaps(pre + '_snaps.bin')
    ns = next(iter(snaps.values())).shape[1]
    K, PH, POS, VAL, SYN = read_truth(pre + '_truth.bin', ns)
    print('weights:', np.bincount(K, minlength=36)[25:].tolist(), '(25..35)')
    sel = K >= kmin
    Om, La = M.om_la(K, POS, VAL)
    live = np.arange(35)[None, :] < K[:, None]
    X = np.where(live, EXP[POS % ORDER], 0); E = np.where(live, VAL, 0)
    Xi = np.where(live, inv(X), 0)
    U = np.ones_like(X)
    for g in M.GAMMAS:
        qv = M.qeval(g, X); U = mul(U, mul(qv, qv))
    sig = np.zeros((ns, 36), np.int64)
    for s in range(ns):
        k = K[s]; sig[s, :k + 1] = La[s, :k + 1][::-1]
    cands = {'La': La[:, :35], 'sig': sig[:, 1:36], 'Om': Om[:, :35]}
    for a in (-2, -1, 0, 1, 2):
        for b in (0, 1):
            w = mul(E, mul(EXP[(a % ORDER) * np.where(live, (np.log2(1) * 0).astype(int), 0)] if False else 1, 1))
            w = E.copy()
            pw = X if a > 0 else Xi
            for _ in range(abs(a)): w = mul(w, pw)
            if b: w = mul(w, U)
            cands[f'G[{a},{b}]'] = interp(X, w, live)
            cands[f'Gr[{a},{b}]'] = interp(Xi, w, live)
    names = list(cands)
    T = np.concatenate([bits(cands[n]) for n in names], 1)
    for op in ops:
        Q = snaps[op].T.astype(np.uint8)
        _, _, f, rank = solve_linear(Q[sel], T[sel])
        out = []
        for i, n in enumerate(names):
            h = int(f[420 * i:420 * (i + 1)].sum())
            if h: out.append(f'{n}:{h}')
        print(op, f'rank {rank}', ' '.join(out) if out else '-', flush=True)


if __name__ == '__main__':
    main()
