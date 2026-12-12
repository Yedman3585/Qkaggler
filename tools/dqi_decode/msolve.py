"""Recover the classical multiplier M of the scan's value polynomial, G = M * Omega / Lambda' mod Lambda.

usage: python msolve.py PREFIX OP X GQUBITS [NUNK] [KLIST]
Root shots fix the 12x12 GF(2) map A' with G-bits = A'(c), c = e X U(X) the residue at X.  On shots of the listed
weights (default 35), y = A'^-1(G-bits) must equal sum_k mu_k w_k with w_k = sum_j X_j^k c_j L_j(X) and
mu_k = M_k / M(X).  Solves for mu over GF(2^12) and reports consistency and the recovered polynomial.
"""
import sys
import numpy as np
from model import read_truth, read_snaps, EXP, ORDER, mul, inv, smul
from linfun import solve_linear
import cfmodel as Mdl
from scanpos import b12


def gf2_inv(A):
    n = A.shape[0]; M = np.concatenate([A % 2, np.eye(n, dtype=np.int64)], 1)
    for c in range(n):
        p = next(r for r in range(c, n) if M[r, c])
        M[[c, p]] = M[[p, c]]
        for r in range(n):
            if r != c and M[r, c]: M[r] ^= M[c]
    return M[:, n:]


def solve_gf(Arows, b):
    """Least-rows Gaussian elimination over GF(2^12). Arows: list of lists (m x n), b: list. Returns (x, ok, rank)."""
    m, n = len(Arows), len(Arows[0])
    A = [list(r) + [bb] for r, bb in zip(Arows, b)]
    piv = []; row = 0
    for c in range(n):
        p = next((r for r in range(row, m) if A[r][c]), None)
        if p is None: continue
        A[row], A[p] = A[p], A[row]
        iv = int(inv(np.array([A[row][c]]))[0])
        A[row] = [smul(v, iv) for v in A[row]]
        for r in range(m):
            if r != row and A[r][c]:
                f = A[r][c]; A[r] = [v ^ smul(f, w) for v, w in zip(A[r], A[row])]
        piv.append(c); row += 1
    ok = all(A[r][n] == 0 for r in range(row, m))
    x = [0] * n
    for k, c in enumerate(piv): x[c] = A[k][n]
    return x, ok, row


def main():
    pre, op, x = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    gq = [int(v) for v in sys.argv[4].split(',')]
    nunk = int(sys.argv[5]) if len(sys.argv) > 5 else 35
    klist = [int(v) for v in sys.argv[6].split(',')] if len(sys.argv) > 6 else [35]
    nq, snaps = read_snaps(pre + '_snaps.bin'); ns = snaps[op].shape[1]
    K, PH, POS, VAL, SYN = read_truth(pre + '_truth.bin', ns)
    Gb = snaps[op][gq].T.astype(np.int64)
    live = np.arange(35)[None, :] < K[:, None]
    X = np.where(live, EXP[POS % ORDER], 0); E = np.where(live, VAL, 0)
    U = np.ones_like(X)
    for g in Mdl.GAMMAS:
        qv = Mdl.qeval(g, X); U = mul(U, mul(qv, qv))
    C = mul(mul(E, X), U)
    occ = live & (X == x); root = occ.any(1)
    cr = np.array([C[s][occ[s]][0] if root[s] else 0 for s in range(ns)])
    coef, const, ok, rank = solve_linear(b12(cr)[root], Gb[root].astype(np.uint8))
    print('root shots', int(root.sum()), 'A\' fit ok', int(ok.sum()), 'const', int(const.sum()))
    A = coef.astype(np.int64)  # G bit i = sum_j A[i, j] c bit j
    Ai = gf2_inv(A)
    rows, rhs = [], []
    for s in np.flatnonzero(np.isin(K, klist) & ~root):
        k = K[s]; Xs = X[s, :k]; Cs = C[s, :k]
        L = np.ones(k, np.int64)
        for j in range(k):
            num = 1; den = 1
            for i in range(k):
                if i != j: num = smul(num, x ^ int(Xs[i])); den = smul(den, int(Xs[j]) ^ int(Xs[i]))
            L[j] = smul(num, int(inv(np.array([den]))[0]))
        base = mul(Cs, L)
        w = []; pw = np.ones(k, np.int64)
        for kk in range(nunk):
            w.append(int(np.bitwise_xor.reduce(mul(base, pw)))); pw = mul(pw, Xs)
        gb = Gb[s]; ybits = (Ai @ gb) % 2
        y = int(sum(int(ybits[b]) << b for b in range(12)))
        rows.append(w); rhs.append(y)
    print('equations', len(rows), 'unknowns', nunk)
    mu, okk, rk = solve_gf(rows, rhs)
    print('consistent:', okk, 'rank', rk)
    if okk:
        print('mu =', mu)


if __name__ == '__main__':
    main()
