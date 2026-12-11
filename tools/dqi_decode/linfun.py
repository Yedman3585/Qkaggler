"""Recover, for every qubit that is a GF(2)-linear (affine) function of the syndrome bits at a snapshot, its functional
as a polynomial A_q(x) = sum_{r=1..70} A_r x^r over K (value = sum_j Tr(e_j A_q(X_j)) for errors e_j at X_j)."""
import numpy as np
from model import *

def trace(z):
    z = np.asarray(z, dtype=np.int64); acc = z.copy(); w = z.copy()
    for _ in range(11):
        w = mul(w, w); acc ^= w
    return acc

def dual_basis():
    # beta*_b with Tr(beta*_b x^j) = [j == b]
    cand = np.arange(4096, dtype=np.int64)
    T = np.stack([trace(mul(cand, 1 << j)) for j in range(12)], 1)  # 4096 x 12: Tr(c x^j)
    out = []
    for b in range(12):
        want = np.zeros(12, np.int64); want[b] = 1
        idx = np.flatnonzero((T == want[None, :]).all(1)); assert len(idx) == 1
        out.append(int(idx[0]))
    return out

def solve_linear(SYNbits, Qbits):
    """SYNbits: shots x 840 (uint8), Qbits: shots x m.  Returns (coef m x 840 uint8, const m, ok m bool)."""
    ns, n = SYNbits.shape; m = Qbits.shape[1]
    A = np.concatenate([SYNbits, np.ones((ns, 1), np.uint8), Qbits], 1)
    P = np.packbits(A, axis=1, bitorder='little'); nb = P.shape[1]
    P = np.concatenate([P, np.zeros((ns, (-nb) % 8), np.uint8)], 1).view(np.uint64).copy()
    def bit(rows, c): return (rows[:, c >> 6] >> np.uint64(c & 63)) & np.uint64(1)
    row = 0; piv = []
    for c in range(n + 1):
        col = bit(P[row:], c)
        hits = np.flatnonzero(col)
        if not len(hits): continue
        r = row + hits[0]
        if r != row: P[[row, r]] = P[[r, row]]
        mask = bit(P, c).astype(bool); mask[row] = False
        P[mask] ^= P[row]
        piv.append(c); row += 1
        if row == ns: break
    rank = row
    Qpart = np.unpackbits(P.view(np.uint8), axis=1, bitorder='little')[:, n + 1:n + 1 + m]
    ok = ~Qpart[rank:].any(0)
    coef = np.zeros((m, n), np.uint8); const = np.zeros(m, np.uint8)
    for k, c in enumerate(piv):
        if c < n: coef[:, c] = Qpart[k]
        else: const[:] = Qpart[k]
    return coef, const, ok, rank

def functional_polys(coef, dual):
    """coef: m x 840 bits laid out as register r (0..69, row r+1) x bit b.  Returns m x 71 K-coefficients A_0..A_70."""
    m = coef.shape[0]; A = np.zeros((m, 71), np.int64)
    for r in range(70):
        for b in range(12):
            A[:, r + 1] ^= np.where(coef[:, 12 * r + b] == 1, dual[b], 0)
    return A

def eval_at_nodes(A):
    """Evaluate each polynomial (rows of A, K-coeffs) at alpha_t = t + theta for all t in K. Returns m x 4096 bool zero."""
    m = A.shape[0]; t = np.arange(4096, dtype=np.int64)
    alpha = (t, np.ones(4096, np.int64)); Z = np.zeros((m, 4096), bool)
    for q in range(m):
        acc = (np.zeros(4096, np.int64), np.zeros(4096, np.int64))
        for c in A[q, ::-1]:
            acc = m24(acc, alpha); acc = (acc[0] ^ int(c), acc[1])
        Z[q] = (acc[0] == 0) & (acc[1] == 0)
    return Z
