"""Can the cubic trick (free rank-1 functions c3 = l0*v3, c4 = l1*v4 on the bit-6 wires) save one high cache?

Necessary condition (full rows h <= 151, lb = 3): a functional phi on functions of h, vanishing on the constant and
the 8 h bits, such that for every output j the low profile p_j(l) = sum_h phi_h * (f_j(l,h) ^ f_j(0,h)) lies in an
allowed span (default {l0, l1}: the low factors the cubic pieces carry).  Prints the nullspace dimension for several
allowed spans.

    python phisys.py submission.npz K
"""
import sys
import numpy as np

N = 1219
L = 8
HF = N // L


def nullspace_dim(A):
    A = (np.asarray(A) % 2).astype(np.uint8).copy()
    rows, cols = A.shape
    r = 0
    for c in range(cols):
        piv = np.nonzero(A[r:, c])[0]
        if piv.size == 0:
            continue
        p = r + piv[0]
        A[[r, p]] = A[[p, r]]
        nz = np.nonzero(A[:, c])[0]
        nz = nz[nz != r]
        A[nz] ^= A[r]
        r += 1
        if r == rows:
            break
    return cols - r


def main():
    npz, k = sys.argv[1], int(sys.argv[2])
    with np.load(npz) as z:
        W = np.asarray(z['angle_words'], dtype=np.int64)
    J = 5
    pad = np.zeros((W.shape[0], 15 * J), dtype=np.int64)
    pad[:, :W.shape[1]] = W
    cur = pad[:, k * J:(k + 1) * J]
    prev = pad[:, (k - 1) * J:k * J] if k else np.zeros_like(cur)
    d = cur ^ prev
    outs = [((d[:, j] >> b) & 1).astype(np.uint8) for j in range(J) for b in range(6)]
    lin = [np.ones(HF, dtype=np.uint8)] + [((np.arange(HF) >> i) & 1).astype(np.uint8) for i in range(8)]
    lows = np.arange(L)
    allowed_sets = {
        '{l0,l1}': [lows & 1, (lows >> 1) & 1],
        '{l0,l1,l0l1}': [lows & 1, (lows >> 1) & 1, (lows & 1) & ((lows >> 1) & 1)],
        '{l0,l1,l2}': [lows & 1, (lows >> 1) & 1, (lows >> 2) & 1],
        'all 7 (no constraint)': [(lows >> 0) & 1, (lows >> 1) & 1, (lows >> 2) & 1, lows & (lows >> 1) & 1,
                                  lows & (lows >> 2) & 1, (lows >> 1) & (lows >> 2) & 1, lows & (lows >> 1) & (lows >> 2) & 1],
    }
    for name, A in allowed_sets.items():
        A = np.array(A, dtype=np.uint8)  # m x 8, functions on l (all vanish at l = 0)
        # constraints: profile p (vector over l = 0..7, p[0] = 0 automatically) must be in rowspace(A).
        # Build annihilator: vectors y (over l = 1..7) with y . a = 0 for all a in A -> constraint y . p = 0.
        M = A[:, 1:]
        # nullspace basis of M (as 7-vectors y with M y = 0)
        ys = []
        for mask in range(1, 1 << 7):
            y = np.array([(mask >> i) & 1 for i in range(7)], dtype=np.uint8)
            if not ((M @ y) % 2).any():
                ys.append(y)
        # reduce ys to a basis
        basis = []
        for y in ys:
            cand = basis + [y]
            if nullspace_dim(np.array(cand).T) == 0:
                basis.append(y)
        rowsC = []
        for f in outs:
            F = f[:HF * L].reshape(HF, L).T  # [l][h]
            Rr = F[1:] ^ F[0:1]  # 7 x HF, rows l = 1..7
            for y in basis:
                rowsC.append((y @ Rr) % 2)
        C = np.array(rowsC + lin, dtype=np.uint8)
        print(f'k {k:2d} allowed {name:22s}: {len(rowsC)} profile constraints + {len(lin)} linear, unknowns {HF}: '
              f'nullspace dim {nullspace_dim(C)}')


if __name__ == '__main__':
    main()
