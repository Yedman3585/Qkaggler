"""Refinement of phisys.py: the cross term c3*c4 = l0 l1 v3 v4 + ... can carry the low factor l0*l1 in a new
h-direction only if phi(v3*v4) = 1.  Solves {phi : profiles in span{l0, l1, l0 l1}, phi(1) = phi(h bits) = 0} and
reports whether some solution has phi(v3 v4) = 1 and a nonzero l0l1 component; prints v3, v4.

    python crossterm.py submission.npz K
"""
import sys
import numpy as np
sys.path.insert(0, __file__.rsplit('/', 1)[0])
from annih import gf2_nullspace

N = 1219
L = 8
HF = N // L


def main():
    npz, k = sys.argv[1], int(sys.argv[2])
    with np.load(npz) as z:
        W = np.asarray(z['angle_words'], dtype=np.int64)
    J = 5
    # v3, v4 from c3, c4 (same for every batch): rank-1 factor rows
    vs = []
    for j in (3, 4):
        c = (((W[:, j] >> 5) ^ (W[:, j] >> 6)) & 1).astype(np.uint8)
        F = c[:HF * L].reshape(HF, L).T
        R = F ^ F[0:1] ^ F[:, 0:1] ^ F[0, 0]
        row = R[np.nonzero(R.any(axis=1))[0][0]]
        hb = [i for i in range(8) if (((np.arange(HF) >> i) & 1) == row).all()]
        vs.append(row)
        print(f'c{j}: rank-1 h factor equals h bit {hb} (selection q{[3 + i for i in hb]})')
    v34 = vs[0] & vs[1]
    pad = np.zeros((W.shape[0], 15 * J), dtype=np.int64)
    pad[:, :W.shape[1]] = W
    cur = pad[:, k * J:(k + 1) * J]
    prev = pad[:, (k - 1) * J:k * J]
    d = cur ^ prev
    outs = [((d[:, j] >> b) & 1).astype(np.uint8) for j in range(J) for b in range(6)]
    lin = [np.ones(HF, dtype=np.uint8)] + [((np.arange(HF) >> i) & 1).astype(np.uint8) for i in range(8)]
    # profile p over l = 1..7 must satisfy p4 = 0, p5 = p1, p6 = p2, p7 = p3 (span{l0, l1, l0l1})
    ys = []
    for (a, b) in ((4, None), (5, 1), (6, 2), (7, 3)):
        y = np.zeros(7, dtype=np.uint8)
        y[a - 1] = 1
        if b:
            y[b - 1] = 1
        ys.append(y)
    rows = []
    for f in outs:
        F = f[:HF * L].reshape(HF, L).T
        Rr = F[1:] ^ F[0:1]
        for y in ys:
            rows.append((y @ Rr) % 2)
    C = np.array(rows + lin, dtype=np.uint8)
    sol = gf2_nullspace(C)
    vals = [int((phi @ v34) % 2) for phi in sol]
    # l0l1 component of profile: p3 + p1 + p2 (coefficient of l0 l1 in the ANF over l = 0..3)
    def l01(phi):
        out = []
        for f in outs:
            F = f[:HF * L].reshape(HF, L).T
            p = ((F ^ F[0:1]) @ phi) % 2
            out.append(int(p[3] ^ p[1] ^ p[2]))
        return out
    comp = [any(l01(phi)) for phi in sol]
    print(f'k {k}: solution space dim {len(sol)}; phi(v3 v4) over a basis: {vals}; basis vectors with an l0l1 part: {sum(comp)}')
    # does some phi have both phi(v3v4)=1 and an l0l1 part?  (span search over basis combos is 2^23; test linear
    # condition: the l0l1 part is linear in phi, so check rank of [l0l1-part map] restricted to {phi(v3v4)=1}.)
    import itertools
    A = np.array([[int((phi @ v34) % 2)] + l01(phi) for phi in sol], dtype=np.uint8)  # rows: basis vectors
    print('  rank of the map phi -> (phi(v3v4), l0l1 parts):', np.linalg.matrix_rank(A.astype(float)))
    has_l01_zero_v = any(A[i, 1:].any() and A[i, 0] == 0 for i in range(len(sol)))
    print('  needs phi(v3v4) = 1 whenever the l0l1 part is nonzero; basis rows with l0l1 part and phi(v3v4)=0:',
          int(sum(1 for i in range(len(sol)) if A[i, 1:].any() and A[i, 0] == 0)))


if __name__ == '__main__':
    main()
