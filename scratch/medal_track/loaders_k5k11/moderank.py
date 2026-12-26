"""Mode ranks of a loader's delta table f_k (30 independent output bits: bits 0..5 of each word; bit 6 = bit 5).

lb low bits: F_j[l][h].  Interaction T_j = F_j + F_j[0,.] + F_j[.,0] + F_j[0,0].  Reports the GF(2) rank of the
h-mode flattening (rows (j,l), columns h) and the l-mode flattening, both with the partial last row (h = H-1, only
l < N - (H-1)*L exist) handled as don't-care by dropping that column (lower bound) and keeping it with zeros.

    python moderank.py submission.npz K [--lb 3]
"""
import sys
import numpy as np

N = 1219


def rank_gf2(m):
    m = (np.asarray(m) % 2).astype(np.uint8).copy()
    r = 0
    rows, cols = m.shape
    for c in range(cols):
        piv = np.nonzero(m[r:, c])[0]
        if piv.size == 0:
            continue
        p = r + piv[0]
        m[[r, p]] = m[[p, r]]
        nz = np.nonzero(m[:, c])[0]
        nz = nz[nz != r]
        m[nz] ^= m[r]
        r += 1
        if r == rows:
            break
    return r


def main():
    npz, k = sys.argv[1], int(sys.argv[2])
    lb = int(sys.argv[sys.argv.index('--lb') + 1]) if '--lb' in sys.argv else 3
    L = 1 << lb
    with np.load(npz) as z:
        W = np.asarray(z['angle_words'], dtype=np.int64)
    J = 5
    pad = np.zeros((W.shape[0], 15 * J), dtype=np.int64)
    pad[:, :W.shape[1]] = W
    cur = pad[:, k * J:(k + 1) * J]
    prev = pad[:, (k - 1) * J:k * J] if k else np.zeros_like(cur)
    d = cur ^ prev
    outs = []
    for j in range(J):
        b5 = (d[:, j] >> 5) & 1
        b6 = (d[:, j] >> 6) & 1
        assert (b5 == b6).all(), 'bit6 != bit5 in delta'
        for b in range(6):
            outs.append((d[:, j] >> b) & 1)
    # words themselves: bit6 == bit5 ?
    w56 = all((((cur[:, j] >> 5) ^ (cur[:, j] >> 6)) & 1 == 0).all() for j in range(J))
    Hf = N // L  # full rows
    rows_h, rows_l = [], []
    for f in outs:
        F = f[:Hf * L].reshape(Hf, L).T  # [l][h]
        T = F ^ F[0:1, :] ^ F[:, 0:1] ^ F[0, 0]
        rows_h.append(T[1:])          # 7 x Hf
        rows_l.append(T[:, 1:].T)     # Hf-1 x L
    Mh = np.vstack(rows_h)
    Ml = np.vstack(rows_l)
    print(f'k {k} lb {lb}: words bit6==bit5: {w56}; outputs {len(outs)}; nonzero outputs {sum(int(f.any()) for f in outs)}')
    print(f'  h-mode rank (full rows only, {Hf} cols): {rank_gf2(Mh)}   l-mode rank: {rank_gf2(Ml)}')
    # high marginals B_j(h) = F_j[0][h] (value at l=0), as vectors over all H rows incl. partial row
    H = (N + L - 1) // L
    B = np.array([f[np.arange(H) * L] for f in outs])
    one = np.ones((1, H), dtype=np.int64)
    hb = np.array([((np.arange(H) >> i) & 1) for i in range(int(np.ceil(np.log2(H))))])
    print(f'  rank of [1, h bits, 30 high marginals]: {rank_gf2(np.vstack([one, hb, B]))} of {H}')


if __name__ == '__main__':
    main()
