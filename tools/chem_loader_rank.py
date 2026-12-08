"""How much a chemistry loader has to compute: GF(2) ranks of the batch deltas of a word table.

For batch size J, circuit k swaps batch k-1 and batch k of every row (the verifier applies the same circuit
forward and in reverse).  Its outputs are the 7J bits of delta_k(a) = batch_k(a) xor batch_{k-1}(a), a function
of the 11-bit address a (rows 0..n-1).  Split a = 16*hi + lo.  A cheap output is one that, after free linear
combinations, is a function of hi alone plus a function of lo alone (both bases are cached in the public loaders).

For each circuit this prints:
  rank      rank of the delta bits as functions of a
  generic   rank modulo (functions of hi) + (functions of lo): the outputs that need products
  carriers  linear functionals of the incoming word that are the same in batch k-1 and batch k (free features)

    python tools/chem_loader_rank.py submission.npz --J 5 7
"""
from __future__ import annotations

import argparse

import numpy as np


def gf2_rank(rows: np.ndarray) -> int:
    """Rank over GF(2) of a 0/1 matrix (rows are vectors)."""
    m = np.packbits(rows.astype(np.uint8), axis=1)
    m = m.copy()
    r = 0
    ncols = rows.shape[1]
    for c in range(ncols):
        byte, bit = divmod(c, 8)
        mask = np.uint8(0x80 >> bit)
        piv = np.flatnonzero(m[r:, byte] & mask)
        if len(piv) == 0:
            continue
        p = r + piv[0]
        if p != r:
            m[[r, p]] = m[[p, r]]
        hit = np.flatnonzero(m[:, byte] & mask)
        hit = hit[hit != r]
        m[hit] ^= m[r]
        r += 1
        if r == m.shape[0]:
            break
    return r


def pure_basis(n: int) -> np.ndarray:
    """Indicator functions of each hi bank and each lo value, restricted to addresses 0..n-1."""
    a = np.arange(n)
    hi, lo = a >> 4, a & 15
    rows = [hi == h for h in range(hi.max() + 1)] + [lo == l for l in range(16)]
    return np.array(rows, dtype=np.uint8)


def analyse(words: np.ndarray, brot: int, J: int) -> list[tuple[int, int, int, int]]:
    n, nw = words.shape
    K = -(-nw // J)
    pad = np.zeros((n, K * J), dtype=np.int64)
    pad[:, :nw] = words
    bits = ((pad[:, :, None] >> np.arange(brot)) & 1).astype(np.uint8)   # n x (K*J) x brot
    batches = bits.reshape(n, K, J * brot)                                  # n x K x 7J
    pure = pure_basis(n)
    pr = gf2_rank(pure)
    out = []
    for k in range(K):
        prev = batches[:, k - 1, :] if k else np.zeros_like(batches[:, 0, :])
        delta = batches[:, k, :] ^ prev                                     # n x 7J
        rank = gf2_rank(delta.T)
        generic = gf2_rank(np.vstack([pure, delta.T])) - pr
        # carriers: functionals lambda (on the 7J incoming bits) with lambda . delta(a) = 0 for every a
        carriers = J * brot - rank
        out.append((k, rank, generic, carriers))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('npz')
    ap.add_argument('--J', type=int, nargs='+', default=[5])
    ap.add_argument('--brot', type=int, default=7)
    a = ap.parse_args()
    words = np.load(a.npz)['angle_words']
    print('table', words.shape)
    for J in a.J:
        res = analyse(words, a.brot, J)
        print(f'J={J}: {len(res)} circuits, outputs per circuit {J * a.brot}')
        for k, rank, generic, carriers in res:
            print(f'  k={k:2d}  rank {rank:3d}  generic {generic:3d}  carriers {carriers:3d}')
        print(f'  total generic {sum(r[2] for r in res)}')


if __name__ == '__main__':
    main()
