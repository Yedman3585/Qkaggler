"""Chunk structure of a product block saved by kmeval.py.

usage: python kmchunks.py SPANS.npz TRUTHPREFIX M CHUNKS
CHUNKS: comma list of chunk lengths (e.g. 24,42x31).  For every chunk: rank of its left and right control values,
which earlier chunk has the same left span, and which unconsumed node's r0 = R(alpha) bits lie in its right span.
"""
import sys
import numpy as np
from model import read_truth, m24, inv24
from linfun import solve_linear
import cfmodel as M
from rprobe2 import troot, ev24, bits24, nz, ORDER


def rank(A):
    A = A.copy().astype(np.uint8)
    r = 0
    rows, cols = A.shape
    for c in range(cols):
        piv = np.flatnonzero(A[r:, c])
        if not len(piv):
            continue
        p = r + piv[0]
        if p != r:
            A[[r, p]] = A[[p, r]]
        m = A[:, c].astype(bool); m[r] = False
        A[m] ^= A[r]
        r += 1
        if r == rows:
            break
    return r


def main():
    Z = np.load(sys.argv[1]); L, R = Z['L'], Z['R']
    ns = L.shape[0]
    K, PH, POS, VAL, SYN = read_truth(sys.argv[2] + '_truth.bin', ns)
    m = int(sys.argv[3])
    lens = []
    for part in sys.argv[4].split(','):
        if 'x' in part:
            a, b = part.split('x'); lens += [int(a)] * int(b)
        else:
            lens.append(int(part))
    assert sum(lens) == L.shape[1], (sum(lens), L.shape[1])
    Om, La = M.om_la(K, POS, VAL)
    nodes = [l for l in range(17) if l not in set(ORDER[:m])]
    r0 = {}
    ok = np.ones(ns, bool)
    for l in nodes:
        t = troot(M.GAMMAS[l])
        Lv, _ = ev24(La, t); Ov, _ = ev24(Om, t)
        ok &= nz(Lv)
        r0[l] = np.stack(bits24(m24(Ov, inv24(Lv))), 1)
    sub = np.flatnonzero(ok)[:1500]
    o = 0; xs = []
    for i, n in enumerate(lens):
        Lc, Rc = L[sub, o:o + n], R[sub, o:o + n]
        rl, rr = rank(Lc.T), rank(Rc.T)
        same = [j for j, Xj in enumerate(xs) if rank(np.concatenate([Xj, Lc], 1).T) == max(rl, rank(Xj.T))]
        xs.append(Lc)
        hits = []
        for l in nodes:
            _, _, f, _ = solve_linear(Rc, r0[l][sub])
            if f.sum():
                hits.append(f'{M.GAMMAS[l]}:{int(f.sum())}')
        print(f'chunk {i:2d} ops {Z["ops"][o]}..{Z["ops"][o + n - 1]} T {n}: rank L {rl} R {rr}  sameL {same[:6]}  r0 bits {hits}')
        o += n


if __name__ == '__main__':
    main()
