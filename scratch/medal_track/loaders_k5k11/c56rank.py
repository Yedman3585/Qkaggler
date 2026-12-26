"""Interaction rank (lb = 3) of c = bit5 XOR bit6 of every word w_k (the value parked on a bit-6 wire)."""
import sys
import numpy as np
sys.path.insert(0, __file__.rsplit('/', 1)[0])
from moderank import rank_gf2

N = 1219
L = 8
Hf = N // L
with np.load(sys.argv[1]) as z:
    W = np.asarray(z['angle_words'], dtype=np.int64)
J = 5
pad = np.zeros((W.shape[0], 15 * J), dtype=np.int64)
pad[:, :W.shape[1]] = W


def irank(f):
    F = f[:Hf * L].reshape(Hf, L).T
    T = F ^ F[0:1, :] ^ F[:, 0:1] ^ F[0, 0]
    return rank_gf2(T)


for k in range(15):
    row = []
    for j in range(J):
        w = pad[:, k * J + j]
        c = ((w >> 5) ^ (w >> 6)) & 1
        row.append(f'{irank(c)}:{int(c.sum())}')
    print(f'w_{k:2d}  c=b5^b6 rank:ones per word  ', ' '.join(row))
