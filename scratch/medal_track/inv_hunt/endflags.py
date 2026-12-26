"""Describe non-x wires at a moment as functions of x: ones count, k-class profile (inv_hunt, 26.12).
usage: endflags.py qdump.bin OP"""
import sys, numpy as np
g = open(sys.argv[1], 'rb')
mx = int(np.fromfile(g, np.uint64, 1)[0]); nq = int(np.fromfile(g, np.uint32, 1)[0]); n = int(np.fromfile(g, np.uint32, 1)[0])
lst = [int(v) for v in np.fromfile(g, np.uint64, n)]; nwx = (mx + 63) // 64
D = np.fromfile(g, np.uint64, n * nq * nwx).reshape(n, nq, nwx)
op = int(sys.argv[2]); B = np.unpackbits(D[lst.index(op)].view(np.uint8), axis=1, bitorder='little')[:, :mx]
x = np.arange(1, mx + 1)
k = np.full(mx, -1)
for kk in range(11): k[(x >= (1 << 20) >> (2 * kk)) & (x < (1 << 22) >> (2 * kk))] = kk
xb = ((x[None, :] >> np.arange(22)[:, None]) & 1).astype(np.uint8)
for q in range(nq):
    v = B[q]; s = int(v.sum())
    if s == 0: continue
    isx = q < 22 and np.array_equal(v, xb[q])
    if isx: continue
    prof = ''.join('1' if v[k == kk].all() else ('0' if not v[k == kk].any() else '~') for kk in range(11))
    print(f'q{q}: ones {s}  class profile k0..k10 = {prof}  min x with 1: {int(x[v == 1].min())}')
