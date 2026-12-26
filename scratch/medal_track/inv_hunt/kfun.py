"""Values of wires before given ops as functions of the class k (or report if not a function of k) (inv_hunt, 26.12).
usage: kfun.py qdump.bin W:OP ..."""
import sys, numpy as np
g = open(sys.argv[1], 'rb')
mx = int(np.fromfile(g, np.uint64, 1)[0]); nq = int(np.fromfile(g, np.uint32, 1)[0]); n = int(np.fromfile(g, np.uint32, 1)[0])
lst = [int(v) for v in np.fromfile(g, np.uint64, n)]; nwx = (mx + 63) // 64
D = np.fromfile(g, np.uint64, n * nq * nwx).reshape(n, nq, nwx)
x = np.arange(1, mx + 1); k = np.full(mx, -1)
for kk in range(11): k[(x >= (1 << 20) >> (2 * kk)) & (x < (1 << 22) >> (2 * kk))] = kk
for qq in sys.argv[2:]:
    w, op = map(int, qq.split(':')); v = np.unpackbits(D[lst.index(op), w].view(np.uint8), bitorder='little')[:mx]
    prof = ''.join('1' if v[k == kk].all() else ('0' if not v[k == kk].any() else '~') for kk in range(11))
    print(f'q{w}@{op}: k0..k10 = {prof}')
