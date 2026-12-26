"""Load invstate dumps (inv_hunt, 26.12)."""
import numpy as np
MAXX = 3133452

def load(path, bits=False):
    h = np.fromfile(path, dtype=np.uint8, count=16)
    max_x = int(h[:8].view(np.uint64)[0]); nq = int(h[8:12].view(np.uint32)[0]); nb = int(h[12:16].view(np.uint32)[0])
    nwx = (max_x + 63) // 64
    mm = np.memmap(path, dtype=np.uint64, mode='r', offset=16)
    q = np.array(mm[:nq * nwx]).reshape(nq, nwx)
    qb = np.unpackbits(q.view(np.uint8).reshape(nq, -1), axis=1, bitorder='little')[:, :max_x].astype(np.uint8)
    if bits:
        b = np.array(mm[nq * nwx: nq * nwx + nb * nwx]).reshape(nb, nwx)
        return qb, b
    return qb

def xs():
    return np.arange(1, MAXX + 1, dtype=np.int64)

def kclass(x):
    # n = x * 4^k in [2^20, 2^22)
    k = np.zeros_like(x)
    for kk in range(11):
        lo = 2 ** 20 // 4 ** kk
        hi = 2 ** 22 // 4 ** kk
        k[(x >= lo) & (x < hi)] = kk
    k[x < 1] = -1
    return k
