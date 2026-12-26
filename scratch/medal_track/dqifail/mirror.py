"""mirror (26.12): how the end of a DQI ops file mirrors its beginning (dqisim compile format).

    python mirror.py circuit.ops [--span 3000000] [--step 100000] [--k 12]

Header: u64 n, u32 nq, nb, ns, ne, then ns + ne index vectors (u32 len + len u32), then n 20-byte ops
(u8 code, u8 cond, u16 pad, u32 a, b, c, cb).  For windows of the first --span ops (forward) it reports the fraction
of k-op windows whose exact reversed copy (same codes and operands) occurs among the last --span ops (reverse), and
the typical position offset: op t in the forward maps to op N-1-t-d in the reverse.
"""
import argparse, os, collections
import numpy as np
ap = argparse.ArgumentParser()
ap.add_argument('ops'); ap.add_argument('--span', type=int, default=3000000); ap.add_argument('--step', type=int, default=100000)
ap.add_argument('--k', type=int, default=12)
a = ap.parse_args()
with open(a.ops, 'rb') as f:
    n = int(np.frombuffer(f.read(8), '<u8')[0]); nq, nb, ns, ne = np.frombuffer(f.read(16), '<u4')
    off = 24
    for _ in range(int(ns) + int(ne)):
        k = int(np.frombuffer(f.read(4), '<u4')[0]); f.seek(4 * k, 1); off += 4 + 4 * k
dt = np.dtype([('code', 'u1'), ('cond', 'u1'), ('pad', '<u2'), ('a', '<u4'), ('b', '<u4'), ('c', '<u4'), ('cb', '<u4')])
ops = np.memmap(a.ops, dtype=dt, mode='r', offset=off, shape=(n,))
print(f'n {n} nq {nq} nb {nb}')
S = min(a.span, n // 2)
fw = np.array(ops[:S]); rv = np.array(ops[n - S:])[::-1]          # rv[t] = op N-1-t
def key(arr):
    # hash of (code, a, b, c) per op; cb (classical bit) differs between directions, cond kept as flag only
    h = (arr['code'].astype(np.uint64) * np.uint64(1000003) ^ arr['a'].astype(np.uint64) * np.uint64(7919)
         ^ arr['b'].astype(np.uint64) * np.uint64(104729) ^ arr['c'].astype(np.uint64) * np.uint64(1299709))
    return h
hf, hr = key(fw), key(rv)
K = a.k
def kmers(h):
    m = np.zeros(len(h) - K + 1, np.uint64)
    for j in range(K):
        m = m * np.uint64(1469598103934665603) ^ h[j:len(h) - K + 1 + j]
    return m
# the reversed sequence of the reverse half read forward = rv; a forward window [t, t+K) mirrors rv window [t', t'+K)
# when the reverse ops are the forward ops in reverse order, i.e. rv[t'+j] == fw[t+j]
mf, mr = kmers(hf), kmers(hr)
pos = {}
for i, v in enumerate(mr.tolist()):
    pos.setdefault(v, i)
for lo in range(0, S - K, a.step):
    hi = min(lo + a.step, S - K)
    hit = 0; offs = collections.Counter()
    for t in range(lo, hi, 97):
        j = pos.get(int(mf[t]))
        if j is not None:
            hit += 1; offs[j - t] += 1
    tot = len(range(lo, hi, 97))
    top = offs.most_common(2)
    print(f'forward [{lo:9d}, {hi:9d}): mirrored k-mers {hit / tot:6.1%}  offsets d (rev index - fwd index): {top}')
