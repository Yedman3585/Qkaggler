"""Bit-packed numpy simulator of an invsqrt .iops circuit over all x; saves qubit values at chosen ops.

usage: invvals.py circuit.iops out.npz OP [OP ...]     (values are taken BEFORE the given op index; use n_ops for the end)
Output: snaps[k, q, word] uint64 (bit j of word w = value for x = 64w + j + 1), ops list, phase bit (half-turn) per snap.
"""
import sys, struct, numpy as np
path, out = sys.argv[1], sys.argv[2]
want = sorted(set(int(a) for a in sys.argv[3:]))
with open(path, 'rb') as f:
    n, nq, nb, w = struct.unpack('<QIII', f.read(20)); xq = struct.unpack(f'<{w}I', f.read(4 * w))
    rec = np.frombuffer(f.read(), dtype=np.dtype([('code', 'u1'), ('cond', 'u1'), ('zc', 'u1'), ('pad', 'u1'), ('a', '<u4'), ('b', '<u4'), ('c', '<u4'), ('cb', '<u4'), ('ang', '<u8')]))
MAXX = 3133452
NW = (MAXX + 63) // 64
x = np.arange(1, NW * 64 + 1, dtype=np.uint64)
valid = np.zeros(NW * 64, bool); valid[:MAXX] = True
def pack(bits): return np.packbits(bits.reshape(NW, 64)[:, ::-1], axis=1).view('>u8').reshape(NW).astype(np.uint64)
Q = np.zeros((nq, NW), np.uint64); Bt = np.zeros((nb, NW), np.uint64)
for i, q in enumerate(xq): Q[q] = pack(((x >> np.uint64(i)) & np.uint64(1)).astype(bool) & valid)
ALL = pack(valid)
rng = np.random.default_rng(1)
cur = ALL.copy(); stack = []
snaps = []; ph = np.zeros(NW, np.uint64)
wi = 0
for i in range(n + 1):
    while wi < len(want) and want[wi] == i:
        snaps.append(Q.copy()); wi += 1
    if i == n: break
    o = rec[i]; c = o['code']; a, b, cc = int(o['a']), int(o['b']), int(o['c'])
    if c == 14: stack.append(cur.copy()); cur = cur & (Bt[int(o['cb'])] if o['cond'] else ALL); continue
    if c == 15: cur = stack.pop(); continue
    act = cur & Bt[int(o['cb'])] if o['cond'] else cur
    if c == 0: Q[a] ^= act
    elif c == 1: Q[b] ^= act & Q[a]
    elif c == 2: Q[cc] ^= act & Q[a] & Q[b]
    elif c == 3: ph ^= act & Q[a]
    elif c == 4: ph ^= act & Q[a] & Q[b]
    elif c == 5: ph ^= act & Q[a] & Q[b] & Q[cc]
    elif c == 6: t = (Q[a] ^ Q[b]) & act; Q[a] ^= t; Q[b] ^= t
    elif c == 7: t = (Q[b] ^ Q[cc]) & act & Q[a]; Q[b] ^= t; Q[cc] ^= t
    elif c == 8: r = rng.integers(0, 2**63, NW, dtype=np.uint64) * np.uint64(2) + rng.integers(0, 2, NW, dtype=np.uint64); ph ^= act & Q[a] & r; Q[a] &= ~act
    elif c == 9:
        r = rng.integers(0, 2**63, NW, dtype=np.uint64) * np.uint64(2) + rng.integers(0, 2, NW, dtype=np.uint64)
        ph ^= act & Q[a] & r; Bt[b] = (Bt[b] & ~act) | (r & act); Q[a] &= ~act
    elif c == 10: Bt[a] ^= act
    elif c == 11: Bt[a] &= ~act
    elif c == 12: Bt[a] |= act
    elif c == 13: ph ^= act
np.savez_compressed(out, snaps=np.array(snaps), ops=np.array(want), xq=np.array(xq))
print('saved', len(snaps), 'snapshots;', 'final nonzero scratch:', [q for q in range(nq) if q not in xq and Q[q].any()])
