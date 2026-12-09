import sys, numpy as np, math
d = np.load(sys.argv[1]); S = d['snaps']; ops = d['ops']
nq = S.shape[1]; NW = S.shape[2]; MAXX = 3133452
x = np.arange(1, NW * 64 + 1, dtype=np.int64); valid = x <= MAXX
def pack(bits):
    bits = bits & valid
    return np.packbits(bits.reshape(NW, 64)[:, ::-1], axis=1).view('>u8').reshape(NW).astype(np.uint64)
F = {}
def addint(name, v, nbits):
    for j in range(nbits): F[f'{name}{j}'] = pack(((v >> j) & 1).astype(bool))
xv = np.minimum(x, MAXX)
addint('x', xv, 22)
k = np.zeros_like(xv); n = xv.copy()
while True:
    m = n < (1 << 20)
    if not m.any(): break
    n[m] <<= 2; k[m] += 1
addint('k', k, 4); addint('n', n, 22)
for j in range(11): F[f'k=={j}'] = pack(k == j)
s = np.array([math.isqrt(int(t)) for t in n], dtype=np.int64)
addint('s', s, 12); addint('r', n - s * s, 13)
sx = np.array([math.isqrt(int(t)) for t in xv], dtype=np.int64)
addint('sx', sx, 12); addint('rx', xv - sx * sx, 13)
# odd/even normalisation: n2 = x*2^j in [2^21, 2^22)
j2 = np.zeros_like(xv); n2 = xv.copy()
while True:
    m = n2 < (1 << 21)
    if not m.any(): break
    n2[m] <<= 1; j2[m] += 1
addint('m', n2, 22); addint('j', j2, 5)
names = list(F); M = np.array([F[t] for t in names])
lastmask = np.uint64((1 << (MAXX - 64 * (NW - 1))) - 1)
M[:, -1] &= lastmask
for kk, op in enumerate(ops):
    row = []
    for q in range(nq):
        v = S[kk, q].copy(); v[-1] &= lastmask
        if not v.any(): row.append('.'); continue
        eqm = ~(M ^ v).any(axis=1)
        nv = v ^ np.uint64(0xFFFFFFFFFFFFFFFF); nv[-1] &= lastmask
        neq = ~(M ^ nv).any(axis=1)
        h = [names[i] for i in np.flatnonzero(eqm)] + ['~' + names[i] for i in np.flatnonzero(neq)]
        row.append(h[0] if h else '#')
    print(f'{op:6d}', ' '.join(f'{r:>5}' for r in row))
