"""Classical model of the quadratic-node Thiele decoder (D70 math) + dqitrace snapshot/truth readers + GF(2) span probe."""
import numpy as np
from functools import lru_cache

POLY, ORDER, DELTA = 0x1053, 4095, 2048
EXP = np.zeros(2 * ORDER + 2, dtype=np.int64); LOG = np.zeros(4096, dtype=np.int64)
x = 1
for i in range(ORDER):
    EXP[i] = x; LOG[x] = i; x <<= 1
    if x & 0x1000: x ^= POLY
EXP[ORDER:2 * ORDER] = EXP[:ORDER]

def mul(a, b):
    a = np.asarray(a, dtype=np.int64); b = np.asarray(b, dtype=np.int64)
    r = EXP[(LOG[a] + LOG[b]) % ORDER]
    return np.where((a == 0) | (b == 0), 0, r)

def inv(a):
    a = np.asarray(a, dtype=np.int64)
    return np.where(a == 0, 0, EXP[(ORDER - LOG[a]) % ORDER])

def smul(a, b):  # scalar python ints
    return int(mul(a, b))

def node(i):
    t = 2 * i
    return t, DELTA ^ smul(t, t) ^ t

# GF(2^24) = K[theta], theta^2 = theta + DELTA; element = (lo, hi) arrays
def m24(a, b):
    a0, a1 = a; b0, b1 = b
    aa, bb = mul(a0, b0), mul(a1, b1)
    return (aa ^ mul(DELTA, bb), mul(a0 ^ a1, b0 ^ b1) ^ aa)

def inv24(a):
    x0, y0 = a
    nrm = mul(x0, x0) ^ mul(x0, y0) ^ mul(DELTA, mul(y0, y0))
    r = inv(nrm)
    return (mul(x0 ^ y0, r), mul(y0, r))

def scale24(a, c):
    return (mul(a[0], c), mul(a[1], c))

def polymul(p, q):
    out = [0] * (len(p) + len(q) - 1)
    for i, a in enumerate(p):
        for j, b in enumerate(q):
            out[i + j] ^= smul(a, b)
    return out

@lru_cache(None)
def U_poly():
    U = [1]
    for i in range(35):
        U = polymul(U, [node(i)[1], 1, 1])
    return tuple(U)

def peval(poly, xs):  # poly over K (python ints), xs array over K
    r = np.zeros_like(np.asarray(xs, dtype=np.int64))
    for c in reversed(poly):
        r = mul(r, xs) ^ c
    return r

# ---------- readers
def read_truth(path, nshots, n=70, m=4095):
    rec = 8 + 4 * 70 + 2 * n + 2 * m
    b = open(path, 'rb').read(); assert len(b) == rec * nshots, (len(b), rec * nshots)
    K = np.zeros(nshots, np.int64); PH = np.zeros(nshots, np.int64)
    POS = np.zeros((nshots, 35), np.int64); VAL = np.zeros((nshots, 35), np.int64)
    SYN = np.zeros((nshots, n), np.int64)
    for s in range(nshots):
        o = s * rec
        K[s], PH[s] = np.frombuffer(b[o:o + 8], np.int32)
        pv = np.frombuffer(b[o + 8:o + 8 + 280], np.int32); POS[s] = pv[:35]; VAL[s] = pv[35:]
        SYN[s] = np.frombuffer(b[o + 288:o + 288 + 2 * n], np.uint16)
    return K, PH, POS, VAL, SYN

def read_snaps(path, W=None):
    b = open(path, "rb").read(); nq = int(np.frombuffer(b[:4], np.uint32)[0]); o = 4; out = {}
    if W is None:
        import os; W = 128 if "8" in os.path.basename(path).split("_")[0] else 16
    while o < len(b):
        idx = int(np.frombuffer(b[o:o + 8], np.uint64)[0]); o += 8
        qv = np.frombuffer(b[o:o + 8 * nq * W], np.uint64).reshape(nq, W); o += 8 * nq * W
        o += 8 * W + 8
        bits = np.unpackbits(qv.view(np.uint8), axis=1, bitorder='little')  # nq x (64W) shots
        out[idx] = bits
    return nq, out

def read_smap(path):
    return [list(map(int, l.split())) for l in open(path) if l.strip()]

# ---------- residues from syndromes (two ways)
def residues_formula(K, POS, VAL):
    ns = len(K); Uc = U_poly()
    Y = [None] * 35
    X = np.where(np.arange(35)[None, :] < K[:, None], EXP[POS % ORDER], 0)
    E = np.where(np.arange(35)[None, :] < K[:, None], VAL, 0)
    UX = peval(Uc, X)
    C = mul(mul(E, X), UX)
    for i in range(35):
        t, _ = node(i)
        acc0 = np.zeros(ns, np.int64); acc1 = np.zeros(ns, np.int64)
        for j in range(35):
            d = inv24((X[:, j] ^ t, np.ones(ns, np.int64)))
            v = scale24(d, C[:, j])
            live = np.arange(ns) >= 0
            acc0 ^= np.where(j < K, v[0], 0); acc1 ^= np.where(j < K, v[1], 0)
        Y[i] = (acc0, acc1)
    return Y

@lru_cache(None)
def residue_powers(i, count):
    t, _ = node(i)
    out = [(1, 0)]
    for _ in range(1, count):
        a, b = out[-1]
        out.append((smul(t, a) ^ smul(DELTA, b), a ^ smul(t ^ 1, b)))
    return tuple(out)

@lru_cache(None)
def geometry_matrix():
    U = U_poly(); M = []
    for i in range(35):
        pw = residue_powers(i, 70)
        for c in range(2):
            row = []
            for r in range(1, 71):
                v = 0
                for j in range(71 - r):
                    v ^= smul(U[j + r], pw[j][c])
                row.append(v)
            M.append(row)
    return M

def residues_geometry(SYN):
    M = geometry_matrix(); ns = SYN.shape[0]; out = []
    for i in range(35):
        pair = []
        for c in range(2):
            acc = np.zeros(ns, np.int64)
            for r in range(70):
                if M[2 * i + c][r]: acc ^= mul(SYN[:, r], M[2 * i + c][r])
            pair.append(acc)
        out.append(tuple(pair))
    return out

# ---------- D70 Thiele extraction (generic slots; tail not modelled)
def extract(Y, nslots=35):
    ns = len(Y[0][0]); one = (np.ones(ns, np.int64), np.zeros(ns, np.int64))
    carry = one; P = []; U_ = []; V_ = []; inputs = []
    for i in range(nslots):
        cur = Y[i]
        if i: cur = m24(carry, cur)
        inputs.append(cur)
        for l in range(i):
            coef = node(l)[1] ^ node(i)[1]
            t = 2 * i
            head = (P[l][0] ^ mul(t, P[l][1]), P[l][1])  # node_view to value at alpha_i
            d = carry
            d = (d[0] ^ m24(head, cur)[0], d[1] ^ m24(head, cur)[1])
            d = scale24(d, smul(1, int(inv(coef))))
            cur, carry = d, cur
        u, v = cur, carry
        U_.append(u); V_.append(v)
        ui = inv24(u)
        pval = m24(ui, v)
        t = 2 * i
        P.append((pval[0] ^ mul(t, pval[1]), pval[1]))  # coefficient view (a, b)
        carry = ui
    return dict(P=P, U=U_, V=V_, inputs=inputs, carry=carry)

# ---------- GF(2) span tools (columns = shots)
def to_int(bitrow):
    return int.from_bytes(np.packbits(bitrow.astype(np.uint8), bitorder='little').tobytes(), 'little')

def word_bits(word, nbits=12):
    w = np.asarray(word, dtype=np.int64)
    return [((w >> b) & 1).astype(np.uint8) for b in range(nbits)]

class Span:
    def __init__(self, rows=()):
        self.basis = {}  # pivot bit -> row
        for r in rows: self.add(r)
    def reduce(self, r):
        while r:
            p = r.bit_length() - 1
            if p in self.basis: r ^= self.basis[p]
            else: return r
        return 0
    def add(self, r):
        r = self.reduce(r)
        if r: self.basis[r.bit_length() - 1] = r; return True
        return False
    def contains(self, r): return self.reduce(r) == 0
    def rank(self): return len(self.basis)
