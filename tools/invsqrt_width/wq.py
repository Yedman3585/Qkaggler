"""How much of each word bit is fixed by the root Q (and k): H(W_p | Q), H(W_p | Q, W_above), for the 36-qubit word."""
import sys
import numpy as np

Wv = np.load(sys.argv[1]).astype(np.int64)
MX = 3133452
x = np.arange(1, MX + 1, dtype=np.int64); k = np.zeros(MX, np.int64); n = x.copy()
for _ in range(11):
    sh = n < (1 << 20); n = np.where(sh, n << 2, n); k += sh
Np = n >> 6; rem = ((Np >> 14) & 3) - 1; Q = np.ones_like(n)
for j in range(6, -1, -1):
    pair = (Np >> (2 * j)) & 3; neg = rem < 0
    rem = np.where(neg, 4 * rem + pair + 4 * Q + 3, 4 * rem + pair - 4 * Q - 1); Q = 2 * Q + (rem >= 0)
print("W range", Wv.min(), Wv.max(), "bits", int(Wv.max()).bit_length(), " Q range", Q.min(), Q.max())

def cond_ent(target, key):
    """H(target | key) in bits, and the number of key groups where target is not constant."""
    kk = key * 2 + target
    _, c2 = np.unique(kk, return_counts=True)
    _, c1 = np.unique(key, return_counts=True)
    h = -(c2 * np.log2(c2 / MX)).sum() / MX + (c1 * np.log2(c1 / MX)).sum() / MX
    # groups with both values
    u, inv = np.unique(key, return_inverse=True)
    s = np.bincount(inv, weights=target, minlength=len(u)); c = np.bincount(inv, minlength=len(u))
    mixed = ((s > 0) & (s < c)).sum()
    return h, mixed, len(u)

for p in range(26, 14, -1):
    wp = (Wv >> p) & 1
    if wp.min() == wp.max():
        print(f"W{p}: constant {wp[0]}"); continue
    above = Wv >> (p + 1)
    h1, m1, g1 = cond_ent(wp, Q)
    h2, m2, g2 = cond_ent(wp, Q * 64 + (above & 63))
    h3, m3, g3 = cond_ent(wp, (Q * 64 + (above & 63)) * 16 + k)
    print(f"W{p}: H(.|Q) {h1:.4f} mixed {m1}/{g1};  H(.|Q,W>p low6) {h2:.4f} mixed {m2}/{g2};  +k {h3:.4f} mixed {m3}/{g3}")
