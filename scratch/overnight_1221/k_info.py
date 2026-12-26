"""Cycle 2a (21.12): where the k information must live, and per-phase lower bounds, exact on all 3,133,452 x.

Outputs
  1. H(k | m): how many classes share one normalised m (MAIN must carry this on top of m).
  2. Free states of the 22-bit m register (parking capacity), per number of flag wires.
  3. NORM: thermometer chain z_j = [top 2j bits zero]; binary k bits as XORs of z (exact check);
     CSWAP floor from the number of destinations of each x bit.
  4. END: destinations of each word bit over the classes (bits below the class tolerance excluded);
     CSWAP floor for the routing, one way.
Run: python k_info.py
"""
import math

import numpy as np

XMAX = 3_133_452
x = np.arange(1, XMAX + 1, dtype=np.int64)

# ---------------------------------------------------------------- 1. k and m
k = np.zeros_like(x)
m = x.copy()
for s in (8, 4, 2, 1):
    c = m < (1 << (22 - 2 * s))
    m = np.where(c, m << (2 * s), m)
    k += s * c
assert ((m >= 1 << 20) & (m < 1 << 22)).all()
cnt = np.bincount(k, minlength=11)
print("class sizes:", dict(enumerate(cnt.tolist())))
_, inv, mult = np.unique(m, return_inverse=True, return_counts=True)
mx = mult[inv]
print(f"1. classes per m: max {mult.max()} (log2 = {math.log2(mult.max()):.2f} bits); "
      f"x whose m is shared: {(mx > 1).sum():,} ({(mx > 1).mean():.1%})")
Hk = float(np.mean(np.log2(mx)))       # H(k | m) with x uniform = E log2(mult)
print(f"   H(k | m) = {Hk:.3f} bits on average; m with mult>4: {(mult > 4).sum():,}, >8: {(mult > 8).sum():,}")
for f in (0, 1, 2, 3):
    lab = 1 << f
    excess = int(np.maximum(mult - lab, 0).sum())          # (m, k) pairs that do not fit f flags
    print(f"   {f} flag wires: (m,k) pairs needing parking = {excess:,}")
used = np.zeros(1 << 22, dtype=bool)
used[m] = True
free_top00 = (1 << 20)
free_hi = int((~used[1 << 20:]).sum())
print(f"2. free m states: top pattern 00: {free_top00:,}; inside [2^20, 2^22): {free_hi:,} "
      f"(m > XMAX and m not = 0 mod 4)")

# ---------------------------------------------------------------- 3. NORM
z = []
run = np.ones_like(x, dtype=bool)
for j in range(1, 11):
    top = (x >> (22 - 2 * j)) & 3
    run = run & (top == 0)
    z.append(run.astype(np.int64))
Z = np.array(z)                                             # Z[j-1] = z_j
k_th = Z.sum(0)
ok_k = bool((k_th == k).all())
k0 = np.bitwise_xor.reduce(Z, axis=0)
k1 = Z[1] ^ Z[3] ^ Z[5] ^ Z[7] ^ Z[9]
k2 = Z[3] ^ Z[7]
k3 = Z[7]
ok_bits = all(((k >> b) & 1 == v).all() for b, v in enumerate((k0, k1, k2, k3)))
print(f"3. thermometer: sum z_j == k: {ok_k}; k bits = XORs of z (k0 all, k1 even j, k2 = z4+z8, k3 = z8): {ok_bits}")
print("   cost: z_1 = NOR(pair) 1 AND, z_j = z_(j-1) & NOR(pair) 2 AND -> 19 forward (vs sequential zero tests "
      "15+7+3+1 = 26); k3 = AND of 16 bits alone needs 15")
dest = []
for i in range(22):
    ks = {int(kk) for kk in range(11) if i + 2 * kk <= 21 and cnt[kk] and ((x >> i) & 1)[k == kk].any()}
    dest.append(len(ks))
floor_norm = sum(math.ceil(math.log2(d)) for d in dest if d > 1)
print(f"   destinations per x bit (i = 0..21): {dest}")
print(f"   CSWAP count if each controlled gate moves one data bit: {floor_norm} one way "
      f"(NOT a floor: the reference NORM is 46.0 forward incl. flags)")

# ---------------------------------------------------------------- 4. END routing
# Word W = 2^35 / sqrt(m) in (2^24, 2^25]; bit t has absolute phase weight 2^(k - 35 + t).
# A bit can be left unrouted for class k if its weight is below tol_min(k) / 8.
tolmin = np.array([float(2.0 ** -24 / np.sqrt(x[k == kk].max())) if cnt[kk] else 0 for kk in range(11)])
destW = []
for t in range(25):
    d = sum(1 for kk in range(11) if cnt[kk] and 2.0 ** (kk - 35 + t) >= tolmin[kk] / 8)
    destW.append(d)
floor_end = math.ceil(sum(math.ceil(math.log2(d)) for d in destW if d > 1) / 2)
print(f"4. word bit destinations (t = 0..24): {destW}")
print(f"   routing count (two word bits per CSWAP): {floor_end} one way, {2 * floor_end} with the unroute "
      f"(not a floor; whole reference END = 114.5)")
