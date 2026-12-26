"""Reserve 4b (21.12): three new invsqrt families, paper gate with exact widths on all normalized m.

R1  digit recurrence for m^(-1/2) without a divisor:  y_(j+1) = y_j + d 2^-j,  R = 2^70 - m Y^2,  z = m Y.
    Each step: d = [R >= 2^(t+1) z + 4^t m], R -= d (...), z += d 2^t m.  Registers m, R, z live together.
R2  multiplicative normalization (CORDIC-like):  m_(j+1) = m_j (1 + d 2^-j)^2 -> 1,  y = prod (1 + d 2^-j).
R3  log domain:  phase = 2^(-L/2), L = log2 x = log2 m - 2k.
Reference: Q 36, C 1,668.8, Q*C 60,076; MAIN row ~26 Toffoli forward (frontier), mirror x 1.18.
Run: python fam_reserve_gate.py
"""
from math import isqrt

import numpy as np

QC0 = 60_076
m = np.arange(1 << 20, 1 << 22, dtype=np.int64)          # every normalized m (superset of the real ones)
mx = [int(v) for v in m]
W = [isqrt((1 << 70) // v) for v in mx]                   # floor(2^35 / sqrt(m)), exact
R = [(1 << 70) - v * w * w for v, w in zip(mx, W)]
Z = [v * w for v, w in zip(mx, W)]
bR = max(r.bit_length() for r in R)
bZ = max(z.bit_length() for z in Z)
bW = max(w.bit_length() for w in W)
assert all(r >= 0 for r in R) and all(((w + 1) ** 2) * v > (1 << 70) for v, w in zip(mx[::4097], W[::4097]))
print(f"R1: over all {len(mx):,} m: final residual R < 2^{bR}, z = mY < 2^{bZ}, word {bW} bits")
q1 = 22 + bR + bZ
row1 = bR + 2 * bZ                                        # compare + conditional subtract + conditional add, >= 1/bit
c1 = 25 * row1 * (1 + 724 / 613)
print(f"    width >= m 22 + R {bR} + z {bZ} = {q1};  per digit >= {row1} Toffoli -> C >= {c1:,.0f}; "
      f"Q*C >= {q1 * c1:,.0f}  (reference {QC0:,})")

# R2: in-place m <- m (1 + 2^-j)^2 = m + 2^(1-j) m + 2^-2j m drops 3j - 1 low bits per step unless kept
g = sum(3 * j - 1 for j in range(1, 26))
print(f"R2: exact reversibility of in-place shift-adds keeps the dropped bits: sum over 25 steps = {g} garbage bits;"
      f" or a 25 + 50 guard-bit register.  y is not additive in d (phase = y itself) -> a 26-bit y register with one "
      f"shift-add per digit.  Per digit >= 2 x 26 (m) + 26 (y) + 26 (test) = 104 Toffoli -> C >= "
      f"{25 * 104 * (1 + 724 / 613):,.0f}")
print("R3: phase = 2^(-L/2) is exp of a register: not a sum of per-bit rotations (exp(a+b) = exp(a) exp(b) is a "
      "product of angles, not of phases).  The k part of L returns as the factor 2^k on the phase (same routing), "
      "and log + exp are two 25-bit transcendental evaluations, each >= a MAIN (families T/N: >= 1,050 forward).")
