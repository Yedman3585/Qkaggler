"""Cycle 2c, mechanism M6' (21.12): cheaper NORM flags. Exact check on all 3,133,452 x, Python-level gate network.

Reference NORM (calibrated model of the frontier, proto_a1_srd ledger): four sequential zero tests on the shifted
register, 16/8/4/2 bits -> 15 + 7 + 3 + 1 = 26 forward; mirror erases each flag by the phase of its AND on the
register state it was computed from -> 14 + 6 + 2 + 0 = 22.  CSWAP 58 each way.  89 / 80 with ~5 extra forward.

M6':
  forward  k3 = AND of the top 16 bits, built as a chain of 4-bit blocks: z4 = c1 & c2 (top 8) is an intermediate.
           Keep z4 as the k2 wire; k2 = z4 xor k3 (CNOT).  The k2 test on the shifted register (7) disappears.
           k1, k0: tests on the shifted register as before (3 + 1).            -> 19 forward instead of 26
  mirror   unshift 2, erase k0 (CZ, 0); unshift 4, erase k1 (AND-4 phase, 2); unshift 8, unshift 16 (k2, k3 still
           live as controls), then erase k2 and k3 together on the restored x:
           phase (-1)^(a k2 + b k3) = (-1)^(a z4 + (a xor b) z8): z4 into a temp (AND-8, 7), Z^a on it,
           then the phase of z8 = AND(z4, 8 bits) (AND-9 phase, 7).            -> 16 in the mirror instead of 22
MBU check: erasing a wire that holds f(state) by X-measurement needs the fix-up phase (-1)^(o g(state)) with
g == f on every basis state; checked below on all x for every erased flag.
"""
import sys

import numpy as np

sys.path.insert(0, "../clean_invsqrt")
import numerics as NUM                                       # noqa: E402

x = NUM.all_x()
k_ref, m_ref, _ = NUM.norm(x)
NB = 22


def bit(v, i):
    return (v >> i) & 1


def nor_and(v, hi, lo):
    """AND of the negated bits hi..lo of v (inclusive)."""
    r = np.ones_like(v)
    for i in range(lo, hi + 1):
        r &= 1 - bit(v, i)
    return r


def cshift_up(v, s, c):
    """Controlled shift left by s (register NB bits, top s bits known zero when c = 1)."""
    moved = (v << s) & ((1 << NB) - 1)
    return np.where(c == 1, moved, v)


def cshift_down(v, s, c):
    return np.where(c == 1, v >> s, v)


tof_f, tof_m, csw = 0, 0, 0
# ------------------------------------------------------------------ forward
reg = x.copy()
c1 = nor_and(reg, 21, 18); c2 = nor_and(reg, 17, 14); c3 = nor_and(reg, 13, 10); c4 = nor_and(reg, 9, 6)
tof_f += 4 * 3
z4 = c1 & c2; u = c3 & c4; z8 = z4 & u
tof_f += 3
k3 = z8.copy()
k2 = z4 ^ k3                                                  # CNOT, the 16-bit tree's intermediate is reused
reg = cshift_up(reg, 16, k3); csw += 6
# reference k2 test on the shifted register (what M6' saves)
assert (nor_and(reg, 21, 14) == k2).all(), "k2 from z4 xor z8 must equal the shifted-register test"
reg = cshift_up(reg, 8, k2); csw += 14
k1 = nor_and(reg, 21, 18); tof_f += 3
reg = cshift_up(reg, 4, k1); csw += 18
k0 = nor_and(reg, 21, 20); tof_f += 1
reg = cshift_up(reg, 2, k0); csw += 20
k = 8 * k3 + 4 * k2 + 2 * k1 + k0
assert (k == k_ref).all() and (reg == m_ref).all(), "forward must give m = x 4^k and the binary k"
print(f"forward: m and k exact on all {x.size:,} x; zero tests {tof_f} Toffoli (reference 26), CSWAP {csw}")

# ------------------------------------------------------------------ mirror
reg = cshift_down(reg, 2, k0)
assert (nor_and(reg, 21, 20) == k0).all(); tm = 0            # CZ fix-up: Clifford
reg = cshift_down(reg, 4, k1)
assert (nor_and(reg, 21, 18) == k1).all(); tm += 2           # AND-4 phase
reg = cshift_down(reg, 8, k2)
reg = cshift_down(reg, 16, k3)
assert (reg == x).all()
z4m = nor_and(reg, 21, 14); z8m = z4m & nor_and(reg, 13, 6)
ok = True
for a in (0, 1):
    for b in (0, 1):
        want = (a * k2 + b * k3) & 1
        got = (a * z4m + (a ^ b) * z8m) & 1
        ok &= bool((want == got).all())
assert ok, "joint phase fix-up must equal a k2 + b k3 for all outcomes"
tm += 7 + 7
print(f"mirror: x restored, every flag's MBU fix-up exact for all outcomes; erase {tm} Toffoli (reference 22), "
      f"CSWAP 58")

d = (26 - tof_f) + (22 - tm)
Q, C = 36, 1668.8 - d
print(f"M6': -{d} Toffoli -> Q*C = {Q * C:,.0f} (reference 60,076; {33.632 * ((60076 / (Q * C)) ** (1 / 3) - 1):+.3f} "
      f"overall); multiplicative-complexity floor of the 4 flags >= 17 forward (z10 = k3 & k1 & ~k0 has MC 19)")
