"""Cycle 2b-c (21.12): paper gate of mechanisms for the 2^k scale, with exact checks on all 3,133,452 x.

Reference (user): Q 36, C 1,668.8, Q*C 60,076.  Gold now Q*C <= 54,470, forecast <= 52,450.  One wire = 46 Toffoli.
Tax of the reference family: NORM 89 forward + 80 back, END routing ~96, 3 k wires (+ parking of 47 (m, k) pairs).
Prices: MAIN quotient digit ~26 Toffoli forward and the same in the mirror; rotation ~7.18 Toffoli-eq; CSWAP 1.

Mechanisms (each states how it differs from the closed ones):
  M1 one-hot window 2^k in the remainder of a STORED-quotient division (A1's head, W's storage)
  M2 k parked in the 2k zero LSBs of m for k >= 1, class 0 separated by one flag
  M3 separate path for small x (k >= K) so the main path serves K classes
  M4 2^k on the phase side: one-hot copies with Clifford HMR fix-ups / sequential MUX copies / thermometer angles
  M5 recompute k from live data instead of storing it
  M6 cheaper NORM: thermometer chain z_j, binary k by XOR, deferred-MBU erasure
  M7 (own) interleaved word so that the un-NORM rotation by 2k is the END routing by k
  M8 (own) split k: the word absorbs k0, routing only by 2*floor(k/2)
Run: python k_scale_gate.py
"""
import math
import sys

import numpy as np

sys.path.insert(0, "../clean_invsqrt")
import numerics as NUM                                       # noqa: E402

Q0, C0, QC0 = 36, 1668.8, 60_076
GOLD, F352 = 54_470, 52_450
ROW, ROT = 26, 237 / 33
OVERALL = 33.632


def ent(v):
    _, c = np.unique(v, return_counts=True)
    p = c / c.sum()
    return float(-(p * np.log2(p)).sum())


x = NUM.all_x()
k, m, _ = NUM.norm(x)
T = 1.0 / np.sqrt(x.astype(np.float64))
rows = []


def mech(name, dQ, dC, verdict):
    Q, C = Q0 + dQ, C0 + dC
    qc = Q * C
    rows.append((name, Q, C, qc, OVERALL * ((QC0 / qc) ** (1 / 3) - 1), verdict))


# ---------------------------------------------------------------- M1
n = 7
s, D, e = NUM.root_split(m, n)
y = T * D / np.exp2(k + n - 11)                              # = (1 + eps)^(-1/2): the dividend over its one-hot head
top8 = np.floor(y * 256).astype(np.int64)
print(f"M1: dividend N = T*D in units of the head 2^(k+n-11): range [{y.min():.5f}, {y.max():.5f}]; "
      f"entropy of its top 8 bits = {ent(top8):.2f} bits (data must fill the window for width-neutral rows)")
mech("M1 one-hot head + stored quotient", +11 - 3, -96 + 2 * (110 - 58),
     "fixed angles need the quotient at absolute positions k..k+24: register 35 wires instead of 24 (+11), "
     "flags go into the head (-3); un-NORM from a one-hot head is 110 CSWAP each way instead of 58")

# ---------------------------------------------------------------- M2
F = (k >= 1).astype(np.int64)
codes = {1: 0b01}
free4 = [c for c in range(16) if (c & 3) != 0b01]
for kk in range(2, 11):
    codes[kk] = free4[kk - 2]
mp = m.copy()
for kk, c in codes.items():
    sel = k == kk
    mp[sel] = m[sel] | c
key = (F << 22) | mp
inj = np.unique(key).size == key.size
W = np.floor(2.0 ** 35 / np.sqrt(m.astype(np.float64))).astype(np.int64)
low = [ent((W & 15)[k == kk]) for kk in range(2, 7)]
print(f"M2: code (F, m with k in its low zeros) injective on all x: {inj}; entropy of the word's low 4 bits for "
      f"k = 2..6: {[round(v, 2) for v in low]} (of 4): those wires are needed at the end of MAIN")
mech("M2 k in the zero LSBs of m", -2 + 4, 0,
     "a 25-digit quotient from a 22-bit dividend overwrites every dividend wire; the code (wires 0-3) is evicted "
     "at rows 19-22 with no free wire, and the word's low 4 bits carry ~4 bits for every class")

# ---------------------------------------------------------------- M3
cnt = np.bincount(k, minlength=11)
print("M3: small-path size by main classes K:", {K: int(cnt[K:].sum()) for K in (4, 5, 6, 8)})
mech("M3 separate small-x path, K = 4", -1, int(cnt[4:].sum()) - 1 - 2 * 21 - 2 * 25,
     "2 flags need K <= 4: 16,383 small x; a lookup of distinct 25-bit words costs >= N - 1 Toffoli "
     "(no wires for select-swap); re-using MAIN on 4^K x keeps all 11 labels")
mech("M3 separate small-x path, K = 8", 0, int(cnt[8:].sum()) - 1,
     "3 flags without parking: 63 x cost >= 62 against the frontier's k3 parking; no wire saved")

# ---------------------------------------------------------------- M4
mech("M4a one-hot copies, Clifford HMR fix-ups", +2, 25 * 11 + 20 - 96 + 2 * ROT,
     "275 ANDs (each word bit x 11 classes) + decode, no unroute; 11 one-hot wires at END")
mech("M4b sequential MUX copies, 1 temp", +1, 33 * 10 - 96,
     "a 10-MUX tree per slot, 33 slots; no unroute, but 330 > 96")
mech("M4c thermometer angles 2^k = 1 + sum [k>=j] 2^(j-1)", +7, 250 + 250 * ROT - 96,
     "terms w_t & tau_j add, not XOR: 250 separate rotations")
mech("M4d in-place barrel (reference)", 0, 0,
     "destination count 48 CSWAP each way is NOT a floor (reference NORM beats its analogue); whole END 114.5")

# ---------------------------------------------------------------- M5
_, inv, mult = np.unique(m, return_inverse=True, return_counts=True)
print(f"M5: x whose m is shared by >= 2 classes: {(mult[inv] > 1).mean():.1%}; worst case 11 classes")
mech("M5 recompute k from live data", 0, float("nan"),
     "the MAIN state is a function of m; 43.8% of x share m, worst case 11 classes = 3.46 bits")

# ---------------------------------------------------------------- M6
mech("M6' NORM flags: z4 reuse + joint k2/k3 erase", 0, (77 + 74) - (46.0 + 38.5),
     "k_norm_flags.py: -13 against OUR NORM model (89 + 80), but the measured reference NORM is 46.0 + 38.5 "
     "(prof36.npz, ops 0-870 and 34,700-end): M6' = 77 + 74")

# ---------------------------------------------------------------- M7, M8
mech("M7 interleaved word, un-NORM network routes it", 0, 2 * 58 - 96,
     "the 2k rotation of 22 wires is 58 CSWAP each way at END (vs 48), and un-NORM is still needed later")
mech("M8 split k: word absorbs k0 (= S1 family)", +1, -21 - 40 + 1 + 2 * ROW * 1.09,
     "base-16 NORM: -1 flag, but m' in [2^18, 2^22) costs +1 root bit and +1 word bit, +1 MAIN row")

print(f"\nreference Q {Q0}, C {C0}, Q*C {QC0:,}; gold now <= {GOLD:,}, forecast <= {F352:,}")
print(f"{'mechanism':<46} {'Q':>3} {'C':>8} {'Q*C':>9} {'d overall':>9}  verdict")
for r in rows:
    qc = "    n/a  " if r[3] != r[3] else f"{r[3]:>9,.0f}"
    dov = "     n/a" if r[4] != r[4] else f"{r[4]:>+9.3f}"
    c = "    n/a" if r[2] != r[2] else f"{r[2]:>8.1f}"
    ok = "PASS" if r[3] == r[3] and r[3] < QC0 else "no"
    print(f"{r[0]:<46} {r[1]:>3} {c} {qc} {dov}  {ok}: {r[5]}")
