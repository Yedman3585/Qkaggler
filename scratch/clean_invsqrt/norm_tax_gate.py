"""Paper gate (20.12.2026): mechanisms for the 2^k scale in invsqrt, against the normalisation tax.

Tax of the stored-word family (README, cycle 4): NORM forward 89 + back 80, END routing ~96, i.e. ~265 Toffoli,
plus 3 k wires (+ parking of k3 in m's unused top pattern 00) alive through MAIN.
Targets (user, 20.12):
  * -1 k wire pays at <= +46 Toffoli (C/Q at Q 36);
  * -3 wires at equal C: +1.0 overall;  halving the tax (-132) at Q 36: +0.9.
Prices: one MAIN quotient digit ~26 Toffoli forward and as much in the mirror; a rotation ~7.18 Toffoli-eq
(237 / 33 at the frontier margin); a controlled rotation = 2 rotations.
Run: python norm_tax_gate.py
"""
Q0, C0, OVERALL = 36, 1670.2, 33.632
ROT = 237 / 33
ROW = 26
NORM_F, NORM_B, END = 89, 80, 96
GOLD_QC = 54_470


def overall_delta(Q, C):
    return OVERALL * ((Q0 * C0 / (Q * C)) ** (1 / 3) - 1)


rows = []


def mech(name, differs, dQ, dC, why):
    Q, C = Q0 + dQ, C0 + dC
    rows.append((name, dQ, dC, Q * C, overall_delta(Q, C), differs, why))


# S1: coarse base 16 (6 classes): -1 flag, -1 NORM stage, -1 END stage; mantissa range 16x instead of 4x.
mech("S1 coarse base 16 (6 classes)", "fewer classes, k in 2 flags + parking",
     -1 + 2 + 1, -(21 + 20) - 24 + 2 * 2 * ROW,
     "m in [2^18, 2^22): word 2^-9..2^-35 (+2, generous), root +1 bit for eps 2^-7, +2 digits")
# S2: fine base 2: top bit of m implicit, but odd j needs sqrt(2) * 2^-p angles.
mech("S2 fine base 2 (22 classes)", "mantissa range 2x, one implicit bit",
     +1 - 1, +42 + 33 * 2 * ROT,
     "odd j: a second angle set, 33 controlled rotations = 66 rotations; 5th NORM stage")
# S3: park k-2 in the 2k zero LSBs of m (k >= 2), persistent flags F = [k >= 2] and k0 only.
mech("S3 k parked in the zero LSBs of m", "uses the 2k zero bits of class k, not the top pattern",
     -1 + 4, 0,
     "contradiction: MAIN writes quotient digits 19..22 into those wires; eviction needs 4 fresh wires")
# S4: one-hot class + multiplexed phase instead of routing.
mech("S4 one-hot k, multiplexed phase", "no CSWAP routing: rotations on parities of w_t & c_k",
     +2, 25 * 11 + 20 - END + 2 * ROT,
     "275 ANDs + decode 20 against routing 96; 11 one-hot wires at END (9 free)")
# S5: thermometer code: 2^k = 1 + sum_j [k >= j] 2^(j-1) is additive in the flags.
mech("S5 thermometer-additive phase", "angle 2^k split additively over [k >= j]",
     +7, 250 + 250 * ROT - END,
     "terms w_t & tau_j are summed, not XORed: 250 separate rotations")
# S6: circular (mod 25) absolute word: each wire has <= 2 candidate positions, 2-way choice by [k >= t].
mech("S6 circular absolute word", "2-way angle choice per wire instead of 11-way routing",
     0, 10 + 10 * ROT,
     "the normalised word must still be rotated cyclically by k: a barrel rotator = routing 96")
# S7: measurement-based uncompute of the flags at the end (wires are free then).
mech("S7 HMR erase of the k flags", "phase fixup instead of recompute",
     0, -4, "the fixup is the same AND tree (n - 2 per test): -4 at most")
# S8: early phase split W = W0(s) + delta, W0 from the 7-bit root.
mech("S8 early phase from the root", "applies 2^k W0(s) before MAIN",
     0, +33 * ROT,
     "2^k delta still needs k at END; only adds a second rotation set")

print(f"frontier Q {Q0}, C {C0}, Q*C {Q0 * C0:,.0f}; gold now Q*C <= {GOLD_QC:,}; one wire = {C0 / Q0:.1f} Toffoli")
print(f"{'mechanism':<38} {'dQ':>4} {'dC':>7} {'Q*C':>8} {'d overall':>9}  why")
for r in rows:
    print(f"{r[0]:<38} {r[1]:>+4} {r[2]:>+7.0f} {r[3]:>8,.0f} {r[4]:>+9.3f}  {r[6]}")
best = min(rows, key=lambda r: r[3])
print(f"\nbest: {best[0]} (Q*C {best[3]:,.0f}).  Partial targets: -1 wire at <= +46, tax -132 at Q 36.")
