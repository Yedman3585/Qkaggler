"""Cycle 4, families T (table + polynomial) and N (Newton / Goldschmidt): optimistic paper gates.

Both work on the normalised u = m / 2^20 in [1, 4), f(u) = u^(-1/2), with the k flags and END routing of the
frontier family counted at their frontier price (3 flags, routing ~50 Toffoli each way).  Every count below is a
LOWER bound: products are priced at a*b Toffoli forward and 0 for the mirror (measurement uncompute), QROM at
N - 1 Toffoli forward and 0 for its uncompute, rotations at the frontier rate.

T: piecewise degree-d minimax polynomial on 2^h equal segments of [1, 4).  Error of the Chebyshev interpolant on a
   segment of width w at u: 2 (w/4)^(d+1) |f^(d+1)(u)| / (d+1)!, relative to f(u).  Need <= 2^-26 (half the
   2^-25 room left after the word is rounded).
   Width: the 22 x wires + 3 k flags + the coefficient register (all d+1 coefficients, so that Horner can run
   without reloading) + the Horner accumulator.
N: seed y0 on h bits (QROM), then Newton steps y <- y (3 - u y^2) / 2, rel. error e -> 1.5 e^2.

Run:  $PY fam_table_newton.py
"""
from __future__ import annotations

import math

import numpy as np

TARGET_REL = 2.0 ** -26
ROT_EQ = 33 * 27.6 / 4          # frontier rotation block, Toffoli-equivalent
ROUTE = 2 * 50.0                 # k routing at END, both ways
GOLD = dict(now=54_470.0, final=52_450.0)


def deriv_coef(j: int) -> float:
    """|f^(j)(u)| = c_j u^(-1/2-j) for f = u^(-1/2)."""
    c = 1.0
    for i in range(j):
        c *= 0.5 + i
    return c


def segments_needed(d: int) -> int:
    for h in range(1, 20):
        n = 1 << h
        w = 3.0 / n
        u = 1.0 + w * np.arange(n)                 # worst point of each segment is its left end
        err = 2 * (w / 4) ** (d + 1) * deriv_coef(d + 1) * u ** (-0.5 - d - 1) / math.factorial(d + 1)
        rel = err / u ** -0.5
        if rel.max() <= TARGET_REL:
            return h
    return 99


def family_t() -> None:
    print("[T] piecewise polynomial on 2^h segments")
    print(f"{'d':>2} {'h':>3} {'QROM':>7} {'coef bits':>10} {'products':>9} {'Q >=':>5} {'C >=':>7} {'QxC >=':>9}")
    for d in range(1, 6):
        h = segments_needed(d)
        w = 3.0 / (1 << h)
        lbits = max(1, 22 - 2 - h)                  # bits of the offset t inside a segment (m has 22 bits)
        cb = []
        for j in range(d + 1):                      # term j: c_j t^j, |c_j t^j| <= |f^(j)| w^j / j!
            mag = deriv_coef(j) * w ** j / math.factorial(j)
            cb.append(max(1, math.ceil(math.log2(mag / TARGET_REL))) if mag > TARGET_REL else 0)
        # Horner: acc = c_d; for j = d-1..0: acc = acc * t + c_j  -> d products of (bits of acc) x (bits of t used)
        prods = 0
        for j in range(d - 1, -1, -1):
            acc_bits = cb[j + 1]
            t_bits = min(lbits, max(1, cb[j + 1]))
            prods += acc_bits * t_bits
        qrom = (1 << h) - 1
        Q = 22 + 3 + sum(cb) + max(cb)
        C = qrom + prods + ROUTE + ROT_EQ
        print(f"{d:2d} {h:3d} {qrom:7d} {str(cb):>10} {prods:9d} {Q:5d} {C:7.0f} {Q * C:9,.0f}")


def family_n() -> None:
    print("[N] Newton from a seed table: steps s, seed bits h, rel. error after the steps")
    print(f"{'s':>2} {'h':>3} {'QROM':>6} {'products (fwd)':>15} {'Q >=':>5} {'C >=':>7} {'QxC >=':>9}")
    for s in (1, 2, 3):
        for h in range(4, 16):
            e = 2.0 ** -h
            for _ in range(s):
                e = 1.5 * e * e
            if e <= TARGET_REL:
                break
        # each step at precision p_out = bits after the step: y^2 (p_in x p_in), u*y^2 (22 x 2p_in, truncated to
        # p_out + p_in correction bits ~ p_out * p_in), y * corr (p_in x p_out)
        p, prods, regs = h, 0, 0
        for _ in range(s):
            p_out = min(26, int(2 * p - 0.6))
            prods += p * p + p_out * p + p * p_out
            regs = max(regs, p + 2 * p + p_out)     # y, y^2, correction live together
            p = p_out
        qrom = (1 << h) - 1
        Q = 22 + 3 + regs
        C = qrom + prods + ROUTE + ROT_EQ
        print(f"{s:2d} {h:3d} {qrom:6d} {prods:15d} {Q:5d} {C:7.0f} {Q * C:9,.0f}")


if __name__ == "__main__":
    family_t()
    family_n()
    print(f"gold now Q*C <= {GOLD['now']:,.0f}; final forecast <= {GOLD['final']:,.0f}")
