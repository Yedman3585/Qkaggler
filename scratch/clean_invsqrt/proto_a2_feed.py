"""Cycle 3, prototype A2: one stream for the whole phase, T = 2^(n-11) 2^k (2^P + U) / (2^P D).

Primitives checked exactly on all x (k <= n-1):
* odd stream with a READ-ONLY feed bit f at position 1:  r_t = 2 r_(t-1) + 2 f_t - s_t D,  s_t = +1 iff r_(t-1) >= 0.
  r stays odd for t >= 1, and s_t = +1 iff r_t = 2 + 2 f_t - D (mod 4): the digit is recovered from (r_t, f_t), so
  the feed bit is only read (CSWAP in, CNOT fix, CSWAP back) and the digit needs no wire.
  Identity: r_L 2^-L = r_0 + sum_t f_t 2^(1-t) - D sum_t s_t 2^-t.
* U = round(2^P Y), Y = (1 + eps)^(-1/2) - 1: the smallest P that keeps the whole error under 0.9 tol, and the signed
  width of U next to the width of e/4 it would replace.

Then the width ledger of the stream: U must sit at fixed wires but be read at slot P + 1 + k - i (bit i), i.e. k-aligned.
"""
from __future__ import annotations

import sys

import numpy as np

import numerics as NUM


def stream_feed_check(n: int, trials: int = 200_000, seed: int = 1) -> dict:
    rng = np.random.default_rng(seed)
    x = NUM.all_x()
    k, m, _ = NUM.norm(x)
    s, D, e = NUM.root_split(m, n)
    sel = np.flatnonzero(k <= n - 1)
    pick = rng.choice(sel, size=min(trials, sel.size), replace=False)
    k, D = k[pick], D[pick]
    L = 40
    f = rng.integers(0, 2, size=(L + 1, k.size))
    r = np.left_shift(np.int64(1), k)
    r0 = r.copy()
    S = np.zeros_like(r)          # sum s_t 2^(L-t)
    F = np.zeros_like(r)          # sum f_t 2^(L+1-t)
    rec_ok = True
    in_range = True
    for t in range(1, L + 1):
        sg = np.where(r >= 0, 1, -1)
        rn = 2 * r + 2 * f[t] - sg * D
        if t >= 2:
            rec = np.where(((rn - 2 - 2 * f[t] + D) & 3) == 0, 1, -1)
            rec_ok &= bool((rec == sg).all())
        in_range &= bool(((rn >= -D - 2) & (rn <= D + 2)).all())
        S = 2 * S + sg
        F = 2 * F + 2 * f[t]
        r = rn
    exact = bool((r == (r0 << L) + F - D * S).all())
    return dict(recover=rec_ok, identity=exact, range=in_range, n_tested=int(k.size))


def u_width(n: int, frac_tol: float = 0.9) -> dict:
    x = NUM.all_x()
    k, m, _ = NUM.norm(x)
    s, D, e = NUM.root_split(m, n)
    T = 1.0 / np.sqrt(x.astype(np.float64))
    tol = 2.0 ** -24 * T
    eps = e / ((4.0 ** (12 - n)) * D.astype(np.float64) ** 2)
    Y = 1.0 / np.sqrt1p(eps) - 1.0 if hasattr(np, "sqrt1p") else (1.0 + eps) ** -0.5 - 1.0
    scale = np.exp2(k + n - 11) / D                  # T = scale (1 + Y)
    out = None
    for P in range(14, 40):
        U = np.rint(Y * 2.0 ** P)
        err = np.abs(scale * U * 2.0 ** -P - scale * Y)
        if (err <= frac_tol * tol / 2).all():        # half the budget to U, half to the stream tail + rotations
            bits = int(np.ceil(np.log2(np.abs(U).max() + 1))) + 1
            out = dict(P=P, U_bits=bits, U_lsb_over_tol=float((err / tol).max()))
            break
    e4 = (e // 4) if n < 12 else e
    out["e4_bits"] = int(np.ceil(np.log2(np.abs(e4).max() + 1))) + 1
    out["n"] = n
    return out


def width_ledger(n: int, uw: dict) -> dict:
    base = (n - 2) + uw["U_bits"]                   # s + U in place of e/4
    window = n + 1                                   # signed remainder, odd representation + rotating fresh wire
    rows = {
        "ring + gate (flags kept, active flag)": base + window + 4 + 1 + 2,
        "ring + 10 zero slack (no gate)": base + 10 + window + 2,
        "one-hot multiplexer (11 one-hot kept)": base + window + 11 + 2,
    }
    return rows


if __name__ == "__main__":
    ns = [int(a) for a in sys.argv[1:]] or [4, 5, 6, 7, 9, 12]
    for n in ns:
        chk = stream_feed_check(n)
        uw = u_width(n)
        w = width_ledger(n, uw)
        print(f"n={n:2d}  feed stream: digit recovered {chk['recover']}, identity {chk['identity']}, "
              f"|r| <= D+2 {chk['range']} ({chk['n_tested']:,} x, random feeds)")
        print(f"      U = round(2^P Y): P = {uw['P']}, U needs {uw['U_bits']} signed bits vs e/4 {uw['e4_bits']} "
              f"(+{uw['U_bits'] - uw['e4_bits']}); max U-rounding error {uw['U_lsb_over_tol']:.3f} tol")
        for name, q in w.items():
            print(f"      Q >= {q:2d}  {name}")
