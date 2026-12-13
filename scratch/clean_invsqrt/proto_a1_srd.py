"""Prototype A1: streaming restoring division (SRD) phase oracle for x^(-1/2) on 22 + w wires.

Idea: never store the quotient word.  Only (x data, divisor D, one window r < D) are live; the quotient digit of
r <- 2r mod D is the low bit of the new r (D odd), so each digit is rotated the moment it appears and costs no wire.
k is not kept in flags: the window starts at r_0 = 2^k (one-hot), which also gives every digit a fixed rotation
angle 2^(n-11-j) turns, independent of k.

Forward stages (the mirror runs them backwards, so all scratch returns to |0>):
  NORM    x -> m = x 4^k: four zero tests + controlled shifts by 16, 8, 4, 2; flags k3..k0
  ONEHOT  flags -> window = 2^k (decoder); flags cleared by parities (CNOT only)
  ROOT    M = m >> 2c -> (s, R), non-restoring integer root in place, D = 2s + 1 implicit
  CENTRE  rho -> e/4 = rho - 4^(c-1)(4s + 1) (one subtract)
  TERMA   L steps: c = [r > s]; r -= c(s + 1); rotate-left with c as the new low bit; rotate that bit
  CORR    T - 2^(k+n-11)/D: data-dependent terms (not designed here; priced at 0 = lower bound)

Usage:  python proto_a1_srd.py [n] [--scan]
"""
from __future__ import annotations

import sys

import model as M
import numerics as NUM

QMAX = 32                     # the 35.0 gate: w <= 10


def build(n: int, L: int, onehot: bool = True, rev_mode: str = "real") -> M.Ledger:
    led = M.Ledger(f"A1-SRD n={n} L={L} {'onehot' if onehot else 'flags'} rev={rev_mode}")
    live = 22
    # NORM: zero test of the top t bits -> flag; CSWAP shift of the low bits.  Mirror: unshift, then the flag is
    # erased by HMR with a C^(t-1)Z fix-up, i.e. an AND of t-1 bits (t-2 Toffoli).
    for shift, t, moved in ((16, 16, 6), (8, 8, 14), (4, 4, 18), (2, 2, 20)):
        tof, tmp = M.and_tree(t, QMAX - live - 1)
        led.add(M.Step(f"zero test top {t} -> flag k(shift {shift})", "NORM", tof, max(t - 2, 0), +1, tmp,
                       note=f"AND tree, {tmp} temps"))
        live += 1
        led.add(M.Step(f"cswap shift by {shift} ({moved} bits)", "NORM", moved, moved, 0, 0))
    if onehot:
        dec = n + 3                                  # 4->(n-1) decoder from shared 2-bit predecoders
        led.add(M.Step("flags -> window 2^k (one-hot), clear flags", "ONEHOT", dec, None, n - 4, 2,
                       note="valid for k <= n-2 only"))
        live += n - 4
    else:
        led.add(M.Step("window 2^k mod D (flags kept)", "ONEHOT", n + 3, None, n, 2))
        live += n
    # ROOT: non-restoring root of M (2n-2 bits): step j adds/subtracts a (j+3)-bit pattern; final fix-up n.
    root = sum(j + 3 for j in range(1, n - 1)) + n
    led.add(M.Step(f"non-restoring isqrt, {n - 2} steps", "ROOT", root, None, 0, 3, note="1 headroom + 2 carries"))
    led.add(M.Step("e/4 = rho - 4^(c-1)(4s+1)", "CENTRE", n, None, 0, 2))
    # TERMA: one digit per step
    f_step = M.compare(n) + M.ctrl_add(n, n - 2)          # 3n - 2
    r_step = f_step if rev_mode == "opt" else f_step + n  # mirror must also clean the compare's carry chain
    for j in range(1, L + 1):
        led.add(M.Step(f"digit {j}: r <- 2r mod D", "TERMA", f_step, r_step, 0, 3,
                       rotations=(2.0 ** (n - 11 - j),), note="" if j in (1, L) else "..."))
    led.add(M.Step("rounding offset (half ulp)", "TERMA", 0, 0, 0, 0, rotations=(2.0 ** (n - 12 - L),)))
    led.add(M.Step("corrections T - 2^(k+n-11)/D", "CORR", 0, 0, 0, 0, note="NOT priced: lower bound 0"))
    return led


def evaluate(n: int, rev_mode: str = "real", onehot: bool = True, num=None, show=False) -> dict:
    L = n + 26
    num = num or NUM.analyse(n, L, check_injective=False, verbose=False)
    led = build(n, L, onehot, rev_mode)
    err = num["trunc_max"] / 2                           # rounded by the offset rotation
    margin = num["tol_min"] - err                        # corrections assumed exact: optimistic
    S = led.summary(margin)
    if show:
        rows = [r for r in S["rows"] if r["stage"] != "TERMA" or r["note"] != "..."]
        S2 = dict(S, rows=rows)
        M.print_profile(S2, led.name + "  (TERMA rows 2..L-1 hidden)")
        print("gate:", M.gate_verdict(S["Q"], S["C"]))
    return dict(n=n, L=L, S=S, num=num)


def corr_lower_bound(n: int, corr_bits: float, q_term: int, per_digit_stream: float) -> tuple[float, int]:
    """Cheapest way to deliver the correction digits inside Q <= QMAX: s digits stored (1 wire each, cheap),
    the rest streamed.  Returns (Toffoli, stored digits used)."""
    s_max = max(0, QMAX - q_term)
    bits = int(round(corr_bits))
    s = min(s_max, bits)
    return (bits - s) * per_digit_stream + s * n * (1 + M.REV_FACTOR), s


def scan() -> None:
    print("\nScan over the root width n.  Columns:")
    print("  C(A only)   real primitives, corrections free, x with k > n-2 not covered")
    print("  C_lb ideal  per digit 2n Toffoli each way (below any known restoring step) + corrections priced at the")
    print("              same ideal rate, with as many digits stored as Q <= 32 allows")
    hdr = (f"{'n':>2} {'L':>3} {'Q':>3} {'TERMA':>6} {'other':>6} {'rot':>6} {'C(A only)':>9} {'|eps|max':>9} "
           f"{'corr bits':>9} {'CORR lb':>8} {'C_lb ideal':>10} {'x uncov':>8}  gate 35.0")
    print(hdr)
    for n in range(5, 13):
        num = NUM.analyse(n, n + 26, check_injective=False, verbose=False)
        real = evaluate(n, "real", True, num)["S"]
        ta = sum(r["tof"] for r in real["rows"] if r["stage"] == "TERMA")
        other = real["tof"] - ta
        ideal_digit = 4.0 * n
        q_term = 22 + n + 3
        corr_lb, _ = corr_lower_bound(n, num["corr_sig_bits"], q_term, ideal_digit)
        c_lb = (n + 26) * ideal_digit + other + real["rot"]["tof_eq"] + corr_lb
        ok = real["Q"] <= QMAX and c_lb <= 1667
        print(f"{n:2d} {n + 26:3d} {real['Q']:3d} {ta:6.0f} {other:6.0f} {real['rot']['tof_eq']:6.1f} "
              f"{real['C']:9.0f} {num['eps_max']:9.5f} {num['corr_sig_bits']:9.1f} {corr_lb:8.0f} {c_lb:10.0f} "
              f"{num['k_over']:8d}  {'pass' if ok else 'FAIL'}")
    print("CORR lb ignores that the correction digits have k-dependent weights (span over k in numerics), the")
    print("series terms eps^2.. and the fallback for k > n-2; all of these only add cost.")


def per_digit_table() -> None:
    print("\nPer quotient digit, round trip (forward + mirror), same primitives:")
    print(f"{'n':>2} {'stored (non-restoring)':>23} {'streamed (restoring)':>21} {'extra per freed wire':>21}")
    for n in (6, 7, 8, 9, 12):
        stored = n * (1 + M.REV_FACTOR)
        f = M.compare(n) + M.ctrl_add(n, n - 2)
        streamed_lo, streamed_hi = 2 * f, 2 * f + n
        print(f"{n:2d} {stored:23.1f} {streamed_lo:10.1f} .. {streamed_hi:6.1f} "
              f"{streamed_lo - stored:10.1f} .. {streamed_hi - stored:6.1f}")
    print("Break-even of one wire at the frontier: 46 Toffoli (whole circuit).")


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1].isdigit() else 7
    num = NUM.analyse(n, n + 26, check_injective=True, verbose=True)
    evaluate(n, "real", True, num, show=True)
    o = evaluate(n, "opt", True, num)["S"]
    print(f"optimistic mirror (no compare clean-up): C {o['C']:.1f}")
    per_digit_table()
    if "--scan" in sys.argv:
        scan()
