"""Cycle 2, prototype A1b: A1 with a cheaper streamed digit (odd-remainder non-restoring division).

Step: r_j = 2 r_(j-1) - s_j D, s_j = +1 if r_(j-1) >= 0 else -1, r in [-D, D).  For j >= 1 every r_j is odd, and
the step is a bijection on odd residues: s_j is recovered from the new remainder as  s_j = +1  iff  r_j = D (mod 4).
So the digit needs no wire (like the restoring LSB trick) but the step is ONE add/sub with a CNOT-controlled
complement: n Toffoli forward instead of 3n - 2.  The rotation for s_j acts on the sign wire of r_(j-1).

This file checks the identity exactly on all x and re-prices A1, then prices the three ways to give the
correction term its 2^k scale (the obstruction found in cycle 1).
"""
from __future__ import annotations

import sys

import numpy as np

import model as M
import numerics as NUM
import proto_a1_srd as A1


def odd_stream(k, D, L):
    r = np.left_shift(np.int64(1), k) % D
    digits = []
    ok_recover = True
    prev = r
    for j in range(1, L + 1):
        s = np.where(prev >= 0, 1, -1)
        r = 2 * prev - s * D
        if j >= 2:
            rec = np.where((r & 3) == (D & 3), 1, -1)
            ok_recover &= bool((rec == s).all())
        assert ((r >= -D) & (r < D)).all()
        digits.append(s)
        prev = r
    return digits, r, ok_recover


def check(n: int) -> dict:
    L = n + 26
    x = NUM.all_x()
    k, m, _ = NUM.norm(x)
    s, D, e = NUM.root_split(m, n)
    sel = k <= n - 2
    k, D = k[sel], D[sel]
    digits, rL, ok = odd_stream(k, D, L)
    # value check: 2^k/D = sum s_j 2^-j + r_L 2^-L / D, exactly (integers): 2^(k+L) = D * sum s_j 2^(L-j) + r_L
    S = np.zeros_like(D)
    for sj in digits:
        S = 2 * S + sj
    exact = bool((np.left_shift(np.int64(1), k + L) == D * S + rL).all())
    odd = bool((rL & 1).all())
    print(f"[A1b n={n}] digit recovered from r_j mod 4 at every step: {ok}; 2^(k+L) = D*S + r_L exactly: {exact}; "
          f"r_L odd: {odd}  ({sel.sum():,} x with k <= n-2)")
    return dict(ok=ok, exact=exact)


def build_b(n: int, L: int) -> M.Ledger:
    led = A1.build(n, L, onehot=True, rev_mode="opt")
    for st in led.steps:
        if st.stage == "TERMA" and st.name.startswith("digit"):
            st.tof_fwd = M.add_inplace(n + 1)                 # one add/sub, complement by CNOTs
            st.tof_rev = None                                 # frontier mirror ratio
            st.name = st.name.replace("r <- 2r mod D", "r <- 2r -/+ D (odd)")
    return led


def corr_options(n: int, num: dict, base: dict) -> None:
    """Price the correction T - 2^(k+n-11)/D under the three ways to apply its 2^k scale."""
    bits = int(round(num["corr_sig_bits"]))
    row = n * (1 + M.REV_FACTOR)                              # one stored/streamed row, round trip
    q_stream = 22 + n + 3
    print(f"\nCorrection term at n={n}: {bits} significant bits per x, weights spread over "
          f"{num['corr_weight_span'][0] - num['corr_weight_span'][1] + 1} positions by k.  Options:")
    # (a) keep binary k (4 wires) and inject the data bits at position k (decode + add per bit)
    qa = q_stream + 4
    ca = bits * (3 * n) * (1 + M.REV_FACTOR)
    print(f"  (a) inject at position k from kept flags: Q >= {qa}, extra Toffoli >= {ca:.0f}")
    # (b) pre-shift the numerator by k: the one-hot bit and the data must fit in the window + data register
    qb = 22 + max(n, 11) + 3
    print(f"  (b) pre-shift numerator by k: needs window >= 11 bits -> Q >= {qb}")
    # (c) separate stored-word pass (flags, routing) before ONEHOT: three in-place divisions + own rotations
    rows = 3 * bits
    cc = rows * row + 2 * 4 * bits + bits * 7.0
    print(f"  (c) separate routed correction word: ~{rows} rows + routing + {bits} more rotations -> "
          f"extra C >= {cc:.0f}")
    for tag, q, extra in (("a", qa, ca), ("b", qb, 0.0), ("c", max(q_stream, 22 + 4 + 2 + 3), cc)):
        C = base["C"] + extra
        print(f"    option {tag}: Q {q}, C >= {C:,.0f}, score >= {q * C:,.0f} "
              f"(frontier 60,128) -> {'better' if q * C < 60128 else 'worse'}")


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 7
    check(n)
    num = NUM.analyse(n, n + 26, check_injective=False, verbose=False)
    led = build_b(n, n + 26)
    margin = num["tol_min"] - num["trunc_max"] / 2
    S = led.summary(margin)
    S2 = dict(S, rows=[r for r in S["rows"] if r["stage"] != "TERMA" or r["note"] != "..."])
    M.print_profile(S2, led.name.replace("A1-SRD", "A1b-odd") + "  (TERMA rows 2..L-1 hidden)")
    print("gate (corrections free):", M.gate_verdict(S["Q"], S["C"]))
    corr_options(n, num, S)
