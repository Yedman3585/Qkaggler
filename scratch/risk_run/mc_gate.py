"""Steps 2-3 of the loader-core audit: is 243 ANDs near the true optimum?

The ANGLE_k head is a multi-output Boolean function: 11 address bits in, 30
independent output bits out (5 of the 35 word bits duplicate another column),
defined on the 1219 used addresses and don't-care on the other 829.  Its cost in
the score is its AND count (CCX); XOR/NOT are free (CX/X) and the uncomputation
is already free (HMR + CZ fix-ups).

So the only question that matters is the MULTIPLICATIVE COMPLEXITY of that
function.  A counting bound is easy; the useful part is how LOOSE such a bound
is, which this script measures by computing the exact optimum on toy functions
of the same kind by exhaustive search over AND-circuits.

    python mc_gate.py [--trials 20]

Counting bound: a circuit with m AND gates on n inputs, with free XOR/NOT, is
determined by the two XOR-combinations feeding each AND and by the output
combinations, so the number of distinct functions it can realise is at most

    2 ** ((n + m + 1) * k + 2 * sum_{i<m} (n + i + 1))

which must be at least 2 ** (k * L) for L defined input points.
"""
from __future__ import annotations

import argparse
import itertools

import numpy as np


def counting_bound(n: int, k: int, L: int) -> int:
    """Smallest m whose m-AND circuit family is big enough to cover k*L bits."""
    m = 0
    while True:
        bits = (n + m + 1) * k + 2 * sum(n + i + 1 for i in range(m))
        if bits >= k * L:
            return m
        m += 1


def span_contains(basis: list[int], targets: list[int], width: int) -> bool:
    """Are all targets in the GF(2) span of basis (vectors are bitmasks)?"""
    red: list[int] = []
    for v in basis:
        for r in red:
            v = min(v, v ^ r)
        if v:
            red.append(v)
            red.sort(reverse=True)
    for t in targets:
        for r in red:
            t = min(t, t ^ r)
        if t:
            return False
    return True


def exact_mc(truth: list[int], n: int, cap: int = 5) -> int | None:
    """Exact AND count of a multi-output function by breadth-first search.

    `truth` holds one bitmask per output, over the 2**n input points.  The
    search adds one AND of two XOR-combinations of the current basis at a time.
    Returns None if no circuit with at most `cap` ANDs exists.
    """
    N = 1 << n
    full = (1 << N) - 1
    inputs = []
    for b in range(n):
        v = 0
        for x in range(N):
            if (x >> b) & 1:
                v |= 1 << x
        inputs.append(v)
    const = full
    base0 = inputs + [const]

    def combos(basis: list[int]) -> list[int]:
        out = set()
        for r in range(len(basis) + 1):
            for sub in itertools.combinations(basis, r):
                v = 0
                for s in sub:
                    v ^= s
                out.add(v)
        return sorted(out)

    if span_contains(base0, truth, N):
        return 0
    frontier = [tuple(base0)]
    for m in range(1, cap + 1):
        nxt = set()
        for basis in frontier:
            cs = combos(list(basis))
            for i in range(len(cs)):
                for j in range(i, len(cs)):
                    g = cs[i] & cs[j]
                    if g in basis or g == 0:
                        continue
                    nb = tuple(sorted(set(basis) | {g}))
                    if span_contains(list(nb), truth, N):
                        return m
                    nxt.add(nb)
        frontier = sorted(nxt)
        if len(frontier) > 6000:
            frontier = frontier[:6000]
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=12)
    a = ap.parse_args()

    print("== counting bound of the real head")
    print(f"   n=11 inputs, k=30 outputs, L=1219 defined points -> "
          f"m >= {counting_bound(11, 30, 1219)} ANDs   (public head k0 uses 243)")
    print(f"   same with all 2048 addresses defined            -> "
          f"m >= {counting_bound(11, 30, 2048)}")
    print()
    print("== how loose is that bound?  exact optimum of toy functions of the same kind")
    print(" n  k |  L | bound | exact (random functions)        | exact/bound")
    rng = np.random.default_rng(7)
    for n, k in [(3, 2), (3, 3), (3, 4), (3, 5), (3, 6), (3, 8)]:
        N = 1 << n
        bound = counting_bound(n, k, N)
        got = []
        for _ in range(a.trials):
            truth = [int(rng.integers(0, 1 << N)) for _ in range(k)]
            m = exact_mc(truth, n, cap=6)
            if m is not None:
                got.append(m)
        if not got:
            print(f"{n:2d} {k:2d} | {N:2d} | {bound:5d} | (none found within cap)")
            continue
        mean = sum(got) / len(got)
        print(f"{n:2d} {k:2d} | {N:2d} | {bound:5d} | "
              f"min {min(got)} max {max(got)} mean {mean:.2f} (n={len(got)})"
              f"{'':6s}| {mean / max(bound, 1):.2f}")


if __name__ == "__main__":
    main()
