"""Family P, rigorous per-interval bounds: every dyadic interval x in [2^j, 2^(j+1)) is a j-bit subcube of the
22-bit input (bits above j are 0, bit j is 1), so any parity-rotation circuit restricts to a j-bit parity expansion
with no more terms.  Parseval on each interval (no free values) gives a true lower bound N_j; N >= max_j N_j.
Also prints the sup-norm error of the top-N truncation (an upper-bound heuristic, not optimal for sup)."""
import sys
import numpy as np
from fam_phasepoly import fwht, count, XMAX


def interval(j: int, top: int | None = None):
    nb = j
    base = 1 << j
    span = 1 << nb
    if base + span - 1 > XMAX:                        # top interval: use the largest valid subcube inside it
        nb = j - 2
        span = 1 << nb
    x = base + np.arange(span, dtype=np.float64)
    f = 1.0 / np.sqrt(x)
    tol = 2.0 ** -24 * f
    w = fwht(f)
    n = count(w, float((tol ** 2).sum()) / span)
    # sup check of keeping the top n' coefficients
    order = np.argsort(-np.abs(w))
    res = {}
    for keep in (n, 2 * n, 4 * n):
        keep = min(keep, span)
        ww = np.zeros_like(w)
        ww[order[:keep]] = w[order[:keep]]
        approx = fwht(ww) * span                       # inverse = forward * n (with the 1/n in fwht)
        res[keep] = float(np.max(np.abs(approx - f) / tol))
    return nb, n, res


tot = 0
for j in range(int(sys.argv[1]) if len(sys.argv) > 1 else 1, 22):
    nb, n, res = interval(j)
    tot += n
    print(f"j={j:2d} ({nb:2d} free bits): L2 bound {n:7,d}; sup err/tol of top-N: "
          + ", ".join(f"N={k:,}: {v:.2f}" for k, v in res.items()))
print("sum over intervals (not a bound, terms are shared):", tot)
