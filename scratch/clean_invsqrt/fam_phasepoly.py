"""Cycle 4, family P (phase polynomial): no arithmetic, the phase is a sum of rotations on parities of x bits.

A rotation by theta on the parity p_S(x) = XOR_{i in S} x_i costs one rotation and only CNOTs, so the circuit is
Toffoli-free and needs no scratch wire at all (Q = 22).  The phase is  sum_S theta_S p_S(x) = c0 - sum_S theta_S/2 chi_S
with chi_S = (-1)^p_S, i.e. a sparse Walsh expansion.  Gate: how many terms does x^(-1/2) need?

Lower bound (L2, Parseval): any approximation with |err(x)| <= tol(x) on the valid x has mean-square error at most
mean(tol^2) over them.  Keeping the N largest Walsh coefficients is the best N-term L2 approximation over the whole
cube, so N_min >= min{N : sum of the dropped c_S^2 <= (sum over valid x of tol^2) / 2^22}.  Values on invalid x
(x = 0, x > max_x) are free; we fill them with the smooth continuation, which only helps the count.
Products (AND monomials) instead of parities cost d-1 Toffoli plus a rotation each; the AND basis count is printed too.

Run:  $PY fam_phasepoly.py
"""
from __future__ import annotations

import numpy as np

XMAX = 3_133_452
NB = 22


def fwht(a: np.ndarray) -> np.ndarray:
    a = a.copy()
    h = 1
    n = a.size
    while h < n:
        a = a.reshape(-1, 2, h)
        u, v = a[:, 0, :].copy(), a[:, 1, :].copy()
        a[:, 0, :], a[:, 1, :] = u + v, u - v
        a = a.reshape(n)
        h *= 2
    return a / n


def mobius(a: np.ndarray) -> np.ndarray:
    """Coefficients of the multilinear (AND) expansion f = sum_S c_S prod_{i in S} x_i."""
    a = a.copy()
    h, n = 1, a.size
    while h < n:
        a = a.reshape(-1, 2, h)
        a[:, 1, :] -= a[:, 0, :]
        a = a.reshape(n)
        h *= 2
    return a


def count(coef: np.ndarray, budget: float) -> int:
    e = np.sort(coef * coef)                      # ascending: drop the smallest first
    c = np.cumsum(e)
    dropped = np.searchsorted(c, budget, side="right")
    return int(coef.size - dropped)


def main() -> None:
    x = np.arange(1 << NB, dtype=np.float64)
    f = np.empty_like(x)
    f[1:] = 1.0 / np.sqrt(x[1:])
    f[0] = 1.0
    valid = (x >= 1) & (x <= XMAX)
    tol = np.where(valid, 2.0 ** -24 * f, 0.0)
    budget_all = float((tol ** 2).sum())          # sum over valid x of tol^2
    w = fwht(f)
    # Parseval: sum_x err^2 = 2^NB * sum_S dc_S^2  (with the 1/n normalisation of fwht)
    n_walsh = count(w, budget_all / (1 << NB))
    print(f"[P] Walsh terms needed on raw x (L2 lower bound): {n_walsh:,}")

    # class k = 0 alone (x in [2^20, 2^22), 75% of inputs): normalised, no k needed at all
    m = np.arange(1 << NB, dtype=np.float64)
    g = 1.0 / np.sqrt(np.maximum(m, 1 << 20))     # constant continuation below 2^20 (free values)
    vm = (m >= 1 << 20) & (m <= XMAX)
    tm = np.where(vm, 2.0 ** -24 * g, 0.0)
    wg = fwht(g)
    n0 = count(wg, float((tm ** 2).sum()) / (1 << NB))
    print(f"[P] Walsh terms needed for class k = 0 alone: {n0:,}")

    # AND basis on class 0 (Mobius transform is exact, no L2 optimality; count |c_S| above tol_min / 64)
    c = mobius(g)
    thr = 2.0 ** -24 * g[vm].min() / 64
    big = np.abs(c) > thr
    deg = np.array([bin(i).count("1") for i in range(1 << 12)], dtype=np.int64)
    idx = np.flatnonzero(big)
    d = deg[idx & 0xFFF] + deg[idx >> 12]
    print(f"[P] AND monomials with |c| > tol_min/64 on class 0: {big.sum():,}; Toffoli for their ANDs "
          f"{int(np.maximum(d - 1, 0).sum()):,}")
    rot_eq = 6.9                                   # Toffoli-equivalent of one fine rotation (~27.6 T / 4)
    for tag, nq, cgate in (("35.0 (Q 32)", 32, 1667), ("gold now (Q 22)", 22, 54470 / 22)):
        print(f"  budget {tag}: <= {cgate / rot_eq:,.0f} rotations")


if __name__ == "__main__":
    main()


def subcube_bound() -> None:
    """Rigorous version: the subcube m = 100xxxx... (19 free bits) lies wholly inside the valid class-0 inputs.
    Fixing 3 bits maps any 22-bit parity expansion to a 19-bit one with no more terms, and there are no free
    values on the subcube, so the Parseval count is a true lower bound (for real-valued phases)."""
    nb = 19
    base = 1 << 21
    m = base + np.arange(1 << nb, dtype=np.float64)
    assert m[-1] <= XMAX
    g = 1.0 / np.sqrt(m)
    tm = 2.0 ** -24 * g
    n_sub = count(fwht(g), float((tm ** 2).sum()) / (1 << nb))
    print(f"[P] rigorous bound on the subcube m in [2^21, 2^21 + 2^19): {n_sub:,} parity rotations")


subcube_bound()
