"""Reserve 4a (21.12): does wrapping mod 1 weaken the family-P bound of 723?  A rigorous mod-1 bound.

Family P: the phase is P(x) = sum_S theta_S chi_S(x) (parity rotations, Q = 22).  With wrap it only has to satisfy
|P(x) - f(x) - n(x)| <= tol(x) for some integer function n on each dyadic interval (a subcube of nb free bits).
Walsh coefficients of an integer function lie in 2^-nb Z (normalised transform), so for a parity set T of size N
    mean tol^2 >= ||P - f - n||^2 >= sum_{S not in T} (f^(S) + n^(S))^2 >= sum_{S not in T} r(S)^2,
    r(S) = dist(f^(S), 2^-nb Z)
(relaxing n^ to independent grid values only lowers the bound).  N_wrap = the least N with tail <= budget.
Also: angles theta in (1/8)Z are Clifford+T (T = 1/4 Toffoli-eq.): the bound counts all nonzero fine terms;
dyadic terms are a part of n's freedom only if they are integer-valued in total, which the relaxation covers.
Run: python pp_wrap_bound.py
"""
import sys

import numpy as np

sys.path.insert(0, "../clean_invsqrt")
from fam_phasepoly import XMAX, count, fwht           # noqa: E402

best = (0, 0, 0)
for j in range(8, 22):
    nb = j
    if (1 << j) + (1 << nb) - 1 > XMAX:
        nb = j - 2
    span = 1 << nb
    x = (1 << j) + np.arange(span, dtype=np.float64)
    f = 1.0 / np.sqrt(x)
    tol = 2.0 ** -24 * f
    budget = float((tol ** 2).sum()) / span
    w = fwht(f)
    g = 2.0 ** -nb
    r = np.abs(w - g * np.round(w / g))
    r[0] = 0.0                                          # global phase is free
    n_real = count(w, budget)
    n_wrap = count(r, budget)
    r8 = np.abs(w - (g / 8) * np.round(w / (g / 8)))     # dyadic (Clifford+T) terms + wrap absorbed: grid 2^-nb/8
    r8[0] = 0.0
    n_t = count(r8, budget)
    big = int((np.abs(w[1:]) >= g / 2).sum())
    print(f"j={j:2d} nb={nb:2d}: real bound {n_real:6,d}, mod-1 bound {n_wrap:6,d}, "
          f"with free Clifford+T terms {n_t:6,d}, coefficients >= half grid step: {big}")
    if n_t > best[1]:
        best = (j, n_t, n_real)
j, nw, nr = best
print(f"max: j = {j}: mod-1 bound with free Clifford+T terms {nw:,} (real {nr:,}); budget at Q 22 for gold: <= 337 rotations "
      f"-> {'contradiction stands' if nw > 337 else 'bound too weak'}")
