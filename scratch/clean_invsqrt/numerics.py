"""Exact integer emulation of the track-A arithmetic over all x in [1, 3,133,452] (numpy, int64).

Notation (prototype A1, see proto_a1_srd.py)
* NORM: m = x 4^k in [2^20, 2^22), k in 0..10, four conditional shifts by 16, 8, 4, 2 bits.
* ROOT: c = 12 - n, M = m >> 2c, s = isqrt(M) in [2^(n-2), 2^(n-1)), D = 2s + 1 (n bits, odd, top and bottom bits
  constant, n - 2 stored wires), e = 4m - 4^c D^2.  Then 4m = (2^c D)^2 (1 + eps), eps = e / (4^c D^2), and
      phase T = x^(-1/2) = 2^k m^(-1/2) = 2^(k+n-11) / D * (1 + eps)^(-1/2).
* TERM A = 2^(k+n-11) / D, streamed: window r_0 = 2^k (one-hot), r_j = 2 r_(j-1) mod D, digit b_j = r_j & 1
  (D odd, so the digit is the low bit of the new remainder and needs no wire).  sum_j b_j 2^-j = frac(2^k / D).
"""
from __future__ import annotations

import numpy as np

XMAX = 3_133_452


def all_x() -> np.ndarray:
    return np.arange(1, XMAX + 1, dtype=np.int64)


def isqrt_vec(a: np.ndarray) -> np.ndarray:
    s = np.floor(np.sqrt(a.astype(np.float64))).astype(np.int64)
    s = np.where((s + 1) * (s + 1) <= a, s + 1, s)
    s = np.where(s * s > a, s - 1, s)
    assert ((s * s <= a) & ((s + 1) * (s + 1) > a)).all()
    return s


def norm(x: np.ndarray):
    """Binary normalization; returns k, m and per-stage (shift, zero-test width, moved bits, condition)."""
    m, k, stages = x.copy(), np.zeros_like(x), []
    for s in (8, 4, 2, 1):
        lim = 22 - 2 * s
        cond = m < (1 << lim)
        stages.append(dict(shift=2 * s, test_bits=22 - lim, moved_bits=lim, frac=float(cond.mean())))
        m = np.where(cond, m << (2 * s), m)
        k = k + s * cond
    assert ((m >= 1 << 20) & (m < 1 << 22)).all()
    return k, m, stages


def root_split(m: np.ndarray, n: int):
    c = 12 - n
    s = isqrt_vec(m >> (2 * c))
    D = 2 * s + 1
    e = 4 * m - (4 ** c) * D * D
    return s, D, e


def termA_stream(k, D, L, m=None, check_mask=None, check_steps=()):
    """Run the window recurrence; returns B = floor(frac(2^k/D) 2^L) as int64 and {step: injective} on check_mask.

    Injective means: (m, window) still determines x, i.e. the window keeps k apart for inputs with equal m."""
    r = (np.left_shift(np.int64(1), k)) % D
    B = np.zeros_like(D)
    inj = {}
    for j in range(1, L + 1):
        r = 2 * r
        r = np.where(r >= D, r - D, r)
        B = 2 * B + (r & 1)
        if j in check_steps:
            key = ((m << 13) | r)[check_mask]
            inj[j] = np.unique(key).size == key.size
    return B, r, inj


def analyse(n: int, L: int, check_injective: bool = True, verbose: bool = True) -> dict:
    x = all_x()
    k, m, stages = norm(x)
    s, D, e = root_split(m, n)
    T = 1.0 / np.sqrt(x.astype(np.float64))            # target (mod 1 only matters for x = 1)
    tol = 2.0 ** -24 * T
    eps = e / ((4.0 ** (12 - n)) * D.astype(np.float64) ** 2)

    # term A digits: exact check against integer division
    over = k > n - 2                                     # one-hot 2^k does not fit below D
    steps = sorted({1, 2, L // 2, L}) if check_injective else ()
    B, rL, inj = termA_stream(k, D, L, m, ~over, steps)
    ref = ((np.left_shift(np.int64(1), k + L)) // D) & ((np.int64(1) << L) - 1) if 10 + L < 62 else None
    digits_ok = bool((B == ref).all()) if ref is not None else None

    intpart = np.left_shift(np.int64(1), k) // D         # floor(2^k/D): its phase 2^(n-11)*intpart needs a fallback
    TA_stream = B.astype(np.float64) * 2.0 ** (n - 11 - L)
    TA_exact = np.exp2(k + n - 11) / D
    trunc = TA_exact - (TA_stream + intpart * 2.0 ** (n - 11))
    corr = T - TA_exact                                  # what the correction terms must supply
    rel_corr = corr / T

    # where the correction bits sit: from its leading bit down to tol/8, as absolute weights (k-scaling span)
    lead = np.floor(np.log2(np.abs(corr) + 1e-300))
    low = np.floor(np.log2(tol / 8))
    nz = np.abs(corr) > tol / 8
    out = dict(n=n, L=L, digits_ok=digits_ok, injective=inj,
               k_over=int(over.sum()), x_over_max=int(x[over].max()) if over.any() else 0,
               intpart_nonzero=int((intpart > 0).sum()),
               trunc_max=float(trunc.max()), trunc_over_tolmin=float(trunc.max() / tol.min()),
               eps_max=float(np.abs(eps).max()), rel_corr_max=float(np.abs(rel_corr).max()),
               corr_sig_bits=float(np.log2(np.abs(corr[nz]) / (tol[nz] / 8)).max()) if nz.any() else 0.0,
               corr_weight_span=(int(lead[nz].max()), int(low[nz].min())) if nz.any() else None,
               tol_min=float(tol.min()), stages=stages,
               e_bits_signed=int(np.ceil(np.log2(np.abs(e // 4 if n < 12 else e).max() + 1))) + 1)
    if verbose:
        print(f"[numerics n={n} L={L}] digits==floor(2^(k+L)/D) mod 2^L: {out['digits_ok']}; "
              f"(m, window) injective on k <= n-2 at steps {out['injective']}")
        print(f"  x with k > n-2 (one-hot 2^k >= D, needs a fallback): {out['k_over']} (x <= {out['x_over_max']})")
        print(f"  term-A truncation max {out['trunc_max']:.3e} = {out['trunc_over_tolmin']:.3f} tol_min;"
              f"  |eps| max {out['eps_max']:.4f} = 2^{np.log2(out['eps_max']):.2f}")
        print(f"  correction (T - 2^(k+n-11)/D): |rel| max {out['rel_corr_max']:.3e}, needs up to "
              f"{out['corr_sig_bits']:.1f} bits per x (lead .. tol/8); absolute weights span "
              f"2^{out['corr_weight_span'][0]} .. 2^{out['corr_weight_span'][1]} over all k")
        print(f"  e/4 = m - 4^(c-1) D^2 needs {out['e_bits_signed']} signed bits (rho has {24 - n} wires)")
    return out


if __name__ == "__main__":
    import sys
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 7
    L = int(sys.argv[2]) if len(sys.argv) > 2 else n + 26
    analyse(n, L)
