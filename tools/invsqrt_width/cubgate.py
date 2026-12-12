"""Precision gate for a coarser root split m (ThemBones g8 chain, ideal real arithmetic):
the self-consistent DIV1 y + alpha y^2 = K eps leaves a residual (cubic and higher) in U; how many top bits of y
does a correction table need so that the leftover is small, for m = 7 (their cubtab: 5 bits) and m = 6?
Errors are reported in LSB of the 25-bit word (the unit of the verified error budget, about +-1.8 used in total)."""
import numpy as np

MX = 3133452
x = np.arange(1, MX + 1, dtype=np.int64); n = x.copy()
for _ in range(11):
    sh = n < (1 << 20); n = np.where(sh, n << 2, n)

def root(n, m):
    sh = 2 * (10 - m); Np = n >> sh
    rem = ((Np >> (2 * m)) & 3) - 1; Q = np.ones_like(n)
    for j in range(m - 1, -1, -1):
        pair = (Np >> (2 * j)) & 3; neg = rem < 0
        rem = np.where(neg, 4 * rem + pair + 4 * Q + 3, 4 * rem + pair - 4 * Q - 1); Q = 2 * Q + (rem >= 0)
    return Q

nf = n.astype(np.float64)
W25 = 2.0 ** 35 / np.sqrt(nf)                     # the 25-bit word scale (W in [2^24, 2^25])
for m in (7, 6):
    Q = root(n, m); d = (2 * Q + 1).astype(np.float64); c = 2.0 ** (9 - m); s = c * d
    eps = (nf - s * s) / (s * s)
    K = 32.0 * c * c; alpha = 0.75 / K                  # g8: F1 = 5, alpha = 0.75 / (2^F1 4^S)
    y = (np.sqrt(1.0 + 4.0 * alpha * K * eps) - 1.0) / (2.0 * alpha)
    rel_model = -y / (2.0 * K)                          # model of (1 + eps)^(-1/2) - 1
    rel_true = 1.0 / np.sqrt(1.0 + eps) - 1.0
    resU = (rel_true - rel_model) * 2.0 ** 27           # residual in U units (a function of eps only)
    toW = 2.0 ** (m + 1) / d / 4.0                     # U unit -> 25-bit word LSB (W = N / d, N = 2^(28+m) + 2^(m+1) U)
    res = resU * toW
    print(f"m={m}: |eps| max 2^{np.log2(np.abs(eps).max()):.2f}  y range {y.min():.1f}..{y.max():.1f}  "
          f"residual {res.min():.2f}..{res.max():.2f} LSB (no table)")
    # table on the top t bits of y (cells uniform over the y range), value = midrange of the cell
    lo, hi = y.min(), y.max()
    for t in range(3, 11):
        cell = np.minimum(((y - lo) / (hi - lo) * (1 << t)).astype(np.int64), (1 << t) - 1)
        cmin = np.full(1 << t, np.inf); cmax = np.full(1 << t, -np.inf)
        np.minimum.at(cmin, cell, resU); np.maximum.at(cmax, cell, resU)
        vals = np.where(np.isfinite(cmin), (cmax + cmin) / 2, 0)
        left = (resU - vals[cell]) * toW                 # leftover after the table, in word LSB
        half = np.abs(left).max()
        span = np.ptp(vals[np.isfinite(cmin)])          # table values span, in U units
        print(f"   table {t:2d} input bits: leftover max {half:6.3f} LSB; table values span {span:7.2f} "
              f"U units, ~{int(np.ceil(np.log2(span + 1)))} bits at 1-U resolution)")
