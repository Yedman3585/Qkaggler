"""A1 gate: AND cost of the cubic correction table at root split m = 6 against m = 7 (same model, same method).

Model (as cubgate.py): DIV1 solves y + alpha y^2 = K eps exactly (alpha = 0.75/K), U-model = -y 2^26/K, so the
residual in U units is resU = 2^27 ((1+eps)^-1/2 - 1 + (sqrt(1+3 eps) - 1)/3); 1 U unit = 2^(m+1)/d/4 word LSB.
Table: reads the top t bits of y (offset binary: top bit = sign), adds an integer o (U units); negative side in one's
complement + carry-in, so an exactly odd table costs nothing for the sign.  Windows: every integer o with
max over the cell |resU - o| * toW <= L (L = leftover target, LSB of the 25-bit word).
Cost: XAG AND count by a multi-output Shannon decomposition (MSB first) with linear sharing; table values chosen in
the windows to make aligned blocks constant (most trailing zeros).  Calibrated on ThemBones' real m=7 table
(cubtab, 5 inputs; their search found 6 ANDs)."""
import json
import sys
import numpy as np

MX = 3133452


def normalize():
    n = np.arange(1, MX + 1, dtype=np.int64)
    for _ in range(11):
        n = np.where(n < (1 << 20), n << 2, n)
    return n


def root(n, m):
    Np = n >> (2 * (10 - m))
    rem = ((Np >> (2 * m)) & 3) - 1
    Q = np.ones_like(n)
    for j in range(m - 1, -1, -1):
        pair = (Np >> (2 * j)) & 3
        neg = rem < 0
        rem = np.where(neg, 4 * rem + pair + 4 * Q + 3, 4 * rem + pair - 4 * Q - 1)
        Q = 2 * Q + (rem >= 0)
    return Q


def model(n, m):
    Q = root(n, m)
    d = (2 * Q + 1).astype(np.float64)
    c = 2.0 ** (9 - m)
    s2 = (c * d) ** 2
    eps = (n.astype(np.float64) - s2) / s2
    K = 32.0 * c * c
    y = (2 * K / 3) * np.expm1(0.5 * np.log1p(3 * eps))
    relT = np.expm1(-0.5 * np.log1p(eps))
    relM = -np.expm1(0.5 * np.log1p(3 * eps)) / 3
    return y, (relT - relM) * 2.0 ** 27, 2.0 ** (m + 1) / d / 4.0


# ---------------------------------------------------------------- GF(2) truth-table algebra (python ints)
def rref(vecs):
    basis = {}                      # pivot bit -> vector
    for v in vecs:
        while v:
            p = v.bit_length() - 1
            if p in basis:
                v ^= basis[p]
            else:
                basis[p] = v
                break
    return basis


def reduce_against(vecs, base):
    out = []
    for v in vecs:
        while v:
            p = v.bit_length() - 1
            if p in base:
                v ^= base[p]
            else:
                break
        if v:
            out.append(v)
    return out


AFF = {}


def affine_base(b):
    if b not in AFF:
        full = (1 << (1 << b)) - 1
        vs = [full]
        for i in range(b):
            vs.append(sum(1 << u for u in range(1 << b) if (u >> i) & 1))
        AFF[b] = rref(vs)
    return AFF[b]


MEMO = {}


def mc(funcs, b):
    """AND-count upper bound for the multi-output function (truth tables over b inputs, top input = bit b-1)."""
    if b == 0:
        return 0
    base = dict(affine_base(b))
    red = rref(reduce_against(funcs, base))
    # reduce fully modulo affine + each other
    vecs = [v for v in red.values()]
    if not vecs:
        return 0
    key = (b, tuple(sorted(vecs)))
    if key in MEMO:
        return MEMO[key]
    half = 1 << (b - 1)
    mask = (1 << half) - 1
    F0 = [v & mask for v in vecs]
    F1 = [(v >> half) & mask for v in vecs]
    D = [a ^ c for a, c in zip(F0, F1)]
    full = mask
    r = len(rref(D + [full])) - 1           # products x*Delta: rank of Delta modulo constants
    val = r + mc(F0 + F1, b - 1)
    MEMO[key] = val
    return val


def tables_to_funcs(vals, nbits_out):
    """vals: list of ints (two's complement allowed) indexed by input u; returns truth tables of the output bits."""
    out = []
    for j in range(nbits_out):
        tt = 0
        for u, v in enumerate(vals):
            if (int(v) >> j) & 1:
                tt |= 1 << u
        out.append(tt)
    return out


# ---------------------------------------------------------------- table construction in the windows
def windows(y, resU, toW, Y, t, L):
    w = 2.0 * Y / (1 << t)
    idx = np.clip(np.floor((y + Y) / w).astype(np.int64), 0, (1 << t) - 1)
    lo = np.full(1 << t, -np.inf)
    hi = np.full(1 << t, np.inf)
    np.maximum.at(lo, idx, resU - L / toW)
    np.minimum.at(hi, idx, resU + L / toW)
    a = np.ceil(lo)
    bb = np.floor(hi)
    neg = np.arange(1 << t) < (1 << (t - 1))
    a[neg] -= 1                                   # negative side: o + 1 (carry-in) is the added value
    bb[neg] -= 1
    used = np.isfinite(lo)
    a[~used], bb[~used] = -1e9, 1e9               # empty cell: anything
    return a, bb, used


def feasible(y, resU, toW, Y, t, L):
    a, bb, used = windows(y, resU, toW, Y, t, L)
    return bool((a <= bb).all())


def min_L(y, resU, toW, Y, t):
    lo, hi = 0.0, 64.0
    if not feasible(y, resU, toW, Y, t, hi):
        return None
    for _ in range(40):
        mid = (lo + hi) / 2
        if feasible(y, resU, toW, Y, t, mid):
            hi = mid
        else:
            lo = mid
    return hi


def pick(win_lo, win_hi):
    """integer in [lo, hi] with the most trailing zeros (ties: closest to the middle)."""
    lo, hi = int(win_lo), int(win_hi)
    best = None
    for z in range(20, -1, -1):
        step = 1 << z
        first = -(-lo // step) * step
        if first <= hi:
            cands = range(first, hi + 1, step)
            mid = (lo + hi) / 2
            best = min(cands, key=lambda v: abs(v - mid))
            break
    return best


def choose(a, bb, t):
    """o_p(u) on the positive half, o_q(u) on the mirrored negative half; aligned-block constants; odd where possible."""
    h = 1 << (t - 1)
    ap, bp = a[h:], bb[h:]                         # positive cells u
    aq, bq = a[h - 1::-1], bb[h - 1::-1]           # mirror cells (~idx), indexed by u
    S_lo = np.maximum(ap, -bq - 1)
    S_hi = np.minimum(bp, -aq - 1)
    sym = S_lo <= S_hi
    wl = np.where(sym, S_lo, ap)
    wh = np.where(sym, S_hi, bp)
    op = np.full(h, np.nan)
    size = h
    while size >= 1:
        for s0 in range(0, h, size):
            blk = slice(s0, s0 + size)
            if np.isnan(op[blk]).all():
                lo, hi = wl[blk].max(), wh[blk].min()
                if lo <= hi:
                    op[blk] = pick(lo, hi)
        size //= 2
    op = op.astype(np.int64)
    oq = -op - 1                                   # one's complement mirror
    bad = (oq < aq) | (oq > bq)
    oq[bad] = np.clip(oq[bad], aq[bad], bq[bad]).astype(np.int64)
    return op, oq, int(sym.sum()), int(bad.sum())


def cost_signed(op, oq, t):
    allv = np.concatenate([op, oq])
    nb = int(max(np.abs(allv).max(), 1)).bit_length() + 1
    mask = (1 << nb) - 1
    fp = tables_to_funcs([int(v) & mask for v in op], nb)
    e = [(int(p) ^ (~int(q))) & mask for p, q in zip(op, oq)]          # o_q = ~o_p ^ e
    fe = tables_to_funcs(e, nb)
    b = t - 1
    main = mc(fp + fe, b)
    full = (1 << (1 << b)) - 1
    r_sign = len(rref([f for f in fe if f] + [full])) - 1                # (~s) * e products
    return main + r_sign, main, r_sign, nb


def main():
    out = {}
    # calibration on ThemBones' real m=7 table (5 folded inputs, values 0..19)
    cub = [0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 1, 0, 1, 0, 1, 2, 2, 3, 3, 5, 6, 7, 8, 8, 9, 10, 11, 14, 15, 18, 19]
    MEMO.clear()
    out["calib_thembones_m7_5in"] = mc(tables_to_funcs(cub, 5), 5)
    print(f"calibration: ThemBones m=7 cubtab (5 in, 5 out): our method {out['calib_thembones_m7_5in']} ANDs "
          f"(their search: 6)")
    n = normalize()
    res = {}
    for m, Y in ((7, 4.0), (6, 32.0)):
        y, resU, toW = model(n, m)
        print(f"m={m}: y {y.min():.2f}..{y.max():.2f}, residual {(resU * toW).min():.2f}..{(resU * toW).max():.2f} LSB")
        res[m] = (y, resU, toW, Y)
        for t in range(4, 11):
            L = min_L(y, resU, toW, Y, t)
            print(f"   t={t:2d} signed input bits: smallest leftover {L if L is None else round(L, 3)} LSB")
    # reference leftover: m=7 with ThemBones' resolution (5 folded bits = t 6 signed)
    y, resU, toW, Y = res[7]
    L7 = min_L(y, resU, toW, Y, 6)
    for m, t, L in ((7, 6, L7), (7, 6, 1.25 * L7), (6, 8, L7), (6, 9, L7), (6, 8, 1.5 * L7), (6, 9, 1.25 * L7),
                    (6, 10, L7)):
        y, resU, toW, Y = res[m]
        if not feasible(y, resU, toW, Y, t, L):
            print(f"m={m} t={t} L={L:.3f}: infeasible")
            continue
        a, bb, used = windows(y, resU, toW, Y, t, L)
        op, oq, nsym, nbad = choose(a, bb, t)
        MEMO.clear()
        tot, mainc, rs, nb = cost_signed(op, oq, t)
        print(f"m={m} t={t} L={L:.3f} LSB: table {1 << t} cells, {nb} output bits; odd-symmetric cells {nsym}/"
              f"{1 << (t - 1)}, mirror fixes {nbad}; ANDs {tot} (folded part {mainc} + sign-dependent {rs})")
        out[f"m{m}_t{t}_L{L:.3f}"] = tot
    json.dump(out, sys.stdout)
    print()


if __name__ == "__main__":
    main()
