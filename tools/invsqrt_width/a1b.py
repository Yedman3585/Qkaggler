"""A1, tighter: same table model as a1gate.py; AND count by Shannon splits with the split variable chosen greedily
at every level (functions kept over the full cube), plus a local search over table values inside the windows.
Calibration: ThemBones' m=7 cubtab (their program: 6 ANDs) and our own m=7 tables at the same leftover."""
import os
import sys
import time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import a1gate as G

MASK0 = {}


def masks(n):
    if n not in MASK0:
        N = 1 << n
        m0 = []
        for i in range(n):
            m0.append(sum(1 << u for u in range(N) if not (u >> i) & 1))
        MASK0[n] = m0
    return MASK0[n]


def rref_list(vecs, base=None):
    basis = dict(base) if base else {}
    out = []
    for v in vecs:
        while v:
            p = v.bit_length() - 1
            if p in basis:
                v ^= basis[p]
            else:
                basis[p] = v
                out.append(v)
                break
    return basis, out


PROJ = {}


def proj(n):
    if n not in PROJ:
        N = 1 << n
        PROJ[n] = [sum(1 << u for u in range(N) if (u >> i) & 1) for i in range(n)]
    return PROJ[n]


MEMO = {}


def mc2(funcs, left, n):
    """funcs over the full n-cube, independent of the variables not in `left`."""
    if not left:
        return 0
    full = (1 << (1 << n)) - 1
    pj = proj(n)
    abase, _ = rref_list([full] + [pj[v] for v in left])
    _, vecs = rref_list(funcs, abase)
    if not vecs:
        return 0
    basis, _ = rref_list(vecs, abase)
    key = (left, tuple(sorted(v for p, v in basis.items() if v not in abase.values())))
    if key in MEMO:
        return MEMO[key]
    m0 = masks(n)
    best = None
    for v in left:
        sh = 1 << v
        a = [((f & m0[v]) | ((f & m0[v]) << sh)) for f in vecs]
        b = [((f & ~m0[v] & full) | ((f & ~m0[v] & full) >> sh)) for f in vecs]
        D = [x ^ y for x, y in zip(a, b)]
        _, dind = rref_list(D, rref_list([full])[0])
        r = len(dind)
        nl = tuple(w for w in left if w != v)
        nb, _ = rref_list([full] + [pj[w] for w in nl])
        _, nxt = rref_list(a + D, nb)
        cand = (r, len(nxt), v, a + D, nl)
        if best is None or cand[:2] < best[:2]:
            best = cand
    r, _, v, nf, nl = best
    val = r + mc2(nf, nl, n)
    MEMO[key] = val
    return val


def funcs_of(vals, nb):
    out = []
    for j in range(nb):
        tt = 0
        for u, x in enumerate(vals):
            if (int(x) >> j) & 1:
                tt |= 1 << u
        out.append(tt)
    return out


def cost_signed2(op, oq, t):
    allv = np.concatenate([op, oq])
    nb = int(max(np.abs(allv).max(), 1)).bit_length() + 1
    mask = (1 << nb) - 1
    b = t - 1
    fp = funcs_of([int(v) & mask for v in op], nb)
    fe = funcs_of([(int(p) ^ (~int(q))) & mask for p, q in zip(op, oq)], nb)
    main = mc2(fp + fe, tuple(range(b)), b)
    full = (1 << (1 << b)) - 1
    _, ind = rref_list([f for f in fe if f], rref_list([full])[0])
    return main + len(ind)


def search(m, t, L, budget_s):
    y, resU, toW, Y = RES[m]
    a, bb, used = G.windows(y, resU, toW, Y, t, L)
    op, oq, _, _ = G.choose(a, bb, t)
    h = 1 << (t - 1)
    ap, bp = a[h:], bb[h:]
    aq, bq = a[h - 1::-1], bb[h - 1::-1]
    cur = cost_signed2(op, oq, t)
    start = cur
    t0 = time.time()
    rng = np.random.default_rng(1)
    improved = True
    while improved and time.time() - t0 < budget_s:
        improved = False
        for u in rng.permutation(h):
            if time.time() - t0 > budget_s:
                break
            lo, hi = int(max(ap[u], -1e6)), int(min(bp[u], 1e6))
            if hi - lo > 64:
                lo, hi = int(op[u]) - 8, int(op[u]) + 8
            for c in range(lo, hi + 1):
                if c == op[u]:
                    continue
                q = -c - 1
                q = int(min(max(q, aq[u]), bq[u]))
                o1, q1 = op.copy(), oq.copy()
                o1[u], q1[u] = c, q
                val = cost_signed2(o1, q1, t)
                if val < cur:
                    op, oq, cur, improved = o1, q1, val, True
                    break
        if len(MEMO) > 400000:
            MEMO.clear()
    return start, cur, time.time() - t0


RES = {}


def main():
    budget = float(sys.argv[1]) if len(sys.argv) > 1 else 120
    cfg = [0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 1, 0, 1, 0, 1, 2, 2, 3, 3, 5, 6, 7, 8, 8, 9, 10, 11, 14, 15, 18, 19]
    print("calibration, ThemBones m=7 cubtab (their program 6 ANDs): greedy-split method",
          mc2(funcs_of(cfg, 5), tuple(range(5)), 5), flush=True)
    n = G.normalize()
    for m, Y in ((7, 4.0), (6, 32.0)):
        y, resU, toW = G.model(n, m)
        RES[m] = (y, resU, toW, Y)
    for m, t, L in ((7, 6, 0.346), (7, 6, 0.277), (6, 9, 0.346), (6, 9, 0.32), (6, 10, 0.277), (6, 10, 0.346)):
        s0, s1, dt = search(m, t, L, budget)
        print(f"m={m} t={t} (folded {t - 1} bits) leftover <= {L}: ANDs {s0} -> {s1} after local search "
              f"({dt:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
