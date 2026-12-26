"""Paper gate for the k-flag erasure, adaptive model (scratch, 25.12, fork INVSQRT BLOCK).

Functions of k are class masks over 10 classes: bit 0 = k in {0,1}, bit c-1 = k = c for c = 2..10.
ONE = all classes; E10 = [k = 10] is x-linear (x20 xor x21) and therefore always available.

Given the alive span W (always containing ONE and E10):
  free:   span(W) + pairwise products a&b                                (Z, CZ)
  atoms:  (S, M): S a set of digits in {2..10}, t = prod_{i in S} not p_i (not p_10 is linear),
          M a product of r alive functions (r = 0: M = ONE; r = 1: M in W; r = 2: M in P2).
          (-1)^(M t) is a function of k iff M vanishes on Z_S = {classes > min S, not in S};
          its value is M & [k < min S]; cost = #linear factors - 2 = 2|S \ {10}| + [10 in S] + r - 2.
          (S = {}, M a triple product): cost 1; 4-product: cost 2.
Moves (expected Toffoli-eq):
  erase f (W -> hyperplane W'): branch 0 (1/2) continues with W'; branch 1 (1/2) pays the fix-up (-1)^f with
  atoms, optionally after adding helper wires g in P2(W') (CCX, cost 1 each) that stay alive afterwards.
"""
import sys
from functools import lru_cache
import numpy as np

NB = 10
NV = 1 << NB
ONE = NV - 1
E10 = 1 << 9
INF = 10 ** 6


def cls_mask(ks):
    m = 0
    for k in ks:
        m |= 1 << (0 if k <= 1 else k - 1)
    return m


FLAGS = {
    'q24': [0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
    'q25': [0, 1, 2, 3],
    'q26': [0, 1, 2, 3, 4, 5, 6, 7],
    'q27': [6, 7, 8],
    'q28': [0, 1, 2, 3, 4, 7, 8],
    'q29': [0, 1, 2],
    'q30': [2, 3, 4, 5, 6, 7, 8],
}


def show(v):
    out = []
    for b in range(NB):
        if v >> b & 1:
            out.append('01' if b == 0 else str(b + 1))
    return '{' + ','.join(out) + '}'


def rref(gens):
    basis = {}
    for g in gens:
        g = int(g)
        while g:
            p = g.bit_length() - 1
            if p in basis:
                g ^= basis[p]
            else:
                basis[p] = g
                break
    # full reduction
    ps = sorted(basis, reverse=True)
    for p in ps:
        for q in ps:
            if q != p and basis[q] >> p & 1:
                basis[q] ^= basis[p]
    return tuple(sorted(basis.values(), reverse=True))


def elems(basis):
    e = np.zeros(1, dtype=np.int64)
    for b in basis:
        e = np.concatenate([e, e ^ b])
    return e


def reducer(basis):
    """vectorised reduction of values modulo span(basis) (basis in RREF)."""
    piv = [(b.bit_length() - 1, b) for b in basis]

    def red(v):
        v = np.array(v, dtype=np.int64)
        for p, b in piv:
            v = np.where((v >> p) & 1, v ^ b, v)
        return v
    return red


W0 = rref([ONE, E10])
DIGITS = list(range(2, 11))


def subsets(maxsize):
    out = []
    n = len(DIGITS)
    for m in range(1, 1 << n):
        s = [DIGITS[i] for i in range(n) if m >> i & 1]
        if len(s) <= maxsize:
            out.append(s)
    return out


SSETS = subsets(3)


def zmask(S):
    lo = min(S)
    z = 0
    for c in range(lo + 1, 11):
        if c not in S:
            z |= 1 << (c - 1)
    return z


def lowmask(j):
    return (1 << (j - 1)) - 1  # classes < j: bits 0..j-2


SINFO = [(S, zmask(S), lowmask(min(S)), 2 * len([d for d in S if d != 10]) + (1 if 10 in S else 0)) for S in SSETS]


@lru_cache(maxsize=None)
def table(Wb):
    """(free basis, reduce fn, dist over quotient reps) for alive basis Wb."""
    S1 = elems(Wb)
    P2 = np.unique(np.bitwise_and.outer(S1, S1).ravel())
    Fb = rref(list(Wb) + list(P2))
    red = reducer(Fb)
    P3 = np.unique(np.bitwise_and.outer(P2, S1).ravel())
    P4 = np.unique(np.bitwise_and.outer(P2, P2).ravel())
    cand = {}

    def add(vals, cost):
        vals = red(vals)
        for v in np.unique(vals):
            v = int(v)
            if v and cand.get(v, INF) > cost:
                cand[v] = cost
    add(P3, 1)
    add(P4, 2)
    # M candidates: r=0 (ONE), r=1 (S1 nonconstant), r=2 (P2)
    Ms = [(np.array([ONE], dtype=np.int64), 0), (S1[(S1 != 0) & (S1 != ONE)], 1), (P2[P2 != 0], 2)]
    for S, z, lo, f in SINFO:
        for arr, r in Ms:
            if not len(arr):
                continue
            cost = f + r - 2
            if cost < 0:
                cost = 0
            ok = arr[(arr & z) == 0]
            if len(ok):
                add(ok & lo, cost)
    # Dijkstra on quotient: nodes = reduced reps
    dist = {0: 0}
    atoms = sorted(cand.items(), key=lambda t: t[1])
    frontier = {0}
    # simple Bellman-Ford style relaxation with small costs
    changed = True
    while changed:
        changed = False
        items = list(dist.items())
        for v, dv in items:
            for a, ca in atoms:
                w = int(red([v ^ a])[0])
                nd = dv + ca
                if nd < dist.get(w, INF):
                    dist[w] = nd
                    changed = True
    return Fb, red, dist


def dist_of(Wb, f):
    Fb, red, dist = table(Wb)
    return dist.get(int(red([f])[0]), INF)


def hyperplanes(Wb):
    """hyperplanes W' of W with W0 in W', and a representative f of W \\ W'."""
    # basis of W adapted: W0 first
    ind = [ONE, E10]
    span = set(elems(rref(ind)).tolist())
    rest = []
    for b in Wb:
        if b not in span:
            rest.append(b)
            span |= {s ^ b for s in span}
    d = len(rest)
    out = []
    for func in range(1, 1 << d):
        piv = next(i for i in range(d) if func >> i & 1)
        ker = [ONE, E10]
        for i in range(d):
            if i == piv:
                continue
            ker.append(rest[i] ^ rest[piv] if func >> i & 1 else rest[i])
        out.append((rref(ker), rest[piv]))
    return out


def helpers(Wb):
    S1 = elems(Wb)
    P2 = np.unique(np.bitwise_and.outer(S1, S1).ravel())
    red = reducer(Wb)
    reps = np.unique(red(P2))
    return [int(g) for g in reps if g]


sys.setrecursionlimit(10000)
STATS = {'states': 0}


@lru_cache(maxsize=None)
def C(Wb, h):
    """min expected cost to erase W (no debt), with at most h helper wires along any path."""
    if Wb == W0:
        return 0.0, None
    STATS['states'] += 1
    best = (float(INF), None)
    for Wp, f in hyperplanes(Wb):
        c0 = C(Wp, h)[0]
        if c0 >= 2 * best[0]:
            continue
        d = dist_of(Wp, f)
        c1 = d + c0
        how = ('pay', d)
        if h > 0:
            for g in helpers(Wp):
                Wg = rref(list(Wp) + [g])
                dg = dist_of(Wg, f)
                if 1 + dg >= c1:
                    continue
                cg = 1 + dg + C(Wg, h - 1)[0]
                if cg < c1:
                    c1, how = cg, ('helper', g, dg)
        tot = 0.5 * c0 + 0.5 * c1
        if tot < best[0]:
            best = (tot, (f, Wp, how))
    return best


def plan(Wb, h, depth=0, prob=1.0, out=None):
    if out is None:
        out = []
    if Wb == W0:
        return out
    cost, mv = C(Wb, h)
    f, Wp, how = mv
    out.append('%s erase %s  (p=%.4f) branch1: %s   [sub-cost %.4f]' % ('  ' * depth, show(f), prob,
               how if how[0] == 'pay' else ('helper %s then pay %d' % (show(how[1]), how[2])), cost))
    plan(Wp, h, depth + 1, prob * 0.5, out)
    if how[0] == 'helper':
        Wg = rref(list(Wp) + [how[1]])
        out.append('%s [branch1 after helper]' % ('  ' * (depth + 1)))
        plan(Wg, h - 1, depth + 1, prob * 0.5, out)
    return out


def main():
    h = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    W = rref([cls_mask(v) for v in FLAGS.values()] + [ONE, E10])
    print('dim span =', len(W), [show(b) for b in W])
    cost, _ = C(W, h)
    print('optimum (helpers <= %d): %.4f Toffoli-eq   states %d  tables %d' % (h, cost, STATS['states'],
                                                                            table.cache_info().currsize))
    for line in plan(W, h)[:80]:
        print(line)


if __name__ == '__main__':
    main()
