"""Paper gate for the k-flag erasure (scratch, 25.12, fork INVSQRT BLOCK).

Model.  Wires hold functions of k = floor(log4 x) in {0..10}, written as 11-bit masks (bit k).  The digit
p_j = [x_{2j} or x_{2j+1}] is quadratic in x, except p_10 = x20 xor x21 (x20 x21 = 0 because max_x < 3 * 2^20), so
e10 = [k = 10] is x-linear and free.  Given the alive set W (a subspace incl. the constant 1 and e10):
  free  : span(W) and pairwise products a&b (Z, CZ)
  cost 1: e_j = [k = j] if some L in W has top(L) = j   (CCZ(x_2j, x_2j+1, L) = (-1)^(p_j L), rest CZ)
          triple products a&b&c                      (CCZ on three alive wires)
  cost 2: e_j if some pairwise product has top j     (CCX into a scratch wire, CCZ, free MBU of the scratch)
          4-products a&b&c&d
Sequential MBU: erase one dimension at a time; the fix-up (prob 1/2) is the cheapest atom sum equal to the erased
function modulo the free set of what stays alive.  DP over all subspaces of span(flags, 1).
"""
import sys
from functools import lru_cache
import numpy as np

NK = 11
NV = 1 << NK
ONE = NV - 1
E10 = 1 << 10

FLAGS = {  # q24..q30 at op 32829 of 064a11bf, as k-sets
    'q24': [0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
    'q25': [0, 1, 2, 3],
    'q26': [0, 1, 2, 3, 4, 5, 6, 7],
    'q27': [6, 7, 8],
    'q28': [0, 1, 2, 3, 4, 7, 8],
    'q29': [0, 1, 2],
    'q30': [2, 3, 4, 5, 6, 7, 8],
}


def mask(ks):
    m = 0
    for k in ks:
        m |= 1 << k
    return m


def span_elems(gens):
    els = {0}
    for g in gens:
        if g not in els:
            els |= {e ^ g for e in els}
    return els


def reduce_basis(gens):
    basis = []
    for g in gens:
        for b in basis:
            g = min(g, g ^ b)
        if g:
            basis.append(g)
            basis.sort(reverse=True)
            # re-reduce
            nb = []
            for b in basis:
                for c in nb:
                    b = min(b, b ^ c)
                if b:
                    nb.append(b)
            basis = sorted(nb, reverse=True)
    # full reduction to canonical RREF
    basis = sorted(basis, reverse=True)
    for i in range(len(basis)):
        for j in range(len(basis)):
            if i != j and (basis[j] >> (basis[i].bit_length() - 1)) & 1:
                basis[j] ^= basis[i]
    return tuple(sorted(basis, reverse=True))


def top(v):
    return v.bit_length() - 1


ARANGE = np.arange(NV, dtype=np.int64)


@lru_cache(maxsize=None)
def dist_table(Wbasis):
    """min atom cost to reach each function modulo free(W).  Wbasis includes ONE; E10 is added here."""
    S = np.array(sorted(span_elems(list(Wbasis) + [E10])), dtype=np.int64)
    P2 = np.unique(np.bitwise_and.outer(S, S).ravel())
    free = span_elems(list(S) + list(P2))
    tops = set(int(v).bit_length() - 1 for v in S if v)
    a1 = set(1 << j for j in tops)
    P3 = np.unique(np.bitwise_and.outer(P2, S).ravel())
    a1 |= set(int(v) for v in P3)
    tops2 = set(int(v).bit_length() - 1 for v in P2 if v) - tops
    a2 = set(1 << j for j in tops2)
    P4 = np.unique(np.bitwise_and.outer(P2, P2).ravel())
    a2 |= set(int(v) for v in P4) - a1
    a1 = np.array(sorted(a1), dtype=np.int64)
    a2 = np.array(sorted(a2), dtype=np.int64)
    INF = 99
    dist = np.full(NV, INF, dtype=np.int64)
    dist[np.array(sorted(free), dtype=np.int64)] = 0
    for c in range(1, 8):
        cur = np.zeros(NV, dtype=bool)
        f1 = np.nonzero(dist == c - 1)[0]
        if len(f1) and len(a1):
            cur[np.bitwise_xor.outer(f1, a1).ravel()] = True
        if c >= 2:
            f2 = np.nonzero(dist == c - 2)[0]
            if len(f2) and len(a2):
                cur[np.bitwise_xor.outer(f2, a2).ravel()] = True
        new = cur & (dist == INF)
        dist[new] = c
        if (dist < INF).all():
            break
    return dist


def hyperplanes(Wbasis):
    """hyperplanes of W that contain ONE, with a representative of the erased coset."""
    others = [b for b in Wbasis]
    # basis of W adapted so that ONE is a basis vector
    gens = [ONE] + [b for b in others]
    basis = []
    for g in gens:
        r = g
        for b in basis:
            if r ^ b < r:
                pass
        basis.append(g)
    # make an independent list starting with ONE
    ind = []
    els = {0}
    for g in gens:
        if g not in els:
            ind.append(g)
            els |= {e ^ g for e in els}
    rest = ind[1:]
    d = len(rest)
    out = []
    for func in range(1, 1 << d):     # functional on rest (ONE -> 0)
        ker = [ONE]
        # kernel of the functional: pick pivot
        piv = next(i for i in range(d) if func >> i & 1)
        for i in range(d):
            if i == piv:
                continue
            if func >> i & 1:
                ker.append(rest[i] ^ rest[piv])
            else:
                ker.append(rest[i])
        out.append((reduce_basis(ker), rest[piv]))
    return out


@lru_cache(maxsize=None)
def best(Wbasis):
    """expected cost to erase all of W (sequential MBU), and the plan."""
    if len(Wbasis) <= 1:
        return 0.0, ()
    res = (1e9, ())
    for Wp, f in hyperplanes(Wbasis):
        c = 0.5 * dist_table(Wp)[f]
        if c >= res[0]:
            continue
        sub, plan = best(Wp)
        if c + sub < res[0]:
            res = (c + sub, ((f, int(dist_table(Wp)[f])),) + plan)
    return res


def show(v):
    return '{' + ','.join(str(k) for k in range(NK) if v >> k & 1) + '}'


def main():
    gens = [mask(v) for v in FLAGS.values()] + [ONE]
    W = reduce_basis(gens)
    print('dim span(flags,1) =', len(W))
    cost, plan = best(W)
    print('sequential optimum: %.4f Toffoli-eq' % cost)
    for f, c in plan:
        print('  erase %s  fix-up atoms %d' % (show(f), c))
    print('cache sizes', best.cache_info(), dist_table.cache_info())


if __name__ == '__main__':
    main()
