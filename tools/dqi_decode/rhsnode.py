"""Which quadratic node reduces the converter RHS rows?  w-steps use node 3169 (u, w Euclid); the RHS row reduction
at step K uses an unknown node g: c' = (c - Pc w_K)/q_g with Pc = (c/w_K)(nu_g).  Tests every irreducible q_g.

usage: python rhsnode.py PREFIX OP STEP ROW [PRIOR]   (ROW c or d; PRIOR = comma list of nodes of the earlier RHS steps)
RHS steps happen at w-steps 1, 3, 5, ...; STEP is the w-step index (odd).
"""
import sys
import numpy as np
from model import read_snaps, mul, m24, inv24
import cfmodel as Mdl
from convprobe import bits
from convprobe3 import node_root, ev24, fm
import convcf
from affinetest import AffineTester


def trace(g):
    s = 0; x = g
    for _ in range(12):
        s ^= x; x = fm(x, x)
    return s


def reduce_row(row, w, g):
    t = node_root(g)
    P = m24(ev24(row, t), inv24(ev24(w, t)))
    a, b = convcf.lin_of(P, t)
    T = row ^ convcf.pl(a, b, w)
    Q, r0, r1 = Mdl.divq(T, g)
    return Q, (r0 | r1)


def main():
    pre, op, step, rown = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
    prior = [int(v) for v in sys.argv[5].split(',')] if len(sys.argv) > 5 and sys.argv[5] else []
    NS = 3000
    nq, snaps = read_snaps(pre + '_snaps.bin'); ns = next(iter(snaps.values())).shape[1]
    st = convcf.base(pre, ns)
    steps, ok = convcf.model(st, [3169] * 16, 99, 1)   # rhs_start 99: RHS never reduced in the model
    sel = np.flatnonzero(ok & (st['A'][:, 17] != 0))[:NS]
    row = (st['Cm'] if rown == 'c' else st['D'])[sel]
    for j, g in enumerate(prior):
        K = 1 + 2 * j
        row, bad = reduce_row(row, steps[K]['w'][sel], g)
        assert not bad.any()
    w = steps[step]['w'][sel]
    tester = AffineTester(snaps[op].T.astype(np.uint8)[sel])
    print('shots', len(sel), 'rank', tester.rank, flush=True)
    res = []
    for g in range(4096):
        if trace(g) != 1:
            continue
        Q, bad = reduce_row(row, w, g)
        if bad.any():
            continue
        dg = max([j for j in range(Q.shape[1]) if Q[:, j].any()] + [0])
        f = tester(bits(Q[:, :dg + 1])).reshape(dg + 1, 12)
        nfull = int(f.all(1).sum())
        res.append((nfull, int(f.sum()), g, ''.join('#' if r.all() else ('+' if r.any() else '.') for r in f)))
    res.sort(reverse=True)
    for r in res[:12]:
        print(r)


if __name__ == '__main__':
    main()
