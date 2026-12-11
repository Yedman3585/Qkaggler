"""linrep.py with the converter CF model candidates (convcf.py).

usage: python linrep2.py SPANS.npz TRUTHPREFIX BASIS [NODES]
BASIS: comma list of convcf candidate names (u0, w0, c0, d0, w1, Pu0, wv1, a17, c17, ...).
"""
import sys
import numpy as np
from linfun import solve_linear
from convprobe import bits
from convprobe3 import b24
import convcf


def main():
    Z = np.load(sys.argv[1]); pre = sys.argv[2]; basis = sys.argv[3].split(',')
    nodes = [int(v) for v in sys.argv[4].split(',')] if len(sys.argv) > 4 else convcf.SLOTS[:9]
    ns = Z['X'].shape[0]
    st = convcf.base(pre, ns)
    steps, ok = convcf.model(st, nodes)
    sel = np.flatnonzero(ok & (st['A'][:, 17] != 0))
    cd = convcf.cands_for(st, steps, ok, len(nodes))
    cols = []; labels = []
    for b in basis:
        v = cd[b]
        m = (b24(v) if isinstance(v, tuple) else bits(v))[sel]
        cols.append(m); labels += [(b, k // 12) for k in range(m.shape[1])]
    Bm = np.concatenate(cols, 1)
    for side in ('X', 'Y'):
        S = Z[side][sel]
        coef, const, okk, rank = solve_linear(Bm, S)
        print(f'{side}: {S.shape[1]} dims, expressible {int(okk.sum())}, basis rank {rank}')
        if okk.any():
            used = coef[okk].any(0)
            summ = {}
            for i in np.flatnonzero(used):
                b, k = labels[i]
                summ.setdefault(b, set()).add(k)
            for b in basis:
                if b in summ:
                    print(f'   {b}: words {sorted(summ[b])}')


if __name__ == '__main__':
    main()
