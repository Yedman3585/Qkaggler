"""Express the operand span of one component (from kmeval.py) as GF(2)-linear functions of model data.

usage: python linrep.py SPANS.npz TRUTHPREFIX BASIS
BASIS: comma list of candidate names from convprobe3.build_cands (e.g. Amod,B,Cmod,D,a17,c17).  For each span side the
script solves span = L(basis bits) + const and prints, per basis polynomial, which coefficients the span touches.
"""
import sys
import numpy as np
from linfun import solve_linear
from convprobe3 import build_cands


def main():
    Z = np.load(sys.argv[1]); pre = sys.argv[2]; basis = sys.argv[3].split(',')
    ns = Z['X'].shape[0]
    sel, names, widths, T = build_cands(pre, ns, None, verbose=False)
    offs = {}; o = 0
    for n, w in zip(names, widths):
        offs[n] = (o, w); o += w
    cols = []; labels = []
    for b in basis:
        o, w = offs[b]
        cols.append(T[:, o:o + w]); labels += [(b, k // 12, k % 12) for k in range(w)]
    Bm = np.concatenate(cols, 1)
    for side in ('X', 'Y'):
        S = Z[side][sel]
        coef, const, ok, rank = solve_linear(Bm, S)
        print(f'{side}: {S.shape[1]} dims, expressible {int(ok.sum())}, basis rank {rank}')
        if ok.any():
            used = coef[ok].any(0)
            summ = {}
            for i in np.flatnonzero(used):
                b, k, _ = labels[i]
                summ.setdefault(b, set()).add(k)
            for b in basis:
                if b in summ:
                    print(f'   {b}: coeffs {sorted(summ[b])}')


if __name__ == '__main__':
    main()
