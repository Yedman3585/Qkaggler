"""Test projective encodings of the CF remainder at the unconsumed nodes, normalised by Lambda or Omega.

usage: python rcheck3.py PREFIX OPS M
After the slots ORDER[:M], (Lambda, Omega) = A_M (num_M, den_M).  At an unconsumed node alpha (all values in
GF(2^24)) the candidates are num_M/Lambda, den_M/Lambda, W_M/Lambda^2 (W = num' den + num den', the Wronskian) and
the same with Omega, plus the local value and derivative of f_M = num_M/den_M.  Constant factors do not change
affinity, so det A_M is left out.  One elimination per op tests all candidates of all nodes.
"""
import sys
import numpy as np
from model import read_truth, read_snaps, m24, inv24
from linfun import solve_linear
import cfmodel as M
from rprobe2 import troot, ev24, bits24, nz, add, ORDER


def main():
    pre = sys.argv[1]
    ops = [int(v) for v in sys.argv[2].split(',')]
    m = int(sys.argv[3])
    nq, snaps = read_snaps(pre + '_snaps.bin')
    ns = next(iter(snaps.values())).shape[1]
    K, PH, POS, VAL, SYN = read_truth(pre + '_truth.bin', ns)
    Om, La = M.om_la(K, POS, VAL)
    P, V, num, den = M.cf(La, Om, ORDER[:m])
    ok = V[-1].copy() if m else np.ones(ns, bool)
    nodes = [l for l in range(17) if l not in set(ORDER[:m])]
    names = ['num/La', 'den/La', 'W/La2', 'num/Om', 'den/Om', 'W/Om2', 'f', "f'", 'num/den2', 'W/den2']
    cols = []
    for l in nodes:
        t = troot(M.GAMMAS[l])
        Lv, _ = ev24(La, t); Ov, _ = ev24(Om, t)
        nv, nd = ev24(num, t); dv, dd = ev24(den, t)
        W = add(m24(nd, dv), m24(nv, dd))
        iL, iO, iD = inv24(Lv), inv24(Ov), inv24(dv)
        ok &= nz(Lv) & nz(Ov) & nz(dv)
        c = [m24(nv, iL), m24(dv, iL), m24(W, m24(iL, iL)), m24(nv, iO), m24(dv, iO), m24(W, m24(iO, iO)),
             m24(nv, iD), m24(W, m24(iD, iD)), m24(nv, m24(iD, iD)), m24(W, m24(iD, m24(iD, iD)))]
        cols.append(np.stack(sum((bits24(v) for v in c), []), 1))
    T = np.concatenate(cols, 1)
    nc = len(names)
    for op in ops:
        Q = snaps[op].T.astype(np.uint8)
        _, _, f, _ = solve_linear(Q[ok], T[ok])
        out = []
        for i, l in enumerate(nodes):
            hits = [names[j] for j in range(nc) if f[24 * (nc * i + j):24 * (nc * i + j + 1)].all()]
            part = [f'{names[j]}:{int(f[24 * (nc * i + j):24 * (nc * i + j + 1)].sum())}' for j in range(nc)
                    if 0 < f[24 * (nc * i + j):24 * (nc * i + j + 1)].sum() < 24]
            out.append(f'{M.GAMMAS[l]}[' + ','.join(hits + part) + ']')
        print(op, ' '.join(out), flush=True)


if __name__ == '__main__':
    main()
