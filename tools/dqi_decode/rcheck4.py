"""Test the conversion hypothesis: the scale of the projective pair is 1/sqrt(W_ref).

usage: python rcheck4.py PREFIX OPS M MREF
num, den = CF remainder after ORDER[:M]; W = Wronskian (num' den + num den') of the remainder after ORDER[:MREF];
sW = sqrt(W).  At every node outside ORDER[:M] it tests La/sW, Om/sW, num/sW, den/sW, sW/num, sW/den, plus
W/La^2 and the value f = num/den.  One elimination per op.
"""
import sys
import numpy as np
from model import read_truth, read_snaps, m24, inv24
from linfun import solve_linear
import cfmodel as M
from rprobe2 import troot, ev24, bits24, nz, add, sqrt24, ORDER


def main():
    pre = sys.argv[1]
    ops = [int(v) for v in sys.argv[2].split(',')]
    m, mref = int(sys.argv[3]), int(sys.argv[4])
    nq, snaps = read_snaps(pre + '_snaps.bin')
    ns = next(iter(snaps.values())).shape[1]
    K, PH, POS, VAL, SYN = read_truth(pre + '_truth.bin', ns)
    Om, La = M.om_la(K, POS, VAL)
    P, V, num, den = M.cf(La, Om, ORDER[:m])
    _, Vr, numr, denr = M.cf(La, Om, ORDER[:mref])
    ok = (V[-1] if m else np.ones(ns, bool)) & (Vr[-1] if mref else np.ones(ns, bool))
    nodes = [l for l in range(17) if l not in set(ORDER[:m])]
    names = ['La/sW', 'Om/sW', 'num/sW', 'den/sW', 'sW/num', 'sW/den', 'W/La2', 'f']
    cols = []
    for l in nodes:
        t = troot(M.GAMMAS[l])
        Lv, _ = ev24(La, t); Ov, _ = ev24(Om, t)
        nv, _ = ev24(num, t); dv, _ = ev24(den, t)
        a, ad = ev24(numr, t); b, bd = ev24(denr, t)
        W = add(m24(ad, b), m24(a, bd))
        sW = sqrt24(W); isW = inv24(sW)
        ok &= nz(Lv) & nz(Ov) & nz(dv) & nz(nv) & nz(W)
        iL = inv24(Lv)
        c = [m24(Lv, isW), m24(Ov, isW), m24(nv, isW), m24(dv, isW), m24(sW, inv24(nv)), m24(sW, inv24(dv)),
             m24(W, m24(iL, iL)), m24(nv, inv24(dv))]
        cols.append(np.stack(sum((bits24(v) for v in c), []), 1))
    T = np.concatenate(cols, 1)
    nc = len(names)
    for op in ops:
        Q = snaps[op].T.astype(np.uint8)
        _, _, f, _ = solve_linear(Q[ok], T[ok])
        out = []
        for i, l in enumerate(nodes):
            seg = lambda j: f[24 * (nc * i + j):24 * (nc * i + j + 1)]
            hits = [names[j] for j in range(nc) if seg(j).all()]
            part = [f'{names[j]}:{int(seg(j).sum())}' for j in range(nc) if 0 < seg(j).sum() < 24]
            out.append(f'{M.GAMMAS[l]}[' + ','.join(hits + part) + ']')
        print(op, ' '.join(out), flush=True)


if __name__ == '__main__':
    main()
