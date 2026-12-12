"""Bezout preimages in the (r1, B) basis (r1 = A mod B) for a family of classical multipliers F, tested at snapshots.

usage: python convmult2.py PREFIX OPS
P r1 + Q B = F C,  P' r1 + Q' B = F D  (deg P <= 16, deg Q <= 15); candidates P, Q, P', Q', Y = Q + x P', Z = P + Q'.
"""
import sys
import numpy as np
from model import read_snaps
from linfun import solve_linear
from convprobe import bits
from convprobe3 import pmul, pdivmod, padd, deg, fixlen, fi, fm, Npoly, report
import convcf


def family():
    q = [3169, 1, 1]
    out = {}
    p = [1]
    for k in range(9):
        out[f'q{k}'] = p
        out[f'xq{k}'] = [0] + p
        p = pmul(p, q)
    out['N'] = Npoly()
    return out


def main():
    pre = sys.argv[1]; ops = [int(v) for v in sys.argv[2].split(',')]
    nq, snaps = read_snaps(pre + '_snaps.bin'); ns = next(iter(snaps.values())).shape[1]
    st = convcf.base(pre, ns)
    Am, B, C, D = st['Am'], st['B'], st['C'], st['D']
    fam = family()
    sel = []; res = {k: [[] for _ in range(6)] for k in fam}
    for s in range(ns):
        a = [int(v) for v in Am[s, :17]]; b = [int(v) for v in B[s, :18]]
        if deg(a) != 16:
            continue
        r0, r1 = b, a; s0, s1 = [0], [1]
        while deg(r1) > 0:
            qq, rr = pdivmod(r0, r1)
            r0, r1 = r1, rr; s0, s1 = s1, padd(s0, pmul(qq, s1))
        if deg(r1) != 0:
            continue
        ig = fi(r1[0]); U = [fm(ig, v) for v in s1]
        sel.append(s)
        cc = [int(v) for v in C[s, :18]]; dd = [int(v) for v in D[s, :17]]
        for k, F in fam.items():
            out = []
            for rhs in (pmul(F, cc), pmul(F, dd)):
                P = pdivmod(pmul(U, rhs), b)[1]
                Q, rem = pdivmod(padd(rhs, pmul(P, a)), b)
                out.append((fixlen(P, 19), fixlen(Q, 19)))
            (Pc, Qc), (Pd, Qd) = out
            Y = padd(Qc, [0] + Pd)[:19]; Z = padd(Pc, Qd)[:19]
            for i, v in enumerate((Pc, Qc, Pd, Qd, Y, Z)):
                res[k][i].append(fixlen(v, 19))
    sel = np.array(sel)
    names = []; blocks = []
    for k in fam:
        for i, nm in enumerate(('P', 'Q', "P'", "Q'", 'Y', 'Z')):
            arr = np.array(res[k][i], np.int64)
            dg = max([j for j in range(arr.shape[1]) if arr[:, j].any()] + [0])
            names.append(f'{nm}[{k}]'); blocks.append(bits(arr[:, :dg + 1]))
    widths = [b.shape[1] for b in blocks]; T = np.concatenate(blocks, 1)
    print('shots', len(sel), flush=True)
    for op in ops:
        Qb = snaps[op].T.astype(np.uint8)[sel]
        _, _, f, rank = solve_linear(Qb, T)
        print(op, f'rank {rank}', report(f, names, widths), flush=True)


if __name__ == '__main__':
    main()
