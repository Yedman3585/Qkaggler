"""Find quadratic nodes x^2 + x + g whose value of a model polynomial lies in a component's operand span.

usage: python nodefind2.py SPANS.npz TRUTHPREFIX POLYS [SIDE]
POLYS: comma list of convprobe3 candidate polynomials (A, B, C, D, Amod, Cmod, ...).  SIDE: X, Y or XY (default).
Also tests K-points (12-bit values poly(t), t in K).
"""
import sys
import numpy as np
from model import DELTA, mul, m24, read_truth
from linfun import solve_linear
from convprobe3 import fm, ev24, b24
import convcf
from convprobe import bits


def main():
    Z = np.load(sys.argv[1]); pre = sys.argv[2]; polys = sys.argv[3].split(',')
    side = sys.argv[4] if len(sys.argv) > 4 else 'XY'
    ns = Z['X'].shape[0]
    st = convcf.base(pre, ns)
    steps, ok = convcf.model(st, convcf.SLOTS[:9])
    sel = np.flatnonzero(ok & (st['A'][:, 17] != 0))
    cd = convcf.cands_for(st, steps, ok, 9)
    S = (np.concatenate([Z['X'], Z['Y']], 1) if side == 'XY' else Z[side])[sel]
    tr = {}
    for t in range(4096):
        g = fm(t, t) ^ t ^ DELTA
        tr.setdefault(g, t)
    for pname in polys:
        P = cd[pname][sel]
        nco = P.shape[1]
        hits = []
        gs = sorted(tr)
        for i0 in range(0, len(gs), 256):
            chunk = gs[i0:i0 + 256]
            cols = []
            for g in chunk:
                lo, hi = ev24(P, tr[g])
                cols.append(np.concatenate([bits(lo[:, None]), bits(hi[:, None])], 1))
            _, _, f, _ = solve_linear(S, np.concatenate(cols, 1))
            f = f.reshape(len(chunk), 24)
            for g, ff in zip(chunk, f):
                if ff.sum() >= 12:
                    hits.append((g, int(ff.sum())))
        kh = []
        for i0 in range(0, 4096, 512):
            cols = []
            for t in range(i0, i0 + 512):
                acc = np.zeros(len(sel), np.int64)
                for k in range(nco - 1, -1, -1):
                    acc = mul(acc, t) ^ P[:, k]
                cols.append(bits(acc[:, None]))
            _, _, f, _ = solve_linear(S, np.concatenate(cols, 1))
            f = f.reshape(512, 12)
            for t, ff in zip(range(i0, i0 + 512), f):
                if ff.all():
                    kh.append(t)
        print(f'{pname}: quadratic nodes {hits}  K-points {kh[:20]}{"..." if len(kh) > 20 else ""}', flush=True)


if __name__ == '__main__':
    main()
