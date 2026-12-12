"""Evaluate the operand spans of one product block on real shots.

usage: python kmeval.py LTBIN SNAPPREFIX SNAPOP OP0 OUT.npz
LTBIN must be a lintrack window that starts at SNAPOP, and SNAPPREFIX must hold a snapshot at SNAPOP.  For the
component whose first Toffoli is at op OP0, every Toffoli's two control forms are evaluated on every shot (product
variables are evaluated in order), and a basis of the X span and the Y span is saved as per-shot bit columns:
X (shots x dimX), Y (shots x dimY), plus the window-start snapshot Q (shots x nq), the per-Toffoli
left and right control values L, R (shots x T), and the op and target of every Toffoli.
"""
import sys
import numpy as np
from ltblocks import load, segment, Span
from ltcomp import components
from model import read_snaps


def main():
    ltbin, pre, snapop, op0, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
    nq, nvars, recs = load(ltbin)
    target = None
    for blk in segment(nq, recs):
        for ts in components(nq, recs, blk):
            if recs[ts[0]][0] == op0:
                target = ts
    assert target is not None, 'component not found'
    last = target[-1]
    _, snaps = read_snaps(pre + '_snaps.bin')
    S = snaps[snapop]  # nq x shots, uint8
    ns = S.shape[1]
    packed = np.packbits(S, axis=1, bitorder='little')
    packed = np.concatenate([packed, np.zeros((nq, (-packed.shape[1]) % 8), np.uint8)], 1).view(np.uint64)
    nw = packed.shape[1]
    vals = [packed[i] for i in range(nq)]
    vals.append(np.full(nw, ~np.uint64(0)))
    fav, fbv = {}, {}

    def ev(m):
        acc = np.zeros(nw, np.uint64)
        while m:
            low = m & -m
            acc ^= vals[low.bit_length() - 1]
            m ^= low
        return acc
    want = set(target)
    for t in range(last + 1):
        fa, fb = recs[t][5], recs[t][6]
        a, b = ev(fa), ev(fb)
        vals.append(a & b)
        if t in want:
            fav[t], fbv[t] = a, b
    X, Y = Span(), Span()
    xcols, ycols = [], []
    lvals, rvals = [], []
    for t in target:
        fa, fb = recs[t][5], recs[t][6]
        ca = (X.reduce(fa) != 0) + (Y.reduce(fb) != 0)
        cb = (X.reduce(fb) != 0) + (Y.reduce(fa) != 0)
        (l, lv), (r, rv) = ((fa, fav[t]), (fb, fbv[t])) if ca <= cb else ((fb, fbv[t]), (fa, fav[t]))
        if X.add(l):
            xcols.append(lv)
        if Y.add(r):
            ycols.append(rv)
        lvals.append(lv); rvals.append(rv)

    def unpack(cols):
        A = np.stack(cols, 0).view(np.uint8)
        return np.unpackbits(A, axis=1, bitorder='little')[:, :ns].T.copy()
    Xb, Yb = unpack(xcols), unpack(ycols)
    np.savez_compressed(out, X=Xb, Y=Yb, Q=S.T.copy(), L=unpack(lvals), R=unpack(rvals),
                        ops=np.array([recs[t][0] for t in target]), tg=np.array([recs[t][4] for t in target]))
    print(f'component T {len(target)}: X {Xb.shape[1]} Y {Yb.shape[1]} shots {ns} -> {out}')


if __name__ == '__main__':
    main()
