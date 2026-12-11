"""Identify the scan position and the encodings of Lambda(x) and G(x) at one scan step.

usage: python scanpos.py PREFIX OP ZQUBITS GQUBITS
ZQUBITS, GQUBITS: comma lists of the 12 zero-test qubits and the 12 value qubits of the step.
For every x in K* the script tests whether the 12 zero-test bits are GF(2)-affine in the bits of Lambda(x) (monic)
or of sigma(1/x) (reversed locator), then tests value candidates G_s(x) for the matching x.
"""
import sys
import numpy as np
from model import read_truth, read_snaps, EXP, ORDER, mul, inv
from linfun import solve_linear
import cfmodel as M
from convprobe import interp


def peval_rows(C, x):
    acc = np.zeros(C.shape[0], np.int64)
    for k in range(C.shape[1] - 1, -1, -1):
        acc = mul(acc, x) ^ C[:, k]
    return acc


def b12(v):
    return np.stack([(v >> b) & 1 for b in range(12)], 1).astype(np.uint8)


def affine_ok(Qbits, Tbits):
    _, _, f, _ = solve_linear(Tbits, Qbits)
    return f


def main():
    pre, op = sys.argv[1], int(sys.argv[2])
    zq = [int(v) for v in sys.argv[3].split(',')]; gq = [int(v) for v in sys.argv[4].split(',')]
    nq, snaps = read_snaps(pre + '_snaps.bin')
    ns = next(iter(snaps.values())).shape[1]
    K, PH, POS, VAL, SYN = read_truth(pre + '_truth.bin', ns)
    S = snaps[op]
    Z = S[zq].T.astype(np.uint8); G = S[gq].T.astype(np.uint8)
    Om, La = M.om_la(K, POS, VAL)
    best = []
    for x in range(1, 4096):
        lv = peval_rows(La, x)
        f = affine_ok(Z, b12(lv))
        if f.sum() >= 10: best.append(('La', x, int(f.sum())))
    print('Lambda(x) matches:', best[:10])
    live = np.arange(35)[None, :] < K[:, None]
    X = np.where(live, EXP[POS % ORDER], 0); E = np.where(live, VAL, 0); Xi = np.where(live, inv(X), 0)
    U = np.ones_like(X)
    for g in M.GAMMAS:
        qv = M.qeval(g, X); U = mul(U, mul(qv, qv))
    for (_, x, _) in best[:3]:
        res = []
        for a in range(-3, 4):
            for b in (0, 1):
                w = E.copy(); pw = X if a > 0 else Xi
                for _ in range(abs(a)): w = mul(w, pw)
                if b: w = mul(w, U)
                Gc = interp(X, w, live)
                gv = peval_rows(Gc, x)
                f = affine_ok(G, b12(gv))
                res.append(f'G[{a},{b}]:{int(f.sum())}')
        print('x =', x, ' '.join(res))


if __name__ == '__main__':
    main()
