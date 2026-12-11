"""What a block adds to the r1 slots of the unconsumed nodes.

usage: python xprobe2.py PREFIX OP1 OP2 M
At OP1 the r0 = R(alpha) and r1 = R'(alpha) of every node not in ORDER[:M] must be affine in the qubits.  Their
functionals are applied to the qubits at OP2 (same run).  If a block in between only toggles qubits, the read-back
slot values are r0 + D0 and r1 + D1.  For every node it prints how often D0 = 0, and tests D1 against
c * r0^k with c in K (k = 0, 1, 2, 3), and whether c is a polynomial of degree <= 6 in t (alpha = t + theta).
"""
import sys
import numpy as np
from model import read_truth, read_snaps, m24, inv24, mul, inv
from linfun import solve_linear
import cfmodel as M
from rprobe2 import troot, ev24, bits24, nz, add, ORDER


def frombits(B):
    w0 = np.zeros(B.shape[0], np.int64); w1 = np.zeros(B.shape[0], np.int64)
    for b in range(12):
        w0 |= B[:, b].astype(np.int64) << b
        w1 |= B[:, 12 + b].astype(np.int64) << b
    return (w0, w1)


def kpow(t, e):
    r = 1
    for _ in range(e):
        r = int(mul(np.int64(r), np.int64(t)))
    return r


def polyfit_k(ts, cs, deg):
    """Per shot: fit c(t) = sum_i g_i t^i over K through the first deg+1 nodes; return mask of shots where the
    fit predicts every other node."""
    n = len(ts)
    A = np.array([[kpow(t, i) for i in range(deg + 1)] for t in ts], dtype=np.int64)
    # Gaussian elimination over K on the (deg+1) x (deg+1) system, applied to all shots at once
    sub = list(range(deg + 1))
    Mx = A[sub].copy(); rhs = np.stack([cs[j] for j in sub], 0).copy()  # (deg+1) x shots
    for col in range(deg + 1):
        piv = next(r for r in range(col, deg + 1) if Mx[r, col])
        Mx[[col, piv]] = Mx[[piv, col]]; rhs[[col, piv]] = rhs[[piv, col]]
        iv = int(inv(np.int64(Mx[col, col])))
        Mx[col] = mul(Mx[col], iv); rhs[col] = mul(rhs[col], iv)
        for r in range(deg + 1):
            if r != col and Mx[r, col]:
                f = int(Mx[r, col])
                Mx[r] ^= mul(Mx[col], f); rhs[r] ^= mul(rhs[col], f)
    g = rhs  # coefficients per shot
    good = np.ones(cs[0].shape[0], bool)
    for j in range(deg + 1, n):
        pred = np.zeros_like(cs[j])
        for i in range(deg + 1):
            pred ^= mul(g[i], kpow(ts[j], i))
        good &= pred == cs[j]
    return good


def main():
    pre, op1, op2, m = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
    nq, snaps = read_snaps(pre + '_snaps.bin')
    ns = next(iter(snaps.values())).shape[1]
    K, PH, POS, VAL, SYN = read_truth(pre + '_truth.bin', ns)
    Om, La = M.om_la(K, POS, VAL)
    nodes = [l for l in range(17) if l not in set(ORDER[:m])]
    data = {}
    okall = np.ones(ns, bool)
    for l in nodes:
        t = troot(M.GAMMAS[l])
        Lv, Ld = ev24(La, t); Ov, Od = ev24(Om, t)
        iL = inv24(Lv)
        r0 = m24(Ov, iL)
        r1 = m24(add(m24(Od, Lv), m24(Ov, Ld)), m24(iL, iL))
        okall &= nz(Lv) & nz(Ov)
        data[l] = (t, r0, r1)
    T = np.concatenate([np.stack(bits24(data[l][1]) + bits24(data[l][2]), 1) for l in nodes], 1)
    Q1 = snaps[op1].T.astype(np.uint8); Q2 = snaps[op2].T.astype(np.int64)
    coef, const, ok, rank = solve_linear(Q1[okall], T[okall])
    print(f'affine at {op1}: {int(ok.sum())}/{len(ok)}')
    RB = (Q2 @ coef.T.astype(np.int64) + const) % 2
    ts, c_by_k = [], {k: [] for k in range(4)}
    for i, l in enumerate(nodes):
        t, r0, r1 = data[l]
        b0 = frombits(RB[:, 48 * i:48 * i + 24]); b1 = frombits(RB[:, 48 * i + 24:48 * i + 48])
        D0 = add(b0, r0); D1 = add(b1, r1)
        z0 = ((D0[0] == 0) & (D0[1] == 0))[okall].mean()
        z1 = ((D1[0] == 0) & (D1[1] == 0))[okall].mean()
        line = f'node {M.GAMMAS[l]} t={t}: D0=0 {z0:.3f}  D1=0 {z1:.3f}'
        p = (np.ones(ns, np.int64), np.zeros(ns, np.int64))
        ir0 = inv24(r0)
        for k in range(4):
            c = m24(D1, p) if k == 0 else c
            if k > 0:
                c = m24(c, ir0)
            ink = (c[1] == 0)[okall].mean()
            line += f'  D1/r0^{k} in K {ink:.3f}'
            c_by_k[k].append(c[0])
        ts.append(t)
        print(line, flush=True)
    for k in range(4):
        for deg in (0, 1, 2, 3, 4, 5, 6):
            if deg + 2 > len(ts):
                break
            good = polyfit_k(ts, c_by_k[k], deg)[okall].mean()
            print(f'D1/r0^{k}: K-part is a degree-{deg} polynomial in t in {good:.3f} of shots')


if __name__ == '__main__':
    main()
