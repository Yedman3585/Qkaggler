"""Follow the qubits that hold a node's data at the decoder entry into a later snapshot.

usage: python xprobe.py ENTRY_PREFIX ENTRY_OP LATER_PREFIX LATER_OP
At ENTRY_OP every node's r0 = R(alpha) and r1 = R'(alpha) (R = Omega/Lambda) are affine in the qubits.  The
functionals found there are applied to the qubits at LATER_OP (another run is fine: the functionals do not depend on
the shot).  For each node it prints how the read-back values X0, X1 relate to the true r0, r1 of the later run.
"""
import sys
import numpy as np
from model import read_truth, read_snaps, m24, inv24
from linfun import solve_linear
import cfmodel as M
from rprobe2 import troot, ev24, bits24, nz, add


def node_data(pre, op):
    nq, snaps = read_snaps(pre + '_snaps.bin')
    ns = next(iter(snaps.values())).shape[1]
    K, PH, POS, VAL, SYN = read_truth(pre + '_truth.bin', ns)
    Om, La = M.om_la(K, POS, VAL)
    out = []
    for l in range(17):
        t = troot(M.GAMMAS[l])
        Lv, Ld = ev24(La, t)
        Ov, Od = ev24(Om, t)
        iL = inv24(Lv)
        r0 = m24(Ov, iL)
        r1 = m24(add(m24(Od, Lv), m24(Ov, Ld)), m24(iL, iL))
        out.append((nz(Lv), r0, r1))
    return snaps[op].T.astype(np.uint8), out


def tobits(v):
    return np.stack(bits24(v), 1)


def frombits(B):
    w0 = np.zeros(B.shape[0], np.int64); w1 = np.zeros(B.shape[0], np.int64)
    for b in range(12):
        w0 |= B[:, b].astype(np.int64) << b
        w1 |= B[:, 12 + b].astype(np.int64) << b
    return (w0, w1)


def main():
    Q0, D0 = node_data(sys.argv[1], int(sys.argv[2]))
    Q1, D1 = node_data(sys.argv[3], int(sys.argv[4]))
    for l in range(17):
        ok0, r0, r1 = D0[l]
        okL, s0, s1 = D1[l]
        res = []
        for name, v in (('r0', r0), ('r1', r1)):
            coef, const, ok, rank = solve_linear(Q0[ok0], tobits(v)[ok0])
            if not ok.all():
                res.append(f'{name}:not-affine'); continue
            X = frombits((Q1.astype(np.int64) @ coef.T.astype(np.int64) + const) % 2)
            for tname, tv in (('r0', s0), ('r1', s1)):
                eq = ((X[0] == tv[0]) & (X[1] == tv[1]))[okL].mean()
                if eq > 0.01:
                    res.append(f'{name}->{tname} {eq:.3f}')
            if name == 'r1':
                # residual of the r1 slot against the true r1 of the later run
                Dv = add(X, s1)
                res.append(f'r1slot=r1 in {((Dv[0] == 0) & (Dv[1] == 0))[okL].mean():.3f} of shots')
                np.save(f'xprobe_{M.GAMMAS[l]}.npy', np.stack([X[0], X[1], s0[0], s0[1], s1[0], s1[1]]))
        print(M.GAMMAS[l], ' | '.join(res), flush=True)


if __name__ == '__main__':
    main()
