"""Match the operand spans saved by kmeval.py against the classical model.

usage: python kmtest.py SPANS.npz TRUTHPREFIX M
M = number of CF slots already consumed (ORDER[:M]).  Tests, for the X and the Y span separately, which 24-bit
quantities are GF(2)-affine in the span: the quotient coefficients a_k, b_k (k < M), and per unconsumed node the
local data of f_0 = Lambda/Omega and of f_M (value and derivative), R = 1/f_0 and its derivative.
"""
import sys
import numpy as np
from model import read_truth, m24, inv24, mul
from linfun import solve_linear
import cfmodel as M
from rprobe2 import troot, ev24, bits24, nz, add, ORDER


def kbits(v):
    return np.stack([((v >> b) & 1).astype(np.uint8) for b in range(12)], 1)


def local(num, den, t):
    nv, nd = ev24(num, t)
    dv, dd = ev24(den, t)
    idv = inv24(dv)
    val = m24(nv, idv)
    der = m24(add(m24(nd, dv), m24(nv, dd)), m24(idv, idv))
    return nz(dv) & nz(nv), val, der


def main():
    Z = np.load(sys.argv[1])
    X, Y = Z['X'], Z['Y']
    ns = X.shape[0]
    K, PH, POS, VAL, SYN = read_truth(sys.argv[2] + '_truth.bin', ns)
    m = int(sys.argv[3])
    Om, La = M.om_la(K, POS, VAL)
    P, V, num, den = M.cf(La, Om, ORDER[:m])
    ok_all = V[-1] if m else np.ones(ns, bool)
    used = set(ORDER[:m])
    for side, S in (('X', X), ('Y', Y)):
        print(f'== {side} span ({S.shape[1]} dims)')
        res = []
        for k in range(m):
            a, b = P[k]
            for nm, v in (('a', a), ('b', b)):
                _, _, f, _ = solve_linear(S[ok_all], kbits(v)[ok_all])
                if f.sum():
                    res.append(f'{nm}{k}:{int(f.sum())}')
        print('  quotients:', ' '.join(res) if res else 'none')
        for l in range(17):
            if l in used:
                continue
            t = troot(M.GAMMAS[l])
            out = []
            for tag, (nm_, dn_) in (('f0', (La, Om)), (f'f{m}', (num, den))):
                ok, val, der = local(nm_, dn_, t)
                ok &= ok_all
                for q, v in (('v', val), ('d', der), ('1/v', inv24(val))):
                    _, _, f, _ = solve_linear(S[ok], np.stack(bits24(v), 1)[ok])
                    if f.sum():
                        out.append(f'{tag}.{q}:{int(f.sum())}')
            print(f'  node {M.GAMMAS[l]}:', ' '.join(out) if out else '-', flush=True)


if __name__ == '__main__':
    main()
