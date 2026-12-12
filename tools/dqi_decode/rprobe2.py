"""Probe the representation of the unconsumed nodes inside an extractor update block.

usage: python rprobe2.py PREFIX OPS MS [FORMS]
  PREFIX  snapshot prefix (PREFIX_snaps.bin, PREFIX_truth.bin, 8,192 shots if the prefix contains an 8)
  OPS     comma-separated snapshot ops
  MS      comma-separated numbers of applied quotients m to test
  FORMS   optional comma-separated subset of form names (default: all)

For every unconsumed node (root alpha = t + theta of q_l), with (num_m, den_m) the CF remainder pair started from
(Lambda, Omega) (cfmodel normalization) and W0 = Lambda' Omega + Lambda Omega' (their Wronskian), the forms are pairs
of GF(2^24) values (48 bits):
  pair      (num, den)(alpha)
  valder    (R_m, R_m')(alpha) with R_m = num/den
  pair/Om   (num, den)/Omega          pair/La   (num, den)/Lambda
  pair/rW0  (num, den)/sqrt(W0)       pair*Om/W0, pair*La/W0
  pair/rWm  (num, den)/sqrt(Wm), Wm = num' den + num den'
  nder      (num', den')(alpha)
Prints, per snapshot and form, the number of the 48 x 13 bits that are GF(2)-affine in the qubits.
"""
import sys
import numpy as np
from model import read_truth, read_snaps, mul, m24, inv24, DELTA, smul
from linfun import solve_linear
import cfmodel as M

ORDER = [0, 0, 1, 1, 13, 13, 11, 11, 10, 10, 15, 15, 7, 7, 8, 8, 9, 9, 6, 6, 14, 14, 12, 12, 16, 16, 4, 4, 5, 5, 3, 3, 2, 2]


def troot(g):
    for t in range(4096):
        if smul(t, t) ^ t == g ^ DELTA:
            return t
    raise ValueError


def ev24(P, t):
    S, Ln = P.shape
    one = np.ones(S, np.int64)
    z = np.zeros(S, np.int64)
    al = (np.full(S, t, np.int64), one)
    v = (z.copy(), z.copy())
    d = (z.copy(), z.copy())
    for i in range(Ln - 1, -1, -1):
        dm = m24(d, al)
        d = (dm[0] ^ v[0], dm[1] ^ v[1])
        vm = m24(v, al)
        v = (vm[0] ^ P[:, i], vm[1])
    return v, d


def add(a, b):
    return (a[0] ^ b[0], a[1] ^ b[1])


def sqrt24(a):
    for _ in range(23):
        a = m24(a, a)
    return a


def nz(a):
    return (a[0] | a[1]) != 0


def bits24(a):
    return [((w >> b) & 1).astype(np.uint8) for w in a for b in range(12)]


def main():
    pre = sys.argv[1]
    ops = [int(v) for v in sys.argv[2].split(',')]
    ms = [int(v) for v in sys.argv[3].split(',')]
    want = sys.argv[4].split(',') if len(sys.argv) > 4 else None
    nq, snaps = read_snaps(pre + '_snaps.bin')
    ns = next(iter(snaps.values())).shape[1]
    K, PH, POS, VAL, SYN = read_truth(pre + '_truth.bin', ns)
    Om, La = M.om_la(K, POS, VAL)
    for m in ms:
        if m:
            P, V, num, den = M.cf(La, Om, ORDER[:m])
            base = V[-1].copy()
        else:
            num, den, base = La, Om, np.ones(ns, bool)
        rest = [l for l in range(17) if l not in ORDER[:m]]
        forms_by_node = {}
        for l in rest:
            t = troot(M.GAMMAS[l])
            nv, nd = ev24(num, t)
            dv, dd = ev24(den, t)
            Lv, Ld = ev24(La, t)
            Ov, Od = ev24(Om, t)
            W0 = add(m24(Ld, Ov), m24(Lv, Od))
            Wm = add(m24(nd, dv), m24(nv, dd))
            ok = base & nz(dv) & nz(Ov) & nz(Lv) & nz(W0) & nz(Wm)
            idv, iO, iL, iW0 = inv24(dv), inv24(Ov), inv24(Lv), inv24(W0)
            rW0, rWm = inv24(sqrt24(W0)), inv24(sqrt24(Wm))
            val = m24(nv, idv)
            der = m24(Wm, m24(idv, idv))
            f = {
                'pair': (nv, dv),
                'valder': (val, der),
                'pair/Om': (m24(nv, iO), m24(dv, iO)),
                'pair/La': (m24(nv, iL), m24(dv, iL)),
                'pair/rW0': (m24(nv, rW0), m24(dv, rW0)),
                'pair*Om/W0': (m24(nv, m24(Ov, iW0)), m24(dv, m24(Ov, iW0))),
                'pair*La/W0': (m24(nv, m24(Lv, iW0)), m24(dv, m24(Lv, iW0))),
                'pair/rWm': (m24(nv, rWm), m24(dv, rWm)),
                'nder': (nd, dd),
            }
            forms_by_node[l] = (ok, f)
        names = [k for k in next(iter(forms_by_node.values()))[1] if want is None or k in want]
        for op in ops:
            Q = snaps[op].T.astype(np.uint8)
            res = []
            for name in names:
                hit = tot = 0
                for l, (ok, f) in forms_by_node.items():
                    a, b = f[name]
                    T = np.stack(bits24(a) + bits24(b), 1)[ok]
                    _, _, found, _ = solve_linear(Q[ok], T)
                    hit += int(found.sum())
                    tot += 48
                res.append(f'{name}:{hit}/{tot}')
            print(f'm={m} op {op:>10}: ' + '  '.join(res), flush=True)


if __name__ == '__main__':
    main()
