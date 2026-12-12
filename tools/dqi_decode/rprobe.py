"""Probe for the CF remainder R_m at remaining nodes: (R_m(alpha_l), R_m'(alpha_l)) in GF(2^24), 48 bits, value form.
Also tests the 24-bit value alone and the reciprocal form."""
import sys, numpy as np
from model import read_truth, read_snaps, mul, inv, m24, inv24, DELTA, smul
from linfun import solve_linear
import cfmodel as M
ORDER = [0, 0, 1, 1, 13, 13, 11, 11, 10, 10, 15, 15, 7, 7, 8, 8, 9, 9, 6, 6, 14, 14, 12, 12, 16, 16, 4, 4, 5, 5, 3, 3, 2, 2]

def troot(g):
    for t in range(4096):
        if smul(t, t) ^ t == g ^ DELTA: return t
    raise ValueError

def ev24(P, t):  # evaluate K-poly rows (S, L) at alpha = t + theta, and derivative
    S, Ln = P.shape; one = np.ones(S, np.int64); z = np.zeros(S, np.int64)
    al = (np.full(S, t, np.int64), one)
    v = (z.copy(), z.copy()); d = (z.copy(), z.copy())
    for i in range(Ln - 1, -1, -1):
        # d = d*al + v ; v = v*al + P_i   (derivative via Horner)
        dm = m24(d, al); d = (dm[0] ^ v[0], dm[1] ^ v[1])
        vm = m24(v, al); v = (vm[0] ^ P[:, i], vm[1])
    return v, d

def bits24(a):
    return [((w >> b) & 1).astype(np.uint8) for w in a for b in range(12)]

pre = sys.argv[1]; ops = [int(v) for v in sys.argv[2].split(',')]; ms = [int(v) for v in sys.argv[3].split(',')]
nq, snaps = read_snaps(pre + '_snaps.bin'); ns = next(iter(snaps.values())).shape[1]
K, PH, POS, VAL, SYN = read_truth(pre + '_truth.bin', ns)
Om, La = M.om_la(K, POS, VAL)
for m in ms:
    P, V, num, den = M.cf(La, Om, ORDER[:m]) if m else ([], [np.ones(ns, bool)], La, Om)
    base = V[-1] if m else np.ones(ns, bool)
    rest = [l for l in range(17) if l not in ORDER[:m]] + ([ORDER[m]] if m % 2 == 1 else [])
    cands = {}
    for l in rest:
        t = troot(M.GAMMAS[l])
        nv, nd = ev24(num, t); dv, dd = ev24(den, t)
        ok = base & ((dv[0] | dv[1]) != 0)
        di = inv24(dv); val = m24(nv, di)
        der = m24((m24(nd, dv)[0] ^ m24(nv, dd)[0], m24(nd, dv)[1] ^ m24(nv, dd)[1]), m24(di, di))
        rec = inv24(val)
        lv, _ = ev24(La, t); ov, _ = ev24(Om, t)
        il, io = inv24(lv), inv24(ov)
        forms = [val, der, rec, m24(dv, il), m24(nv, il), m24(dv, io), m24(nv, io)]
        cands[l] = (ok & ((val[0] | val[1]) != 0) & ((ov[0] | ov[1]) != 0), forms)
    for op in ops:
        Q = snaps[op].T.astype(np.uint8); out = []
        for l, (ok, forms) in cands.items():
            T = np.stack(sum((bits24(f) for f in forms), []), 1)[ok]
            _, _, f, _ = solve_linear(Q[ok], T)
            out.append(f'{M.GAMMAS[l]}:' + '/'.join(str(int(f[24 * i:24 * i + 24].sum())) for i in range(len(forms))))
        print(f'm={m:2d} op {op:>11,}: ' + ' '.join(out), flush=True)
