"""Which local functions of a node's data are affine in the qubits at a snapshot?

usage: python rcheck2.py PREFIX OPS
With R = Omega/Lambda (the stored data), r0 = R(alpha), r1 = R'(alpha) at each node root alpha, tests 24-bit
candidates r0, r1, 1/r0, r1/r0, r0/r1, 1/r1, r1/r0^2, r0^2/r1, sqrt(r1), r0/sqrt(r1), 1/sqrt(r1), r1/r0 + r0 ...
and prints, per node, the names of the candidates that are fully affine (24/24).
"""
import sys
import numpy as np
from model import read_truth, read_snaps, m24, inv24
from linfun import solve_linear
import cfmodel as M
from rprobe2 import troot, ev24, bits24, nz, sqrt24, add

pre = sys.argv[1]
ops = [int(v) for v in sys.argv[2].split(',')]
nq, snaps = read_snaps(pre + '_snaps.bin')
ns = next(iter(snaps.values())).shape[1]
K, PH, POS, VAL, SYN = read_truth(pre + '_truth.bin', ns)
Om, La = M.om_la(K, POS, VAL)
cands = {}
for l in range(17):
    t = troot(M.GAMMAS[l])
    Lv, Ld = ev24(La, t)
    Ov, Od = ev24(Om, t)
    iL = inv24(Lv)
    r0 = m24(Ov, iL)
    # R' = (Om' La + Om La')/La^2
    r1 = m24(add(m24(Od, Lv), m24(Ov, Ld)), m24(iL, iL))
    ok = nz(Lv) & nz(Ov) & nz(r1)
    i0, i1 = inv24(r0), inv24(r1)
    s1 = sqrt24(r1)
    is1 = inv24(s1)
    c = {
        'r0': r0, 'r1': r1, '1/r0': i0, 'r1/r0': m24(r1, i0), 'r0/r1': m24(r0, i1), '1/r1': i1,
        'r1/r0^2': m24(r1, m24(i0, i0)), 'r0^2/r1': m24(m24(r0, r0), i1), 'sqrt(r1)': s1,
        'r0/sqrt(r1)': m24(r0, is1), '1/sqrt(r1)': is1, 'sqrt(r1)/r0': m24(s1, i0),
    }
    cands[l] = (ok, c)
names = list(next(iter(cands.values()))[1])
for op in ops:
    Q = snaps[op].T.astype(np.uint8)
    out = []
    for l in range(17):
        ok, c = cands[l]
        T = np.stack(sum((bits24(c[n]) for n in names), []), 1)[ok]
        _, _, f, _ = solve_linear(Q[ok], T)
        hits = [n for i, n in enumerate(names) if f[24 * i:24 * i + 24].all()]
        out.append(f'{M.GAMMAS[l]}[' + ','.join(hits) + ']')
    print(op, ' '.join(out), flush=True)
