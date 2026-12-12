"""Sanity check: are the syndromes and R(alpha) = Omega/Lambda at the 17 nodes affine in the qubits at a snapshot?
usage: python rcheck.py PREFIX OPS"""
import sys
import numpy as np
from model import read_truth, read_snaps, m24, inv24
from linfun import solve_linear
import cfmodel as M
from rprobe2 import troot, ev24, bits24, nz

pre = sys.argv[1]
ops = [int(v) for v in sys.argv[2].split(',')]
nq, snaps = read_snaps(pre + '_snaps.bin')
ns = next(iter(snaps.values())).shape[1]
K, PH, POS, VAL, SYN = read_truth(pre + '_truth.bin', ns)
Om, La = M.om_la(K, POS, VAL)
synbits = np.stack([((SYN[:, r] >> b) & 1).astype(np.uint8) for r in range(70) for b in range(12)], 1)
Rv = {}
for l in range(17):
    t = troot(M.GAMMAS[l])
    Lv, _ = ev24(La, t)
    Ov, _ = ev24(Om, t)
    Rv[l] = (nz(Lv), m24(Ov, inv24(Lv)), m24(Lv, inv24(Ov)))
for op in ops:
    Q = snaps[op].T.astype(np.uint8)
    out = []
    hR = hI = 0; per = []
    for l in range(17):
        ok, R, Ri = Rv[l]
        _, _, f1, _ = solve_linear(Q[ok], np.stack(bits24(R), 1)[ok]); hR += int(f1.sum())
        _, _, f2, _ = solve_linear(Q[ok], np.stack(bits24(Ri), 1)[ok]); hI += int(f2.sum())
        per.append(f'{M.GAMMAS[l]}:{int(f1.sum())}/{int(f2.sum())}')
    out.append(f'R(alpha) {hR}/408  1/R(alpha) {hI}/408  ' + ' '.join(per))
    print(op, ' '.join(out), flush=True)
