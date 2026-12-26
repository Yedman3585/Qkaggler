"""Static gate profile of a dqisim ops file in op-index bins (DQI reverse engineering, 25.12).

usage: python ops_profile.py circuit.ops BIN [LO HI]
Prints, per bin, counts of Toffoli-like ops (CCX, CCZ, CSWAP), HMR, conditional ops and PUSH; and the first Toffoli.
"""
import sys

import numpy as np

sys.path.insert(0, __file__.rsplit("/", 2)[0])
from dqi_opsdump import open_ops  # noqa: E402

ops, nq, nb = open_ops(sys.argv[1])
B = int(sys.argv[2])
lo = int(sys.argv[3]) if len(sys.argv) > 3 else 0
hi = int(sys.argv[4]) if len(sys.argv) > 4 else len(ops)
code = np.asarray(ops["code"][lo:hi])
cond = np.asarray(ops["cond"][lo:hi])
tof = np.isin(code, (2, 5, 7))
first = int(np.argmax(tof)) + lo if tof.any() else -1
print(f"ops {len(ops):,}, nq {nq}, nb {nb}; window {lo:,}-{hi:,}; first Toffoli-like op {first:,}")
nbin = (hi - lo + B - 1) // B
idx = np.arange(hi - lo) // B
ct = np.bincount(idx[tof], minlength=nbin)
ch = np.bincount(idx[code == 9], minlength=nbin)
cc = np.bincount(idx[(cond != 0) & (code != 14)], minlength=nbin)
cp = np.bincount(idx[code == 14], minlength=nbin)
for i in range(nbin):
    if ct[i] or ch[i] or cc[i]:
        print(f"{lo + i * B:>12,} tof {ct[i]:>7,} hmr {ch[i]:>6,} cond {cc[i]:>7,} push {cp[i]:>6,}")
