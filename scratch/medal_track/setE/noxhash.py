"""Streaming hash of a dqisim ops file with all X ops (code 0) removed; also op and X counts."""
import hashlib, sys
import numpy as np
sys.path.insert(0, sys.argv[1])
from dqi_opsdump import open_ops
ops, nq, nb = open_ops(sys.argv[2])
h = hashlib.sha256(); n = len(ops); nx = 0; CH = 20_000_000
for lo in range(0, n, CH):
    seg = np.asarray(ops[lo:lo + CH])
    m = seg["code"] != 0
    nx += int((~m).sum())
    h.update(seg[m].tobytes())
print(sys.argv[2], "ops", n, "nq", nq, "nb", nb, "X", nx, "noX-sha", h.hexdigest()[:16])
