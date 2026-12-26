"""List (non-X ops before it, qubit, cond, cb) for every X op; print the X ops present in file A but not in file B."""
import sys
from collections import Counter
import numpy as np
sys.path.insert(0, sys.argv[1])
from dqi_opsdump import open_ops

def xs(path):
    ops, _, _ = open_ops(path)
    out = Counter(); n = len(ops); CH = 20_000_000; nonx = 0
    for lo in range(0, n, CH):
        seg = np.asarray(ops[lo:lo + CH])
        isx = seg["code"] == 0
        cnt = np.cumsum(~isx) - (~isx)          # non-X ops before each op inside the chunk
        idx = np.nonzero(isx)[0]
        for i in idx:
            out[(nonx + int(cnt[i]), int(seg["a"][i]), int(seg["cond"][i]), int(seg["cb"][i]))] += 1
        nonx += int((~isx).sum())
    return out

a, b = xs(sys.argv[2]), xs(sys.argv[3])
extra = a - b; missing = b - a
print("in A not B:", sorted(extra.items())[:10])
print("in B not A:", sorted(missing.items())[:10])
