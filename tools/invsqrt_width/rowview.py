"""Print ops a..b of the numbered listing with live width, marking allocations/frees and the width-36 ops."""
import sys
import numpy as np
z = np.load(sys.argv[1]); L = z["live"]; cnt = L.sum(1)
a, b = int(sys.argv[3]), int(sys.argv[4])
ops = {}
with open(sys.argv[2]) as f:
    for line in f:
        i, s = line.rstrip("\n").split("\t", 1)
        i = int(i)
        if a <= i < b:
            ops[i] = s
for i in range(a, b):
    born = np.where(L[i] & ~L[i - 1])[0] if i > 0 else []
    died = np.where(L[i - 1] & ~L[i])[0] if i > 0 else []
    tag = (" +" + ",".join(f"q{q}" for q in born) if len(born) else "") + (" -" + ",".join(f"q{q}" for q in died) if len(died) else "")
    print(f"{i:6d} w{cnt[i]:2d}{'*' if cnt[i] >= 36 else ' '} {ops.get(i, '?'):40s}{tag}")
