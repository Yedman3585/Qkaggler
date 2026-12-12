"""For the 36-qubit invsqrt circuit: idle stretches of long-lived wires that cover the width-36 ops in the bottleneck.
A wire is idle on (t1, t2) if no op touches it there.  For each width-36 op, list the wires that are live there,
idle across it, and the idle stretch they sit in."""
import re
import sys
import numpy as np

z = np.load(sys.argv[1]); L = z["live"]; cnt = L.sum(1); n, nq = L.shape
touch = [[] for _ in range(nq)]
with open(sys.argv[2]) as f:
    for line in f:
        i, s = line.rstrip("\n").split("\t", 1)
        for q in re.findall(r"\bq(\d+)", s):
            touch[int(q)].append(int(i))
lo, hi = int(sys.argv[3]), int(sys.argv[4])
# idle stretch of wire q containing op i: previous touch < i < next touch
nxt = np.full((nq, n), n, np.int64); prv = np.full((nq, n), -1, np.int64)
for q in range(nq):
    t = np.array(sorted(set(touch[q])), np.int64)
    if len(t) == 0:
        continue
    idx = np.searchsorted(t, np.arange(n), side="right")      # first touch > i
    nxt[q] = np.where(idx < len(t), t[np.minimum(idx, len(t) - 1)], n)
    idx2 = np.searchsorted(t, np.arange(n), side="left") - 1  # last touch < i
    prv[q] = np.where(idx2 >= 0, t[np.maximum(idx2, 0)], -1)
w36 = [i for i in range(lo, hi) if cnt[i] >= 36]
print(len(w36), "width-36 ops in", lo, hi)
# for each wire: the set of width-36 ops (in range) where it is live and idle (not touched by that op)
for q in range(nq):
    sel = [i for i in w36 if L[i, q] and prv[q, i] < i < nxt[q, i]]
    if not sel:
        continue
    st = sorted(set((int(prv[q, i]), int(nxt[q, i])) for i in sel))
    longst = [(a, b) for a, b in st if b - a >= 300]
    cov = sum(1 for i in sel if nxt[q, i] - prv[q, i] >= 300)
    print(f"q{q:2d}: idle at {len(sel):5d} of {len(w36)} width-36 ops; in stretches >=300 ops: {cov:5d}; "
          f"long stretches: {longst[:6]}{' ...' if len(longst) > 6 else ''}")
