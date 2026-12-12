"""Live-interval map of the 36-qubit invsqrt circuit: which wires are long-lived at the width-36 points."""
import sys
import numpy as np

z = np.load(sys.argv[1])
L = z["live"]; tof = z["tof"]
n, nq = L.shape
cnt = L.sum(1)
# live intervals per qubit
iv = []
for q in range(nq):
    a = L[:, q].astype(np.int8)
    d = np.diff(np.concatenate([[0], a, [0]]))
    s = np.where(d == 1)[0]; e = np.where(d == -1)[0]
    for i, j in zip(s, e):
        iv.append((q, i, j))           # live on ops [i, j)
lens = np.array([j - i for _, i, j in iv])
print("intervals", len(iv), "length quantiles", np.percentile(lens, [10, 25, 50, 75, 90, 99]).round())
# per op: the length of the interval each live wire is in
own = np.zeros((n, nq), np.int64)
for q, i, j in iv:
    own[i:j, q] = j - i
for thr in (30, 100, 300, 1000, 3000):
    longc = ((own >= thr) & L).sum(1)
    m36 = cnt >= 36
    print(f"thr {thr:5d}: at width-36 ops, long-lived wires: min {longc[m36].min()} mean {longc[m36].mean():.2f} max {longc[m36].max()};"
          f"  temps (shorter): min {(cnt - longc)[m36].min()} mean {(cnt - longc)[m36].mean():.2f}")
# segment view: ops 0..n in 500 blocks, max long-lived (>=1000) count and max width
longc = ((own >= 1000) & L).sum(1)
print("block   maxW  maxLong(>=1000)  frac(W36)  tof")
for s in range(0, n, 1000):
    e = min(n, s + 1000)
    print(f"{s:6d}  {cnt[s:e].max():3d}  {longc[s:e].max():3d} {longc[s:e].min():3d}   {np.mean(cnt[s:e] >= 36):.2f}  {tof[s:e].sum():6.1f}")
