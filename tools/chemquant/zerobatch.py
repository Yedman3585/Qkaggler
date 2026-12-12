"""Locality probe for the chemistry ANGLE tables: on the public tree and J = 5 batches, how many (row, batch)
pairs carry almost no amplitude (so their 5 words could be forced to 0 and the batch delta vanish), what that
truncation costs per vector, against the expected b7 rounding error per vector.  usage: zerobatch.py npz"""
import sys
import numpy as np

z = np.load(sys.argv[1], allow_pickle=False)
U, E = z["U"], z["tree_edges"]
N = U.shape[2]
V = U.reshape(-1, N).astype(np.float64)
V /= np.linalg.norm(V, axis=1)[:, None]
T, J = len(E), 5
K = -(-T // J)
children = {i: [] for i in range(N)}
for p, c in E:
    children[int(p)].append(int(c))
def subtree(c):
    out, st = [], [c]
    while st:
        x = st.pop(); out.append(x); st.extend(children[x])
    return out
sub = [np.array(subtree(int(c))) for _, c in E]
amp2 = np.stack([(V[:, s] ** 2).sum(1) for s in sub], 1)          # amplitude^2 sent through edge t
# parent amplitude^2 just before edge t (forward), from the inverse decode
X = V.copy(); par2 = np.zeros_like(amp2)
for t in range(T - 1, -1, -1):
    p, c = E[t]
    a, b = X[:, p].copy(), X[:, c].copy()
    par2[:, t] = a * a + b * b
    X[:, p] = np.hypot(a, b); X[:, c] = 0
step = np.pi / 64
rnd2 = (step ** 2 / 12) * par2.sum(1)                               # expected b7 rounding error^2 per vector
print(f"expected b7 rounding error^2 per vector: median {np.median(rnd2):.2e}  (norm {np.sqrt(np.median(rnd2)):.4f})")
bw = np.stack([amp2[:, k * J:(k + 1) * J].sum(1) for k in range(K)], 1)  # batch weight
for tau in (1e-5, 1e-4, 1e-3):
    zb = bw < tau
    zd = zb.copy(); zd[:, 1:] = zb[:, 1:] & zb[:, :-1]               # delta_k = batch_k ^ batch_(k-1) is zero
    # exact truncation: zero every component inside the subtrees of zeroed batches
    lost = np.zeros(V.shape[0])
    for r in range(V.shape[0]):
        idx = set()
        for k in np.nonzero(zb[r])[0]:
            for t in range(k * J, min(T, (k + 1) * J)):
                idx.update(sub[t].tolist())
        if idx:
            lost[r] = (V[r, sorted(idx)] ** 2).sum()
    print(f"tau {tau:.0e}: zeroable batches {zb.mean():6.2%}, zero deltas {zd.mean():6.2%}; truncation error^2 per "
          f"vector median {np.median(lost):.2e} / p90 {np.percentile(lost, 90):.2e}  (= {np.median(lost / rnd2):.2f} x "
          f"rounding^2 median)")
print("zeroable-batch share by batch index at tau 1e-4:", np.round((bw < 1e-4).mean(0), 2))
