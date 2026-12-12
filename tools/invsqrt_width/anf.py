"""Truth table and ANF of word bit W_p as a function of a small support (root bits + lower word bits); counts
don't-care rows and tries the don't-care completion that minimises the ANF size (exhaustive for <= 8 don't-cares,
otherwise both trivial completions)."""
import itertools
import sys
import numpy as np

Wv = np.load(sys.argv[1]).astype(np.int64)
p = int(sys.argv[2])
supp = sys.argv[3].split(",")          # names like Q1, W19
MX = 3133452
x = np.arange(1, MX + 1, dtype=np.int64); n = x.copy()
for _ in range(11):
    sh = n < (1 << 20); n = np.where(sh, n << 2, n)
Np = n >> 6; rem = ((Np >> 14) & 3) - 1; Q = np.ones_like(n)
for j in range(6, -1, -1):
    pair = (Np >> (2 * j)) & 3; neg = rem < 0
    rem = np.where(neg, 4 * rem + pair + 4 * Q + 3, 4 * rem + pair - 4 * Q - 1); Q = 2 * Q + (rem >= 0)
def bit(name):
    v = Q if name[0] == "Q" else Wv
    return (v >> int(name[1:])) & 1
idx = np.zeros(MX, np.int64)
for j, s in enumerate(supp):
    idx |= bit(s) << j
t = (Wv >> p) & 1
m = len(supp); N = 1 << m
c1 = np.bincount(idx, weights=t, minlength=N); c = np.bincount(idx, minlength=N)
conflict = ((c1 > 0) & (c1 < c)).sum()
tt = np.where(c > 0, (c1 > 0).astype(int), -1)
dc = np.where(tt < 0)[0]
print(f"W{p} on {supp}: rows {N}, occurring {int((c > 0).sum())}, don't-care {len(dc)}, conflicting {conflict}")
def anf(v):
    a = v.copy()
    for i in range(m):
        step = 1 << i
        for s in range(N):
            if s & step:
                a[s] ^= a[s ^ step]
    return a
def show(a):
    terms = []
    for s in range(N):
        if a[s]:
            terms.append("*".join(supp[j] for j in range(m) if s >> j & 1) or "1")
    return terms
best = None
cands = [0, 1] if len(dc) > 8 else None
if cands is None:
    for fill in itertools.product([0, 1], repeat=len(dc)):
        v = tt.copy(); v[dc] = fill
        a = anf(np.clip(v, 0, 1))
        sz = int(a.sum()); deg = max((bin(s).count("1") for s in range(N) if a[s]), default=0)
        if best is None or (sz, deg) < best[0]:
            best = ((sz, deg), a)
else:
    for f in cands:
        v = tt.copy(); v[dc] = f
        a = anf(np.clip(v, 0, 1))
        sz = int(a.sum()); deg = max((bin(s).count("1") for s in range(N) if a[s]), default=0)
        if best is None or (sz, deg) < best[0]:
            best = ((sz, deg), a)
(sz, deg), a = best
print(f"ANF: {sz} monomials, degree {deg}")
print("  " + " + ".join(show(a)))
