"""Fact checks for the 12 December note: k-flag touch ranges, Toffolis in ops 9039-9109, the MAIN carry pattern,
and delta / theta ranges at root split m = 6 and 7."""
import sys
import numpy as np

prof, ops = sys.argv[1], sys.argv[2]
tof = np.load(prof)["tof"]
touch = {q: [] for q in ("q28", "q32", "q33")}
lines = {}
with open(ops) as f:
    for line in f:
        i, s = line.rstrip("\n").split("\t", 1)
        i = int(i); lines[i] = s
        toks = s.replace(",", " ").split()
        for q in touch:
            if q in toks:
                touch[q].append(i)
for q, v in touch.items():
    v = np.array(v); gaps = np.diff(v); big = np.argsort(gaps)[-3:][::-1]
    print(q, "touched", len(v), "times; longest untouched gaps:", [(int(v[j]), int(v[j + 1])) for j in big])
print("executed Toffolis ops 9039..9109:", round(float(tof[9039:9110].sum()), 2))
print("ops 7000..7012:"); [print("  ", i, lines[i]) for i in range(7000, 7013)]
MX = 3133452
x = np.arange(1, MX + 1, dtype=np.int64); n = x.copy()
for _ in range(11):
    sh = n < (1 << 20); n = np.where(sh, n << 2, n)
def root(n, m):
    sh = 2 * (10 - m); Np = n >> sh
    rem = ((Np >> (2 * m)) & 3) - 1; Q = np.ones_like(n)
    for j in range(m - 1, -1, -1):
        pair = (Np >> (2 * j)) & 3; neg = rem < 0
        rem = np.where(neg, 4 * rem + pair + 4 * Q + 3, 4 * rem + pair - 4 * Q - 1); Q = 2 * Q + (rem >= 0)
    return Q
for m in (7, 6):
    Q = root(n, m); d = 2 * Q + 1; s = (1 << (9 - m)) * d; delta = n - s * s
    th = (delta << 5) / d
    print(f"m={m}: d {d.min()}..{d.max()}  delta {delta.min()}..{delta.max()} (log2 {np.log2(np.abs(delta).max()):.2f})"
          f"  theta {th.min():.1f}..{th.max():.1f} (log2 {np.log2(np.abs(th).max()):.2f})")
