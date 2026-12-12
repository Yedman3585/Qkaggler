#!/usr/bin/env python3
"""mkd16.py -- qflip target and start from the public 70-term D16 formula (inputs_70.tsv, outputs_70.tsv).

usage: python3 -I mkd16.py D16DIR OUTDIR
The formula is F(z) = sum_t out_t (lhs_t . z)(rhs_t . z) on 36 input wires -> 24 output wires.  Its quadratic part
(the alternating tensor) is the target; the formula itself is the start (rank 70).
"""
import os
import sys

d, out = sys.argv[1], sys.argv[2]
ins = [l.split() for l in open(os.path.join(d, "inputs_70.tsv")) if l.strip() and not l.startswith("#")]
outs = [int(l.split()[0], 16) for l in open(os.path.join(d, "outputs_70.tsv")) if l.strip() and not l.startswith("#")]
L = [int(a, 16) for a, b in ins]
R = [int(b, 16) for a, b in ins]
assert len(L) == len(outs) == 70
N, M = 36, 24
A = [[0] * N for _ in range(N)]
for l, r, c in zip(L, R, outs):
    for i in range(N):
        for j in range(N):
            if i != j and ((l >> i & 1) and (r >> j & 1)):
                A[i][j] ^= c
                A[j][i] ^= c
os.makedirs(out, exist_ok=True)
with open(os.path.join(out, "qtarget.txt"), "w") as f:
    f.write(f"{N} {M}\n" + " ".join(str(A[i][j]) for i in range(N) for j in range(N)) + "\n")
with open(os.path.join(out, "qstart_70.txt"), "w") as f:
    for l, r, c in zip(L, R, outs):
        f.write(f"{l} {r} {c}\n")
print("D16 target (36 -> 24) and the 70-term start written to", out)
