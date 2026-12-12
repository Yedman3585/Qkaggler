#!/usr/bin/env python3
"""mkquad.py -- alternating (quadratic-formula) targets for qflip.cpp from a bilinear tensor file of flip.cpp.

usage: mkquad.py TENSOR [BILINEAR_START] OUTDIR
For a bilinear map x (n1 bits) times y (n2 bits) -> n3 bits, the input of the quadratic formula is z = x | y << n1.
The target is A[i][n1+j] = A[n1+j][i] = T[i][j].  A bilinear start (a, b, c) becomes the quadratic start (a, b << n1, c).
Writes OUTDIR/qtarget.txt and, if a start is given, OUTDIR/qstart_<name>.txt.
"""
import os
import sys

args = sys.argv[1:]
tensor, out = args[0], args[-1]
start = args[1] if len(args) == 3 else None
vals = open(tensor).read().split()
n1, n2, n3 = int(vals[0]), int(vals[1]), int(vals[2])
T = [int(v) for v in vals[3:3 + n1 * n2]]
N = n1 + n2
A = [[0] * N for _ in range(N)]
for i in range(n1):
    for j in range(n2):
        A[i][n1 + j] = A[n1 + j][i] = T[i * n2 + j]
os.makedirs(out, exist_ok=True)
with open(os.path.join(out, "qtarget.txt"), "w") as f:
    f.write(f"{N} {n3}\n" + " ".join(str(A[i][j]) for i in range(N) for j in range(N)) + "\n")
msg = f"quadratic target {N} -> {n3} written"
if start:
    terms = [tuple(int(v) for v in line.split()) for line in open(start) if line.strip()]
    name = os.path.splitext(os.path.basename(start))[0]
    with open(os.path.join(out, f"qstart_{name}.txt"), "w") as f:
        for a, b, c in terms:
            f.write(f"{a} {b << n1} {c}\n")
    msg += f"; start {name} ({len(terms)} terms)"
print(msg, "->", out)
