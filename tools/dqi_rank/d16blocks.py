#!/usr/bin/env python3
"""d16blocks.py -- split the D16 quadratic map into its bilinear blocks, and assemble a naive quadratic start.

usage: python3 -I d16blocks.py split D16TARGET OUTDIR       writes OUTDIR/blk_<g1><g2>/tensor.txt (+ schoolbook start)
       python3 -I d16blocks.py join OUTDIR F01 F02 F12      writes OUTDIR/qstart_naive.txt from block formulas
Groups: wires 0-11, 12-23, 24-35.  Block (g1,g2) is the bilinear map (z_g1, z_g2) -> outputs of the target.
"""
import os
import sys

GROUPS = [(0, 12), (12, 24), (24, 36)]


def read_target(path):
    v = open(path).read().split()
    n, m = int(v[0]), int(v[1])
    A = [int(x) for x in v[2:2 + n * n]]
    return n, m, A


def split(target, out):
    n, m, A = read_target(target)
    for g1, g2 in ((0, 1), (0, 2), (1, 2)):
        a0, a1 = GROUPS[g1]
        b0, b1 = GROUPS[g2]
        T = [[A[i * n + j] for j in range(b0, b1)] for i in range(a0, a1)]
        d = os.path.join(out, f"blk_{g1}{g2}")
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, "tensor.txt"), "w") as f:
            f.write(f"{a1 - a0} {b1 - b0} {m}\n" + " ".join(str(T[i][j]) for i in range(a1 - a0) for j in range(b1 - b0)) + "\n")
        with open(os.path.join(d, "start_school.txt"), "w") as f:
            for i in range(a1 - a0):
                for j in range(b1 - b0):
                    if T[i][j]:
                        f.write(f"{1 << i} {1 << j} {T[i][j]}\n")
        nz = sum(1 for i in range(a1 - a0) for j in range(b1 - b0) if T[i][j])
        print(f"block {g1}{g2}: {nz} nonzero entries -> {d}")
    # the diagonal blocks must be empty
    for g in range(3):
        a0, a1 = GROUPS[g]
        assert all(A[i * n + j] == 0 for i in range(a0, a1) for j in range(a0, a1)), f"diagonal block {g} not empty"


def join(out, f01, f02, f12):
    terms = []
    for (g1, g2), path in (((0, 1), f01), ((0, 2), f02), ((1, 2), f12)):
        for line in open(path):
            if line.strip():
                a, b, c = (int(x) for x in line.split())
                terms.append((a << GROUPS[g1][0], b << GROUPS[g2][0], c))
    with open(os.path.join(out, "qstart_naive.txt"), "w") as f:
        for a, b, c in terms:
            f.write(f"{a} {b} {c}\n")
    print(f"naive quadratic start: {len(terms)} terms -> {out}/qstart_naive.txt")


if __name__ == "__main__":
    if sys.argv[1] == "split":
        split(sys.argv[2], sys.argv[3])
    else:
        join(sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5])
