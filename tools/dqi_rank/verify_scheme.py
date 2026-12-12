#!/usr/bin/env python3
"""verify_scheme.py -- independent check of a bilinear multiplication formula for GF(2)[x]/(P).

usage: verify_scheme.py SCHEME [P=0x1053]
SCHEME: lines "a b c" (decimal masks).  The formula claims x*y = sum_t <a_t,x> <b_t,y> c_t (bit i = coefficient of x^i)
for all x, y.  Checked on all pairs of basis vectors (which proves it, by bilinearity) and on 20000 random pairs.
"""
import random
import sys


def main():
    path = sys.argv[1]
    P = int(sys.argv[2], 0) if len(sys.argv) > 2 else 0x1053
    n = P.bit_length() - 1

    def mul(x, y):
        r = 0
        while y:
            if y & 1:
                r ^= x
            y >>= 1
            x <<= 1
            if x >> n & 1:
                x ^= P
        return r

    terms = [tuple(int(v) for v in line.split()) for line in open(path) if line.strip()]
    lim = 1 << n
    assert all(0 < a < lim and 0 < b < lim and 0 < c < lim for a, b, c in terms), "factor out of range or zero"

    def formula(x, y):
        r = 0
        for a, b, c in terms:
            if bin(a & x).count("1") & 1 and bin(b & y).count("1") & 1:
                r ^= c
        return r
    bad = [(i, j) for i in range(n) for j in range(n) if formula(1 << i, 1 << j) != mul(1 << i, 1 << j)]
    rng = random.Random(12345)
    bad_rand = 0
    for _ in range(20000):
        x, y = rng.randrange(lim), rng.randrange(lim)
        bad_rand += formula(x, y) != mul(x, y)
    ok = not bad and not bad_rand
    print(f"{path}: {len(terms)} terms, GF(2^{n}) modulus {P:#x}: basis pairs wrong {len(bad)}, random pairs wrong "
          f"{bad_rand}/20000 -> {'VALID' if ok else 'INVALID'}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
