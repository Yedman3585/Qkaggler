#!/usr/bin/env python3
"""qverify.py -- independent check of a quadratic (AND-count) formula for multiplication in GF(2)[x]/(P).

usage: qverify.py FORMULA P
FORMULA: lines "l m c" (decimal): z = x | y << n, F(z) = sum_t c_t (l_t . z)(m_t . z) over GF(2) (Boolean ANDs).
Valid iff F(z) + x*y is an affine function of z (the affine part is then removed with CNOTs and NOTs).  Checked
exactly: the quadratic part of F + x*y must vanish, i.e. D(z1, z2) = G(z1+z2) + G(z1) + G(z2) + G(0) = 0 on all
pairs of basis vectors (which proves it), plus 20000 random pairs.  Prints the affine correction's size.
"""
import random
import sys


def main():
    terms = [tuple(int(v) for v in line.split()) for line in open(sys.argv[1]) if line.strip()]
    P = int(sys.argv[2], 0)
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

    def par(v):
        return bin(v).count("1") & 1

    def G(z):
        r = 0
        for l, m, c in terms:
            if par(l & z) and par(m & z):
                r ^= c
        return r ^ mul(z & ((1 << n) - 1), z >> n)

    N = 2 * n
    g0 = G(0)
    bad = 0
    for i in range(N):
        for j in range(i + 1, N):
            a, b = 1 << i, 1 << j
            bad += (G(a ^ b) ^ G(a) ^ G(b) ^ g0) != 0
    rng = random.Random(7)
    badr = 0
    for _ in range(20000):
        a, b = rng.randrange(1 << N), rng.randrange(1 << N)
        badr += (G(a ^ b) ^ G(a) ^ G(b) ^ g0) != 0
    lin = sum(1 for i in range(N) if G(1 << i) ^ g0)
    ok = bad == 0 and badr == 0
    print(f"{sys.argv[1]}: {len(terms)} ANDs, GF(2^{n}) modulus {P:#x}: quadratic residue on basis pairs {bad}, random "
          f"{badr}/20000; affine correction touches {lin} input bits -> {'VALID' if ok else 'INVALID'}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
