#!/usr/bin/env python3
"""mktower.py -- evaluation-tower start for multiplication in GF(2^(k*m)) = GF(2^k)[y]/(g), g irreducible of degree m.

usage: mktower.py K M BASE OUTDIR
  BASE: a bilinear formula for GF(2)[t]/(Pk) (Pk = smallest irreducible of degree K), lines "a b c" (decimal masks):
        X*Y = sum_s <a_s,X> <b_s,Y> c_s.
A product of two polynomials of degree < M over GF(2^K) is interpolated from its values at 2M-1 points of GF(2^K) (needs
2^K >= 2M-1); each value costs len(BASE) products.  Rank = (2M-1) * len(BASE).
Element encoding (tower basis): bit K*i + l = bit l of the coefficient of y^i.  The tensor is built in the same basis.
Writes OUTDIR/tensor.txt and OUTDIR/start_tower.txt (checked against the tensor).
"""
import os
import sys


def xor_all(vals):
    r = 0
    for v in vals:
        r ^= v
    return r


def pmod2(a, b):
    db = b.bit_length() - 1
    while a and a.bit_length() - 1 >= db:
        a ^= b << (a.bit_length() - 1 - db)
    return a


def irreducible2(p):
    n = p.bit_length() - 1
    return all(pmod2(p, q) for d in range(1, n // 2 + 1) for q in range(1 << d, 1 << (d + 1)))


def main():
    K, M, base_path, out = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3], sys.argv[4]
    Pk = next(p for p in range((1 << K) + 1, 1 << (K + 1), 2) if irreducible2(p))
    Q = 1 << K

    def fm(a, b):                                   # GF(2^K) product
        r = 0
        for i in range(K):
            if b >> i & 1:
                r ^= a << i
        for i in range(2 * K - 2, K - 1, -1):
            if r >> i & 1:
                r ^= Pk << (i - K)
        return r
    inv = {a: next(b for b in range(1, Q) if fm(a, b) == 1) for a in range(1, Q)}
    base = [tuple(int(v) for v in line.split()) for line in open(base_path) if line.strip()]
    for X in range(Q):                              # check the base formula exhaustively
        for Y in range(Q):
            v = xor_all(c for a, b, c in base if bin(a & X).count("1") & 1 and bin(b & Y).count("1") & 1)
            assert v == fm(X, Y), "BASE is not a formula for GF(2^K)"

    def pmul(p, q):
        r = [0] * (len(p) + len(q) - 1)
        for i, a in enumerate(p):
            for j, b in enumerate(q):
                r[i + j] ^= fm(a, b)
        return r

    def pmod(p, g):
        p = list(p)
        dg = len(g) - 1
        for i in range(len(p) - 1, dg - 1, -1):
            if p[i]:
                f = fm(p[i], inv[g[-1]])
                for j in range(dg + 1):
                    p[i - dg + j] ^= fm(f, g[j])
        return (p + [0] * dg)[:dg]

    def peval(p, x):
        r = 0
        for c in reversed(p):
            r = fm(r, x) ^ c
        return r

    def irreducible_m(g):                           # no factor of degree <= M/2 (brute force over monic polys)
        from itertools import product
        for d in range(1, M // 2 + 1):
            for cs in product(range(Q), repeat=d):
                q = list(cs) + [1]
                if not any(pmod(g, q)):
                    return False
        return True
    from itertools import product
    g = None
    for cs in product(range(Q), repeat=M):
        if cs[0] == 0:
            continue
        cand = list(cs) + [1]
        if any(peval(cand, x) == 0 for x in range(Q)):
            continue
        if irreducible_m(cand):
            g = cand
            break
    n = K * M

    def to_poly(mask):
        return [(mask >> (K * i)) & (Q - 1) for i in range(M)]

    def to_mask(poly):
        poly = (list(poly) + [0] * M)[:M]
        return sum(c << (K * i) for i, c in enumerate(poly))

    def tmul(x, y):
        return to_mask(pmod(pmul(to_poly(x), to_poly(y)), g))
    T = [[tmul(1 << i, 1 << j) for j in range(n)] for i in range(n)]
    assert 2 * M - 1 <= Q
    pts = list(range(2 * M - 1))
    terms = []
    for p in pts:
        F = [sum(((peval(to_poly(1 << kk), p) >> l) & 1) << kk for kk in range(n)) for l in range(K)]
        L, den = [1], 1
        for q in pts:
            if q != p:
                L = pmul(L, [q, 1])
                den = fm(den, p ^ q)
        Lg = pmod([fm(c, inv[den]) for c in L], g)
        for a, b, c in base:
            fa = xor_all(F[l] for l in range(K) if a >> l & 1)
            fb = xor_all(F[l] for l in range(K) if b >> l & 1)
            terms.append((fa, fb, to_mask([fm(c, cf) for cf in Lg])))
    for i in range(n):                              # check against the tensor
        for j in range(n):
            v = xor_all(c for a, b, c in terms if a >> i & 1 and b >> j & 1)
            assert v == T[i][j], (i, j)
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "tensor.txt"), "w") as f:
        f.write(f"{n} {n} {n}\n" + " ".join(str(T[i][j]) for i in range(n) for j in range(n)) + "\n")
    with open(os.path.join(out, "start_tower.txt"), "w") as f:
        for a, b, c in terms:
            f.write(f"{a} {b} {c}\n")
    print(f"GF(2^{n}) = GF(2^{K})[y]/{g} (GF(2^{K}) modulus {Pk:#x}): tower start of rank {len(terms)} checked; "
          f"written to {out}")


if __name__ == "__main__":
    main()
