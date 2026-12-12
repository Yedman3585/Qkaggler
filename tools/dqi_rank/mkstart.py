#!/usr/bin/env python3
"""mkstart.py -- GF(2^n) multiplication tensors over GF(2) and starting decompositions for flip.cpp.

usage: mkstart.py N OUTDIR
  N = 12: K = GF(2)[x]/(0x1053), the DQI verifier's field (polynomial basis, bit i = coefficient of x^i).
          Starts: schoolbook (144 terms) and 8 rank-42 tower formulas.  The tower is GF(8)^4: a product of two degree-3
          polynomials over GF(8) is interpolated from 7 of the 8 points of GF(8) (one start per left-out point), each
          GF(8) product costs 6 (Karatsuba).  The formulas are built in the tower basis and mapped into the polynomial
          basis of K by a field isomorphism (x -> a root theta of 0x1053 in the tower).
  other N: GF(2)[x]/(smallest irreducible of degree N), schoolbook start only (benchmarks).
Every decomposition is checked against the tensor before it is written.
Output: OUTDIR/tensor.txt ("n n n" then the n*n masks of e_i * e_j, row-major), OUTDIR/start_*.txt ("a b c" per line).
"""
import os
import sys
from itertools import product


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


def make_mul(n, P):
    def mul(x, y):
        r = 0
        for i in range(n):
            if y >> i & 1:
                r ^= x << i
        for i in range(2 * n - 2, n - 1, -1):
            if r >> i & 1:
                r ^= P << (i - n)
        return r
    return mul


def check(terms, M, n):
    for i in range(n):
        for j in range(n):
            if xor_all(c for a, b, c in terms if a >> i & 1 and b >> j & 1) != M[i][j]:
                return False
    return True


# ---------------------------------------------------------------- tower GF(8)^4 (n = 12 only)
T3 = 0b1011                                       # GF(8) = GF(2)[t]/(t^3 + t + 1)


def m8(a, b):
    r = 0
    for i in range(3):
        if b >> i & 1:
            r ^= a << i
    for i in (4, 3):
        if r >> i & 1:
            r ^= T3 << (i - 3)
    return r


INV8 = {a: next(b for b in range(1, 8) if m8(a, b) == 1) for a in range(1, 8)}


def pmul8(p, q):
    r = [0] * (len(p) + len(q) - 1)
    for i, a in enumerate(p):
        for j, b in enumerate(q):
            r[i + j] ^= m8(a, b)
    return r


def pmod8(p, g):
    p = list(p)
    dg = len(g) - 1
    inv = INV8[g[-1]]
    for i in range(len(p) - 1, dg - 1, -1):
        if p[i]:
            f = m8(p[i], inv)
            for j in range(dg + 1):
                p[i - dg + j] ^= m8(f, g[j])
    return (p + [0] * dg)[:dg]


def peval8(p, x):
    r = 0
    for c in reversed(p):
        r = m8(r, x) ^ c
    return r


def irreducible8_4(g):
    if any(peval8(g, x) == 0 for x in range(8)):
        return False
    for a in range(8):
        for b in range(8):
            q = [b, a, 1]
            if all(peval8(q, x) for x in range(8)) and not any(pmod8(g, q)):
                return False
    return True


G8 = next([c0, c1, c2, c3, 1] for c3 in range(8) for c2 in range(8) for c1 in range(8) for c0 in range(1, 8)
          if irreducible8_4([c0, c1, c2, c3, 1]))


def t_poly(mask):
    return [(mask >> (3 * i)) & 7 for i in range(4)]


def t_mask(poly):
    poly = (list(poly) + [0] * 4)[:4]
    return sum(c << (3 * i) for i, c in enumerate(poly))


def tmul(x, y):
    return t_mask(pmod8(pmul8(t_poly(x), t_poly(y)), G8))


U = [(0,), (1,), (2,), (0, 1), (0, 2), (1, 2)]   # Karatsuba forms on the 3 bits of a GF(8) element


def form(u, X):
    return sum(X >> l & 1 for l in u) & 1


def kar_w():
    """W_t with X*Y = sum_t form_t(X) form_t(Y) W_t for all X, Y in GF(8)."""
    for W in product(range(8), repeat=6):
        if all(xor_all(W[t] for t in range(6) if form(U[t], X) & form(U[t], Y)) == m8(X, Y)
               for X in range(8) for Y in range(8)):
            return W
    raise SystemExit("no Karatsuba reconstruction")


def tower42(skip, W):
    pts = [p for p in range(8) if p != skip]
    terms = []
    for p in pts:
        # F[l]: bit l of A(p) as a functional on the 12 tower coordinates of A
        F = [sum(((peval8(t_poly(1 << k), p) >> l) & 1) << k for k in range(12)) for l in range(3)]
        L, den = [1], 1                            # Lagrange basis polynomial of p over the 7 points
        for q in pts:
            if q != p:
                L = pmul8(L, [q, 1])
                den = m8(den, p ^ q)
        Lg = pmod8([m8(c, INV8[den]) for c in L], G8)
        for u, w in zip(U, W):
            a = xor_all(F[l] for l in u)
            terms.append((a, a, t_mask([m8(w, cf) for cf in Lg])))
    return terms


def k_iso(P):
    """Field isomorphism GF(2)[x]/(P) -> tower, x -> theta (a root of P in the tower): images of x^i and the inverse map."""
    n = 12

    def tpow(x, e):
        r = 1
        for _ in range(e):
            r = tmul(r, x)
        return r
    theta = next(th for th in range(2, 1 << n) if xor_all(tpow(th, i) for i in range(n + 1) if P >> i & 1) == 0)
    pw = [tpow(theta, i) for i in range(n)]               # Phi(x^i) in tower coordinates
    inv = {}
    for x in range(1 << n):
        inv[xor_all(pw[i] for i in range(n) if x >> i & 1)] = x
    assert len(inv) == 1 << n
    return pw, inv


def to_k_basis(terms, iso):
    """Map a tower-basis decomposition into the polynomial basis of K."""
    pw, inv = iso

    def par(v):
        return bin(v).count("1") & 1
    return [(sum(par(a & pw[i]) << i for i in range(12)), sum(par(b & pw[i]) << i for i in range(12)), inv[c])
            for a, b, c in terms]


def write(path, terms):
    with open(path, "w") as f:
        for a, b, c in terms:
            f.write(f"{a} {b} {c}\n")


def main():
    n, out = int(sys.argv[1]), sys.argv[2]
    P = 0x1053 if n == 12 else next(p for p in range((1 << n) + 1, 1 << (n + 1), 2) if irreducible2(p))
    assert irreducible2(P)
    mul = make_mul(n, P)
    M = [[mul(1 << i, 1 << j) for j in range(n)] for i in range(n)]
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "tensor.txt"), "w") as f:
        f.write(f"{n} {n} {n}\n" + " ".join(str(M[i][j]) for i in range(n) for j in range(n)) + "\n")
    school = [(1 << i, 1 << j, M[i][j]) for i in range(n) for j in range(n)]
    assert check(school, M, n)
    write(os.path.join(out, "start_school.txt"), school)
    msg = f"GF(2^{n}) modulus {P:#x}: tensor, schoolbook start ({n * n})"
    if n == 12:
        W = kar_w()
        iso = k_iso(P)
        for skip in range(8):
            t = to_k_basis(tower42(skip, W), iso)
            assert len(t) == 42 and check(t, M, n), skip
            write(os.path.join(out, f"start_t8_{skip}.txt"), t)
        msg += ", 8 tower starts of rank 42"
    print(msg + "; all checked; written to", out)


if __name__ == "__main__":
    main()
