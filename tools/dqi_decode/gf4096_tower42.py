"""Build and verify a rank-42 bilinear formula for GF(2^12) multiplication (modulus 0x1053, polynomial basis).

Tower view: K = GF(8)[y]/(min poly of alpha over GF(8)), alpha = x.  A product C(y) = A(y) B(y) of degree <= 6 is
recovered by Lagrange interpolation from its values at the 7 points {0, 1, b, ..., b^5} of GF(8); each value is a
GF(8) product, which costs 6 GF(2) products (Karatsuba-like).  So A*B = sum_{p,s} u_s(A(p)) v_s(B(p)) gamma_s L_p(alpha).

usage: python gf4096_tower42.py OUT.txt
Writes 42 lines "a b c" (12-bit hex masks): A*B = sum_t <a_t, A> <b_t, B> c_t over GF(2), in the polynomial basis
(bit i = coefficient of x^i).
"""
import sys

MOD = 0x1053


def mul(a, b):
    r = 0
    while b:
        if b & 1:
            r ^= a
        b >>= 1
        a <<= 1
        if a & 0x1000:
            a ^= MOD
    return r


def power(a, e):
    r = 1
    while e:
        if e & 1:
            r = mul(r, a)
        a = mul(a, a)
        e >>= 1
    return r


def inv(a):
    return power(a, 4094)


def solve_gf2(cols, target):
    """Solve sum_i s_i cols[i] = target over GF(2) (cols are ints); return the selection mask."""
    n = len(cols)
    rows = []  # (vector, combination)
    for i, c in enumerate(cols):
        rows.append([c, 1 << i])
    basis = {}
    for v, comb in rows:
        while v:
            p = v.bit_length() - 1
            if p in basis:
                bv, bc = basis[p]
                v ^= bv
                comb ^= bc
            else:
                basis[p] = (v, comb)
                break
    v, comb = target, 0
    while v:
        p = v.bit_length() - 1
        assert p in basis, 'not in span'
        bv, bc = basis[p]
        v ^= bv
        comb ^= bc
    return comb


def main():
    alpha = 2
    beta = power(alpha, 585)  # generator of GF(8) inside K
    assert power(beta, 8) == beta and beta != 1
    gf8 = [0] + [power(beta, k) for k in range(7)]
    # GF(2)-basis of K: beta^i alpha^j
    basis = [mul(power(beta, i), power(alpha, j)) for j in range(4) for i in range(3)]  # index 3*j + i

    def coords(a):
        """GF(8) coordinates A_0..A_3 of a in the GF(8)-basis 1, alpha, alpha^2, alpha^3."""
        comb = solve_gf2(basis, a)
        out = []
        for j in range(4):
            v = 0
            for i in range(3):
                if comb >> (3 * j + i) & 1:
                    v ^= power(beta, i)
            out.append(v)
        return out

    points = [0, 1] + [power(beta, k) for k in range(1, 6)]

    def evalp(a, p):
        c = coords(a)
        v, pk = 0, 1
        for j in range(4):
            v ^= mul(c[j], pk)
            pk = mul(pk, p)
        return v

    # GF(8) elements as 3-bit coordinates in basis 1, beta, beta^2
    b8 = [1, beta, mul(beta, beta)]

    def c8(u):
        return solve_gf2(b8, u)

    # 6-term formula for GF(8): products of the forms below; find gamma_s by solving on the basis
    forms = [(1, 1), (2, 2), (4, 4), (3, 3), (5, 5), (6, 6)]  # (u mask, v mask) on 3-bit coordinates
    # u*v = sum_s <f_s,u><f_s,v> gamma_s; solve for gamma via all 9 basis pairs (each a GF(8) equation)
    # unknown gamma_s in GF(8): linear system over GF(8) with 9 equations and 6 unknowns, solved over GF(2) bitwise
    gam_cols = []
    for s, (fu, fv) in enumerate(forms):
        col = []
        for i in range(3):
            for j in range(3):
                col.append(((fu >> i) & 1) & ((fv >> j) & 1))
        gam_cols.append(col)
    gammas = []
    # For each output coordinate bit k of GF(8): find selection of s such that sum_s col_s[i,j] * gamma_s,k = bit k of b8[i]*b8[j]
    sel = []
    for k in range(3):
        tgt = 0
        for idx, (i, j) in enumerate([(i, j) for i in range(3) for j in range(3)]):
            if c8(mul(b8[i], b8[j])) >> k & 1:
                tgt |= 1 << idx
        cols = [sum(c << idx for idx, c in enumerate(col)) for col in gam_cols]
        sel.append(solve_gf2(cols, tgt))
    for s in range(6):
        g = 0
        for k in range(3):
            if sel[k] >> s & 1:
                g ^= b8[k]
        gammas.append(g)
    for u in gf8:
        for v in gf8:
            acc = 0
            cu, cv = c8(u), c8(v)
            for s, (fu, fv) in enumerate(forms):
                if bin(cu & fu).count('1') & 1 and bin(cv & fv).count('1') & 1:
                    acc ^= gammas[s]
            assert acc == mul(u, v)
    # Lagrange basis values L_p(alpha)
    def lag(pi):
        num, den = 1, 1
        for pj in points:
            if pj != pi:
                num = mul(num, alpha ^ pj)
                den = mul(den, pi ^ pj)
        return mul(num, inv(den))
    terms = []
    for p in points:
        Lp = lag(p)
        for s, (fu, fv) in enumerate(forms):
            a_mask = 0
            for i in range(12):
                if bin(c8(evalp(1 << i, p)) & fu).count('1') & 1:
                    a_mask |= 1 << i
            b_mask = 0
            for i in range(12):
                if bin(c8(evalp(1 << i, p)) & fv).count('1') & 1:
                    b_mask |= 1 << i
            terms.append((a_mask, b_mask, mul(gammas[s], Lp)))
    # verify on all basis pairs
    for i in range(12):
        for j in range(12):
            acc = 0
            for a, b, c in terms:
                if a >> i & 1 and b >> j & 1:
                    acc ^= c
            assert acc == mul(1 << i, 1 << j), (i, j)
    with open(sys.argv[1], 'w') as f:
        for a, b, c in terms:
            f.write(f'{a:03x} {b:03x} {c:03x}\n')
    print(len(terms), 'terms verified')


if __name__ == '__main__':
    main()
