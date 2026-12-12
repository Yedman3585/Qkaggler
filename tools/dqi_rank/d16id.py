#!/usr/bin/env python3
"""d16id.py -- identify the D16 map's blocks as field products and build a naive bilinear-composed start.

usage: python3 -I d16id.py D16TARGET K42 OUTDIR
D16TARGET: qtarget.txt of the D16 map (36 -> 24); groups x = wires 0-11, y = 12-23, z = 24-35; out1 = bits 0-11,
out2 = bits 12-23.  K42: a 42-term formula for K = GF(2)[t]/(0x1053) ("a b c" per line).
Checks, with exact linear algebra:
  1. block x*z -> out1 is a field product up to bases: A(x,z) = S (phi(x) * z) with phi(x) = A_e0^-1 A_x in a field F'
     isomorphic to K; same for y*z -> out2;
  2. the x*y parts are B1(x,y) = A(x, L1 y) and B3(x,y) = C(y, L3 x) for linear L1, L3 (so out1 = A(x, z + L1 y),
     out2 = C(y, z + L3 x): two field products sharing the summand z).
Writes OUTDIR/qstart_naive84.txt (the two products, 84 ANDs) when both hold.
"""
import os
import sys

P = 0x1053


def read_target(path):
    v = open(path).read().split()
    n, m = int(v[0]), int(v[1])
    return n, m, [int(x) for x in v[2:2 + n * n]]


def par(v):
    return bin(v).count("1") & 1


# --- GF(2) matrices as lists of column bitmasks (n x n, column j = image of e_j)
def mat_vec(M, v):
    r = 0
    j = 0
    while v:
        if v & 1:
            r ^= M[j]
        v >>= 1
        j += 1
    return r


def mat_mul(A, B):
    return [mat_vec(A, c) for c in B]


def mat_inv(M, n):
    # solve M X = I column by column via Gaussian elimination on rows
    rows = [0] * n                      # rows[i] bit j = M[i][j]; augmented with identity in bits n..2n-1
    for j in range(n):
        for i in range(n):
            if M[j] >> i & 1:
                rows[i] |= 1 << j
    for i in range(n):
        rows[i] |= 1 << (n + i)
    r = 0
    for col in range(n):
        piv = next((k for k in range(r, n) if rows[k] >> col & 1), None)
        if piv is None:
            return None
        rows[r], rows[piv] = rows[piv], rows[r]
        for k in range(n):
            if k != r and rows[k] >> col & 1:
                rows[k] ^= rows[r]
        r += 1
    inv_rows = [rows[i] >> n for i in range(n)]   # inv_rows[i] bit j = Inv[i][j]
    return [sum(((inv_rows[i] >> j) & 1) << i for i in range(n)) for j in range(n)]


def solve(cols, target, n):
    """x with sum_j x_j cols[j] = target (cols are ints), or None."""
    basis = {}
    for j, c in enumerate(cols):
        comb = 1 << j
        while c:
            p = c.bit_length() - 1
            if p in basis:
                c ^= basis[p][0]
                comb ^= basis[p][1]
            else:
                basis[p] = (c, comb)
                break
    v, comb = target, 0
    while v:
        p = v.bit_length() - 1
        if p not in basis:
            return None
        v ^= basis[p][0]
        comb ^= basis[p][1]
    return comb


def identify(T, shift, name):
    """T[i][j] = out mask for (u_i, z_j); returns (A_e0, Bmats, Theta, v0) for out bits [shift, shift+12)."""
    n = 12

    def A_of(u):
        return [mat_vec_cols(T, u, j, shift) for j in range(n)]
    A0 = A_of(1)
    A0i = mat_inv(A0, n)
    assert A0i is not None, f"{name}: A_e0 singular"
    Bb = [mat_mul(A0i, A_of(1 << i)) for i in range(n)]
    for i in range(n):
        for j in range(n):
            assert mat_mul(Bb[i], Bb[j]) == mat_mul(Bb[j], Bb[i]), f"{name}: not commutative"

    def B_of(u):
        M = [0] * n
        for i in range(n):
            if u >> i & 1:
                M = [a ^ b for a, b in zip(M, Bb[i])]
        return M
    I = [1 << j for j in range(n)]

    def poly_at(M):                     # P(M) for the K modulus
        acc = [0] * n
        pw = I
        for k in range(13):
            if P >> k & 1:
                acc = [a ^ b for a, b in zip(acc, pw)]
            pw = mat_mul(M, pw)
        return acc
    theta = next((u for u in range(2, 1 << n) if not any(poly_at(B_of(u)))), None)
    assert theta is not None, f"{name}: no root of 0x1053 in F' (not a field isomorphic to K?)"
    print(f"{name}: commutative, root of 0x1053 found (u = {theta:#x})")
    return A0, Bb, B_of(theta), B_of


def mat_vec_cols(T, u, j, shift):
    r = 0
    for i in range(12):
        if u >> i & 1:
            r ^= (T[i][j] >> shift) & 0xFFF
    return r


def main():
    tgt, k42, out = sys.argv[1], sys.argv[2], sys.argv[3]
    n, m, A = read_target(tgt)
    X, Y, Z = 0, 12, 24
    Txz = [[A[(X + i) * n + Z + j] for j in range(12)] for i in range(12)]
    Tyz = [[A[(Y + i) * n + Z + j] for j in range(12)] for i in range(12)]
    Txy = [[A[(X + i) * n + Y + j] for j in range(12)] for i in range(12)]
    assert all((Txz[i][j] >> 12) == 0 for i in range(12) for j in range(12)), "x*z reaches out2"
    assert all((Tyz[i][j] & 0xFFF) == 0 for i in range(12) for j in range(12)), "y*z reaches out1"
    A0x, Bx, Thx, Bofx = identify(Txz, 0, "x*z -> out1")
    A0y, By, Thy, Bofy = identify(Tyz, 12, "y*z -> out2")
    # B1(x, y) = A(x, L1 y): for each y = e_k, out1 of x*y block equals A(x, w_k) for all x
    L1, L3 = [], []
    for k in range(12):
        # unknown w (12 bits): for all i, sum_j w_j Txz[i][j] = Txy[i][k] (low bits) -> stack i as 12-bit chunks
        cols = [sum(((Txz[i][j] & 0xFFF) << (12 * i)) for i in range(12)) for j in range(12)]
        tgtv = sum(((Txy[i][k] & 0xFFF) << (12 * i)) for i in range(12))
        w = solve(cols, tgtv, 12)
        L1.append(w)
    for k in range(12):
        # B3(x, y) = C(y, L3 x): for x = e_k, out2 of x*y block equals C(y, w_k) for all y
        cols = [sum((((Tyz[i][j] >> 12) & 0xFFF) << (12 * i)) for i in range(12)) for j in range(12)]
        tgtv = sum((((Txy[k][i] >> 12) & 0xFFF) << (12 * i)) for i in range(12))
        w = solve(cols, tgtv, 12)
        L3.append(w)
    ok1, ok3 = all(w is not None for w in L1), all(w is not None for w in L3)
    print("B1(x,y) = A(x, L1 y):", ok1, "| B3(x,y) = C(y, L3 x):", ok3)
    if not (ok1 and ok3):
        return
    print("L1 rank", rank_cols(L1), "L3 rank", rank_cols(L3))
    # naive start: out1 = A(x, z + L1 y) = A0x * (phi(x) * (z + L1 y)) in F'_x; out2 = C(y, z + L3 x) likewise.
    k42t = [tuple(int(v) for v in line.split()) for line in open(k42) if line.strip()]
    terms = []
    for (A0, Bb, Th, Bof, ug, sh, Lmat, lg) in ((A0x, Bx, Thx, Bofx, X, 0, L1, Y), (A0y, By, Thy, Bofy, Y, 12, L3, X)):
        v0 = 1
        kap = []                                  # kappa(t^i) = Th^i v0
        vec = v0
        for i in range(12):
            kap.append(vec)
            vec = mat_vec(Th, vec)
        kinv = mat_inv(kap, 12)
        assert kinv is not None
        phi = [mat_vec(Bb[i], v0) for i in range(12)]      # phi~(e_i) = B_{e_i} v0
        Mphi = mat_mul(kinv, phi)                           # x -> kappa^-1(phi~(x))
        for a, b, c in k42t:
            fa = sum(par(a & Mphi[i]) << i for i in range(12))        # functional on u (group ug)
            fb = sum(par(b & kinv[j]) << j for j in range(12))        # functional on w = z + L u'
            # w = z + L(lg-group input): functional on z is fb; on the other group: fb o L
            fl = sum(par(fb & Lmat[k]) << k for k in range(12))
            cc = mat_vec(A0, mat_vec(kap, c)) << sh
            l_form = fa << ug
            m_form = (fb << Z) | (fl << lg)
            terms.append((l_form, m_form, cc))
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "qstart_naive84.txt"), "w") as f:
        for l, mm, c in terms:
            f.write(f"{l} {mm} {c}\n")
    print(f"naive start with {len(terms)} ANDs written to {out}/qstart_naive84.txt")


def rank_cols(cols):
    basis = []
    for c in cols:
        for b in basis:
            if c ^ b < c:
                c ^= b
        if c:
            basis.append(c)
            basis.sort(reverse=True)
    return len(basis)


if __name__ == "__main__":
    main()
