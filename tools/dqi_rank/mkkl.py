#!/usr/bin/env python3
"""mkkl.py -- the K x GF(2^24) product as a tensor, and its GF(8)-tower start.

GF(2^24) = K[w]/(q), so k * (u0 + u1 w) = (k u0) + (k u1) w: two K products sharing k (K = GF(2)[x]/(0x1053)).
Tensor 12 x 24 x 24: input u = u0 | u1 << 12, output k u0 | (k u1) << 12.  (Any K-linear basis of GF(2^24) gives an
equivalent tensor, so the rank is that of the frontier's K x GF(2^24) product.)

usage: mkkl.py base OUTDIR            writes OUTDIR/tensor.txt and start_school.txt for the 3 x 6 x 6 block
                                      "GF(8) scalar times a pair of GF(8) elements" (GF(8) = GF(2)[t]/(t^3+t+1))
       mkkl.py kl BASEFORMULA OUTDIR  writes OUTDIR/tensor.txt (12 x 24 x 24) and OUTDIR/start_tower.txt:
                                      K = GF(8)^4 evaluated at 7 points of GF(8), each point costs len(BASEFORMULA);
                                      built in tower coordinates and mapped into the 0x1053 basis, checked.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mkstart as ms   # noqa: E402  (GF(8) tower helpers, k_iso)


def write_tensor(path, n1, n2, n3, T):
    with open(path, "w") as f:
        f.write(f"{n1} {n2} {n3}\n" + " ".join(str(T[i][j]) for i in range(n1) for j in range(n2)) + "\n")


def write_terms(path, terms):
    with open(path, "w") as f:
        for a, b, c in terms:
            f.write(f"{a} {b} {c}\n")


def check(terms, T, n1, n2):
    return all(ms.xor_all(c for a, b, c in terms if a >> i & 1 and b >> j & 1) == T[i][j]
               for i in range(n1) for j in range(n2))


def base(out):
    T = [[(ms.m8(1 << i, 1 << j) if j < 3 else ms.m8(1 << i, 1 << (j - 3)) << 3) for j in range(6)] for i in range(3)]
    school = [(1 << i, 1 << j, T[i][j]) for i in range(3) for j in range(6)]
    assert check(school, T, 3, 6)
    os.makedirs(out, exist_ok=True)
    write_tensor(os.path.join(out, "tensor.txt"), 3, 6, 6, T)
    write_terms(os.path.join(out, "start_school.txt"), school)
    print("GF(8) x GF(8)^2 block: tensor and schoolbook start (18) written to", out)


def kl(base_path, out):
    bf = [tuple(int(v) for v in line.split()) for line in open(base_path) if line.strip()]
    for X in range(8):                                     # check the block formula exhaustively
        for Y in range(64):
            v = ms.xor_all(c for a, b, c in bf if bin(a & X).count("1") & 1 and bin(b & Y).count("1") & 1)
            assert v == ms.m8(X, Y & 7) | ms.m8(X, Y >> 3) << 3, "BASEFORMULA is not a formula for the block"
    P = 0x1053
    mulK = ms.make_mul(12, P)
    pw, inv = ms.k_iso(P)                                  # K (0x1053 basis) -> tower coordinates
    pts = list(range(1, 8))                                # 7 of the 8 points of GF(8)
    terms = []
    for p in pts:
        F = [sum(((ms.peval8(ms.t_poly(1 << k), p) >> l) & 1) << k for k in range(12)) for l in range(3)]
        L, den = [1], 1
        for q in pts:
            if q != p:
                L = ms.pmul8(L, [q, 1])
                den = ms.m8(den, p ^ q)
        Lg = ms.pmod8([ms.m8(c, ms.INV8[den]) for c in L], ms.G8)
        for a, b, c in bf:
            fa = ms.xor_all(F[l] for l in range(3) if a >> l & 1)          # on k (tower coordinates)
            fb0 = ms.xor_all(F[l] for l in range(3) if b >> l & 1)         # on u0
            fb1 = ms.xor_all(F[l] for l in range(3) if b >> (l + 3) & 1)   # on u1
            c0 = ms.t_mask([ms.m8(c & 7, cf) for cf in Lg])
            c1 = ms.t_mask([ms.m8(c >> 3, cf) for cf in Lg])
            terms.append((fa, fb0 | fb1 << 12, c0 | c1 << 12))

    def par(v):
        return bin(v).count("1") & 1

    def fun(a):                                            # functional on tower coords -> on 0x1053 coords
        return sum(par(a & pw[i]) << i for i in range(12))
    mapped = []
    for a, b, c in terms:
        mapped.append((fun(a), fun(b & 0xFFF) | fun(b >> 12) << 12, (inv[c & 0xFFF] if c & 0xFFF else 0) |
                       (inv[c >> 12] if c >> 12 else 0) << 12))
    mapped = [t for t in mapped if t[0] and t[1] and t[2]]
    T = [[(mulK(1 << i, 1 << j) if j < 12 else mulK(1 << i, 1 << (j - 12)) << 12) for j in range(24)]
         for i in range(12)]
    assert check(mapped, T, 12, 24), "composed start does not decompose the K x GF(2^24) tensor"
    os.makedirs(out, exist_ok=True)
    write_tensor(os.path.join(out, "tensor.txt"), 12, 24, 24, T)
    write_terms(os.path.join(out, "start_tower.txt"), mapped)
    print(f"K x GF(2^24) tensor and tower start of rank {len(mapped)} (7 points x {len(bf)}) checked; written to {out}")


if __name__ == "__main__":
    if sys.argv[1] == "base":
        base(sys.argv[2])
    else:
        kl(sys.argv[2], sys.argv[3])
