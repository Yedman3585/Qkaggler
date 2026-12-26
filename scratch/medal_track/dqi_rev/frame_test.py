"""Frame hypothesis test for the a2171054 failures (DQI reverse engineering, 25.12).

Hypothesis: the decoder evaluates intermediate Euclid polynomials at a fixed point beta of GF(2^24) (a "frame") and
divides by the value; it fails when that value is zero.  Then every failing shot has an intermediate polynomial with
the minimal polynomial of beta over GF(4096) (an irreducible quadratic, or a linear factor if beta is in GF(4096)) as
a factor, and the same factor recurs across failing shots while clean shots show it only by chance.

For every shot (pos/val from `dqi_euclid --idx`) we rebuild S, run the Euclid on (x^70, S) in two conventions (S(x) =
sum S_(j+1) x^j and its reverse) and collect, for the remainders r_i, cofactors t_i and s_i, the set of linear factors
(roots in GF(4096)) and monic irreducible quadratic factors.  Then count how many failing / clean shots contain each.

usage: python frame_test.py tables.bin fail_truepos.txt clean_truepos.txt [MAXCLEAN]
"""
import random
import re
import struct
import sys
from collections import defaultdict

import numpy as np

AL = LG = None
ORD = 4095
N = 70


def load_tables(path):
    global AL, LG, ORD, N
    b = open(path, "rb").read()
    m, n, degree, kmax = struct.unpack_from("<4i", b, 0)
    off = 16 + 8 * (kmax + 1)
    ORD = (1 << degree) - 1
    AL = [int(x) for x in np.frombuffer(b, dtype="<i4", count=ORD, offset=off)]
    LG = [int(x) for x in np.frombuffer(b, dtype="<i4", count=ORD + 1, offset=off + 4 * ORD)]
    N = n


def gmul(a, b):
    if a == 0 or b == 0:
        return 0
    return AL[(LG[a] + LG[b]) % ORD]


def ginv(a):
    return AL[(ORD - LG[a]) % ORD]


def gsq(a):
    return gmul(a, a)


def trim(p):
    while p and p[-1] == 0:
        p.pop()
    return p


def pmod(a, m):
    a = trim(list(a))
    dm = len(m) - 1
    inv = ginv(m[-1])
    while len(a) - 1 >= dm and a:
        c = gmul(a[-1], inv)
        sh = len(a) - 1 - dm
        for i in range(dm + 1):
            if m[i]:
                a[i + sh] ^= gmul(c, m[i])
        trim(a)
    return a


def pdivexact(a, m):
    a = trim(list(a))
    dm = len(m) - 1
    inv = ginv(m[-1])
    q = [0] * max(0, len(a) - dm)
    while len(a) - 1 >= dm and a:
        c = gmul(a[-1], inv)
        sh = len(a) - 1 - dm
        q[sh] = c
        for i in range(dm + 1):
            if m[i]:
                a[i + sh] ^= gmul(c, m[i])
        trim(a)
    assert not a, "not exact"
    return trim(q)


def pmulmod(a, b, m):
    r = [0] * (len(a) + len(b))
    for i, x in enumerate(a):
        if x:
            for j, y in enumerate(b):
                if y:
                    r[i + j] ^= gmul(x, y)
    return pmod(r, m)


def pgcd(a, b):
    a, b = trim(list(a)), trim(list(b))
    while b:
        a, b = b, pmod(a, b)
    if not a:
        return a
    inv = ginv(a[-1])
    return [gmul(x, inv) for x in a]


def frob_mod(p, m):
    """p(x)^2 mod m."""
    r = [0] * (2 * len(p))
    for i, x in enumerate(p):
        if x:
            r[2 * i] = gsq(x)
    return pmod(r, m)


def x_pow_2k_mod(m, k):
    p = pmod([0, 1], m)
    for _ in range(k):
        p = frob_mod(p, m)
    return p


def padd(a, b):
    r = [0] * max(len(a), len(b))
    for i, x in enumerate(a):
        r[i] ^= x
    for i, x in enumerate(b):
        r[i] ^= x
    return trim(r)


def split_quadratics(h, rng):
    """h: product of distinct monic irreducible quadratics over GF(4096).  Returns their list."""
    if len(h) - 1 <= 2:
        return [tuple(h)] if len(h) - 1 == 2 else []
    while True:
        a = trim([rng.randrange(4096) for _ in range(len(h) - 1)])
        if len(a) < 2:
            continue
        # absolute trace GF(q^2)/GF(2): sum_{j<24} a^(2^j) mod h
        t, s = list(a), list(a)
        for _ in range(23):
            s = frob_mod(s, h)
            t = padd(t, s)
        g = pgcd(h, t)
        if 0 < len(g) - 1 < len(h) - 1:
            return split_quadratics(g, rng) + split_quadratics(pdivexact(h, g), rng)


def factors(p, rng):
    """(set of roots in GF(4096), set of monic irreducible quadratic factors) of p."""
    p = trim(list(p))
    if len(p) - 1 < 1:
        return set(), set()
    inv = ginv(p[-1])
    p = [gmul(x, inv) for x in p]
    xq = x_pow_2k_mod(p, 12)
    g1 = pgcd(p, padd(xq, [0, 1]))
    xq2 = xq
    for _ in range(12):
        xq2 = frob_mod(xq2, p)
    g2 = pgcd(p, padd(xq2, [0, 1]))
    roots = set()
    if len(g1) - 1 >= 1:
        for v in range(4096):  # brute-force roots of g1 (degree small for intermediate polynomials)
            acc = 0
            for c in reversed(g1):
                acc = gmul(acc, v) ^ c
            if acc == 0:
                roots.add(v)
    quads = set()
    if len(g2) - 1 > len(g1) - 1:
        h = pdivexact(g2, g1) if len(g1) - 1 >= 1 else g2
        quads = set(split_quadratics(h, rng))
    return roots, quads


def syndrome(pv):
    s = [0] * N
    for p, v in pv:
        for row in range(1, N + 1):
            s[row - 1] ^= AL[(LG[v] + row * p) % ORD]
    return s


def euclid_polys(s, rev):
    a = [0] * N + [1]
    b = trim(list(reversed(s)) if rev else list(s))
    t0, t1 = [], [1]
    s0, s1 = [1], []
    out = [("r", 0, list(b))]
    i = 0
    while len(b) - 1 >= N // 2:
        i += 1
        db = len(b) - 1
        inv = ginv(b[-1])
        q = [0] * (len(a) - db)
        a = list(a)
        while len(a) - 1 >= db and a:
            c = gmul(a[-1], inv)
            sh = len(a) - 1 - db
            q[sh] = c
            for j in range(db + 1):
                if b[j]:
                    a[j + sh] ^= gmul(c, b[j])
            trim(a)
        qt = [0] * (len(q) + len(t1))
        for x_i, x in enumerate(q):
            if x:
                for y_i, y in enumerate(t1):
                    if y:
                        qt[x_i + y_i] ^= gmul(x, y)
        tn = padd(t0, trim(qt))
        qs = [0] * (len(q) + len(s1) + 1)
        for x_i, x in enumerate(q):
            if x:
                for y_i, y in enumerate(s1):
                    if y:
                        qs[x_i + y_i] ^= gmul(x, y)
        sn = padd(s0, trim(qs))
        out += [("r", i, list(a)), ("t", i, tn), ("s", i, sn)]
        a, b = b, a
        t0, t1 = t1, tn
        s0, s1 = s1, sn
    return out


def read_true(path):
    out = {}
    lines = open(path).read().split("\n")
    for i, line in enumerate(lines):
        mm = re.match(r"^(\d+) k(\d+)", line)
        if mm and i + 1 < len(lines) and "pos/val:" in lines[i + 1]:
            out[int(mm.group(1))] = [tuple(map(int, x.split("/"))) for x in lines[i + 1].split(":")[1].split()]
    return out


def shot_factor_sets(pv, rng):
    res = {}
    for rev in (False, True):
        lin, quad = set(), set()
        for kind, i, p in euclid_polys(syndrome(pv), rev):
            if kind == "t" and len(p) - 1 >= len(pv) - 0 and False:
                pass
            r, q = factors(p, rng)
            if kind == "t":
                r = {x for x in r}  # the final t has the true locator roots (inverses of positions); keep, filtered later
            lin |= {(kind, x) for x in r}
            quad |= {(kind, x) for x in q}
        res[rev] = (lin, quad)
    return res


def main():
    load_tables(sys.argv[1])
    fails = read_true(sys.argv[2])
    clean = read_true(sys.argv[3])
    maxclean = int(sys.argv[4]) if len(sys.argv) > 4 else 60
    rng = random.Random(1)
    clean_items = list(clean.items())[:maxclean]
    for rev in (False, True):
        cnt_f_q, cnt_f_l = defaultdict(int), defaultdict(int)
        per = {}
        for idx, pv in fails.items():
            lin, quad = shot_factor_sets(pv, rng)[rev]
            per[idx] = (lin, quad)
            for x in quad:
                cnt_f_q[x] += 1
            for x in lin:
                cnt_f_l[x] += 1
        cnt_c_q, cnt_c_l = defaultdict(int), defaultdict(int)
        for idx, pv in clean_items:
            lin, quad = shot_factor_sets(pv, rng)[rev]
            for x in quad:
                cnt_c_q[x] += 1
            for x in lin:
                cnt_c_l[x] += 1
        nf, nc = len(fails), len(clean_items)
        print(f"== convention {'reversed' if rev else 'forward'}: {nf} failing, {nc} clean shots")
        print("   quadratic factors per failing shot:", [len(per[i][1]) for i in per])
        top = sorted(cnt_f_q.items(), key=lambda kv: -kv[1])[:8]
        for k, v in top:
            print(f"   quad {k}: in {v}/{nf} failing, {cnt_c_q.get(k, 0)}/{nc} clean")
        topl = sorted(cnt_f_l.items(), key=lambda kv: -kv[1])[:8]
        for k, v in topl:
            print(f"   lin  {k}: in {v}/{nf} failing, {cnt_c_l.get(k, 0)}/{nc} clean")


if __name__ == "__main__":
    main()
