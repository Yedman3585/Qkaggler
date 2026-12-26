"""Numerical check of the generalised F3 (20.12.2026): no CF update keeps a node chart, for any (d, mu).

Over K = GF(2^12), random data.  A block M(x) (2x2 polynomial matrix) preserves the Wronskian chart at a live
node r (irreducible of degree d) iff it is projectively stationary at every root of r:
all 2x2 minors of [vec M | vec M'] vanish mod r.  The trace part of that condition is (det M)' = 0 mod r.

Tests:
  A  elementary Thiele steps [[P, q], [1, 0]] (q = r, P = f mod r) along a full run, at every live node;
  B  balanced blocks (reduced basis of {(N, D): N = f D mod s}) consuming one whole node s = r^mu,
     at every other live node -- this covers d >= 3, which does not factor over K into 2-value steps;
  C  square blocks s = r^2 (trace condition holds by construction), sl2 part checked;
  +  positive control: the gauge step [[P~, x^2], [1, 0]], P~ = a + b x + b x^2 h(x), with h' = 1/x^2 at the live
     nodes, must be detected as stationary (and its degree is reported: the loophole's cost).
Run: python chart_dmu.py [seed]
"""
import random
import sys

# ---------------------------------------------------------------- GF(2^12)
MOD = 0x1053                      # x^12 + x^6 + x^4 + x + 1
EXP, LOG = [0] * 8190, [0] * 4096
v = 1
for i in range(4095):
    EXP[i] = v
    LOG[v] = i
    v <<= 1
    if v & 0x1000:
        v ^= MOD
assert len(set(EXP[:4095])) == 4095, "modulus not primitive"
for i in range(4095, 8190):
    EXP[i] = EXP[i - 4095]


def mul(a, b):
    return 0 if a == 0 or b == 0 else EXP[LOG[a] + LOG[b]]


def inv(a):
    return EXP[4095 - LOG[a]]


# ---------------------------------------------------------------- polynomials over K (low -> high)
def trim(a):
    while a and a[-1] == 0:
        a.pop()
    return a


def padd(a, b):
    n = max(len(a), len(b))
    return trim([(a[i] if i < len(a) else 0) ^ (b[i] if i < len(b) else 0) for i in range(n)])


def pmul(a, b):
    if not a or not b:
        return []
    out = [0] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        if x:
            lx = LOG[x]
            for j, y in enumerate(b):
                if y:
                    out[i + j] ^= EXP[lx + LOG[y]]
    return trim(out)


def pdivmod(a, b):
    a = a[:]
    q = [0] * max(0, len(a) - len(b) + 1)
    il = inv(b[-1])
    while len(a) >= len(b) and a:
        c = mul(a[-1], il)
        s = len(a) - len(b)
        q[s] = c
        for j, y in enumerate(b):
            a[s + j] ^= mul(c, y)
        trim(a)
    return trim(q), a


def pmod(a, b):
    return pdivmod(a, b)[1]


def pderiv(a):
    return trim([a[i] if i % 2 == 1 else 0 for i in range(1, len(a))])


def pinvmod(a, m):
    r0, r1, s0, s1 = m[:], pmod(a, m), [], [1]
    while r1:
        q, r = pdivmod(r0, r1)
        r0, r1, s0, s1 = r1, r, s1, padd(s0, pmul(q, s1))
    assert len(r0) == 1, "not a unit"
    return pmod(pmul(s0, [inv(r0[0])]), m)


def ppow(a, e):
    out = [1]
    for _ in range(e):
        out = pmul(out, a)
    return out


def rand_poly(n):
    return trim([random.randrange(4096) for _ in range(n)])


def irreducible(r):
    d = len(r) - 1
    x = [0, 1]

    def frob(p):                  # p^4096 mod r
        for _ in range(12):
            p = pmod(pmul(p, p), r)
        return p
    xp, pw = x, []
    for _ in range(d):
        xp = frob(xp)
        pw.append(xp)
    if pw[-1] != pmod(x, r):
        return False
    for p in {2, 3, 5, 7}:
        if d % p == 0:
            t = padd(pw[d // p - 1], x)
            g0, g1 = r[:], pmod(t, r)
            while g1:
                g0, g1 = g1, pmod(g0, g1)
            if len(g0) > 1:
                return False
    return True


def rand_irred(d):
    if d == 1:
        return [0, 1]             # the node at 0: K* is taken by error positions
    while True:
        r = rand_poly(d) + [1]
        if len(r) == d + 1 and r[0] and irreducible(r):
            return r


# ---------------------------------------------------------------- stationarity of a block at a live node
def stationary(M, r):
    """M = [[a, b], [c, e]] polynomials.  True iff [M] has zero differential at all roots of r."""
    V = [M[0][0], M[0][1], M[1][0], M[1][1]]
    Vd = [pderiv(p) for p in V]
    for i in range(4):
        for j in range(i + 1, 4):
            if pmod(padd(pmul(V[i], Vd[j]), pmul(V[j], Vd[i])), r):
                return False
    return True


def trace_ok(M, r):
    det = padd(pmul(M[0][0], M[1][1]), pmul(M[0][1], M[1][0]))
    return not pmod(pderiv(det), r)


def balanced_block(f, s):
    """Reduced basis of {(N, D): N = f D mod s}: Euclid on (s, f) stopped at half degree."""
    m = len(s) - 1
    r0, r1, v0, v1 = s[:], pmod(f, s), [], [1]
    while len(r1) - 1 >= (m + 1) // 2:
        q, r = pdivmod(r0, r1)
        r0, r1, v0, v1 = r1, r, v1, padd(v0, pmul(q, v1))
    return [[r0, r1], [v0, v1]]


# ---------------------------------------------------------------- tests
def config_nodes(spec):
    """spec: list of (d, mu).  Distinct irreducibles; at most one d = 1 node (the point 0)."""
    nodes, seen = [], set()
    for d, mu in spec:
        while True:
            r = rand_irred(d)
            if tuple(r) not in seen:
                seen.add(tuple(r))
                break
        nodes.append([r, mu, rand_poly(d * mu)])       # [r, multiplicity left, jet f mod r^mu]
    return nodes


def test_A(spec):
    nodes = config_nodes(spec)
    pairs = stat = tr = 0
    order = [i for i, (_, mu) in enumerate(spec) for _ in range(mu)]   # consume node by node
    for c in order:
        r, m, f = nodes[c]
        P = pmod(f, r)
        mat = [[P, r], [[1], []]]                      # f_k = P + r / f_{k+1}
        for j, (rj, mj, fj) in enumerate(nodes):
            if j == c or mj == 0:
                continue
            pairs += 1
            stat += stationary(mat, rj)
            tr += trace_ok(mat, rj)
            mod = ppow(rj, mj)
            nodes[j][2] = pmod(pmul(r, pinvmod(padd(fj, P), mod)), mod)
        h = pdivmod(padd(f, P), r)
        assert not h[1]
        if m - 1 > 0:
            mod = ppow(r, m - 1)
            nodes[c][2] = pinvmod(pmod(h[0], mod), mod)
        nodes[c][1] = m - 1
    return pairs, stat, tr


def test_B(spec, power=None):
    """Each node in turn is consumed by one balanced block (s = r^mu, or r^power); the others are live."""
    nodes = config_nodes(spec)
    pairs = stat = tr = 0
    maxdeg = 0
    for c, (r, mu, f) in enumerate(nodes):
        e = power or mu
        s = ppow(r, e)
        M = balanced_block(pmod(f, s), s)
        maxdeg = max(maxdeg, max(len(p) - 1 for row in M for p in row))
        for j, (rj, _, _) in enumerate(nodes):
            if j == c:
                continue
            pairs += 1
            stat += stationary(M, rj)
            tr += trace_ok(M, rj)
    return pairs, stat, tr, maxdeg


def solve_K(A, b):
    """Solve A g = b over K (A square, list of rows)."""
    n = len(A)
    A = [row[:] + [b[i]] for i, row in enumerate(A)]
    for col in range(n):
        piv = next(i for i in range(col, n) if A[i][col])
        A[col], A[piv] = A[piv], A[col]
        il = inv(A[col][col])
        A[col] = [mul(x, il) for x in A[col]]
        for i in range(n):
            if i != col and A[i][col]:
                c = A[i][col]
                A[i] = [x ^ mul(c, y) for x, y in zip(A[i], A[col])]
    return [A[i][n] for i in range(n)]


def positive_control(spec):
    """Gauge loophole: step consuming x^2 at node 0 made stationary at all live nodes by a high-degree P~."""
    nodes = config_nodes(spec)
    R = [1]
    for r, _, _ in nodes:
        R = pmul(R, r)
    n = len(R) - 1
    u = pinvmod([0, 0, 1], R)                          # x^-2 mod R
    cols = [pmod(ppow([0, 0, 1], i), R) for i in range(n)]
    A = [[(cols[i][k] if k < len(cols[i]) else 0) for i in range(n)] for k in range(n)]
    g = solve_K(A, [(u[k] if k < len(u) else 0) for k in range(n)])
    h = [0] * (2 * n)                                  # h = x g(x^2), h' = g(x^2)
    for i, gi in enumerate(g):
        h[2 * i + 1] = gi
    h = trim(h)
    a, b = random.randrange(1, 4096), random.randrange(1, 4096)
    Pt = padd([a, b], pmul([0, 0, b], h))
    M = [[Pt, [0, 0, 1]], [[1], []]]
    Mplain = [[[a, b], [0, 0, 1]], [[1], []]]
    ok = sum(stationary(M, r) for r, _, _ in nodes)
    ok_plain = sum(stationary(Mplain, r) for r, _, _ in nodes)
    assert pmod(padd(Pt, [a, b]), [0, 0, 1]) == []     # same consumption at 0
    return len(nodes), ok, ok_plain, len(Pt) - 1


if __name__ == "__main__":
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    random.seed(seed)
    configs = {
        "frontier-like 2x2 (8 nodes)": [(2, 2)] * 8,
        "0^10 + 2x2 (6 nodes)": [(1, 10)] + [(2, 2)] * 6,
        "0^6 + 3x2 (5 nodes)": [(1, 6)] + [(3, 2)] * 5,
        "4x2 (4) + 3x2 (2)": [(4, 2)] * 4 + [(3, 2)] * 2,
        "triple quadratic 2x3 (5)": [(2, 3)] * 5,
        "0^4 + 2x4 (4) + 5x2 (1)": [(1, 4)] + [(2, 4)] * 4 + [(5, 2)],
    }
    print("A: elementary steps along a full run  (live pairs, stationary, trace-ok)")
    for name, spec in configs.items():
        print(f"  {name:<30} {test_A(spec)}")
    print("B: balanced block per whole node  (pairs, stationary, trace-ok, max entry degree)")
    for name, spec in configs.items():
        print(f"  {name:<30} {test_B(spec)}")
    print("C: square blocks s = r^2  (pairs, stationary, trace-ok, max entry degree)")
    for name, spec in configs.items():
        print(f"  {name:<30} {test_B(spec, power=2)}")
    print("+: positive control, gauge step at node 0  (live nodes, stationary, plain P stationary, deg P~)")
    for spec in ([(2, 2)] * 6, [(3, 2)] * 4, [(2, 2)] * 17):
        print(f"  {str(spec[0]) + ' x' + str(len(spec)):<30} {positive_control(spec)}")
