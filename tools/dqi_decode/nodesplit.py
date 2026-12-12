"""Split a squarefree product of irreducible quadratics over K into its factors (Cantor-Zassenhaus, char 2)."""
import random
from polyk import *
from model import smul
def mulmod(a, b, m): return pmod(pmul(a, b), m)
def abs_trace_map(a, m, n=24):
    # a + a^2 + a^4 + ... + a^(2^(n-1)) mod m
    acc = list(a); w = list(a)
    for _ in range(n - 1):
        w = mulmod(w, w, m); acc = add(acc, w)
    return acc
def split_quadratics(G, rng=random.Random(1)):
    G = norm(G); d = deg(G)
    if d <= 2: return [G]
    while True:
        a = norm([rng.randrange(4096) for _ in range(d)])
        h = gcd(G, abs_trace_map(a, G))
        if 0 < deg(h) < d:
            q, r = divmod_(G, h); assert not r
            return split_quadratics(h, rng) + split_quadratics(q, rng)
def monic(p):
    c = int(inv(p[-1])); return [smul(x, c) for x in p]
