"""Dense polynomials over K = GF(2^12) as python lists of ints (low degree first)."""
from model import smul, inv, mul
import numpy as np
def norm(p):
    p = list(p)
    while p and p[-1] == 0: p.pop()
    return p
def add(a, b):
    n = max(len(a), len(b)); return norm([(a[i] if i < len(a) else 0) ^ (b[i] if i < len(b) else 0) for i in range(n)])
def pmul(a, b):
    if not a or not b: return []
    out = [0] * (len(a) + len(b) - 1)
    A = np.array(a, np.int64)
    for j, y in enumerate(b):
        if y: out[j:j + len(a)] = list(np.array(out[j:j + len(a)], np.int64) ^ mul(A, y))
    return norm(out)
def divmod_(a, b):
    a = norm(a); b = norm(b); assert b
    q = [0] * max(0, len(a) - len(b) + 1); r = list(a); ib = int(inv(b[-1])); B = np.array(b, np.int64)
    while len(r) >= len(b) and r:
        c = smul(r[-1], ib); s = len(r) - len(b); q[s] = c
        seg = np.array(r[s:], np.int64) ^ mul(B, c); r[s:] = list(seg); r = norm(r)
    return norm(q), r
def pmod(a, b): return divmod_(a, b)[1]
def gcd(a, b):
    a, b = norm(a), norm(b)
    while b: a, b = b, pmod(a, b)
    if a: c = int(inv(a[-1])); a = [smul(x, c) for x in a]
    return a
def powmod_x(e_bits_squarings, m):
    """x^(2^k) mod m for k = e_bits_squarings."""
    r = pmod([0, 1], m)
    for _ in range(e_bits_squarings): r = pmod(pmul(r, r), m)
    return r
def deg(p): return len(norm(p)) - 1
