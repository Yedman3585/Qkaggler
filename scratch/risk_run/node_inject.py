"""Toy test: is the factor-2 redundancy of a DQI node information-theoretic?

A node of the frontier decoder stores a projective pair (N, D) over the local
ring R = K[x]/q^mu.  For a double node that is 96 bits of storage for 48 bits of
information.  Our 2026-12-20 note concluded the scale cannot be removed because
no chart is preserved by the continued-fraction update, so every step pays a
division (the conversions, ~48k T a shot, 15% of the DQI cost).

That conclusion is about *charts* (a fixed choice of representative).  It does
not by itself prove the update loses information.  This script tests the weaker
and decisive question on a toy Reed-Solomon code:

    is the CF step injective on the reachable projective CLASSES?

If it is, a 48-bit encoding of the node exists as a permutation, the redundancy
is an artefact of the representation and not of the information, and a new
division-free family is worth looking at.  If classes collide, the loss is real
and the assumption stands.

No kickmix, no verifier, no submission data: pure toy arithmetic.

    python node_inject.py [--m 4] [--t 2] [--mu 2] [--samples N]
"""
from __future__ import annotations

import argparse
import itertools
import random
from collections import defaultdict

# ---------------------------------------------------------------- GF(2^m)

PRIM = {2: 0b111, 3: 0b1011, 4: 0b10011, 5: 0b100101, 6: 0b1000011}


class GF:
    def __init__(self, m: int):
        self.m = m
        self.q = 1 << m
        self.nz = self.q - 1
        poly = PRIM[m]
        self.exp = [0] * (2 * self.nz)
        self.log = [0] * self.q
        x = 1
        for i in range(self.nz):
            self.exp[i] = x
            self.log[x] = i
            x <<= 1
            if x & self.q:
                x ^= poly
        for i in range(self.nz, 2 * self.nz):
            self.exp[i] = self.exp[i - self.nz]

    def mul(self, a: int, b: int) -> int:
        if a == 0 or b == 0:
            return 0
        return self.exp[self.log[a] + self.log[b]]

    def inv(self, a: int) -> int:
        assert a != 0
        return self.exp[(self.nz - self.log[a]) % self.nz]

    def pow(self, a: int, e: int) -> int:
        if a == 0:
            return 0
        return self.exp[(self.log[a] * e) % self.nz]


# --------------------------------------------------- R = K[eps]/eps^mu

class Local:
    """Truncated power series ring over K, length mu (eps^mu = 0)."""

    def __init__(self, F: GF, mu: int):
        self.F = F
        self.mu = mu

    def add(self, u, v):
        return tuple(a ^ b for a, b in zip(u, v))

    def mul(self, u, v):
        F, mu = self.F, self.mu
        out = [0] * mu
        for i, a in enumerate(u):
            if a == 0:
                continue
            for j, b in enumerate(v):
                if i + j < mu and b:
                    out[i + j] ^= F.mul(a, b)
        return tuple(out)

    def is_unit(self, u):
        return u[0] != 0

    def inv(self, u):
        # Newton / direct: invert the unit u0 + u1 eps + ...
        F, mu = self.F, self.mu
        assert u[0] != 0
        out = [0] * mu
        out[0] = F.inv(u[0])
        for k in range(1, mu):
            acc = 0
            for i in range(1, k + 1):
                if u[i] and out[k - i]:
                    acc ^= F.mul(u[i], out[k - i])
            out[k] = F.mul(out[0], acc)
        return tuple(out)

    def val(self, u):
        """eps-adic valuation (mu if zero)."""
        for i, a in enumerate(u):
            if a:
                return i
        return self.mu


# ------------------------------------------------------------ polynomials

def pdeg(p):
    d = len(p) - 1
    while d >= 0 and p[d] == 0:
        d -= 1
    return d


def pdivmod(F: GF, a, b):
    a = list(a)
    db = pdeg(b)
    lb = F.inv(b[db])
    q = [0] * max(1, len(a) - db)
    for i in range(pdeg(a), db - 1, -1):
        if a[i]:
            c = F.mul(a[i], lb)
            q[i - db] = c
            for j in range(db + 1):
                a[i - db + j] ^= F.mul(c, b[j])
    return q, a


def pjet(F: GF, R: Local, p, a: int):
    """Jet of p at the point a: p(a + eps) in R."""
    mu = R.mu
    v = tuple([0] * mu)
    ae = tuple([a] + [1] + [0] * (mu - 2)) if mu >= 2 else (a,)
    for i in range(pdeg(p), -1, -1):
        v = R.mul(v, ae)
        v = (v[0] ^ p[i],) + v[1:]
    return v


# ------------------------------------------------------- projective class

def pclass(R: Local, N, D):
    """Canonical label of the class of (N : D) under multiplication by a unit."""
    if R.is_unit(D):
        return ('d',) + R.mul(N, R.inv(D))
    if R.is_unit(N):
        return ('n',) + R.mul(D, R.inv(N))
    # both non-units: strip the common eps^v and reduce again
    vN, vD = R.val(N), R.val(D)
    v = min(vN, vD)
    if v >= R.mu:
        return ('zero',)
    Ns = N[v:] + tuple([0] * v)
    Ds = D[v:] + tuple([0] * v)
    if R.is_unit(Ds):
        return ('o', v) + R.mul(Ns, R.inv(Ds))
    return ('o', v, 'n') + R.mul(Ds, R.inv(Ns))


# ------------------------------------------------------------- experiment

def euclid_states(F: GF, R: Local, S, two_t: int, node: int):
    """Euclid on (x^{2t}, S); yield (step, N, D, P) jets at the node."""
    r_prev = [0] * two_t + [1]          # x^{2t}
    r_cur = list(S)
    out = []
    k = 0
    while pdeg(r_cur) >= two_t // 2:
        q, rem = pdivmod(F, r_prev, r_cur)
        out.append((k,
                    pjet(F, R, r_prev, node),
                    pjet(F, R, r_cur, node),
                    pjet(F, R, q, node)))
        r_prev, r_cur = r_cur, rem
        k += 1
        if pdeg(r_cur) < 0:
            break
    out.append((k, pjet(F, R, r_prev, node), pjet(F, R, r_cur, node), None))
    return out


def run(m: int, t: int, mu: int, samples: int, seed: int = 7):
    F = GF(m)
    R = Local(F, mu)
    two_t = 2 * t
    n = F.nz
    rng = random.Random(seed)

    # node: a point that is never an error locator
    node_idx = n - 1
    node = F.exp[node_idx]
    positions = list(range(n - 1))

    patterns = []
    combos = list(itertools.combinations(positions, t))
    mags_all = list(itertools.product(range(1, F.q), repeat=t))
    total = len(combos) * len(mags_all)
    if samples and total > samples:
        for _ in range(samples):
            patterns.append((rng.choice(combos), rng.choice(mags_all)))
    else:
        for c in combos:
            for g in mags_all:
                patterns.append((c, g))

    # transition tables
    det = defaultdict(set)      # (k, class_k, P) -> set of class_{k+1}
    pre = defaultdict(set)      # (k, class_{k+1}, P) -> set of class_k
    pre_noP = defaultdict(set)  # (k, class_{k+1}) -> set of class_k  (P dropped)
    raw_pairs = defaultdict(set)
    classes_at = defaultdict(set)

    for pos, mag in patterns:
        S = [0] * two_t
        for mm in range(1, two_t + 1):
            acc = 0
            for p, e in zip(pos, mag):
                acc ^= F.mul(e, F.pow(F.exp[p], mm))
            S[mm - 1] = acc
        if all(v == 0 for v in S):
            continue
        states = euclid_states(F, R, S, two_t, node)
        for i in range(len(states) - 1):
            k, N, D, P = states[i]
            _, N2, D2, _ = states[i + 1]
            c1 = pclass(R, N, D)
            c2 = pclass(R, N2, D2)
            classes_at[k].add(c1)
            raw_pairs[k].add((N, D))
            det[(k, c1, P)].add(c2)
            pre[(k, c2, P)].add(c1)
            pre_noP[(k, c2)].add(c1)

    print(f"GF(2^{m}), t={t}, mu={mu}, node=alpha^{node_idx}, "
          f"patterns={len(patterns)}")
    print(f"ring |R|={F.q ** mu}, classes in P^1(R) ~ {F.q ** mu + F.q ** (mu - 1)}")
    print()
    print(" k | reachable raw | reachable classes | class determined by (c,P) | "
          "injective given P | without P")
    bad_det = bad_inj = 0
    for k in sorted(classes_at):
        nd = sum(1 for key, v in det.items() if key[0] == k and len(v) > 1)
        ni = sum(1 for key, v in pre.items() if key[0] == k and len(v) > 1)
        nz = sum(1 for key, v in pre_noP.items() if key[0] == k and len(v) > 1)
        bad_det += nd
        bad_inj += ni
        print(f"{k:2d} | {len(raw_pairs[k]):13d} | {len(classes_at[k]):17d} | "
              f"{'yes' if nd == 0 else f'NO ({nd})':>25} | "
              f"{'yes' if ni == 0 else f'NO ({ni})':>17} | "
              f"{'yes' if nz == 0 else f'NO ({nz})':>12}")
    print()
    print(f"non-deterministic (k,class,P) triples: {bad_det}")
    print(f"colliding (k,class,P) triples:         {bad_inj}")
    if bad_inj == 0 and bad_det == 0:
        print("VERDICT: the CF step is a bijection on reachable classes -> "
              "the factor-2 node redundancy is NOT information-theoretic.")
    else:
        print("VERDICT: classes collide -> the loss is real, the assumption stands.")
    return bad_det, bad_inj


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--m', type=int, default=4)
    ap.add_argument('--t', type=int, default=2)
    ap.add_argument('--mu', type=int, default=2)
    ap.add_argument('--samples', type=int, default=0)
    a = ap.parse_args()
    run(a.m, a.t, a.mu, a.samples)
