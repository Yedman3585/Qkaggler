import itertools
def cm(ks):
    m = 0
    for k in ks: m |= 1 << (0 if k <= 1 else k - 1)
    return m
def show(v): return '{' + ','.join(('01' if b == 0 else str(b + 1)) for b in range(10) if v >> b & 1) + '}'
def rank(vs):
    piv = {}
    for v in vs:
        while v:
            p = v.bit_length() - 1
            if p in piv: v ^= piv[p]
            else: piv[p] = v; break
    return len(piv)
def inspan(vs, t): return rank(vs + [t]) == rank(vs)
ONE = 0x3FF
K = [ONE, cm([0,1,3,5,7,9]), cm([3,4,7,8]), cm([0,1,6,7,8,9]), cm([0,1,2])]
P = {'p1{0,1,3,9}': cm([0,1,3,9]), 'p2{3}': cm([3]), 'p3{8,9}': cm([8,9])}
C = [cm(s) for s in ([0,1,4,6,9],[0,1,2,3,6,7,8],[0,1,2,4,7,9],[2,6,7],[2,3,4,7,8,9],[3,4,6,8,9],[0,1,3,8],[3,4,7,8],
     [0,1,4,5,8,9],[0,1,3,5,7,9],[3,6,7,9],[2,3,5,6,8,9],[2,5,7,8],[0,1,3,4,6,9],[0,1,2,4,5,8],list(range(10)))]
D = [cm(s) for s in ([0,1,2,3],[2,3,4,5,6,7,8],[0,1,2],[6,7,8])]   # debt Z's at 32417-32420
D2 = (cm([2,3,4,5,6,7,8]), cm([0,1,2]))                                # CZ at 32421
print('rank K', rank(K), ' rank C+1', rank(C + [ONE]), ' rank K+C', rank(K + C), ' rank V8', rank(K + list(P.values())))
print('K in span(C+1)?', [inspan(C + [ONE], k) for k in K])
for r in (1, 2):
    for sub in itertools.combinations(P, r):
        W = K + [P[s] for s in sub]
        print(sub, 'rank', rank(W), 'C in W:', all(inspan(W, c) for c in C), ' debts in W:', [inspan(W, d) for d in D])
# all products of pairs of K-span elements: which pairs of products give W7 containing C?
from itertools import product
def span(gs):
    s = {0}
    for g in gs:
        if g not in s: s |= {x ^ g for x in s}
    return s
SK = sorted(span(K))
prods = sorted({a & b for a in SK for b in SK} - set(SK))
print('distinct new products of K-span pairs:', len(prods))
good = []
for g1 in prods:
    W1 = K + [g1]
    S1 = sorted(span(W1))
    p2s = {a & b for a in S1 for b in S1} - set(S1)
    for g2 in p2s:
        W = W1 + [g2]
        if all(inspan(W, c) for c in C):
            good.append((g1, g2))
print('2-product expansions covering all controls:', len(good))
seen = set()
for g1, g2 in good:
    key = tuple(sorted(span(K + [g1, g2])))
    if key in seen: continue
    seen.add(key)
    print(' ', show(g1), show(g2), ' debts in W:', [inspan(K + [g1, g2], d) for d in D])
