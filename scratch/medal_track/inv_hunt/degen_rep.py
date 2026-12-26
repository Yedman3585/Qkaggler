"""Report degenerate Toffoli-like gates from degen.cpp tsv files (all seeds must agree). inv_hunt 26.12"""
import sys
S = 3133452
files = sys.argv[1:]
rows = [dict() for _ in files]
for k, f in enumerate(files):
    for line in open(f):
        p = line.split('\t'); i = int(p[0]); rows[k][i] = (p[1], int(p[2]), int(p[3]), int(p[4]), [int(v) for v in p[5:]])
def verdict(nm, s):
    nf = s[0]
    if nf == 0: return 'never-executed', 1.0
    if nm == 'CCX':
        nA, nB, nAB = s[1], s[2], s[3]
        if nAB == 0: return 'product 0 -> drop', 1.0
        if nA == nAB: return 'a=>b -> CX a', 1.0
        if nB == nAB: return 'b=>a -> CX b', 1.0
        if nA == nf: return 'a const 1 -> CX b', 1.0
        if nB == nf: return 'b const 1 -> CX a', 1.0
    if nm == 'CCZ':
        nAB, nAC, nBC, nABC, nA, nB, nC = s[1:8]
        if nABC == 0: return 'abc 0 -> drop', 1.0
        if nAB == nABC: return 'ab=>c -> CZ a b', 1.0
        if nAC == nABC: return 'ac=>b -> CZ a c', 1.0
        if nBC == nABC: return 'bc=>a -> CZ b c', 1.0
    if nm == 'CSWAP':
        nC, nD, nDC = s[1], s[2], s[3]
        if nDC == 0: return 'swap no-op -> drop', 1.0
        if nDC == nD: return '(a!=b)=>c -> SWAP', 1.0
        if nC == nf: return 'c const 1 -> SWAP', 1.0
    return None, 0
hits = []
for i in sorted(rows[0]):
    vs = []
    for r in rows:
        nm, a, b, c, s = r[i]
        v, _ = verdict(nm, s)
        vs.append(v)
    if all(v is not None for v in vs):
        nm, a, b, c, s = rows[0][i]
        hits.append((i, nm, a, b, c, vs[0], s[0] / S))
tot = 0
for h in hits:
    print(*h[:5], h[5], f'w={h[6]:.6f}'); tot += h[6]
print('hits', len(hits), 'weight', round(tot, 6))
