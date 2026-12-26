"""Private-salt outlook of DQI candidates (with invsqrt 064a11bf and our chemistry 5c13661a) and of pairs of final
selections (the private score of a team is the max over its two selected submissions; different binaries have
independent draws).  Failure rates: dqisim, the same 1,024,000 shots (seed 101) for every file; M15 and d856 pooled
over 4,096,000 shots.

    python dqi_pairs.py        (PYTHONPATH = kickmix : verifiers)
"""
import itertools
import math
from dqi.verify_submission_dqi import clopper_pearson_upper_bound, repetition_overhead

N = 102400
REF = dict(inv=2076774.23, dqi=24439463583672.93, chem=3355599588.3155365)
INV, CHEM = 58597.43863, 243995920.05313462
R = [repetition_overhead(clopper_pearson_upper_bound(k, N)) for k in range(16)]


def overall(T, k):
    return (REF['inv'] / INV * REF['dqi'] / (R[k] * 900 ** 2 * T) * REF['chem'] / CHEM) ** (1 / 3)


# name: (official mean T at the default salt where known, failures, shots)
C = {
    'e00da566': (315396.0, 11, 1024000),
    'f49a1192': (315579.9, 11, 1024000),
    'deb7a173': (315573.65, 13, 1024000),
    '8cc4841a': (315664.8, 11, 1024000),
    'a245d193 M15': (315697.74, 33, 4096000),
    'd856de9b': (316114.9, 23, 4096000),
}


def dist(T, f, n):
    lam = f / n * N
    return [(overall(T, k), math.exp(-lam) * lam ** k / math.factorial(k)) for k in range(16)]


print(f'{"file":14s} {"lambda":>6s} {"P(0)":>5s} {"clean":>9s} {"1 fail":>9s} {"expected":>9s}')
D = {}
for name, (T, f, n) in C.items():
    d = dist(T, f, n); D[name] = d
    print(f'{name:14s} {f / n * N:6.2f} {d[0][1]:5.2f} {d[0][0]:9.5f} {d[1][0]:9.5f} {sum(v * p for v, p in d):9.5f}')

print('\npairs (two independent binaries; the second one re-hashed if it is the same file):')
rows = []
for a, b in itertools.combinations_with_replacement(C, 2):
    e = sum(max(va, vb) * pa * pb for va, pa in D[a] for vb, pb in D[b])
    p95 = sum(pa * pb for va, pa in D[a] for vb, pb in D[b] if max(va, vb) >= 33.95)
    p94 = sum(pa * pb for va, pa in D[a] for vb, pb in D[b] if max(va, vb) >= 33.94)
    rows.append((e, a, b, p95, p94))
for e, a, b, p95, p94 in sorted(rows, reverse=True)[:10]:
    print(f'  {a:14s} + {b:14s} E[max] {e:.5f}  P(>=33.95) {p95:.2f}  P(>=33.94) {p94:.2f}')
