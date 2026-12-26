"""Expected overall on an unknown (private) salt for DQI candidates: Poisson failures per 102,400 shots with the
rate measured by dqisim, the verifier's R(eps_plus), invsqrt 064a11bf and our chemistry 5c13661a.

    python dqi_risk2.py        (PYTHONPATH = kickmix : verifiers)
"""
import math
from dqi.verify_submission_dqi import clopper_pearson_upper_bound, repetition_overhead

N = 102400
REF = dict(inv=2076774.23, dqi=24439463583672.93, chem=3355599588.3155365)
INV, CHEM = 58597.43863, 243995920.05313462
R = [repetition_overhead(clopper_pearson_upper_bound(k, N)) for k in range(15)]


def overall(T, k):
    return (REF['inv'] / INV * REF['dqi'] / (R[k] * 900 ** 2 * T) * REF['chem'] / CHEM) ** (1 / 3)


# name, mean Toffoli per shot, failures, shots (dqisim, seed 101 = the same 1,024,000 inputs for all unless noted)
RUNS = [
    ('deb7a173 (A2 public 24.12)', 315573.65, 13, 1024000),
    ('d856de9b (our 12-08 frontier, seeds 101+202)', 316114.9, 23, 4096000),
    ('a245d193 M15 (seeds 101+202)', 315697.74, 33, 4096000),
]
import sys
for arg in sys.argv[1:]:
    name, T, f, n = arg.split(',')
    RUNS.append((name, float(T), int(f), int(n)))
print('R(k):', ' '.join(f'{k}:{r:.5f}' for k, r in enumerate(R[:6])))
for name, T, fails, shots in RUNS:
    lam = fails / shots * N
    lo, hi = [x / shots * N for x in poisson_ci(fails)] if False else (None, None)
    probs = [math.exp(-lam) * lam ** k / math.factorial(k) for k in range(15)]
    e = sum(p * overall(T, k) for k, p in enumerate(probs))
    print(f'{name:45s} lambda {lam:.2f}/102,400  P(0) {probs[0]:.2f}  at 0: {overall(T, 0):.5f}  '
          f'1: {overall(T, 1):.5f}  2: {overall(T, 2):.5f}  expected {e:.5f}')
