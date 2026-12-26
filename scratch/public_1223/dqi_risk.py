"""Expected private-board DQI penalty from a simulated failure rate (Poisson failures per 102,400 shots).

    python dqi_risk.py   (PYTHONPATH = kickmix : verifiers)
"""
import math
from dqi.verify_submission_dqi import clopper_pearson_upper_bound, repetition_overhead

N = 102400
REF = dict(inv=2076774.23, dqi=24439463583672.93, chem=3355599588.3155365)
f_inv, f_chem = REF['inv'] / 58696.668375, REF['chem'] / 244109795.18
R = [repetition_overhead(clopper_pearson_upper_bound(k, N)) for k in range(12)]
print('R(k failures):', ' '.join(f'{k}:{r:.5f}' for k, r in enumerate(R)))


def overall(T, k):
    return (f_inv * REF['dqi'] / (R[k] * 900 ** 2 * T) * f_chem) ** (1 / 3)


RUNS = (('M15 a245d193, seed 101 only', 315697.36, 11, 1024000), ('d856de9b, seed 101 only', 316122.0, 4, 1024000),
        ('M15 a245d193, seeds 101+202', 315697.74, 33, 4096000), ('d856de9b, seeds 101+202', 316114.9, 23, 4096000))
for name, T, fails, shots in RUNS:
    lam = fails / shots * N
    probs = [math.exp(-lam) * lam ** k / math.factorial(k) for k in range(12)]
    e = sum(p * overall(T, k) for k, p in enumerate(probs))
    print(f'{name}: lambda {lam:.2f} per {N} shots; P(0) {probs[0]:.2f}; overall at 0 fails {overall(T, 0):.5f}, '
          f'at 1 {overall(T, 1):.5f}, at 2 {overall(T, 2):.5f}; expected {e:.5f}')
