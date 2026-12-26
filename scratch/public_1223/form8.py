"""Chemistry cost of nearby forms with the official heuristic_costs, loaders priced per row like the frontier.

    python form8.py   (PYTHONPATH = kickmix : verifiers)
"""
import sys
sys.path.insert(0, '/mnt/c/Users/user/Desktop/quantum_kaggle/Qkaggler/scratch/chem_form')
from formmap import cost  # noqa: E402  (prints the frontier map on import)

T0, Q0, _ = cost(9, 127, 45)
LAM = 46.862092600
REF = 3355599588.3155365
for R, B, C in ((9, 127, 45), (8, 127, 50), (8, 127, 48), (8, 127, 51), (8, 111, 56), (9, 127, 40), (9, 111, 45)):
    T, Q, h = cost(R, B, C)
    c = LAM * T * Q
    d = (T * Q) / (T0 * Q0) - 1
    print(f'({R},{B},{C}): T {T:7.0f} Q {Q}  T*Q {d:+.2%}  chem cost {c/1e6:7.2f}M  overall x{(1/(1+d))**(1/3):.4f}'
          f'  -> {33.917857*(1/(1+d))**(1/3):.3f}')
