"""Same forms as form8.py, loaders priced at our own compiler's 3,620 per pass for 1,219 rows (per row).

    python form8_ours.py   (PYTHONPATH = kickmix : verifiers)
"""
import sys
sys.path.insert(0, '/mnt/c/Users/user/Desktop/quantum_kaggle/Qkaggler/scratch/chem_form')
from formmap import cost  # noqa: E402

T0, Q0, _ = cost(9, 127, 45)                       # frontier: public loaders, 3,220 per pass
OURS = 2 * 3620.0 / (76 + 9 * 127)
for R, B, C in ((9, 127, 45), (8, 127, 50), (8, 111, 56), (9, 111, 45)):
    T, Q, h = cost(R, B, C, ang_per_row=OURS)
    d = (T * Q) / (T0 * Q0) - 1
    print(f'({R},{B},{C}) with our loaders: T {T:7.0f} Q {Q}  T*Q vs public frontier {d:+.2%}  '
          f'overall {33.917857 * (1 / (1 + d)) ** (1 / 3):.3f}')
