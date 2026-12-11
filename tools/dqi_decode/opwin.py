"""Print ops in [lo, hi): Toffoli-like, HMR, and a CX/X count between them."""
import sys, numpy as np
sys.path.insert(0, sys.argv[1]); import opsmm
ops, nq, nb, S, E = opsmm.load(sys.argv[2])
lo, hi = int(sys.argv[3]), int(sys.argv[4])
seg = np.asarray(ops[lo:hi])
lin = 0
for j, o in enumerate(seg):
    c = int(o['code'])
    if c in (2, 5, 7, 9, 6, 14, 15) or o['cond']:
        if lin: print(f'      .. {lin} linear'); lin = 0
        print(f'{lo + j:>11,} {opsmm.fmt(o)}')
    else:
        lin += 1
if lin: print(f'      .. {lin} linear')
