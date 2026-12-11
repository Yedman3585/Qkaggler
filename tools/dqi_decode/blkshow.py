"""Show the first N gap-separated Toffoli blocks of a given size in a window, with operand structure."""
import sys, numpy as np
sys.path.insert(0, sys.argv[1]); import opsmm
ops, nq, nb, S, E = opsmm.load(sys.argv[2]); GAP = int(sys.argv[3]); lo, hi = (int(float(v) * 1e6) for v in sys.argv[4].split(':'))
want = int(sys.argv[5]); N = int(sys.argv[6])
seg = np.asarray(ops[lo:hi]); code = seg['code']
p = np.flatnonzero(np.isin(code, (2, 5, 7)))
groups = [g for g in np.split(p, np.flatnonzero(np.diff(p) >= GAP) + 1) if len(g) == want][:N]
for g in groups:
    a0, a1 = g[0], g[-1]
    A = seg['a'][g]; B = seg['b'][g]; C = seg['c'][g]
    ctrl = sorted(set(A) | set(B)); tg = sorted(set(C))
    # surrounding linear ops
    pre = seg[max(0, a0 - 200):a0]; nCX = int((pre['code'] == 1).sum())
    print(f'block @{lo + a0} span {a1 - a0 + 1} ops: controls {len(ctrl)} distinct (A {len(set(A))}, B {len(set(B))}), targets {len(tg)} distinct; A∩C {len(set(A) & set(C))} B∩C {len(set(B) & set(C))}')
    print('   A:', list(A)[:30]); print('   B:', list(B)[:30]); print('   C:', list(C)[:30])
