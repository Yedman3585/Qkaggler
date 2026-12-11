"""Histogram of gap-separated Toffoli block sizes in op windows; also bipartite structure of the CCX control graph."""
import sys, numpy as np
from collections import Counter
sys.path.insert(0, sys.argv[1]); import opsmm
ops, nq, nb, S, E = opsmm.load(sys.argv[2]); GAP = int(sys.argv[3])
for w in sys.argv[4:]:
    lo, hi = (int(float(v) * 1e6) for v in w.split(':'))
    seg = np.asarray(ops[lo:hi]); code = seg['code']; cond = seg['cond'].astype(bool)
    p = np.flatnonzero(np.isin(code, (2, 5, 7)))
    groups = np.split(p, np.flatnonzero(np.diff(p) >= GAP) + 1)
    sizes = Counter(len(g) for g in groups)
    kinds = Counter(int(c) for c in code[p])
    big = sorted(((len(g), lo + g[0]) for g in groups if len(g) >= 150), reverse=True)[:6]
    print(f'{lo/1e6:.2f}M..{hi/1e6:.2f}M: T {len(p)} (CCX {kinds[2]}, CCZ {kinds[5]}, CSWAP {kinds[7]}, cond {int(cond[p].sum())}), HMR {int((code == 9).sum())}')
    print('   sizes:', ' '.join(f'{s}x{n}' for s, n in sorted(sizes.items(), key=lambda t: -t[0] * t[1])[:18]))
    print('   big:', big)
