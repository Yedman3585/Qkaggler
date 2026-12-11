"""Toffoli blocks (gap-separated) between two op indices, with HMR / conditional counts per gap."""
import sys, numpy as np
sys.path.insert(0, sys.argv[1]); import opsmm
ops, nq, nb, S, E = opsmm.load(sys.argv[2])
lo, hi, GAP = int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
seg = np.asarray(ops[lo:hi]); code = seg['code']; cond = seg['cond'].astype(bool)
tof = np.isin(code, (2, 5, 7))
p = np.flatnonzero(tof)
br = np.flatnonzero(np.diff(p) >= GAP) + 1
groups = np.split(p, br)
out = []
for g in groups:
    a, b = g[0], g[-1]
    nc = int(cond[g].sum())
    kinds = ''.join(sorted(set('X' if code[i] == 2 else 'Z' if code[i] == 5 else 'S' for i in g)))
    out.append(f'{len(g)}{"c" + str(nc) if nc else ""}{"" if kinds == "X" else "[" + kinds + "]"}@{lo + a}')
print(f'{lo:,}..{hi:,}: {len(p)} Toffoli-like ({int((cond & tof).sum())} conditional), HMR {int((code == 9).sum())}, blocks:')
print(' '.join(out))
