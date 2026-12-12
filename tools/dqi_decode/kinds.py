"""Per stage: static CCX / CCZ / CSWAP counts, how many are classically conditioned (inline if or inside PUSH blocks)."""
import sys, json, numpy as np
sys.path.insert(0, sys.argv[1]); import opsmm
ops, nq, nb, S, E = opsmm.load(sys.argv[2])
ranges = json.load(open(sys.argv[3]))
print(f'{"stage":36s} {"CCX":>8} {"CCZ":>7} {"CSWAP":>6} {"cond":>6} {"in PUSH":>8}')
for name, lo, hi in ranges:
    seg = np.asarray(ops[lo:hi]); code = seg['code']; cond = seg['cond'].astype(bool)
    depth = np.cumsum((code == 14).astype(np.int64) - (code == 15).astype(np.int64))
    inpush = np.concatenate([[0], depth[:-1]]) > 0
    t = np.isin(code, (2, 5, 7))
    print(f'{name[:36]:36s} {int((code == 2).sum()):8d} {int((code == 5).sum()):7d} {int((code == 7).sum()):6d} {int((t & cond).sum()):6d} {int((t & inpush).sum()):8d}')
