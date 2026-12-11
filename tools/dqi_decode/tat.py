"""Print static Toffoli-like count (CCX, CCZ, CSWAP) between BASE and each op."""
import sys, numpy as np
sys.path.insert(0, sys.argv[1]); import opsmm
ops_, _, _, _, _ = opsmm.load(sys.argv[2]); BASE = int(sys.argv[3]); ops = [int(v) for v in sys.argv[4].split(',')]
code = np.asarray(ops_['code'][BASE:max(ops) + 1]); ct = np.concatenate([[0], np.cumsum(np.isin(code, (2, 5, 7)))])
for op in ops: print(op, int(ct[op - BASE]))
