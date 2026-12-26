# Skeleton of an op range: Toffolis, HMRs, PUSH/POP with depth, BIT ops; consecutive Clifford ops are collapsed.
import sys
sys.path.insert(0, sys.argv[1])
from blockdep import parse
ops, xq = parse(sys.argv[2])
lo, hi = int(sys.argv[3]), int(sys.argv[4])
d = 0; cl = 0; line = []
def flush():
    global cl
    if cl: print('  ' * d + f'.. {cl} clifford'); cl = 0
for i in range(lo, hi):
    n, a, c, _ = ops[i]
    if n in ('CCX', 'CCZ', 'CSWAP', 'HMR', 'PUSH_CONDITION', 'POP_CONDITION') or n.startswith('BIT') or n in ('R', 'M', 'MR', 'Z_POW', 'NEG'):
        flush()
        if n == 'POP_CONDITION': d -= 1; print('  ' * d + f'{i} POP'); continue
        s = f'{i} {n} ' + ' '.join(f'q{t}' if n not in ('BIT_INVERT', 'BIT_STORE0', 'BIT_STORE1') else f'b{t}' for t in (a if n != 'HMR' else a[:1]))
        if n == 'HMR': s += f' -> b{a[1]}'
        if c is not None: s += f' if b{c}'
        print('  ' * d + s)
        if n == 'PUSH_CONDITION': d += 1
    else:
        cl += 1
flush()
