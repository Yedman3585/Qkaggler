import sys
sys.path.insert(0, sys.argv[1])
from blockdep import parse
ops, xq = parse(sys.argv[2])
for lo_hi in sys.argv[3:]:
    lo, hi = map(int, lo_hi.split(':'))
    print('-----', lo, hi)
    for i in range(lo, hi):
        n, a, c, ang = ops[i]
        print(i, n, ' '.join(('b' if (n in ('BIT_INVERT', 'BIT_STORE0', 'BIT_STORE1') or (n == 'HMR' and k == 1)) else 'q') + str(v) for k, v in enumerate(a)),
              f'if b{c}' if c is not None else '', ang or '')
