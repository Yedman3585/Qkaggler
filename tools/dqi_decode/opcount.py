"""Count op codes (and conditional ops) in windows of the binary op file.

usage: python opcount.py OPSFILE LO,HI [LO,HI ...]
"""
import sys
import numpy as np
from opsfind import open_ops, NAMES


def main():
    n, nq, ops = open_ops(sys.argv[1])
    for w in sys.argv[2:]:
        lo, hi = map(int, w.split(','))
        o = ops[lo:hi]
        codes = o['code']; cond = o['cond'] != 0
        cnt = np.bincount(codes, minlength=16); cc = np.bincount(codes[cond], minlength=16)
        print(f'{lo}-{hi}:', ' '.join(f'{NAMES[i]}:{cnt[i]}' + (f'(c{cc[i]})' if cc[i] else '') for i in range(16) if cnt[i]))


if __name__ == '__main__':
    main()
