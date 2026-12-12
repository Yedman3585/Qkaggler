"""Static Toffoli-like count (CCX + CCZ + CSWAP) per op window.

usage: python tcount.py OPSFILE C0,C1,C2,...   (cut points)
"""
import sys
import numpy as np
from opsfind import open_ops


def main():
    n, nq, ops = open_ops(sys.argv[1])
    cuts = [int(float(v)) for v in sys.argv[2].split(',')]
    for lo, hi in zip(cuts, cuts[1:]):
        c = ops['code'][lo:hi]
        t = int(((c == 2) | (c == 5) | (c == 7)).sum())
        print(f'{lo:>10}-{hi:<10} {t:>8}')


if __name__ == '__main__':
    main()
