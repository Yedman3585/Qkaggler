"""Print the ops in a window of the binary op file (dqitrace format), optionally only some codes.

usage: python opsfind.py OPSFILE LO HI [CODES]   (CODES e.g. CCX,CCZ)
"""
import sys
import numpy as np

NAMES = ['X', 'CX', 'CCX', 'Z', 'CZ', 'CCZ', 'SWAP', 'CSWAP', 'R', 'HMR', 'BINV', 'BS0', 'BS1', 'NEG', 'PUSH', 'POP']


def open_ops(path):
    mm = np.memmap(path, dtype=np.uint8, mode='r')
    h = np.frombuffer(mm[:24].tobytes(), np.uint32)
    n = int(h[0]) | (int(h[1]) << 32); nq = int(h[2]); ns = int(h[4]); ne = int(h[5])
    off = 24
    for _ in range(ns + ne):
        k = int(np.frombuffer(mm[off:off + 4].tobytes(), np.uint32)[0]); off += 4 + 4 * k
    dt = np.dtype([('code', 'u1'), ('cond', 'u1'), ('pad', '<u2'), ('a', '<u4'), ('b', '<u4'), ('c', '<u4'), ('cb', '<u4')])
    ops = np.frombuffer(mm, dtype=dt, count=n, offset=off)
    return n, nq, ops


if __name__ == '__main__':
    n, nq, ops = open_ops(sys.argv[1])
    lo, hi = int(sys.argv[2]), int(sys.argv[3])
    want = set(sys.argv[4].split(',')) if len(sys.argv) > 4 else None
    for i in range(lo, min(hi, n)):
        o = ops[i]; nm = NAMES[o['code']]
        if want and nm not in want: continue
        print(i, nm, 'cond' if o['cond'] else '', o['a'], o['b'], o['c'], o['cb'])
