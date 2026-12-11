"""Per-coefficient affinity of model rows at snapshots (which coefficients of c_k, d_k match).

usage: python rowprobe.py PREFIX OPS NAMES [EVERY]
"""
import sys
import numpy as np
from model import read_snaps
from linfun import solve_linear
from convprobe import bits
import convcf


def main():
    pre = sys.argv[1]; ops = [int(v) for v in sys.argv[2].split(',')]; names = sys.argv[3].split(',')
    every = int(sys.argv[4]) if len(sys.argv) > 4 else 2
    nq, snaps = read_snaps(pre + '_snaps.bin'); ns = next(iter(snaps.values())).shape[1]
    st = convcf.base(pre, ns)
    steps, ok = convcf.model(st, [3169] * 16, 1, every)
    sel = np.flatnonzero(ok & (st['A'][:, 17] != 0))
    cd = convcf.cands_for(st, steps, ok, 16)
    for op in ops:
        Qb = snaps[op].T.astype(np.uint8)[sel]
        for n in names:
            v = cd[n][sel]
            _, _, f, _ = solve_linear(Qb, bits(v))
            f = f.reshape(v.shape[1], 12)
            print(op, n, ''.join('#' if r.all() else ('+' if r.any() else '.') for r in f), flush=True)


if __name__ == '__main__':
    main()
