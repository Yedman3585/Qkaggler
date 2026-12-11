"""Which converter-model quantities lie in the X / Y operand spans of one component (from kmeval.py).

usage: python spantest.py SPANS.npz TRUTHPREFIX [GROUPS]
"""
import sys
import numpy as np
from linfun import solve_linear
from convprobe3 import build_cands, report


def main():
    Z = np.load(sys.argv[1])
    groups = sys.argv[3].split(',') if len(sys.argv) > 3 else None
    ns = Z['X'].shape[0]
    sel, names, widths, T = build_cands(sys.argv[2], ns, groups, verbose=False)
    for side in ('X', 'Y', 'XY'):
        S = (np.concatenate([Z['X'], Z['Y']], 1) if side == 'XY' else Z[side])[sel]
        _, _, f, rank = solve_linear(S, T)
        print(f'{side} ({S.shape[1]} dims, rank {rank}):', report(f, names, widths), flush=True)


if __name__ == '__main__':
    main()
