"""Rank rewrite candidates from `dqisim ... --stats` output.

For every Toffoli-like gate the simulator counts, over the sampled shots, how often the gate ran and how often each
control pattern occurred.  A rewrite is a candidate when its implication never failed:

  CCX a b t:  never fires (a&b = 0) -> delete;  a&~b = 0 -> CX a t;  b&~a = 0 -> CX b t
  CCZ a b c:  never fires (abc = 0) -> delete;  ab~c = 0 -> CZ a b;  ac~b = 0 -> CZ a c;  bc~a = 0 -> CZ b c
  CCX a b t with t == a&b before it (an uncompute): HMR t -> m; CZ a b if m  (exact, no Toffoli)

"Never in N shots" is evidence, not proof: a rewrite whose implication fails with probability p per shot costs
about p * 102,400 failed shots per evaluation, and one failed shot costs about as much as 1,450 Toffolis per shot.

    python tools/dqi_stats.py circuit.ops stats.bin [--top 40] [--min-active 0.001]
"""
from __future__ import annotations

import argparse

import numpy as np

OP = np.dtype([('code', 'u1'), ('cond', 'u1'), ('pad', '<u2'), ('a', '<u4'), ('b', '<u4'), ('c', '<u4'), ('cb', '<u4')])
NAMES = ['X', 'CX', 'CCX', 'Z', 'CZ', 'CCZ', 'SWAP', 'CSWAP', 'R', 'HMR', 'BIT_INVERT', 'BIT_STORE0', 'BIT_STORE1',
         'NEG', 'PUSH_CONDITION', 'POP_CONDITION']


def load_ops(path):
    with open(path, 'rb') as f:
        n = int(np.fromfile(f, '<u8', 1)[0])
        _nq, _nb, ns, ne = np.fromfile(f, '<u4', 4)
        for _ in range(int(ns) + int(ne)):
            k = int(np.fromfile(f, '<u4', 1)[0])
            f.seek(4 * k, 1)
        off = f.tell()
    return np.memmap(path, dtype=OP, mode='r', offset=off, shape=(n,))


def text(o):
    name = NAMES[o['code']]
    args = f"q{o['a']} q{o['b']} q{o['c']}"
    return name + ' ' + args + (f" if b{o['cb']}" if o['cond'] else '')


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('ops')
    ap.add_argument('stats')
    ap.add_argument('--top', type=int, default=40)
    ap.add_argument('--min-active', type=float, default=0.0, help='minimum fraction of shots that run the gate')
    a = ap.parse_args()
    ops = load_ops(a.ops)
    with open(a.stats, 'rb') as f:
        ntof, shots = (int(x) for x in np.fromfile(f, '<u8', 2))
        rest = np.fromfile(f, '<u8')
    width = len(rest) // ntof
    st = rest.reshape(ntof, width)
    code = ops['code']
    tof_idx = np.flatnonzero((code == 2) | (code == 5) | (code == 7))
    assert len(tof_idx) == ntof, (len(tof_idx), ntof)
    kind = code[tof_idx]
    act = st[:, 0] / shots
    rows = []
    for i in np.flatnonzero(act >= a.min_active):
        s = st[i]
        if kind[i] == 2:      # CCX: act, a~b, b~a, ab
            cand = [('delete', s[3]), ('CX a t', s[1]), ('CX b t', s[2])]
        elif kind[i] == 5:    # CCZ: act, ab~c, ac~b, bc~a, abc
            cand = [('delete', s[4]), ('CZ a b', s[1]), ('CZ a c', s[2]), ('CZ b c', s[3])]
        else:
            continue
        for name, bad in cand:
            rows.append((int(bad), -act[i], int(i), name))
    rows.sort()
    print(f'{ntof:,} Toffoli-like gates, {shots:,} shots')
    zero = [r for r in rows if r[0] == 0]
    print(f'{len(zero):,} rewrites whose implication never failed; saving if all applied '
          f'{sum(-r[1] for r in {(r[2], r[1]): r for r in zero}.values()):.2f} Toffolis per shot (overlaps counted once)')
    print('top by Toffolis saved per shot (failures, saved/shot, Toffoli #, op #, rewrite, gate):')
    for bad, nact, i, name in sorted(rows, key=lambda r: (r[0] > 0, r[1]))[:a.top]:
        print(f'  {bad:>6} {-nact:9.5f}  T#{i:<7} op#{tof_idx[i]:<10} {name:8s} {text(ops[tof_idx[i]])}')
    if width >= 6:
        ccx = (kind == 2) & (st[:, 0] > 0)
        unc = ccx & (st[:, 4] == 0) & (st[:, 5] > 0)
        print(f'measurement-based uncompute candidates (CCX whose target always equals a&b before it, and is set in some '
              f'shot): {int(unc.sum()):,} gates, {act[unc].sum():.2f} Toffolis per shot')
        idx = np.flatnonzero(unc)
        for i in idx[np.argsort(-act[idx])][:a.top]:
            print(f'  {act[i]:9.5f}  T#{i:<7} op#{tof_idx[i]:<10} {text(ops[tof_idx[i]])}')
    print('near misses (fewest failures with saving >= 0.5 per shot):')
    near = [r for r in rows if r[0] > 0 and -r[1] >= 0.5]
    for bad, nact, i, name in sorted(near)[:a.top]:
        print(f'  {bad:>6} {-nact:9.5f}  T#{i:<7} op#{tof_idx[i]:<10} {name:8s} {text(ops[tof_idx[i]])}')


if __name__ == '__main__':
    main()
