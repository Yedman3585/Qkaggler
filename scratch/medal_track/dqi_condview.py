"""Conditional Toffolis of a DQI ops file: how many, where, which fix-up shapes (read-only).

A Toffoli is conditional if its op has the cond flag (if bN or inside PUSH_CONDITION).  For each conditional Toffoli we
find the nearest preceding HMR of the same classical bit and print a few full examples.

    python dqi_condview.py circuit.ops [--examples 6]
"""
import argparse
from collections import Counter
import numpy as np

NAMES = ['X', 'CX', 'CCX', 'Z', 'CZ', 'CCZ', 'SWAP', 'CSWAP', 'R', 'HMR', 'BINV', 'BS0', 'BS1', 'NEG', 'PUSH', 'POP']
ap = argparse.ArgumentParser()
ap.add_argument('ops')
ap.add_argument('--examples', type=int, default=6)
a = ap.parse_args()
with open(a.ops, 'rb') as f:
    n = int(np.frombuffer(f.read(8), '<u8')[0])
    nq, nb, ns, ne = np.frombuffer(f.read(16), '<u4')
    off = 24
    for _ in range(ns + ne):
        k = int(np.frombuffer(f.read(4), '<u4')[0])
        f.read(4 * k)
        off += 4 + 4 * k
dt = np.dtype([('code', 'u1'), ('cond', 'u1'), ('pad', '<u2'), ('a', '<u4'), ('b', '<u4'), ('c', '<u4'), ('cb', '<u4')])
ops = np.memmap(a.ops, dtype=dt, mode='r', offset=off, shape=(n,))
code = np.asarray(ops['code'])
cond = np.asarray(ops['cond'])
tof = (code == 2) | (code == 5) | (code == 7)
step = (code == 14).astype(np.int8) - (code == 15).astype(np.int8)
depth = np.cumsum(step, dtype=np.int32) - step  # depth before each op
ct = np.flatnonzero(tof & ((cond != 0) | (depth > 0)))
print('max condition depth', int(depth.max()))
print(f'conditional Toffolis: {len(ct):,} (CCX {(code[ct] == 2).sum():,}, CCZ {(code[ct] == 5).sum():,})')
print('cond flag values:', Counter(cond[ct].tolist()))
hist, _ = np.histogram(ct, bins=20, range=(0, n))
print('position histogram (20 bins):', hist.tolist())
# PUSH/POP blocks: count ops inside, and Toffolis per block
push = np.flatnonzero(code == 14)
print(f'PUSH_CONDITION ops: {len(push):,}')


def show(lo, hi):
    for j in range(lo, hi):
        o = ops[j]
        nm = NAMES[o['code']]
        if nm in ('HMR',):
            s = f'HMR q{o["a"]} b{o["b"]}'
        elif nm in ('X', 'Z', 'R'):
            s = f'{nm} q{o["a"]}'
        elif nm in ('CX', 'CZ', 'SWAP'):
            s = f'{nm} q{o["a"]} q{o["b"]}'
        elif nm in ('CCX', 'CCZ', 'CSWAP'):
            s = f'{nm} q{o["a"]} q{o["b"]} q{o["c"]}'
        elif nm == 'PUSH':
            s = f'PUSH_CONDITION b{o["cb"]} (a={o["a"]} b={o["b"]})'
        else:
            s = nm
        c = f'   [cond b{o["cb"]}]' if o['cond'] else ''
        print(f'    {j:,} {s}{c}')


rng = np.random.default_rng(1)
for i in sorted(rng.choice(ct, size=min(a.examples, len(ct)), replace=False)):
    print(f'--- conditional Toffoli at {i:,}')
    show(max(0, i - 14), min(n, i + 4))
