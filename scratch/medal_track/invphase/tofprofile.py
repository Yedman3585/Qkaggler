"""tofprofile (26.12): expected Toffolis per shot by op range of an invsqrt kmx circuit.

    python tofprofile.py circuit.kmx [--shots 8192] [--bins 0,12470,13130,40000] [--step 1000]

Conditions are evaluated on sampled shots (every x < 1,024 plus random x; HMR outcomes random), so the counts are
the verifier's expected counts on that sample.  Prints the expected CCX+CCZ+CSWAP count in each bin, and with --step
a finer profile.  Gate semantics as blockdep.py.
"""
import argparse, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from blockdep import parse, MAXX

ap = argparse.ArgumentParser()
ap.add_argument('kmx'); ap.add_argument('--shots', type=int, default=8192); ap.add_argument('--seed', type=int, default=5)
ap.add_argument('--bins', default=''); ap.add_argument('--step', type=int, default=0)
a = ap.parse_args()
ops, xq = parse(a.kmx)
n = len(ops); nq = 36; nb = 2048; W = a.shots // 64
rng = np.random.default_rng(a.seed)
xs = rng.integers(1, MAXX + 1, size=a.shots); xs[:1023] = np.arange(1, 1024)
ONES = np.full(W, ~np.uint64(0), np.uint64)
def rand():
    return rng.integers(0, 2 ** 63, size=W, dtype=np.int64).astype(np.uint64) ^ (
        rng.integers(0, 2, size=W, dtype=np.int64).astype(np.uint64) << np.uint64(63))
def pc(v):
    return int(np.unpackbits(v.view(np.uint8)).sum())
q = np.zeros((nq, W), np.uint64)
for j, qq in enumerate(xq):
    bits = ((xs >> j) & 1).astype(np.uint8)
    q[qq] = np.packbits(bits.reshape(W, 64)[:, ::-1], axis=1).view('>u8').ravel().astype(np.uint64)
b = np.zeros((nb, W), np.uint64)
stack = [ONES]
cost = np.zeros(n)
for i, (name, args, cond, ang) in enumerate(ops):
    c = stack[-1]
    if name == 'PUSH_CONDITION':
        stack.append(c & b[cond]); continue
    if name == 'POP_CONDITION':
        stack.pop(); continue
    act = c & b[cond] if cond is not None else c
    if name in ('CCX', 'CCZ', 'CSWAP'):
        cost[i] = pc(act) / a.shots
    if name == 'X': q[args[0]] ^= act
    elif name == 'CX': q[args[1]] ^= act & q[args[0]]
    elif name == 'CCX': q[args[2]] ^= act & q[args[0]] & q[args[1]]
    elif name == 'SWAP':
        t = (q[args[0]] ^ q[args[1]]) & act; q[args[0]] ^= t; q[args[1]] ^= t
    elif name == 'CSWAP':
        t = (q[args[1]] ^ q[args[2]]) & act & q[args[0]]; q[args[1]] ^= t; q[args[2]] ^= t
    elif name == 'R': q[args[0]] &= ~act
    elif name == 'HMR':
        r = rand(); b[args[1]] = (b[args[1]] & ~act) | (r & act); q[args[0]] &= ~act
    elif name == 'BIT_INVERT': b[args[0]] ^= act
    elif name == 'BIT_STORE0': b[args[0]] &= ~act
    elif name == 'BIT_STORE1': b[args[0]] |= act
print(f'{n} ops, expected Toffolis {cost.sum():.3f}')
if a.bins:
    e = [int(v) for v in a.bins.split(',')]
    for lo, hi in zip(e, e[1:]):
        print(f'  [{lo:6d}, {hi:6d}): {cost[lo:hi].sum():9.3f}')
if a.step:
    for lo in range(0, n, a.step):
        print(f'  {lo:6d}: {cost[lo:lo + a.step].sum():8.3f}')
