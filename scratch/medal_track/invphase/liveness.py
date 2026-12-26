"""liveness (26.12): which wires are nonzero (on any of S random shots) before each op of an invsqrt kmx circuit.

    python liveness.py circuit.kmx LO HI [--shots 4096] [--paths]     prints, per op in [LO, HI), the free wires
With --paths the shots are split by the record that selects the adder path (b632; path 2 is b666 = not b632).
"""
import argparse
import sys
import os
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from blockdep import parse, MAXX

ap = argparse.ArgumentParser()
ap.add_argument('kmx'); ap.add_argument('lo', type=int); ap.add_argument('hi', type=int)
ap.add_argument('--shots', type=int, default=4096); ap.add_argument('--seed', type=int, default=3)
ap.add_argument('--split', type=int, default=None, help='record index: report liveness separately for b=0 and b=1')
a = ap.parse_args()
ops, xq = parse(a.kmx)
nq = 36
nb = 2048
W = a.shots // 64
rng = np.random.default_rng(a.seed)
xs = rng.integers(1, MAXX + 1, size=a.shots)
q = np.zeros((nq, W), np.uint64)
for j, qq in enumerate(xq):
    bits = ((xs >> j) & 1).astype(np.uint8)
    q[qq] = np.packbits(bits.reshape(W, 64)[:, ::-1], axis=1).view('>u8').ravel().astype(np.uint64)
b = np.zeros((nb, W), np.uint64)
ones = np.full(W, ~np.uint64(0), np.uint64)
stack = [ones]
def rand():
    return rng.integers(0, 2 ** 63, size=W, dtype=np.int64).astype(np.uint64) ^ (
        rng.integers(0, 2, size=W, dtype=np.int64).astype(np.uint64) << np.uint64(63))
rows = []
for i, (name, args, cond, ang) in enumerate(ops):
    if a.lo <= i < a.hi:
        if a.split is None:
            live = [k for k in range(nq) if q[k].any()]
            rows.append((i, [k for k in range(nq) if k not in live], None))
        else:
            m1 = b[a.split]; m0 = ~b[a.split]
            f0 = [k for k in range(nq) if not (q[k] & m0).any()]
            f1 = [k for k in range(nq) if not (q[k] & m1).any()]
            rows.append((i, f0, f1))
    c = stack[-1]
    if name == 'PUSH_CONDITION':
        stack.append(c & b[cond]); continue
    if name == 'POP_CONDITION':
        stack.pop(); continue
    act = c & b[cond] if cond is not None else c
    if name == 'X': q[args[0]] ^= act
    elif name == 'CX': q[args[1]] ^= act & q[args[0]]
    elif name == 'CCX': q[args[2]] ^= act & q[args[0]] & q[args[1]]
    elif name == 'SWAP':
        t = (q[args[0]] ^ q[args[1]]) & act; q[args[0]] ^= t; q[args[1]] ^= t
    elif name == 'CSWAP':
        t = (q[args[1]] ^ q[args[2]]) & act & q[args[0]]; q[args[1]] ^= t; q[args[2]] ^= t
    elif name in ('R',): q[args[0]] &= ~act
    elif name == 'HMR':
        r = rand(); b[args[1]] = (b[args[1]] & ~act) | (r & act); q[args[0]] &= ~act
    elif name == 'BIT_INVERT': b[args[0]] ^= act
    elif name == 'BIT_STORE0': b[args[0]] &= ~act
    elif name == 'BIT_STORE1': b[args[0]] |= act
    if i >= a.hi: break
prev = None
for i, f0, f1 in rows:
    key = (tuple(f0), tuple(f1) if f1 is not None else None)
    if key != prev:
        n, ar, c, _ = ops[i]
        print(f'{i:6d} {n:15s} free{"(b=0)" if f1 is not None else ""} {f0}' + (f'  free(b=1) {f1}' if f1 is not None else ''))
        prev = key
