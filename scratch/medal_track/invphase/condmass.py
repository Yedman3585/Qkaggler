"""condmass (26.12): where the conditional Toffoli mass of an invsqrt kmx circuit sits.

    python condmass.py circuit.kmx [--shots 8192] [--top 40]
For every Toffoli (CCX/CCZ/CSWAP) the fraction of shots on which its condition stack is active is measured on random
x (bit-parallel, same gate semantics as blockdep.py). Prints the expected Toffoli count (verifier-style mean), the
unconditional part, and the conditional Toffolis grouped by their outermost top-level conditional block.
"""
import argparse
import os
import sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from blockdep import parse, MAXX

ap = argparse.ArgumentParser()
ap.add_argument('kmx'); ap.add_argument('--shots', type=int, default=8192); ap.add_argument('--seed', type=int, default=5)
ap.add_argument('--top', type=int, default=40)
a = ap.parse_args()
ops, xq = parse(a.kmx)
nq = 36; nb = 2048; W = a.shots // 64
rng = np.random.default_rng(a.seed)
xs = rng.integers(1, MAXX + 1, size=a.shots)
q = np.zeros((nq, W), np.uint64)
for j, qq in enumerate(xq):
    bits = ((xs >> j) & 1).astype(np.uint8)
    q[qq] = np.packbits(bits.reshape(W, 64)[:, ::-1], axis=1).view('>u8').ravel().astype(np.uint64)
b = np.zeros((nb, W), np.uint64)
ones = np.full(W, ~np.uint64(0), np.uint64)
stack = [ones]; top = []   # top: index of the outermost PUSH_CONDITION currently open
def pc(v):
    return int(np.unpackbits(v.view(np.uint8)).sum())
def rand():
    return rng.integers(0, 2 ** 63, size=W, dtype=np.int64).astype(np.uint64) ^ (
        rng.integers(0, 2, size=W, dtype=np.int64).astype(np.uint64) << np.uint64(63))
tot = 0.0; unc = 0.0; groups = {}
for i, (name, args, cond, ang) in enumerate(ops):
    c = stack[-1]
    if name == 'PUSH_CONDITION':
        if len(stack) == 1: top.append(i)
        stack.append(c & b[cond]); continue
    if name == 'POP_CONDITION':
        stack.pop()
        if len(stack) == 1: top.pop()
        continue
    act = c & b[cond] if cond is not None else c
    if name in ('CCX', 'CCZ', 'CSWAP'):
        p = pc(act) / a.shots
        tot += p
        if len(stack) == 1 and cond is None: unc += 1
        else:
            k = top[-1] if top else i
            g = groups.setdefault(k, [0.0, 0, ops[k][2] if top else cond])
            g[0] += p; g[1] += 1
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
print(f'expected Toffoli {tot:.4f}  unconditional {unc:.0f}  conditional mass {tot - unc:.4f}')
rows = sorted(groups.items(), key=lambda kv: -kv[1][0])
for k, (m, n, cb) in rows[:a.top]:
    print(f'block at op {k:6d} if b{cb}: {n:3d} Toffolis, expected {m:7.4f}')
