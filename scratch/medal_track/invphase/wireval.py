"""wireval (26.12): value of chosen wires at chosen ops for every x in a range (one shot per x, random HMR).

    python wireval.py circuit.kmx LO:HI WIRES OPS     e.g. 1:64 29,32 27600,29000
Prints, per op, for each wire: the set of x where it is 1 (compressed) and whether it equals a given reference.
"""
import sys, os
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from blockdep import parse
ops, xq = parse(sys.argv[1])
lo, hi = map(int, sys.argv[2].split(':'))
wires = [int(t) for t in sys.argv[3].split(',')]
at = sorted(int(t) for t in sys.argv[4].split(','))
xs = np.arange(lo, hi)
S = len(xs); W = (S + 63) // 64; pad = W * 64 - S
xs = np.concatenate([xs, np.full(pad, xs[-1])])
nq = 36; nb = 2048
rng = np.random.default_rng(3)
q = np.zeros((nq, W), np.uint64)
for j, qq in enumerate(xq):
    bits = ((xs >> j) & 1).astype(np.uint8)
    q[qq] = np.packbits(bits.reshape(W, 64)[:, ::-1], axis=1).view('>u8').ravel().astype(np.uint64)
b = np.zeros((nb, W), np.uint64)
stack = [np.full(W, ~np.uint64(0), np.uint64)]
def rand():
    return rng.integers(0, 2 ** 63, size=W, dtype=np.int64).astype(np.uint64) ^ (
        rng.integers(0, 2, size=W, dtype=np.int64).astype(np.uint64) << np.uint64(63))
def unpack(v):
    return np.unpackbits(v.astype('>u8').view(np.uint8)).reshape(W, 64).ravel()[:S]
k = 0
for i, (name, args, cond, ang) in enumerate(ops):
    while k < len(at) and at[k] == i:
        for w in wires:
            u = unpack(q[w]); ones_ = xs[:S][u == 1]
            print(f'op {i} q{w}: {u.sum()} of {S} ones; x with 1: {ones_[:12].tolist()}{"..." if len(ones_) > 12 else ""}')
        k += 1
    if k >= len(at): break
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
    elif name == 'R': q[args[0]] &= ~act
    elif name == 'HMR':
        r = rand(); b[args[1]] = (b[args[1]] & ~act) | (r & act); q[args[0]] &= ~act
    elif name == 'BIT_INVERT': b[args[0]] ^= act
    elif name == 'BIT_STORE0': b[args[0]] &= ~act
    elif name == 'BIT_STORE1': b[args[0]] |= act
