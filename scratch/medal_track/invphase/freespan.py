"""freespan (26.12): maximal op intervals in which a wire is zero on every sampled shot (an unused pebble).

    python freespan.py circuit.kmx [--shots 4096] [--min 200]
"""
import argparse, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from blockdep import parse, MAXX
ap = argparse.ArgumentParser()
ap.add_argument('kmx'); ap.add_argument('--shots', type=int, default=4096); ap.add_argument('--seed', type=int, default=11)
ap.add_argument('--min', type=int, default=200)
ap.add_argument('--xlist', default=None, help='lo:hi, use every x in [lo, hi) (padded by repetition)')
a = ap.parse_args()
ops, xq = parse(a.kmx)
nq = 36; nb = 2048; W = a.shots // 64
rng = np.random.default_rng(a.seed)
xs = rng.integers(1, MAXX + 1, size=a.shots)
if a.xlist:
    lo, hi = map(int, a.xlist.split(':'))
    xs = np.resize(np.arange(lo, hi), a.shots)
q = np.zeros((nq, W), np.uint64)
for j, qq in enumerate(xq):
    bits = ((xs >> j) & 1).astype(np.uint8)
    q[qq] = np.packbits(bits.reshape(W, 64)[:, ::-1], axis=1).view('>u8').ravel().astype(np.uint64)
b = np.zeros((nb, W), np.uint64)
stack = [np.full(W, ~np.uint64(0), np.uint64)]
def rand():
    return rng.integers(0, 2 ** 63, size=W, dtype=np.int64).astype(np.uint64) ^ (
        rng.integers(0, 2, size=W, dtype=np.int64).astype(np.uint64) << np.uint64(63))
start = [0 if not q[k].any() else None for k in range(nq)]
spans = []
touched = [False] * nq
for i, (name, args, cond, ang) in enumerate(ops):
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
    for k in set(args) if name not in ('BIT_INVERT', 'BIT_STORE0', 'BIT_STORE1', 'HMR') else ((args[0],) if name == 'HMR' else ()):
        z = not q[k].any()
        if z and start[k] is None:
            start[k] = i + 1
        elif not z and start[k] is not None:
            if i - start[k] >= a.min: spans.append((k, start[k], i))
            start[k] = None
for k in range(nq):
    if start[k] is not None and len(ops) - start[k] >= a.min: spans.append((k, start[k], len(ops)))
spans.sort(key=lambda s: s[1])
for k, s, e in spans:
    print(f'q{k:<2d} free ops {s:6d}-{e:6d}  ({e - s} ops)')
