"""widthruns (26.12): runs of ops where all 36 wires are live (nonzero on some sampled shot) in an invsqrt kmx.

    python widthruns.py circuit.kmx [--shots 4096] [--cap 36] [--show 60]

Live before op i = nonzero on some shot after ops [0, i).  Prints the number of ops at width >= cap, the runs
(start, end, length, expected Toffolis inside), and per run the wire that is set last before the run starts
(the value whose creation makes the peak) and the wire freed at its end.  Samples include every x < 1,024.
"""
import argparse, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from blockdep import parse, MAXX

ap = argparse.ArgumentParser()
ap.add_argument('kmx'); ap.add_argument('--shots', type=int, default=4096); ap.add_argument('--seed', type=int, default=11)
ap.add_argument('--cap', type=int, default=36); ap.add_argument('--show', type=int, default=60)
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
live = np.zeros((n + 1, nq), bool)
tof = np.zeros(n)
for i, (name, args, cond, ang) in enumerate(ops):
    live[i] = q.any(axis=1)
    c = stack[-1]
    if name == 'PUSH_CONDITION':
        stack.append(c & b[cond]); continue
    if name == 'POP_CONDITION':
        stack.pop(); continue
    act = c & b[cond] if cond is not None else c
    if name in ('CCX', 'CCZ', 'CSWAP'):
        tof[i] = pc(act) / a.shots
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
live[n] = q.any(axis=1)
width = live.sum(axis=1)
print(f'{n} ops; max width {width.max()}; ops at width >= {a.cap}: {(width[:n] >= a.cap).sum()}')
hist = np.bincount(width[:n], minlength=37)
print('width histogram (width: ops):', {w: int(hist[w]) for w in range(37) if hist[w]})
runs = []
i = 0
while i < n:
    if width[i] >= a.cap:
        j = i
        while j < n and width[j] >= a.cap:
            j += 1
        runs.append((i, j))
        i = j
    else:
        i += 1
print(f'{len(runs)} runs at width >= {a.cap}; total Toffolis inside {sum(tof[s:e].sum() for s, e in runs):.2f}')
for s, e in runs[:a.show]:
    born = [w for w in range(nq) if live[s][w] and not live[s - 1][w]] if s > 0 else []
    freed = [w for w in range(nq) if live[e - 1][w] and not live[e][w]]
    print(f'  [{s:6d}, {e:6d}) len {e - s:5d} tof {tof[s:e].sum():6.2f}  born before: {born} at op {s - 1} '
          f'({ops[s - 1][0]})  freed at end: {freed} by op {e - 1} ({ops[e - 1][0]})')
