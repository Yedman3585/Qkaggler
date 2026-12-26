"""flagspan (26.12): is the parked flag f (q29 = [x < 64] in ops 27557-32773 of the 4638 line) a linear (or one-product)
function of the other wires at some op?  Samples: every x < 64 plus random larger x.

    python flagspan.py circuit.kmx [--wire 29] [--lo 27560] [--hi 32770] [--step 25] [--quad]
"""
import argparse, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from blockdep import parse, MAXX, in_span
ap = argparse.ArgumentParser()
ap.add_argument('kmx'); ap.add_argument('--wire', type=int, default=29)
ap.add_argument('--lo', type=int, default=27560); ap.add_argument('--hi', type=int, default=32770)
ap.add_argument('--step', type=int, default=25); ap.add_argument('--quad', action='store_true')
ap.add_argument('--shots', type=int, default=2048)
a = ap.parse_args()
ops, xq = parse(a.kmx)
nq = 36; nb = 2048; W = a.shots // 64
rng = np.random.default_rng(13)
xs = np.concatenate([np.arange(1, 64), rng.integers(64, MAXX + 1, size=a.shots - 63)])
q = np.zeros((nq, W), np.uint64)
for j, qq in enumerate(xq):
    bits = ((xs >> j) & 1).astype(np.uint8)
    q[qq] = np.packbits(bits.reshape(W, 64)[:, ::-1], axis=1).view('>u8').ravel().astype(np.uint64)
b = np.zeros((nb, W), np.uint64)
stack = [np.full(W, ~np.uint64(0), np.uint64)]
ones = np.full(W, ~np.uint64(0), np.uint64)
def rand():
    return rng.integers(0, 2 ** 63, size=W, dtype=np.int64).astype(np.uint64) ^ (
        rng.integers(0, 2, size=W, dtype=np.int64).astype(np.uint64) << np.uint64(63))
for i, (name, args, cond, ang) in enumerate(ops):
    if a.lo <= i <= a.hi and (i - a.lo) % a.step == 0:
        g = q[a.wire].copy()
        others = [k for k in range(nq) if k != a.wire]
        rows = [ones] + [q[k] for k in others]
        ok, _ = in_span(np.array(rows), g)
        msg = f'op {i}: linear {int(ok)}'
        if a.quad and not ok:
            pr = [q[u] & q[v] for ui, u in enumerate(others) for v in others[ui + 1:]]
            ok2, _ = in_span(np.array(rows + pr), g)
            msg += f'  quadratic {int(ok2)}'
        print(msg, flush=True)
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
    if i > a.hi: break
