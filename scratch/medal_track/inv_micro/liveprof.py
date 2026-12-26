"""Live-width profile of an invsqrt kmx on a sample of inputs (26.12, medal track, 36 -> 35 qubit screen).

Bit-parallel value simulation (64 inputs per word): X, CX, CCX, SWAP, CSWAP, R, HMR (random outcome bit, wire reset),
classical conditions (PUSH_CONDITION / POP_CONDITION, `if bN`, BIT_INVERT).  Phase gates are ignored.  After every op
a wire is "constant" if it holds the same value on every sampled shot; the live width is the number of non-constant
wires.  A sample can only under-report liveness, so width-36 points found here are real; width-35 points are
candidates that need an exact check (invsim) before use.

    python liveprof.py C.kmx OUT.npz [--n-rand 131072] [--seed 1]
OUT.npz: live (ops,) live width after each op, const (ops, Q) bool, names (ops,) op names.
"""
import argparse
import sys

import numpy as np

sys.path.insert(0, __file__.rsplit('/', 1)[0] if '/' in __file__ else '.')
from kmxops import parse  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('kmx'); ap.add_argument('out')
ap.add_argument('--n-rand', type=int, default=131072)
ap.add_argument('--seed', type=int, default=1)
a = ap.parse_args()
ops, regs = parse(a.kmx)
# x register: the first APPEND_TO_REGISTER line(s) name the input qubits
xq = []
for line in regs:
    xq += [int(t[1:]) for t in line.split() if t.startswith('q')]
Q = 1 + max(max(op['q']) for op in ops if op['q'])
rng = np.random.default_rng(a.seed)
MAXX = 3133452
xs = np.concatenate([np.arange(1, 65537), rng.integers(1, MAXX + 1, a.n_rand)]).astype(np.uint64)
n = len(xs) - len(xs) % 64
xs = xs[:n]
W = n // 64
bits = ((xs[:, None] >> np.arange(64, dtype=np.uint64)[None, :]) & np.uint64(1)).astype(np.uint8)   # (n, 64)


def pack(col):
    return np.packbits(col.reshape(W, 64), axis=1, bitorder='little').view(np.uint64).ravel()


wires = np.zeros((Q, W), np.uint64)
for j, q in enumerate(xq):
    wires[q] = pack(bits[:, j])
ALL = np.uint64(0xFFFFFFFFFFFFFFFF)
cbits = {}
stack = []
mask = np.full(W, ALL)


def cond_mask():
    m = np.full(W, ALL)
    for b in stack:
        m &= cbits.get(b, np.zeros(W, np.uint64))
    return m


def isconst(v):
    return bool((v == 0).all() or (v == ALL).all())


const = np.ones((len(ops), Q), bool)
cur = np.array([isconst(wires[q]) for q in range(Q)])
live = np.zeros(len(ops), np.int16)
names = []
for i, op in enumerate(ops):
    nm, q = op['name'], op['q']
    names.append(nm)
    if nm == 'PUSH_CONDITION':
        stack.append(op['cond']); mask = cond_mask()
    elif nm == 'POP_CONDITION':
        stack.pop(); mask = cond_mask()
    else:
        m = mask
        if op['cond'] is not None and nm != 'PUSH_CONDITION':
            m = mask & cbits.get(op['cond'], np.zeros(W, np.uint64))
        touched = []
        if nm == 'X':
            wires[q[0]] ^= m; touched = [q[0]]
        elif nm == 'CX':
            wires[q[1]] ^= wires[q[0]] & m; touched = [q[1]]
        elif nm == 'CCX':
            wires[q[2]] ^= wires[q[0]] & wires[q[1]] & m; touched = [q[2]]
        elif nm == 'SWAP':
            d = (wires[q[0]] ^ wires[q[1]]) & m
            wires[q[0]] ^= d; wires[q[1]] ^= d; touched = q[:2]
        elif nm == 'CSWAP':
            d = (wires[q[1]] ^ wires[q[2]]) & wires[q[0]] & m
            wires[q[1]] ^= d; wires[q[2]] ^= d; touched = q[1:3]
        elif nm in ('R',):
            wires[q[0]] &= ~m; touched = [q[0]]
        elif nm == 'HMR':
            b = op['b'][0]
            r = rng.integers(0, 2**63, W, dtype=np.uint64) * np.uint64(2) + rng.integers(0, 2, W, dtype=np.uint64)
            cbits[b] = (cbits.get(b, np.zeros(W, np.uint64)) & ~m) | (r & m)
            wires[q[0]] &= ~m; touched = [q[0]]
        elif nm == 'BIT_INVERT':
            b = op['b'][0]
            cbits[b] = cbits.get(b, np.zeros(W, np.uint64)) ^ m
        elif nm in ('Z', 'CZ', 'CCZ', 'Z_POW', 'NEG', 'T', 'T_DAG', 'S', 'S_DAG', 'H'):
            pass
        else:
            raise SystemExit(f'unknown op {nm} at {i}: {op["line"]}')
        for t in touched:
            cur[t] = isconst(wires[t])
    const[i] = cur
    live[i] = Q - int(cur.sum())
np.savez_compressed(a.out, live=live, const=const, names=np.array(names))
print(f'ops {len(ops)}  Q {Q}  sample {n}  max live {live.max()}  ops at max {int((live == live.max()).sum())}')
for w in range(int(live.max()), int(live.max()) - 4, -1):
    print(f'  live >= {w}: {int((live >= w).sum())} ops')
# runs of live == max
mx = live.max(); runs = []; s = None
for i, v in enumerate(live):
    if v == mx and s is None: s = i
    if v != mx and s is not None: runs.append((s, i - 1)); s = None
if s is not None: runs.append((s, len(live) - 1))
print(f'runs at live {mx}: {len(runs)}')
for r in runs[:80]:
    print('  ', r, r[1] - r[0] + 1)
