"""blockmerge (26.12): can two conditional recompute blocks of an invsqrt kmx circuit be merged by record parity?

    python blockmerge.py circuit.kmx [--shots 2048] [--top 30]

Every top-level PUSH_CONDITION block that holds Toffolis is run a second time on a copy of the state with its own
condition forced on (all shots), tracking the phase bit of every shot (Z, CZ, CCZ, NEG, and an X-basis HMR adds
m & value).  Run twice with independent inner HMR outcomes: a block is a phase unit if the wires come back unchanged
and the phase bits agree.  Its phase function g is then compared with every other unit under a different record:
  equal g                         -> (-1)^{bX g} (-1)^{bY g} = (-1)^{(bX ^ bY) g}: one block under bX ^ bY saves
                                     about half a block of Toffolis;
  g_i ^ g_j affine in the wires   -> the same, plus a Clifford correction under one of the records.
Blocks with Z_POW are skipped.  Samples: every x < 1,024 plus random x (gate semantics as blockdep.py).
"""
import argparse, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from blockdep import parse, MAXX, in_span

ap = argparse.ArgumentParser()
ap.add_argument('kmx'); ap.add_argument('--shots', type=int, default=2048); ap.add_argument('--seed', type=int, default=17)
ap.add_argument('--top', type=int, default=30)
a = ap.parse_args()
ops, xq = parse(a.kmx)
nq = 36; nb = 2048; W = a.shots // 64; n = len(ops)
rng = np.random.default_rng(a.seed)
xs = rng.integers(1, MAXX + 1, size=a.shots); xs[:1023] = np.arange(1, 1024)
ONES = np.full(W, ~np.uint64(0), np.uint64)
def rand():
    return rng.integers(0, 2 ** 63, size=W, dtype=np.int64).astype(np.uint64) ^ (
        rng.integers(0, 2, size=W, dtype=np.int64).astype(np.uint64) << np.uint64(63))

# block ranges: top-level PUSH .. matching POP, with Toffolis inside, without Z_POW
blocks = []
i = 0
while i < n:
    if ops[i][0] == 'PUSH_CONDITION':
        d, j = 0, i
        while True:
            if ops[j][0] == 'PUSH_CONDITION': d += 1
            elif ops[j][0] == 'POP_CONDITION':
                d -= 1
                if d == 0: break
            j += 1
        body = ops[i + 1:j]
        nt = sum(o[0] in ('CCX', 'CCZ', 'CSWAP') for o in body)
        if nt and not any(o[0] == 'Z_POW' for o in body):
            blocks.append((i, j, ops[i][2], nt))
        i = j + 1
    else:
        i += 1
starts = {s: (s, e, r, nt) for (s, e, r, nt) in blocks}

def step(q, b, ph, stack, op):
    name, args, cond, ang = op
    c = stack[-1]
    if name == 'PUSH_CONDITION':
        stack.append(c & b[cond]); return
    if name == 'POP_CONDITION':
        stack.pop(); return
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
        r = rand()
        if ph is not None: ph ^= r & act & q[args[0]]
        b[args[1]] = (b[args[1]] & ~act) | (r & act); q[args[0]] &= ~act
    elif name == 'BIT_INVERT': b[args[0]] ^= act
    elif name == 'BIT_STORE0': b[args[0]] &= ~act
    elif name == 'BIT_STORE1': b[args[0]] |= act
    elif ph is not None:
        if name == 'Z': ph ^= act & q[args[0]]
        elif name == 'CZ': ph ^= act & q[args[0]] & q[args[1]]
        elif name == 'CCZ': ph ^= act & q[args[0]] & q[args[1]] & q[args[2]]
        elif name == 'NEG': ph ^= act

def run_forced(q0, b0, s, e):
    q = q0.copy(); b = b0.copy(); ph = np.zeros(W, np.uint64); stack = [ONES]
    for k in range(s + 1, e):
        step(q, b, ph, stack, ops[k])
    return q, ph

q = np.zeros((nq, W), np.uint64)
for j, qq in enumerate(xq):
    bits = ((xs >> j) & 1).astype(np.uint8)
    q[qq] = np.packbits(bits.reshape(W, 64)[:, ::-1], axis=1).view('>u8').ravel().astype(np.uint64)
b = np.zeros((nb, W), np.uint64)
stack = [ONES]
units = []
for i in range(n):
    if i in starts and len(stack) == 1:
        s, e, r, nt = starts[i]
        q1, g1 = run_forced(q, b, s, e)
        q2, g2 = run_forced(q, b, s, e)
        pure = bool(np.array_equal(q1, q) and np.array_equal(q2, q) and np.array_equal(g1, g2))
        units.append((s, e, r, nt, pure, g1, q.copy()))
    step(q, b, None, stack, ops[i])

def pc(v):
    return int(np.unpackbits(v.view(np.uint8)).sum())
pu = [u for u in units if u[4]]
print(f'{len(units)} top-level blocks with Toffolis, {len(pu)} are phase units')
hits = []
for x in range(len(pu)):
    for y in range(x + 1, len(pu)):
        s1, e1, r1, n1, _, g1, _ = pu[x]
        s2, e2, r2, n2, _, g2, q2 = pu[y]
        if r1 == r2:
            continue
        d = g1 ^ g2
        if not d.any():
            hits.append(('equal', s1, r1, n1, s2, r2, n2)); continue
        rows = np.array([ONES] + [q2[k] for k in range(nq)])
        ok, _ = in_span(rows, d)
        if ok:
            hits.append(('affine', s1, r1, n1, s2, r2, n2))
for h in hits[:a.top]:
    print(f'{h[0]:6s}: block {h[1]} if b{h[2]} ({h[3]} tof)  ~  block {h[4]} if b{h[5]} ({h[6]} tof)')
print(len(hits), 'mergeable pairs')
for u in units[:a.top]:
    print(f'block {u[0]}-{u[1]} if b{u[2]}: {u[3]} Toffolis, phase unit {int(u[4])}, |g| {pc(u[5])}')
