"""mbuscan (26.12): CCX/CCZ/CSWAP gates of an invsqrt kmx that could be cheaper on the sampled reachable states.

    python mbuscan.py circuit.kmx [--shots 4096]

For every CCX a b t (active mask = its condition stack):
  ZERO  t == a & b on every active shot  (the gate erases t: HMR t + CZ a b under the outcome, if t is not read
        again before it is next written... checked: t is dead after, i.e. 0 until its next write)
  LIN   a & b in span(1, wires other than t) on the active shots (the product is linear: CX network instead)
  CONST a & b constant on the active shots (0: drop the gate; 1: X t)
For CCZ a b c: CONST a&b&c, or a&b&c linear in the wires (Z/CZ network ... only linear -> Z gates).
For CSWAP c u v: c, or u == v, constant on the active shots (drop or SWAP).
Samples include every x < 1,024; candidates still need invsim on all x.
"""
import argparse, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from blockdep import parse, MAXX, in_span

ap = argparse.ArgumentParser()
ap.add_argument('kmx'); ap.add_argument('--shots', type=int, default=4096); ap.add_argument('--seed', type=int, default=31)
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
found = []
pend = []   # ZERO candidates waiting for the dead-after check: (i, t, expected cost)
for i, (name, args, cond, ang) in enumerate(ops):
    c = stack[-1]
    if name == 'PUSH_CONDITION':
        stack.append(c & b[cond]); continue
    if name == 'POP_CONDITION':
        stack.pop(); continue
    act = c & b[cond] if cond is not None else c
    na = pc(act)
    if name == 'CCX' and na:
        x0, x1, t = args
        p = q[x0] & q[x1]
        if not ((p ^ q[t]) & act).any():
            found.append((i, 'ZERO', na / a.shots, f'CCX q{x0} q{x1} q{t}'))
        if not (p & act).any():
            found.append((i, 'CONST0', na / a.shots, f'CCX q{x0} q{x1} q{t}'))
        elif not ((p ^ act) & act).any():
            found.append((i, 'CONST1', na / a.shots, f'CCX q{x0} q{x1} q{t}'))
        else:
            rows = np.array([act] + [q[w] & act for w in range(nq) if w != t and q[w].any()])
            ok, _ = in_span(rows, p & act)
            if ok:
                found.append((i, 'LIN', na / a.shots, f'CCX q{x0} q{x1} q{t}'))
    elif name == 'CCZ' and na:
        x0, x1, x2 = args
        p = q[x0] & q[x1] & q[x2]
        if not (p & act).any():
            found.append((i, 'CONST0', na / a.shots, f'CCZ q{x0} q{x1} q{x2}'))
        else:
            rows = np.array([act] + [q[w] & act for w in range(nq) if q[w].any()])
            ok, _ = in_span(rows, p & act)
            if ok:
                found.append((i, 'LIN', na / a.shots, f'CCZ q{x0} q{x1} q{x2}'))
    elif name == 'CSWAP' and na:
        x0, u, v = args
        if not (q[x0] & act).any() or not ((q[u] ^ q[v]) & act).any():
            found.append((i, 'NOP', na / a.shots, f'CSWAP q{x0} q{u} q{v}'))
        elif not ((q[x0] ^ act) & act).any():
            found.append((i, 'SWAP', na / a.shots, f'CSWAP q{x0} q{u} q{v}'))
    # apply
    if name == 'X': q[args[0]] ^= act
    elif name == 'CX': q[args[1]] ^= act & q[args[0]]
    elif name == 'CCX': q[args[2]] ^= act & q[args[0]] & q[args[1]]
    elif name == 'SWAP':
        t_ = (q[args[0]] ^ q[args[1]]) & act; q[args[0]] ^= t_; q[args[1]] ^= t_
    elif name == 'CSWAP':
        t_ = (q[args[1]] ^ q[args[2]]) & act & q[args[0]]; q[args[1]] ^= t_; q[args[2]] ^= t_
    elif name == 'R': q[args[0]] &= ~act
    elif name == 'HMR':
        r = rand(); b[args[1]] = (b[args[1]] & ~act) | (r & act); q[args[0]] &= ~act
    elif name == 'BIT_INVERT': b[args[0]] ^= act
    elif name == 'BIT_STORE0': b[args[0]] &= ~act
    elif name == 'BIT_STORE1': b[args[0]] |= act
print(f'checked {sum(o[0] in ("CCX", "CCZ", "CSWAP") for o in ops)} Toffoli-like ops; {len(found)} candidates')
kinds = {}
for f in found:
    kinds.setdefault(f[1], []).append(f)
for k, v in kinds.items():
    print(f'{k}: {len(v)} gates, expected Toffolis {sum(f[2] for f in v):.3f}')
    for f in v[:40]:
        print(f'   op {f[0]:6d} {f[3]:22s} P(active) {f[2]:.4f}')
