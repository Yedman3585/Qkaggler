"""keepscan (26.12): conditional Toffolis of an invsqrt kmx circuit that recompute a value which was alive earlier and
could have been kept, because at least one wire stays free from its erasure to the recomputation.

    python keepscan.py circuit.kmx [--shots 1024] [--window 4000] [--top 40]

For every CCX/CCZ under a condition (active mask M at op j, product P = a&b on M): candidates are P and P ^ wire(u)
at j (the CX-conjugated carry forms).  Every earlier wire version (op i, wire w) inside the window whose value equals a
candidate on M is a match; e = the op that destroyed it.  Reported: min over ops t in [e, j) of the number of wires that
are zero on ALL shots of mask A (A = active mask at e, the shots on which the keep decision must be made) before and
after t, excluding w.  min >= 1 means the value can be carried (SWAPs) from e to j instead of being recomputed.
Saving per hit ~ P(M) Toffoli (one per recomputed product).  Same gate semantics as blockdep.py.
"""
import argparse
import os
import sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from blockdep import parse, MAXX

ap = argparse.ArgumentParser()
ap.add_argument('kmx'); ap.add_argument('--shots', type=int, default=1024); ap.add_argument('--seed', type=int, default=7)
ap.add_argument('--window', type=int, default=4000); ap.add_argument('--top', type=int, default=40)
a = ap.parse_args()
ops, xq = parse(a.kmx)
nq = 36; nb = 2048; W = a.shots // 64; n = len(ops)
rng = np.random.default_rng(a.seed)
xs = rng.integers(1, MAXX + 1, size=a.shots)
xs[:1023] = np.arange(1, 1024)   # every small x (q29 parks [x < 64]; small-x guards)
q = np.zeros((nq, W), np.uint64)
for j, qq in enumerate(xq):
    bits = ((xs >> j) & 1).astype(np.uint8)
    q[qq] = np.packbits(bits.reshape(W, 64)[:, ::-1], axis=1).view('>u8').ravel().astype(np.uint64)
b = np.zeros((nb, W), np.uint64)
ones = np.full(W, ~np.uint64(0), np.uint64)
stack = [ones]
snap = np.zeros((n + 1, nq, W), np.uint64)     # wire values before op i
amask = np.zeros((n + 1, W), np.uint64)        # active condition mask at op i (stack top)
def rand():
    return rng.integers(0, 2 ** 63, size=W, dtype=np.int64).astype(np.uint64) ^ (
        rng.integers(0, 2, size=W, dtype=np.int64).astype(np.uint64) << np.uint64(63))
conds = []   # (j, M, P, ctrl a, ctrl b)
for i, (name, args, cond, ang) in enumerate(ops):
    snap[i] = q
    c = stack[-1]
    amask[i] = c
    if name == 'PUSH_CONDITION':
        stack.append(c & b[cond]); continue
    if name == 'POP_CONDITION':
        stack.pop(); continue
    act = c & b[cond] if cond is not None else c
    if name in ('CCX', 'CCZ') and (len(stack) > 1 or cond is not None):
        conds.append((i, act.copy(), (q[args[0]] & q[args[1]] & act).copy(), args[0], args[1]))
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
snap[n] = q
def pc(v):
    return int(np.unpackbits(v.view(np.uint8)).sum())
hits = []
for (j, M, P, ca, cb) in conds:
    pm = pc(M)
    if pm == 0 or not P.any():
        continue
    us = [None] + [u for u in range(nq) if u not in (ca, cb)]
    cand = [(P if u is None else (P ^ snap[j][u]) & M) for u in us]
    lo = max(0, j - a.window)
    best = None
    seg = snap[lo:j] & M                                  # (L, nq, W)
    for cv, u in zip(cand, us):
        if not cv.any():
            continue
        eq = np.all(seg == cv, axis=2)                     # (L, nq)
        ii, ww = np.nonzero(eq)
        if len(ii) == 0:
            continue
        for w in set(ww.tolist()):
            i_last = lo + int(ii[ww == w].max())
            e = i_last + 1
            if e >= j:
                continue
            A = amask[e]
            z = np.all((snap[e:j + 1] & A) == 0, axis=2)
            both = z[:-1] & z[1:]
            both[:, w] = False
            mfree = int(both.sum(axis=1).min()) if len(both) else 0
            # full match on A: kept value (wire w at i_last) equals the recompute's product form on every shot of A
            Pf = snap[j][ca] & snap[j][cb]
            cf = Pf if u is None else Pf ^ snap[j][u]
            full = bool(np.all((snap[i_last][w] & A) == (cf & A)))
            key = (mfree, full, e)
            if best is None or key > best[0]:
                best = (key, w, e, i_last, u, pc(A) / a.shots, full, ops[e][0])
    if best is not None:
        hits.append((best[0][0], pm / a.shots, j, best[1], best[2], best[3], ops[j][0], ops[j][1], best[4], best[5],
                     best[6], best[7]))
hits.sort(key=lambda h: (-h[0], -h[1]))
print(f'{len(conds)} conditional Toffolis, {len(hits)} recompute a value alive earlier in the window')
for h in hits[:a.top]:
    print(f'minfree {h[0]} P(M) {h[1]:.3f} P(A) {h[9]:.3f} full {int(h[10])}  op {h[2]} {h[6]} {h[7]} form '
          f'{"a&b" if h[8] is None else "a&b^q%d" % h[8]}  value on q{h[3]} at op {h[5]}, destroyed at {h[4]} by {h[11]}')
