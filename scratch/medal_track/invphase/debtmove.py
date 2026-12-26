"""debtmove (26.12): can a conditional phase-payment block be replaced by Clifford Z gates at another op?

    python debtmove.py circuit.kmx [--shots 2048] [--quad-step 0]

For every top-level PUSH_CONDITION block with Toffolis that is a phase unit (forced on all shots, twice with
independent inner HMR outcomes: wires unchanged, equal phase bits g), and whose inner records are not used outside
the block, look for ops t (anywhere in the circuit where the block's record holds the same value as at the block)
with g in span(1, wires(t)) over GF(2) on the sampled shots.  Then the block's phase (-1)^{b g} could be paid as
Z gates on those wires under b at t, saving the block's expected Toffolis.  With --quad-step S, every S-th op is
also tested against span(1, wires, pairwise products) (CZ payment).  Samples: every x < 1,024 plus random x.
Hits are candidates only: invsim on all x decides.
"""
import argparse, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from blockdep import parse, MAXX

ap = argparse.ArgumentParser()
ap.add_argument('kmx'); ap.add_argument('--shots', type=int, default=2048); ap.add_argument('--seed', type=int, default=23)
ap.add_argument('--quad-step', type=int, default=0)
a = ap.parse_args()
ops, xq = parse(a.kmx)
nq = 36; nb = 2048; W = a.shots // 64; n = len(ops)
rng = np.random.default_rng(a.seed)
xs = rng.integers(1, MAXX + 1, size=a.shots); xs[:1023] = np.arange(1, 1024)
ONES = np.full(W, ~np.uint64(0), np.uint64)
def rand(g):
    return g.integers(0, 2 ** 63, size=W, dtype=np.int64).astype(np.uint64) ^ (
        g.integers(0, 2, size=W, dtype=np.int64).astype(np.uint64) << np.uint64(63))
aux = np.random.default_rng(a.seed + 1000)   # inner HMR outcomes of the forced block runs
REC_WRITE = ('HMR', 'BIT_INVERT', 'BIT_STORE0', 'BIT_STORE1')
def rec_written(op):
    name, args, cond, ang = op
    if name == 'HMR': return args[1]
    if name in ('BIT_INVERT', 'BIT_STORE0', 'BIT_STORE1'): return args[0]
    return None

# blocks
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
            inner = {rec_written(o) for o in body} - {None}
            used_out = False
            for k in list(range(0, i)) + list(range(j + 1, n)):
                o = ops[k]
                if o[2] in inner or (o[0] == 'PUSH_CONDITION' and o[2] in inner):
                    used_out = True; break
            blocks.append(dict(s=i, e=j, rec=ops[i][2], nt=nt, inner=inner, used_out=used_out))
        i = j + 1
    else:
        i += 1
starts = {bl['s']: bl for bl in blocks}

def step(q, b, ph, stack, op, g):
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
        r = rand(g)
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
        step(q, b, ph, stack, ops[k], aux)
    return q, ph

def pc(v):
    return int(np.unpackbits(v.view(np.uint8)).sum())

main = np.random.default_rng(a.seed + 7)
# pass 1: phase functions of the pure blocks, record values at the blocks, expected cost
q = np.zeros((nq, W), np.uint64)
for j, qq in enumerate(xq):
    bits = ((xs >> j) & 1).astype(np.uint8)
    q[qq] = np.packbits(bits.reshape(W, 64)[:, ::-1], axis=1).view('>u8').ravel().astype(np.uint64)
q_init = q.copy()
b = np.zeros((nb, W), np.uint64)
stack = [ONES]
cands = []
for i in range(n):
    if i in starts and len(stack) == 1:
        bl = starts[i]
        q1, g1 = run_forced(q, b, bl['s'], bl['e'])
        q2, g2 = run_forced(q, b, bl['s'], bl['e'])
        pure = np.array_equal(q1, q) and np.array_equal(q2, q) and np.array_equal(g1, g2)
        if pure and not bl['used_out'] and g1.any():
            bl['g'] = g1; bl['bval'] = b[bl['rec']].copy(); bl['p'] = pc(b[bl['rec']]) / a.shots
            cands.append(bl)
    step(q, b, None, stack, ops[i], main)
print(f'{len(blocks)} blocks with Toffolis, {len(cands)} pure phase-payment candidates, '
      f'expected Toffolis {sum(c["nt"] * c["p"] for c in cands):.2f} (upper bound: nt x P(record))')

# pass 2: at every op, test each g against span(1, wires); record validity = same record value as at the block
def reduce_against(rows, vecs):
    """rows: list of basis vectors (W,), pivots: (word, bit). Gaussian elimination; returns residual of each vec."""
    basis = []
    for r in rows:
        v = r.copy()
        for (bv, wi, bi) in basis:
            if (v[wi] >> np.uint64(bi)) & np.uint64(1): v ^= bv
        nz = np.nonzero(v)[0]
        if len(nz):
            wi = nz[0]; bi = int(v[wi]).bit_length() - 1
            basis.append((v, wi, bi))
    out = []
    for g in vecs:
        v = g.copy()
        for (bv, wi, bi) in basis:
            if (v[wi] >> np.uint64(bi)) & np.uint64(1): v ^= bv
        out.append(not v.any())
    return out

main = np.random.default_rng(a.seed + 7)   # replay the same main-run outcomes
q = q_init.copy()
b = np.zeros((nb, W), np.uint64)
stack = [ONES]
ntested = 0
hits = {id(c): [] for c in cands}
qhits = {id(c): [] for c in cands}
for i in range(n + 1):
    live = [c for c in cands if np.array_equal(b[c['rec']], c['bval']) and not (c['s'] <= i <= c['e'])]
    if live and len(stack) == 1:
        rows = [ONES] + [q[w] for w in range(nq) if q[w].any()]
        ntested += 1
        res = reduce_against(rows, [c['g'] for c in live])
        for c, ok in zip(live, res):
            if ok: hits[id(c)].append(i)
        if a.quad_step and i % a.quad_step == 0:
            lw = [w for w in range(nq) if q[w].any()]
            rows2 = rows + [q[u] & q[v] for k, u in enumerate(lw) for v in lw[k + 1:]]
            res2 = reduce_against(rows2, [c['g'] for c in live])
            for c, ok in zip(live, res2):
                if ok: qhits[id(c)].append(i)
    if i < n:
        step(q, b, None, stack, ops[i], main)
print(f'ops tested: {ntested}')
tot = 0.0
for c in cands:
    h = hits[id(c)]; hq = qhits[id(c)]
    save = c['nt'] * c['p']
    flag = 'LINEAR' if h else ('QUAD' if hq else '')
    if flag: tot += save
    print(f'block {c["s"]:6d}-{c["e"]:6d} if b{c["rec"]:4d}: {c["nt"]} tof, P(b) {c["p"]:.3f}, save <= {save:.3f}  '
          f'{flag} {("lin at " + str(h[:6]) + ("..." if len(h) > 6 else "")) if h else ""}'
          f'{(" quad at " + str(hq[:6])) if hq and not h else ""}')
print(f'candidate saving (upper bound) {tot:.3f} Toffolis')
