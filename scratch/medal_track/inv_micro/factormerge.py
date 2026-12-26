"""Screen: conditional Toffoli-like fix-ups with different condition bits that share a product A*B (fork INVSQRT).

(-1)^(b1 A B L1) (-1)^(b2 A B L2) needs only one CCZ per outcome pair: (b1,~b2) CCZ(A,B,L1), (~b1,b2) CCZ(A,B,L2),
(b1,b2) CCZ(A,B,L1+L2) with L1+L2 formed in place by CX.  Probability 3/4 instead of 1/2 + 1/2: saving 0.25 per
pair (more for deeper conditions), no extra wire, if A, B, L1, L2 are all on wires (as XORs) at one moment.

Interpretation with every measurement outcome forced to 1, so every fix-up block runs on every sampled x.  For each
conditional CCX (controls A, B) and CCZ (three pairs) the product is normalised up to affine changes of the factors
(A*B, (A+1)*B, A*(B+1), (A+1)*(B+1) give the same CCZ class).  Matches between gates whose outermost condition bits
differ are reported with their op indices.

    python factormerge.py CIRCUIT.kmb [--samples N]
    PYTHONPATH = kickmix : verifiers : tools : scratch/public_1223
"""
from __future__ import annotations

import argparse
from collections import defaultdict

import numpy as np

import kickmix as km
from analyze_invsqrt import SPEC, parse, table
from fixscreen import contexts


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('circuit')
    ap.add_argument('--samples', type=int, default=2048)
    ap.add_argument('--seed', type=int, default=3)
    a = ap.parse_args()
    c = km.Circuit.from_file(a.circuit, format='kmb')
    x_ids = [q.id for q in c.register_data['x']]
    nq = c.num_qubits
    prog = parse(str(c))
    ctx = contexts(prog)
    rng = np.random.default_rng(a.seed)
    xs = np.unique(np.array(list(range(1, 300)) + rng.integers(1, SPEC.max_x + 1, size=a.samples).tolist(),
                            dtype=np.uint64))
    size = len(xs)
    ones = (1 << size) - 1
    state = [0] * nq
    for k, q in enumerate(x_ids):
        state[q] = table((xs >> np.uint64(k)) & np.uint64(1))
    bits = {}
    stack = [ones]
    gates = []                       # (index, outer bit, depth, kind, [factor tables])
    for i, (num, op, q, b, ang, cond) in enumerate(prog):
        mask = stack[-1] if cond is None else stack[-1] & bits.get(cond, 0)
        if op == 'PUSH_CONDITION':
            stack.append(mask)
            continue
        if op == 'POP_CONDITION':
            stack.pop()
            continue
        cx = ctx[i]
        if op in ('CCX', 'CCZ') and cx and mask == ones:
            fac = [state[w] for w in (q[:2] if op == 'CCX' else q)]
            gates.append((i, cx[0], len(cx), op, fac))
        if op == 'CX':
            state[q[1]] ^= state[q[0]] & mask
        elif op == 'CCX':
            state[q[2]] ^= state[q[0]] & state[q[1]] & mask
        elif op == 'X':
            state[q[0]] ^= mask
        elif op in ('SWAP', 'CSWAP'):
            x0, x1 = q[-2], q[-1]
            d = (state[x0] ^ state[x1]) & mask
            if op == 'CSWAP':
                d &= state[q[0]]
            state[x0] ^= d
            state[x1] ^= d
        elif op in ('HMR', 'R'):
            if op == 'HMR':
                bits[b[0]] = (bits.get(b[0], 0) & ~mask) | mask          # outcome forced to 1
            state[q[0]] &= ones ^ mask
        elif op == 'BIT_INVERT':
            bits[b[0]] = bits.get(b[0], 0) ^ mask
        elif op in ('BIT_STORE0', 'BIT_STORE1'):
            bits[b[0]] = (bits.get(b[0], 0) & ~mask) | (mask if op == 'BIT_STORE1' else 0)

    def canon(A, B):
        cands = []
        for p in (A & B, (A ^ ones) & B, A & (B ^ ones), (A ^ ones) & (B ^ ones)):
            cands.append(p)
        return min(cands)

    cls = defaultdict(list)
    for gi, (i, outer, depth, op, fac) in enumerate(gates):
        pairs = [(0, 1)] if op == 'CCX' else [(0, 1), (0, 2), (1, 2)]
        for u, v in pairs:
            A, B = fac[u], fac[v]
            if A in (0, ones) or B in (0, ones):
                continue
            cls[canon(A, B)].append((i, outer, depth, op, (u, v)))
    print(f'{size} inputs; conditional Toffoli-like gates active on every sample: {len(gates)} '
          f'(weight {sum(0.5 ** g[2] for g in gates):.2f})')
    hits = 0
    for key, lst in cls.items():
        outers = {g[1] for g in lst}
        if len(outers) >= 2:
            hits += 1
            print('shared product class:', [(g[0], 'b%d' % g[1], g[2], g[3], g[4]) for g in lst][:12])
    print('classes with gates under different outermost bits:', hits)


if __name__ == '__main__':
    main()
