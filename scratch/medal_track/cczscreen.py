"""Screen: paid CCZ fix-ups of an invsqrt circuit whose cubic term becomes quadratic at a later moment (read-only).

An HMR fix-up family that pays Toffolis is (in V30) a block of Z / CZ / CCZ under the measured bit m.  Its Z and CZ
are free.  Each CCZ applies (-1)^(m f(x)) with f = w_a w_b w_c at that instruction.  That phase may be applied at any
later top-level moment t before m is rewritten, on any representation of f by the wires of t.  If f lies in
Quad(t) = span{1, w_i, w_i w_j} of the stable wires at t (wires that do not depend on HMR outcomes), the CCZ can be
replaced by m-conditioned NEG / Z / CZ at t: free, saving 0.5 Toffoli per CCZ (one condition level).

fixscreen.py tests the whole family value v at one moment; this tests each CCZ term f alone (v - f stays at the
family as CZ/Z), at every top-level moment.  Sample-based: every hit must pass the exact simulator.

    python cczscreen.py CIRCUIT.kmb [--samples N] [--seed S] [--json OUT]
    PYTHONPATH = kickmix : verifiers : tools : scratch/public_1223
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np

import kickmix as km
from analyze_invsqrt import table, parse
from fixscreen import ProvSpan, contexts, families

PHASE_ONLY = ('Z', 'CZ', 'CCZ', 'NEG')


def run(prog, x_ids, nq, xs, seed, ccz_at, on_moment):
    """Bit-parallel run.  ccz_at: CCZ instruction indices whose triple product is returned.
    on_moment(i, state) is called before every top-level instruction i (state is the live list: copy it)."""
    size = len(xs)
    ones = (1 << size) - 1
    rng = np.random.default_rng(seed)
    state = [0] * nq
    for k, q in enumerate(x_ids):
        state[q] = table((xs >> np.uint64(k)) & np.uint64(1))
    bits: dict[int, int] = {}
    stack = [ones]
    prods = {}
    for i, (num, op, q, b, ang, cond) in enumerate(prog):
        if len(stack) == 1 and cond is None and op not in ('PUSH_CONDITION', 'POP_CONDITION'):
            on_moment(i, state)
        mask = stack[-1] if cond is None else stack[-1] & bits.get(cond, 0)
        if op == 'PUSH_CONDITION':
            stack.append(mask)
            continue
        if op == 'POP_CONDITION':
            stack.pop()
            continue
        if i in ccz_at:
            prods[i] = state[q[0]] & state[q[1]] & state[q[2]]
        if op == 'CX':
            state[q[1]] ^= state[q[0]] & mask
        elif op == 'CCX':
            state[q[2]] ^= state[q[0]] & state[q[1]] & mask
        elif op == 'X':
            state[q[0]] ^= mask
        elif op in ('SWAP', 'CSWAP'):
            a, c = q[-2], q[-1]
            delta = (state[a] ^ state[c]) & mask
            if op == 'CSWAP':
                delta &= state[q[0]]
            state[a] ^= delta
            state[c] ^= delta
        elif op in ('HMR', 'R'):
            outcome = int.from_bytes(rng.bytes((size + 7) // 8), 'little') & ones
            if op == 'HMR':
                bits[b[0]] = (bits.get(b[0], 0) & ~mask) | (outcome & mask)
            state[q[0]] &= ones ^ mask
        elif op == 'BIT_INVERT':
            bits[b[0]] = bits.get(b[0], 0) ^ mask
        elif op in ('BIT_STORE0', 'BIT_STORE1'):
            bits[b[0]] = (bits.get(b[0], 0) & ~mask) | (mask if op == 'BIT_STORE1' else 0)
    return prods


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('circuit')
    p.add_argument('--samples', type=int, default=4096)
    p.add_argument('--seed', type=int, default=7)
    p.add_argument('--json')
    a = p.parse_args()
    t0 = time.time()
    c = km.Circuit.from_file(a.circuit, format='kmb')
    x_ids = [q.id for q in c.register_data['x']]
    nq = c.num_qubits
    prog = parse(str(c))
    ctx = contexts(prog)
    fams = [f for f in families(prog, ctx) if f['weight'] > 0 and f['closed']]
    phase_fams = [f for f in fams if all(prog[j][1] in PHASE_ONLY for j in f['family'])]
    cczs = []                          # (ccz index, family)
    for f in phase_fams:
        for j in f['family']:
            if prog[j][1] == 'CCZ':
                cczs.append((j, f))
    print(f'{len(fams)} paid closed families, {len(phase_fams)} phase-only, {len(cczs)} CCZ terms, '
          f'weight {sum(0.5 ** len(ctx[j]) for j, _ in cczs):.2f}')

    max_x = 3_133_452
    rng = np.random.default_rng(a.seed)
    special = set(range(1, 2049)) | {max_x, max_x - 1} | {4 ** k for k in range(11)} | {4 ** k - 1 for k in range(1, 11)}
    special |= {2 * 4 ** k for k in range(11)} | {2 * 4 ** k - 1 for k in range(1, 11)}
    special = {s for s in special if 1 <= s <= max_x}
    rest = rng.integers(1, max_x + 1, size=max(0, a.samples - len(special)))
    xs = np.array(sorted(special | set(int(r) for r in rest)), dtype=np.uint64)
    ones = (1 << len(xs)) - 1
    print('sample', len(xs))

    ccz_at = {j for j, _ in cczs}
    snaps = {}
    prods1 = run(prog, x_ids, nq, xs, 1, ccz_at, lambda i, s: snaps.__setitem__(i, list(s)))
    stable = {}                        # moment -> bitmask of wires equal under a second HMR seed

    def compare(i, s):
        s1 = snaps[i]
        stable[i] = sum(1 << k for k in range(nq) if s[k] == s1[k])

    prods2 = run(prog, x_ids, nq, xs, 2, ccz_at, compare)
    good = [(j, f) for j, f in cczs if prods1[j] == prods2[j]]
    print(f'moments {len(snaps)}, CCZ terms with outcome-independent value {len(good)} of {len(cczs)} '
          f'({time.time() - t0:.0f} s)')

    hits = {}
    pending = sorted(good, key=lambda t: t[0])
    last_wires = None
    for i in sorted(snaps):
        live = [(j, f) for j, f in pending if j < i < f['end'] and j not in hits]
        if not live:
            continue
        w = snaps[i]
        wires = [k for k in range(nq) if w[k] and stable[i] >> k & 1]
        key = tuple(id(w[k]) for k in wires)
        if key == last_wires:
            continue                   # same wire values as the previous tested moment
        last_wires = key
        gens = [('1', ones)] + [(f'w{k}', w[k]) for k in wires]
        gens += [(f'w{k}w{l}', w[k] & w[l]) for ki, k in enumerate(wires) for l in wires[ki + 1:]]
        sp = ProvSpan()
        for g, (name, v) in enumerate(gens):
            sp.add(v, 1 << g)
        for j, f in live:
            prov = sp.express(prods1[j])
            if prov is not None:
                hits[j] = {'moment': i, 'hmr': f['hmr'], 'bit': f['bit'],
                           'terms': [gens[g][0] for g in range(len(gens)) if prov >> g & 1]}
    print(f'screen done ({time.time() - t0:.0f} s): CCZ terms made free on the sample {len(hits)} of {len(good)}')
    for j in sorted(hits):
        h = hits[j]
        print(f"  CCZ [{j}] {prog[j][2]} of HMR [{h['hmr']}] b{h['bit']} -> moment {h['moment']} "
              f"({h['moment'] - j:+d}) terms {len(h['terms'])}: {' '.join(h['terms'][:10])}")
    if a.json:
        with open(a.json, 'w') as fh:
            json.dump({'cczs': [j for j, _ in cczs], 'hits': {str(k): v for k, v in hits.items()}}, fh)


if __name__ == '__main__':
    main()
