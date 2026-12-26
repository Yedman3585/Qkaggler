"""Screen: HMR fix-up families of an invsqrt circuit that could be made free by moving the fix-up later.

An HMR of a qubit holding v(x) leaves the phase (-1)^(m v(x)), m the random outcome.  The circuit pays for its
fix-up "family": every block whose condition context starts with bit m, from the HMR up to the next write of m.
A phase that depends only on x may be applied at any later moment t, on any representation of v by the wires of
that moment.  If v lies in Quad(t) = span{1, w_i, w_i w_j} of the wires at a moment t outside conditional regions,
the family can be replaced by m-conditioned Z / CZ / NEG gates at t: Clifford, so free.

Static part: families, their Toffoli weight (0.5 per condition level), closure (no other bit logic touches m, and
bits made inside the family are used only inside it).
Dynamic part: bit-parallel interpretation on a sample of x (two HMR seeds: wires at the tested moments must not
depend on the outcomes), v(x) of each family's HMR, and Quad(t) membership every `stride` top-level instructions.

Read-only.  A hit on the sample is only a candidate: the edited circuit must pass the exact simulator.

    python fixscreen.py CIRCUIT.kmb [--samples N] [--stride K] [--json OUT]
    PYTHONPATH = kickmix : verifiers : tools
"""
from __future__ import annotations

import argparse
import json
import time
from collections import Counter, defaultdict

import numpy as np

import kickmix as km
from analyze_invsqrt import TOFFOLI_LIKE, parse, table

WRITES_BIT = ('HMR', 'BIT_INVERT', 'BIT_STORE0', 'BIT_STORE1')


def contexts(prog):
    """Condition context (tuple of bits, outermost first) of every instruction; None for PUSH/POP lines."""
    stack, out = [], []
    for num, op, q, b, ang, cond in prog:
        if op == 'PUSH_CONDITION':
            out.append(None)
            stack.append(cond)
            continue
        if op == 'POP_CONDITION':
            out.append(None)
            stack.pop()
            continue
        out.append(tuple(stack) + ((cond,) if cond is not None else ()))
    return out


def families(prog, ctx):
    """Top-level HMR events and their fix-up families."""
    n = len(prog)
    writes = defaultdict(list)
    for i, (num, op, q, b, ang, cond) in enumerate(prog):
        if op in WRITES_BIT:
            writes[b[0]].append(i)
    users = defaultdict(list)           # bit -> instructions whose context contains it
    for i, c in enumerate(ctx):
        if c:
            for bb in set(c):
                users[bb].append(i)

    def next_write(bit, after):
        for j in writes[bit]:
            if j > after:
                return j
        return n

    out = []
    for i, (num, op, q, b, ang, cond) in enumerate(prog):
        if op != 'HMR' or ctx[i]:
            continue
        m = b[0]
        end = next_write(m, i)
        fam, closed, why = [], True, ''
        for j in users[m]:
            if not (i < j < end):
                continue
            c = ctx[j]
            if c[0] != m:
                closed, why = False, f'bit used at depth {c.index(m)} at {j}'
                break
            fam.append(j)
        if closed:
            for j in range(i + 1, end):
                if prog[j][1] in ('BIT_INVERT', 'BIT_STORE0', 'BIT_STORE1') and ctx[j] and m in ctx[j]:
                    closed, why = False, f'bit logic at {j}'
                    break
        if closed:
            fam_set = set(fam)
            for j in fam:
                if prog[j][1] in WRITES_BIT:
                    mm = prog[j][3][0]
                    e2 = next_write(mm, j)
                    for u in users[mm]:
                        if j < u < e2 and u not in fam_set:
                            closed, why = False, f'inner bit b{mm} used outside at {u}'
                            break
                    if not closed:
                        break
        weight = sum(0.5 ** len(ctx[j]) for j in fam if prog[j][1] in TOFFOLI_LIKE)
        out.append({'hmr': i, 'qubit': q[0], 'bit': m, 'end': end, 'family': fam, 'weight': weight,
                    'closed': closed, 'why': why})
    return out


def interpret(prog, ctx, x_ids, nq, xs, seed, record_hmr, test_at, on_test):
    """Bit-parallel run.  record_hmr: set of instruction indices whose HMR input value is returned.
    test_at: set of top-level instruction indices before which on_test(i, state) is called."""
    size = len(xs)
    ones = (1 << size) - 1
    rng = np.random.default_rng(seed)
    state = [0] * nq
    for k, q in enumerate(x_ids):
        state[q] = table((xs >> np.uint64(k)) & np.uint64(1))
    bits: dict[int, int] = {}
    stack = [ones]
    values = {}
    for i, (num, op, q, b, ang, cond) in enumerate(prog):
        if i in test_at:
            on_test(i, state)
        mask = stack[-1] if cond is None else stack[-1] & bits.get(cond, 0)
        if op == 'PUSH_CONDITION':
            stack.append(mask)
            continue
        if op == 'POP_CONDITION':
            stack.pop()
            continue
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
            if i in record_hmr:
                values[i] = state[q[0]] & mask
            outcome = int.from_bytes(rng.bytes((size + 7) // 8), 'little') & ones
            if op == 'HMR':
                bits[b[0]] = (bits.get(b[0], 0) & ~mask) | (outcome & mask)
            state[q[0]] &= ones ^ mask
        elif op == 'BIT_INVERT':
            bits[b[0]] = bits.get(b[0], 0) ^ mask
        elif op in ('BIT_STORE0', 'BIT_STORE1'):
            bits[b[0]] = (bits.get(b[0], 0) & ~mask) | (mask if op == 'BIT_STORE1' else 0)
        # phase-only gates (Z, CZ, CCZ, NEG, Z_POW) do not change wire values
    return values


class ProvSpan:
    """GF(2) span with provenance: each row remembers which generators it is the XOR of."""

    def __init__(self):
        self.rows: dict[int, tuple[int, int]] = {}

    def add(self, v: int, prov: int) -> None:
        while v:
            top = v.bit_length() - 1
            row = self.rows.get(top)
            if row is None:
                self.rows[top] = (v, prov)
                return
            v ^= row[0]
            prov ^= row[1]

    def express(self, v: int):
        prov = 0
        while v:
            row = self.rows.get(v.bit_length() - 1)
            if row is None:
                return None
            v ^= row[0]
            prov ^= row[1]
        return prov


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('circuit')
    p.add_argument('--samples', type=int, default=1024)
    p.add_argument('--stride', type=int, default=24)
    p.add_argument('--seed', type=int, default=5)
    p.add_argument('--json')
    a = p.parse_args()
    t0 = time.time()
    c = km.Circuit.from_file(a.circuit, format='kmb')
    x_ids = [q.id for q in c.register_data['x']]
    nq = c.num_qubits
    prog = parse(str(c))
    ctx = contexts(prog)
    fams = families(prog, ctx)
    paid = [f for f in fams if f['weight'] > 0]
    print(f'{len(prog)} instructions, {len(fams)} top-level HMRs, {len(paid)} with a paid family, '
          f'weight {sum(f["weight"] for f in paid):.2f}; closed {sum(f["closed"] for f in paid)} '
          f'(weight {sum(f["weight"] for f in paid if f["closed"]):.2f})')
    print('  not closed, reasons:', Counter(f['why'].split(' at ')[0] for f in paid if not f['closed']))

    max_x = 3_133_452
    rng = np.random.default_rng(a.seed)
    special = [1, 2, 3, 4, 5, 8, 15, 16, 27, 63, 64, 255, 256, 1023, 1024, 4095, 4096, max_x, max_x - 1]
    special += [4 ** k for k in range(11)] + [4 ** k - 1 for k in range(1, 11)] + [2 * 4 ** k for k in range(11)]
    special = sorted(set(s for s in special if 1 <= s <= max_x))
    rest = rng.integers(1, max_x + 1, size=a.samples - len(special) - 200)
    xs = np.array(sorted(set(special) | set(range(1, 201)) | set(int(r) for r in rest)), dtype=np.uint64)
    size = len(xs)
    ones = (1 << size) - 1
    print('sample', size)

    record = {f['hmr'] for f in paid if f['closed']}
    top = [i for i in range(len(prog)) if ctx[i] == () and prog[i][1] not in ('PUSH_CONDITION', 'POP_CONDITION')]
    test_at = set(top[::a.stride])
    snaps = {}
    vals = interpret(prog, ctx, x_ids, nq, xs, 1, record, test_at, lambda i, s: snaps.__setitem__(i, list(s)))
    snaps2 = {}
    interpret(prog, ctx, x_ids, nq, xs, 2, set(), test_at, lambda i, s: snaps2.__setitem__(i, list(s)))
    unstable = {i for i in snaps if snaps[i] != snaps2[i]}
    print(f'tested moments {len(snaps)}, outcome-dependent wires at {len(unstable)} of them '
          f'({time.time() - t0:.0f} s)')

    pending = sorted((f for f in paid if f['closed']), key=lambda f: f['hmr'])
    hits = {}
    for i in sorted(snaps):
        if i in unstable:
            continue
        live = [f for f in pending if f['hmr'] < i and f['hmr'] not in hits]
        if not live:
            continue
        w = snaps[i]
        wires = [k for k in range(nq) if w[k]]
        gens = [('1', ones)] + [(f'w{k}', w[k]) for k in wires]
        gens += [(f'w{k}w{l}', w[k] & w[l]) for ki, k in enumerate(wires) for l in wires[ki + 1:]]
        sp = ProvSpan()
        for g, (name, v) in enumerate(gens):
            sp.add(v, 1 << g)
        for f in live:
            prov = sp.express(vals[f['hmr']])
            if prov is not None:
                terms = [gens[g][0] for g in range(len(gens)) if prov >> g & 1]
                hits[f['hmr']] = {'moment': i, 'terms': terms}
    print(f'screen done ({time.time() - t0:.0f} s)')
    got = [f for f in pending if f['hmr'] in hits]
    print(f'families made free on the sample: {len(got)} of {len(pending)}, '
          f'weight {sum(f["weight"] for f in got):.2f} of {sum(f["weight"] for f in pending):.2f}')
    for f in got[:40]:
        h = hits[f['hmr']]
        print(f"  HMR [{f['hmr']}] q{f['qubit']} b{f['bit']} weight {f['weight']:.2f} family {len(f['family'])} "
              f"-> moment {h['moment']} ({h['moment'] - f['hmr']:+d}) terms {len(h['terms'])}: {' '.join(h['terms'][:8])}")
    if a.json:
        with open(a.json, 'w') as fh:
            json.dump({'families': fams, 'hits': {str(k): v for k, v in hits.items()}}, fh)


if __name__ == '__main__':
    main()
