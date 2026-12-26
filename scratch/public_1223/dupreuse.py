"""Product-reuse pool of an invsqrt circuit: an AND computed, erased, and computed again while a wire was free.

Read-only, bit-parallel over sampled x (conventions of tools/analyze_invsqrt.py).  For every unconditional CCX
that writes a product into a zero wire ("compute"), find the latest earlier compute of the identical product
whose wire was cleared before it (by a CCX erase or an HMR).  Keeping that product alive instead would skip the
erase and the recompute, provided one wire is free at every instruction in between (values can hop between free
wires with CNOTs at no Toffoli cost).  Only a sample check; an exact rewrite would still need all-x proofs.

    python dupreuse.py CIRCUIT.kmb [--samples N] [--seed S] [--cap Q]
    PYTHONPATH = kickmix : verifiers : tools
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

import kickmix as km
from analyze_invsqrt import SPEC, parse, table


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('circuit', type=Path)
    ap.add_argument('--samples', type=int, default=8192)
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--cap', type=int, default=None, help='qubit cap (default: the circuit width)')
    a = ap.parse_args()

    circuit = km.Circuit.from_file(str(a.circuit), format='kmb')
    nq = circuit.num_qubits
    cap = a.cap or nq
    x_ids = [q.id for q in circuit.register_data['x']]
    program = parse(str(circuit))
    rng = np.random.default_rng(a.seed)
    edges = [v for k in range(22) for v in ((1 << k) - 1, 1 << k, (1 << k) + 1)] + list(range(1, 257))
    xs = np.unique(np.array([v for v in edges if 1 <= v <= SPEC.max_x]
                            + rng.integers(1, SPEC.max_x + 1, size=a.samples).tolist(), dtype=np.uint64))
    size = len(xs)
    ones = (1 << size) - 1
    state = [0] * nq
    for i, q in enumerate(x_ids):
        state[q] = table((xs >> np.uint64(i)) & np.uint64(1))
    bits, stack = {}, [ones]
    live = []                       # live wires after each instruction
    computes = {}                   # product -> list of [index, wire, erased_at, erase_kind]
    holder = {}                     # wire -> (product, record) while it holds a computed product
    pairs = []
    dups = []                       # peak live width between erase and recompute, per duplicate
    for idx, (number, op, q, b, angle, condition) in enumerate(program):
        mask = stack[-1] if condition is None else stack[-1] & bits.get(condition, 0)
        if op == 'PUSH_CONDITION':
            stack.append(mask); live.append(live[-1] if live else 0); continue
        if op == 'POP_CONDITION':
            stack.pop(); live.append(live[-1] if live else 0); continue
        touched = list(q)
        if op == 'CCX':
            p = state[q[0]] & state[q[1]] & mask
            t = q[2]
            unconditional = mask == ones and len(stack) == 1
            if unconditional and state[t] == 0 and p:
                # a compute: is the same product available from an earlier, erased compute?
                for rec in reversed(computes.get(p, [])):
                    if rec[2] is not None:
                        lo, hi = rec[2], idx
                        peak = max(live[lo:hi], default=0)
                        dups.append(peak)
                        if peak < cap:
                            pairs.append((rec[0], rec[2], rec[3], idx, hi - lo))
                        break
                rec = [idx, t, None, None]
                computes.setdefault(p, []).append(rec)
                holder[t] = (p, rec)
            elif t in holder and state[t] == p and unconditional:
                holder[t][1][2], holder[t][1][3] = idx, 'CCX'
                del holder[t]
            state[t] ^= p
        elif op == 'CX':
            state[q[1]] ^= state[q[0]] & mask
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
            w = q[0]
            if w in holder and holder[w][0] == state[w] and mask == ones:
                holder[w][1][2], holder[w][1][3] = idx, 'HMR'
            outcome = int.from_bytes(rng.bytes((size + 7) // 8), 'little') & ones
            if op == 'HMR':
                bits[b[0]] = (bits.get(b[0], 0) & ~mask) | (outcome & mask)
            state[w] &= ones ^ mask
        elif op == 'BIT_INVERT':
            bits[b[0]] = bits.get(b[0], 0) ^ mask
        elif op in ('BIT_STORE0', 'BIT_STORE1'):
            bits[b[0]] = (bits.get(b[0], 0) & ~mask) | (mask if op == 'BIT_STORE1' else 0)
        for w in touched:           # a holder whose wire changed for another reason no longer holds its product
            if w in holder and state[w] != holder[w][0]:
                del holder[w]
        live.append(sum(1 for v in state if v))

    print(f'{a.circuit.name}: {size} inputs, {len(program)} instructions, width {nq}, cap {cap}')
    from collections import Counter
    print(f'duplicate computes of an erased product: {len(dups)}; peak width in the gap: {dict(sorted(Counter(dups).items()))}')
    print(f'duplicate computes of an erased product with a free wire throughout: {len(pairs)}')
    by_kind = {}
    for j, e, kind, i, gap in pairs:
        by_kind.setdefault(kind, []).append(gap)
    for kind, gaps in by_kind.items():
        print(f'  first copy erased by {kind}: {len(gaps)} pairs, gap median {int(np.median(gaps))}, '
              f'max {max(gaps)}; saving per pair 1 recompute{" + 1 erase CCX" if kind == "CCX" else ""}')
    for j, e, kind, i, gap in sorted(pairs, key=lambda r: r[4])[:12]:
        print(f'    compute {j} erased {e} ({kind}) recomputed {i}  gap {gap}')


if __name__ == '__main__':
    main()
