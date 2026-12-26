"""(histreuse2: conditional recomputes, outcomes forced to 1)  Generalised product reuse (fork INVSQRT, 25.12): a compute CCX whose product equals an earlier, erased product
plus an affine form of the wires of that moment.

dupreuse.py (23.12) asked for the identical product (14 on 064a11bf, every gap 36 wide).  Here P_i = P_j + L
with L in span{1, wires at i} also counts: keep P_j alive on a free wire from its erase to i, then turn that wire
into P_i with CNOTs and use it in place of the CCX target.  Saving 1 Toffoli (+1 if P_j was erased by a CCX).
Needs a free wire throughout the gap: peak live width in [erase_j, i) below the cap.

    python histreuse.py CIRCUIT.kmb [--samples N] [--window W] [--cap Q]
    PYTHONPATH = kickmix : verifiers : tools
"""
from __future__ import annotations

import argparse
from collections import Counter

import numpy as np

import kickmix as km
from analyze_invsqrt import SPEC, parse, table


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('circuit')
    ap.add_argument('--samples', type=int, default=4096)
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--window', type=int, default=8000, help='max ops between erase and recompute')
    ap.add_argument('--cap', type=int, default=None)
    a = ap.parse_args()
    circuit = km.Circuit.from_file(a.circuit, format='kmb')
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
    live = []
    erased = []                     # (erase index, product, compute index, kind)
    holder = {}                     # wire -> (product, compute index)
    found = []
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
            conditional_full = mask == ones and len(stack) > 1
            if conditional_full and state[t] == 0 and p:
                is_cond = True
            else:
                is_cond = False
            if (unconditional or is_cond) and state[t] == 0 and p:
                # basis of the current wires (and 1)
                rows = {}
                for v in [ones] + [s for s in state if s]:
                    while v:
                        top = v.bit_length() - 1
                        r = rows.get(top)
                        if r is None:
                            rows[top] = v
                            break
                        v ^= r
                order = sorted(rows, reverse=True)

                def canon(v):
                    for pb in order:
                        if v >> pb & 1:
                            v ^= rows[pb]
                    return v
                cp = canon(p)
                if cp:                                  # not 'live' (else Clifford would do)
                    for e_idx, pj, j, kind in reversed(erased):
                        if idx - e_idx > a.window:
                            break
                        if canon(pj) == cp:
                            peak = max(live[e_idx:idx], default=0)
                            found.append((idx, j, e_idx, kind, peak, pj == p, is_cond))
                            break
                if not is_cond:
                    holder[t] = (p, idx)
            elif t in holder and state[t] == p and unconditional:
                erased.append((idx, holder[t][0], holder[t][1], 'CCX'))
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
            if w in holder and mask == ones and len(stack) == 1:
                erased.append((idx, holder[w][0], holder[w][1], 'HMR' if holder[w][0] == state[w] else 'HMRmod'))
                del holder[w]
            outcome = ones
            if op == 'HMR':
                bits[b[0]] = (bits.get(b[0], 0) & ~mask) | (outcome & mask)
            state[w] &= ones ^ mask
        elif op == 'BIT_INVERT':
            bits[b[0]] = bits.get(b[0], 0) ^ mask
        elif op in ('BIT_STORE0', 'BIT_STORE1'):
            bits[b[0]] = (bits.get(b[0], 0) & ~mask) | (mask if op == 'BIT_STORE1' else 0)
        for w in touched:
            if w in holder and state[w] != holder[w][0]:
                del holder[w]
        live.append(sum(1 for v in state if v))

    print(f'{size} inputs, {len(program)} instructions, cap {cap}')
    print(f'compute CCX equal to an erased product + affine(wires): {len(found)}; exact duplicates '
          f'{sum(1 for f in found if f[5])}')
    print('peak width in the gap:', dict(sorted(Counter(f[4] for f in found).items())))
    print('conditional recomputes among them:', sum(1 for f in found if f[6]))
    for f in sorted(found, key=lambda r: (r[4], r[0] - r[2])):
        idx, j, e, kind, peak, exact, isc = f
        if peak < cap:
            print(f'  FREE  compute {j} erased {e} ({kind}) -> recompute {idx}  gap {idx - e}  peak {peak}  exact {exact}')
    for f in sorted(found, key=lambda r: (r[0] - r[2]))[:40]:
        idx, j, e, kind, peak, exact, isc = f
        print(f'  compute {j} erased {e} ({kind}) -> recompute {idx} cond {isc}  gap {idx - e}  peak {peak}  exact {exact}  '
              f'36-wide ops in gap {sum(1 for k in range(e, idx) if live[k] >= cap)}')


if __name__ == '__main__':
    main()
