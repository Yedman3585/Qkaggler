"""Where the Toffolis of an invsqrt circuit sit: compute, phase block and uncompute, plus a coarse timeline.

Read-only.  Reuses the bit-parallel interpreter conventions of tools/analyze_invsqrt.py (one integer bit per
sampled x, random HMR outcomes, condition stack).  Self-test: x restored and scratch cleared on every sample.

    python invprofile.py CIRCUIT.kmb [--samples N] [--seed S] [--blocks B] [--json OUT]
    PYTHONPATH = kickmix : verifiers : tools  (or isorun.py with those paths)
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

import kickmix as km
from analyze_invsqrt import SPEC, TOFFOLI_LIKE, parse, table
from invsqrt.verify_submission_invsqrt import z_pow_class


def interpret(program, x_ids, num_qubits, xs, seed):
    size = len(xs)
    ones = (1 << size) - 1
    rng = np.random.default_rng(seed)
    state = [0] * num_qubits
    for i, q in enumerate(x_ids):
        state[q] = table((xs >> np.uint64(i)) & np.uint64(1))
    start = list(state)
    bits: dict[int, int] = {}
    stack = [ones]
    rows = []                       # per instruction: (op, weight, live wires after, conditional?)
    for number, op, q, b, angle, condition in program:
        mask = stack[-1] if condition is None else stack[-1] & bits.get(condition, 0)
        cond = condition is not None or len(stack) > 1
        if op == 'PUSH_CONDITION':
            stack.append(mask)
            rows.append(('PUSH', 0.0, None, cond, q))
            continue
        if op == 'POP_CONDITION':
            stack.pop()
            rows.append(('POP', 0.0, None, cond, q))
            continue
        weight = mask.bit_count() / size
        kind = op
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
        elif op in ('Z', 'CZ', 'CCZ', 'NEG'):
            pass
        elif op == 'Z_POW':
            kind = 'ROT' if z_pow_class(angle) == 'rotation' else ('T' if z_pow_class(angle) == 't' else 'ZC')
        elif op in ('HMR', 'R'):
            outcome = int.from_bytes(rng.bytes((size + 7) // 8), 'little') & ones
            if op == 'HMR':
                bits[b[0]] = (bits.get(b[0], 0) & ~mask) | (outcome & mask)
            state[q[0]] &= ones ^ mask
        elif op == 'BIT_INVERT':
            bits[b[0]] = bits.get(b[0], 0) ^ mask
        elif op in ('BIT_STORE0', 'BIT_STORE1'):
            bits[b[0]] = (bits.get(b[0], 0) & ~mask) | (mask if op == 'BIT_STORE1' else 0)
        else:
            raise ValueError(f'line {number}: unknown instruction {op}')
        live = sum(1 for v in state if v)
        rows.append((kind, weight, live, cond, q))
    if state != start:
        bad = [i for i in range(num_qubits) if state[i] != start[i]]
        raise AssertionError(f'x not restored or scratch not cleared on qubits {bad}')
    return rows


def summarize(rows, lo, hi):
    tof = sum(w for k, w, _, _, _ in rows[lo:hi] if k in TOFFOLI_LIKE)
    tof_cond = sum(w for k, w, _, c, _ in rows[lo:hi] if k in TOFFOLI_LIKE and c)
    static = Counter(k for k, _, _, _, _ in rows[lo:hi] if k in TOFFOLI_LIKE)
    hmr = sum(w for k, w, _, _, _ in rows[lo:hi] if k in ('HMR', 'R'))
    cz = sum(1 for k, _, _, _, _ in rows[lo:hi] if k in ('CZ', 'Z'))
    lives = [l for _, _, l, _, _ in rows[lo:hi] if l is not None]
    return dict(ops=hi - lo, toffoli=round(tof, 4), toffoli_conditional=round(tof_cond, 4),
                static=dict(static), hmr=round(hmr, 3), z_cz_static=cz,
                live_max=max(lives) if lives else None,
                live_ge_35=sum(1 for l in lives if l >= 35))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('circuit', type=Path)
    ap.add_argument('--samples', type=int, default=16384)
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--blocks', type=int, default=24)
    ap.add_argument('--json', type=Path)
    a = ap.parse_args()

    circuit = km.Circuit.from_file(str(a.circuit), format='kmb')
    x_ids = [q.id for q in circuit.register_data['x']]
    program = parse(str(circuit))
    rng = np.random.default_rng(a.seed)
    edges = [v for k in range(22) for v in ((1 << k) - 1, 1 << k, (1 << k) + 1)]
    edges += list(range(1, 257)) + list(range(SPEC.max_x - 255, SPEC.max_x + 1))
    xs = np.unique(np.array([v for v in edges if 1 <= v <= SPEC.max_x]
                            + rng.integers(1, SPEC.max_x + 1, size=a.samples).tolist(), dtype=np.uint64))
    rows = interpret(program, x_ids, circuit.num_qubits, xs, a.seed)
    print(f'{a.circuit.name}: {len(xs)} inputs, {len(program)} instructions, {circuit.num_qubits} qubits; '
          f'self-test passed (x restored, scratch clear)')

    rot = [i for i, r in enumerate(rows) if r[0] == 'ROT']
    first, last = rot[0], rot[-1]
    parts = {'compute (before 1st rotation)': (0, first),
             'phase block (1st..last rotation)': (first, last + 1),
             'uncompute (after last rotation)': (last + 1, len(rows))}
    out = {'circuit': str(a.circuit), 'samples': int(len(xs)), 'qubits': circuit.num_qubits,
           'rotations_static': len(rot), 'parts': {}, 'timeline': []}
    total = summarize(rows, 0, len(rows))
    print(f"total: mean Toffoli {total['toffoli']:.3f} (conditional {total['toffoli_conditional']:.3f}), "
          f"static {total['static']}, HMR {total['hmr']:.1f}, live max {total['live_max']}")
    for name, (lo, hi) in parts.items():
        s = summarize(rows, lo, hi)
        out['parts'][name] = s
        print(f"  {name:34s} ops {s['ops']:6d}  Tof {s['toffoli']:9.3f}  cond {s['toffoli_conditional']:8.3f}  "
              f"static {sum(s['static'].values()):5d}  HMR {s['hmr']:6.1f}  live max {s['live_max']}  "
              f">=35 wires {s['live_ge_35']}")
    # timeline in equal blocks of the compute and uncompute halves
    for name, (lo, hi) in (('C', (0, first)), ('U', (last + 1, len(rows)))):
        step = max(1, (hi - lo) // a.blocks)
        for j, s0 in enumerate(range(lo, hi, step)):
            s = summarize(rows, s0, min(hi, s0 + step))
            out['timeline'].append({'half': name, 'block': j, 'start': s0, **s})
    out['total'] = total
    if a.json:
        a.json.write_text(json.dumps(out, indent=1) + '\n')


if __name__ == '__main__':
    main()
