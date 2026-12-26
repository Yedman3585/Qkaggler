"""Which wire is the 36th in each full-width segment of an invsqrt circuit, and how it is born and dies.

Read-only probe for the Q 35 question on 064a11bf (25.12).  Tracks per-wire liveness (non-zero on some sample) with
the bit-parallel semantics of invprofile.interpret.  For every maximal segment with all Q wires live, reports the
wires born at the segment start and the wires that die at its end (instruction, gate), and a histogram of patterns.

    python segprobe.py CIRCUIT.kmb [--samples N] [--show K]     PYTHONPATH = kickmix : verifiers : tools : scratch/public_1223
"""
from __future__ import annotations

import argparse
import collections
from pathlib import Path

import numpy as np

import kickmix as km
from analyze_invsqrt import SPEC, parse, table

ap = argparse.ArgumentParser()
ap.add_argument('circuit', type=Path)
ap.add_argument('--samples', type=int, default=2048)
ap.add_argument('--seed', type=int, default=1)
ap.add_argument('--show', type=int, default=6)
a = ap.parse_args()
circuit = km.Circuit.from_file(str(a.circuit), format='kmb')
x_ids = [q.id for q in circuit.register_data['x']]
nq = circuit.num_qubits
program = parse(str(circuit))
rng = np.random.default_rng(a.seed)
edges = [v for k in range(22) for v in ((1 << k) - 1, 1 << k, (1 << k) + 1)]
xs = np.unique(np.array([v for v in edges if 1 <= v <= SPEC.max_x]
                        + rng.integers(1, SPEC.max_x + 1, size=a.samples).tolist(), dtype=np.uint64))
size = len(xs)
ones = (1 << size) - 1
state = [0] * nq
for i, q in enumerate(x_ids):
    state[q] = table((xs >> np.uint64(i)) & np.uint64(1))
bits: dict[int, int] = {}
stack = [ones]
live_after = []          # live count after each instruction (None for PUSH/POP)
events = []              # per instruction: (births, deaths) as wire lists
for number, op, q, b, angle, condition in program:
    mask = stack[-1] if condition is None else stack[-1] & bits.get(condition, 0)
    before = [v != 0 for v in state]
    if op == 'PUSH_CONDITION':
        stack.append(mask)
    elif op == 'POP_CONDITION':
        stack.pop()
    elif op == 'CX':
        state[q[1]] ^= state[q[0]] & mask
    elif op == 'CCX':
        state[q[2]] ^= state[q[0]] & state[q[1]] & mask
    elif op == 'X':
        state[q[0]] ^= mask
    elif op in ('SWAP', 'CSWAP'):
        x, y = q[-2], q[-1]
        delta = (state[x] ^ state[y]) & mask
        if op == 'CSWAP':
            delta &= state[q[0]]
        state[x] ^= delta
        state[y] ^= delta
    elif op in ('HMR', 'R'):
        outcome = int.from_bytes(rng.bytes((size + 7) // 8), 'little') & ones
        if op == 'HMR':
            bits[b[0]] = (bits.get(b[0], 0) & ~mask) | (outcome & mask)
        state[q[0]] &= ones ^ mask
    elif op == 'BIT_INVERT':
        bits[b[0]] = bits.get(b[0], 0) ^ mask
    elif op in ('BIT_STORE0', 'BIT_STORE1'):
        bits[b[0]] = (bits.get(b[0], 0) & ~mask) | (mask if op == 'BIT_STORE1' else 0)
    after = [v != 0 for v in state]
    births = [w for w in range(nq) if after[w] and not before[w]]
    deaths = [w for w in range(nq) if before[w] and not after[w]]
    events.append((births, deaths))
    live_after.append(sum(after))
full = [i for i, l in enumerate(live_after) if l >= nq]
segs = []
for i in full:
    if segs and i == segs[-1][1] + 1:
        segs[-1][1] = i
    else:
        segs.append([i, i])


def gate(i):
    number, op, q, b, angle, condition = program[i]
    return f'{op}{tuple(q)}' + (f' if b{condition}' if condition is not None else '')


pat = collections.Counter()
for s, e in segs:
    born = events[s][0]
    died = events[e + 1][1] if e + 1 < len(events) else []
    pat[(program[s][1], program[e + 1][1] if e + 1 < len(program) else None)] += 1
print('segments', len(segs))
print('patterns (gate that opens, gate that closes):', pat.most_common(12))
for s, e in segs[:a.show]:
    print(f'--- segment {s}..{e} ({e - s + 1} instr)')
    for i in range(max(0, s - 4), min(len(program), e + 3)):
        bd = events[i]
        print(f'  {i:6d} live {live_after[i]:2d}  {gate(i):40s}  born {bd[0]} died {bd[1]}')
