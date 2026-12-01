"""Cost breakdown, qubit pressure and redundant-AND screen for an invsqrt circuit.

Read-only.  The circuit is interpreted over many inputs at once (one integer bit
per input), with random HMR outcomes, classical bits and condition stacks.

Self-tests, all of which must pass before any number is reported:
  * x restored, scratch cleared and the phase within the verifier's tolerance
    of beta/sqrt(x) on every sampled x (so the interpreter is right);
  * a CCX duplicated on purpose is detected by the redundancy screen.

Redundancy screen, per Toffoli-like gate (CCX, CSWAP, CCZ):
  live     its AND equals an XOR of wires present at that moment (and 1), so
           Clifford gates could replace it with no extra qubit;
  history  its AND equals an XOR of input bits and earlier ANDs;
  erase    (CCX) the target holds exactly the AND, so the gate only clears it and
           measurement-based uncomputation (HMR + CZ) could replace it.
It runs on a sample, which can only over-report; `--confirm` repeats the flagged
gates on every x in [1, max_x] (one draw of the measurement outcomes each).

The score printed here is an estimate from the sample.  Only the official
verifier on all inputs gives a score.

    python tools/analyze_invsqrt.py CIRCUIT.kmb [--samples N] [--confirm] [--json OUT]
"""
from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from fractions import Fraction
from pathlib import Path

import numpy as np

import kickmix as km
from invsqrt.verify_submission_invsqrt import (ProblemSpecInvSqrt, half_turns_to_units, reference_values,
                                               rotation_t_count, z_pow_class)

SPEC = ProblemSpecInvSqrt.for_n_p(10)
TOFFOLI_LIKE = ('CCX', 'CSWAP', 'CCZ')


class Span:
    """GF(2) span of truth tables stored as integers."""

    def __init__(self, vectors=()):
        self.basis: dict[int, int] = {}
        for v in vectors:
            self.add(v)

    def reduce(self, v: int) -> int:
        while v:
            row = self.basis.get(v.bit_length() - 1)
            if row is None:
                break
            v ^= row
        return v

    def add(self, v: int) -> None:
        v = self.reduce(v)
        if v:
            self.basis[v.bit_length() - 1] = v

    def has(self, v: int) -> bool:
        return self.reduce(v) == 0


def table(bits: np.ndarray) -> int:
    return int.from_bytes(np.packbits(bits.astype(np.uint8), bitorder='little').tobytes(), 'little')


def column(v: int, size: int) -> np.ndarray:
    raw = np.frombuffer(v.to_bytes((size + 7) // 8, 'little'), dtype=np.uint8)
    return np.unpackbits(raw, count=size, bitorder='little').astype(bool)


def parse(text: str):
    """(line number, op, qubits, bits, angle, condition bit) per instruction."""
    program = []
    for number, line in enumerate(text.splitlines()):
        parts = line.split()
        if not parts or parts[0] in ('APPEND_TO_REGISTER', 'REGISTER'):
            continue
        condition = None
        if 'if' in parts:
            at = parts.index('if')
            condition = int(parts[at + 1][1:])
            parts = parts[:at]
        op, args = parts[0], parts[1:]
        angle = Fraction(args.pop()) if op == 'Z_POW' else None
        program.append((number, op, [int(a[1:]) for a in args if a[0] == 'q'],
                        [int(a[1:]) for a in args if a[0] == 'b'], angle, condition))
    return program


def run(program, x_ids, num_qubits, xs, *, seed=0, screen=None, phases=True, record=None):
    """Interpret the circuit on inputs xs.  `screen` selects gates for the redundancy test:
    None = every Toffoli-like gate, an empty set = none, else the given line numbers.
    `record` (a dict) receives, per non-Clifford, non-T Z_POW line, the inputs it phases."""
    size = len(xs)
    ones = (1 << size) - 1
    rng = np.random.default_rng(seed)
    state = [0] * num_qubits
    for i, q in enumerate(x_ids):
        state[q] = table((xs >> np.uint64(i)) & np.uint64(1))
    start = list(state)
    bits: dict[int, int] = {}
    stack = [ones]
    history = Span([ones, *(state[q] for q in x_ids)])
    half = 0                                         # inputs whose phase has an extra half turn
    phase = np.zeros(size, dtype=np.uint64)          # the other phases, in 2^-64 turns
    counts = Counter()
    flagged, live_counts = {}, Counter()

    for number, op, q, b, angle, condition in program:
        mask = stack[-1] if condition is None else stack[-1] & bits.get(condition, 0)
        if op == 'PUSH_CONDITION':
            stack.append(mask)
            continue
        if op == 'POP_CONDITION':
            stack.pop()
            continue
        if op in TOFFOLI_LIKE:
            weight = mask.bit_count() / size
            counts['toffoli'] += weight
            counts['static_' + op] += 1
            wanted = screen is None or number in screen
            if op == 'CCZ':
                products = [(state[q[i]] & state[q[j]], None) for i, j in ((0, 1), (0, 2), (1, 2))]
            elif op == 'CCX':
                products = [(state[q[0]] & state[q[1]], q[2])]
            else:
                products = [(state[q[0]] & (state[q[1]] ^ state[q[2]]), None)]
            if wanted:
                hit = {}
                # The target holds exactly this AND, so the CCX only erases it: HMR + CZ would do.
                if op == 'CCX' and products[0][0] & mask and not (state[q[2]] ^ products[0][0]) & mask:
                    hit['erase'] = True
                for product, target in products:
                    live = Span([mask, *(v & mask for i, v in enumerate(state) if i != target)])
                    if live.has(product & mask):
                        hit['live'] = True
                    if history.has(product):
                        hit['history'] = True
                if hit:
                    flagged[number] = {'op': op, 'qubits': q, 'weight': weight, **hit}
            if screen is None or screen:
                for product, _ in products:
                    history.add(product)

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
        elif op in ('Z', 'CZ', 'CCZ'):
            term = mask
            for i in q:
                term &= state[i]
            half ^= term
        elif op == 'NEG':
            half ^= mask
        elif op == 'Z_POW':
            kind = z_pow_class(angle)
            if kind != 'clifford':
                counts[kind] += mask.bit_count() / size
            if record is not None and kind == 'rotation':
                record[number] = state[q[0]] & mask
            if phases:
                phase[column(state[q[0]] & mask, size)] += np.uint64(half_turns_to_units(angle))
        elif op in ('HMR', 'R'):
            outcome = int.from_bytes(rng.bytes((size + 7) // 8), 'little') & ones
            half ^= outcome & state[q[0]] & mask
            if op == 'HMR':
                bits[b[0]] = (bits.get(b[0], 0) & ~mask) | (outcome & mask)
            state[q[0]] &= ones ^ mask
        elif op == 'BIT_INVERT':
            bits[b[0]] = bits.get(b[0], 0) ^ mask
        elif op in ('BIT_STORE0', 'BIT_STORE1'):
            bits[b[0]] = (bits.get(b[0], 0) & ~mask) | (mask if op == 'BIT_STORE1' else 0)
        else:
            raise ValueError(f'line {number}: unknown instruction {op}')
        live_counts[sum(1 for v in state if v)] += 1

    if state != start:
        bad = [i for i in range(num_qubits) if state[i] != start[i]]
        raise AssertionError(f'x not restored or scratch not cleared on qubits {bad}')
    if phases:
        phase[column(half, size)] += np.uint64(1 << 63)
    return phase, counts, flagged, live_counts


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('circuit', type=Path)
    ap.add_argument('--samples', type=int, default=16384)
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--confirm', action='store_true', help='re-test flagged gates on every x')
    ap.add_argument('--json', type=Path)
    args = ap.parse_args()

    circuit = km.Circuit.from_file(args.circuit, format='kmb')
    x_ids = [q.id for q in circuit.register_data['x']]
    program = parse(str(circuit))

    rng = np.random.default_rng(args.seed)
    edges = [v for k in range(22) for v in ((1 << k) - 1, 1 << k, (1 << k) + 1)]
    edges += list(range(1, 257)) + list(range(SPEC.max_x - 255, SPEC.max_x + 1))
    random = rng.integers(1, SPEC.max_x + 1, size=args.samples)
    xs = np.unique(np.array([v for v in edges if 1 <= v <= SPEC.max_x] + random.tolist(), dtype=np.uint64))
    print(f'{len(xs)} sampled inputs, {len(program)} instructions, {circuit.num_qubits} qubits', flush=True)

    phase, counts, flagged, live_counts = run(program, x_ids, circuit.num_qubits, xs, seed=args.seed)
    target, tol = reference_values(SPEC, xs)
    error = np.abs((phase - target).view(np.int64)).view(np.uint64)
    if np.any(error > tol):
        i = int(np.argmax(error > tol))
        raise AssertionError(f'self-test failed: phase out of tolerance at x={xs[i]}')
    print('self-test 1 passed: x restored, scratch clean, phase within tolerance on every sample', flush=True)

    # Positive control: the first CCX repeated into an unused wire must be flagged.
    at = next(i for i, g in enumerate(program) if g[1] == 'CCX' and g[5] is None)
    number, _, q, _, _, _ = program[at]
    spare, bit = circuit.num_qubits, 10 ** 9
    control = (program[:at + 1] + [(-1, 'CCX', [q[0], q[1], spare], [], None, None),
                                   (-2, 'HMR', [spare], [bit], None, None)] + program[at + 1:])
    _, _, control_flagged, _ = run(control, x_ids, circuit.num_qubits + 1, xs[:2048], seed=args.seed,
                                   screen={-1}, phases=False)
    if -1 not in control_flagged:
        raise AssertionError('self-test failed: the duplicated CCX was not detected')
    print('self-test 2 passed: injected duplicate CCX detected', flush=True)

    rotations, t_count, toffoli = counts['rotation'], counts['t'], counts['toffoli']
    margin = int((tol - error).min())
    eps = math.pi * margin / 2 ** 64 / rotations if rotations else 0.0
    t_total = t_count + (rotations * rotation_t_count(eps) if rotations else 0.0)
    cost = toffoli + t_total / 4
    q = circuit.num_qubits
    print('\ncost estimate (sample, not an official score)')
    print(f'  mean Toffolis        {toffoli:10.2f}   {100 * toffoli / cost:5.1f}% of C')
    print(f'  rotations + T        {t_total / 4:10.2f}   {100 * t_total / 4 / cost:5.1f}% of C   '
          f'({rotations:.1f} rotations, {t_count:.1f} T, eps {eps:.2e})')
    print(f'  C                    {cost:10.2f}')
    print(f'  Q                    {q:10d}   one qubit fewer = -{100 / q:.1f}% score')
    print(f'  score Q*C            {q * cost:10.0f}')

    top = sorted(live_counts, reverse=True)[:4]
    total_ops = sum(live_counts.values())
    print('\nqubit pressure (instructions with n wires not identically zero)')
    for n in top:
        print(f'  {n:3d} wires: {live_counts[n]:7d} instructions ({100 * live_counts[n] / total_ops:.1f}%)')

    kinds = ('erase', 'live', 'history')

    def tally(found):
        return ', '.join(f"{kind} {sum(bool(v.get(kind)) for v in found.values())}" for kind in kinds)

    gates = {op: counts['static_' + op] for op in TOFFOLI_LIKE}
    print(f'\nstatic Toffoli-like gates {gates}')
    print(f'flagged on the sample: {tally(flagged)}', flush=True)

    confirmed = None
    if args.confirm and flagged:
        print(f'confirming {len(flagged)} gates on all {SPEC.max_x} inputs...', flush=True)
        every = np.arange(1, SPEC.max_x + 1, dtype=np.uint64)
        _, _, confirmed, _ = run(program, x_ids, circuit.num_qubits, every, seed=args.seed + 1,
                                 screen=set(flagged), phases=False)
        print(f'confirmed on all inputs: {tally(confirmed)}')
        for number, v in confirmed.items():  # the directly rewritable ones; the rest is in the JSON
            if v.get('erase') or v.get('live'):
                print(f'  line {number}: {v}')

    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps({
            'circuit': str(args.circuit), 'samples': len(xs), 'qubits': q, 'toffoli': toffoli,
            'rotations': rotations, 't': t_count, 'eps': eps, 'C': cost, 'score_estimate': q * cost,
            'static': gates, 'live_wire_histogram': dict(sorted(live_counts.items())),
            'flagged_on_sample': flagged, 'confirmed_on_all_inputs': confirmed}, indent=1) + '\n')


if __name__ == '__main__':
    main()
