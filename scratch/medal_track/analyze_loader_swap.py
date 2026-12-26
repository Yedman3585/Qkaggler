"""(Copy of tools/analyze_loader.py with SWAP support, 25.12.)  Word-equivalence test and exact AND-redundancy analysis of an ANGLE_k family.

Read-only: it never rebuilds words or circuits.  Two independent checks:

1. the official verifier loads the family, and the words it recovers must equal
   the reference ``angle_words`` bit for bit;
2. every wire is evaluated as a truth table over the valid addresses (the
   classical part of these circuits is X/CX/CCX/HMR, so this is exact), and each
   CCX is asked whether its AND was needed:

   live     the AND already equals an XOR of other wires (and a constant), so
            CX gates could replace the CCX with no extra qubit;
   history  the AND is an XOR of address bits and ANDs computed earlier in the
            same circuit, but no longer on a wire: saving it needs an ancilla
            or a different schedule.

Neither count is a score: a rewritten circuit still needs the official verifier.

    python tools/analyze_loader.py FAMILY_DIR [--reference REF.npz] [--json OUT]
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from dfthcsos.scoreinfra.circuits import circuit_costs, load_circuits, register_layout
from dfthcsos.verify import evaluate_circuits, load_inputs, load_tree_edges, rejection_reason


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


def table(bits: np.ndarray) -> int:
    """A boolean column over the addresses as an integer (bit a = address a)."""
    return int.from_bytes(np.packbits(bits.astype(np.uint8), bitorder='little').tobytes(), 'little')


def column(v: int, size: int) -> np.ndarray:
    raw = np.frombuffer(v.to_bytes((size + 7) // 8, 'little'), dtype=np.uint8)
    return np.unpackbits(raw, bitorder='little')[:size].astype(np.int64)


def analyze_circuit(k, circuit, layout, words, live_check=True):
    """Truth-table run of circuit k from the state the forward pass gives it."""
    size, J, brot = len(words), len(layout.words), len(layout.words[0])
    address = np.arange(size, dtype=np.int64)
    ones = (1 << size) - 1
    selection = [q.id for q in layout.selection]
    word_ids = [[q.id for q in register] for register in layout.words]
    in_word = {q for register in word_ids for q in register}

    def batch(index):
        out = np.zeros((size, J), dtype=np.int64)
        if index >= 0:
            part = words[:, index * J:(index + 1) * J]
            out[:, :part.shape[1]] = part
        return out

    state = [0] * circuit.num_qubits
    for i, q in enumerate(selection):
        state[q] = table((address >> i) & 1)
    start_selection = [state[q] for q in selection]
    previous = batch(k - 1)
    for j, register in enumerate(word_ids):
        for b, q in enumerate(register):
            state[q] = table((previous[:, j] >> b) & 1)

    history = Span([ones, *start_selection])
    counts, removable = Counter(), []
    for line_number, line in enumerate(str(circuit).splitlines()):
        parts = line.split()
        if not parts or parts[0] in ('APPEND_TO_REGISTER', 'REGISTER'):
            continue
        op = parts[0]
        if op in ('CZ', 'Z', 'NEG'):
            continue
        if 'if' in parts:
            raise ValueError(f'ANGLE_{k} line {line_number}: conditioned {op} is not analysed')
        q = [int(p[1:]) for p in parts[1:] if p[0] == 'q']
        if op == 'X':
            state[q[0]] ^= ones
        elif op == 'CX':
            state[q[1]] ^= state[q[0]]
        elif op == 'SWAP':
            state[q[0]], state[q[1]] = state[q[1]], state[q[0]]
        elif op in ('HMR', 'R'):
            state[q[0]] = 0
        elif op == 'CCX':
            a, b, target = q
            product = state[a] & state[b]
            counts['ccx'] += 1
            counts['into_word' if target in in_word else 'into_work'] += 1
            counts['word_control'] += (a in in_word) or (b in in_word)
            if history.reduce(product) == 0:
                counts['history'] += 1
            if live_check:
                live = Span([ones, *(v for i, v in enumerate(state) if i != target)])
                if live.reduce(product) == 0:
                    counts['live'] += 1
                    removable.append({'line': line_number, 'controls': [a, b], 'target': target})
            history.add(product)
            state[target] ^= product
        else:
            raise ValueError(f'ANGLE_{k} line {line_number}: unknown instruction {op}')

    # Self-test of the analysis: it must reproduce the XOR oracle on every address.
    got = np.stack([sum(column(state[q], size) << b for b, q in enumerate(register))
                    for register in word_ids], axis=1)
    if not np.array_equal(got, batch(k)):
        raise AssertionError(f'ANGLE_{k}: truth-table run does not load batch {k}')
    if [state[q] for q in selection] != start_selection:
        raise AssertionError(f'ANGLE_{k}: selection changed')
    if any(state[i] for i in range(circuit.num_qubits) if i not in in_word and i not in selection):
        raise AssertionError(f'ANGLE_{k}: workspace not cleared')
    return dict(counts), removable


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('family', type=Path, help='directory with angle_k_*.kmb and submission.npz')
    ap.add_argument('--reference', type=Path, help='npz whose angle_words must be loaded (default: the family npz)')
    ap.add_argument('--shots', type=int, default=1, help='official verifier shots per address')
    ap.add_argument('--no-live', action='store_true', help='skip the slower live-wire test')
    ap.add_argument('--json', type=Path)
    args = ap.parse_args()

    reference = args.reference or args.family / 'submission.npz'
    with np.load(reference, allow_pickle=False) as z:
        expected = np.asarray(z['angle_words'], dtype=np.int64)

    # The same steps as dfthcsos.verify.verify, which does not return the words.
    npz = args.family / 'submission.npz'
    official = evaluate_circuits(load_inputs(npz), load_circuits(args.family),
                                 load_tree_edges(None, args.family), shots_per_address=args.shots)
    reason = rejection_reason(official['metrics'], official['resources'])
    if reason is not None:
        raise SystemExit(f'official verifier rejects the family: {reason}')
    resources = official['resources']
    words = np.asarray(official['angle_words'], dtype=np.int64)
    same_shape = words.shape == expected.shape
    mismatches = int(np.sum(words != expected)) if same_shape else None
    print(f"official: score {official['score']:.0f}  toffoli {resources['toffoli']:.0f}  "
          f"qubits {resources['qubits']}  lambda_eff {official['metrics']['lambda_eff']:.6f}")
    print(f'word equivalence with {reference.name}: '
          f"{'EXACT' if mismatches == 0 else f'DIFFERENT ({mismatches} entries, shape {words.shape})'}", flush=True)

    circuits = load_circuits(args.family)
    layout = register_layout(circuits)
    rows = []
    print(' k  qubits depth  ccx  into_word into_work word_ctrl  live  history')
    for cost, circuit in zip(circuit_costs(circuits), circuits):
        k = cost['k']
        counts, removable = analyze_circuit(k, circuit, layout, words, live_check=not args.no_live)
        row = {**cost, **{key: counts.get(key, 0) for key in
                          ('ccx', 'into_word', 'into_work', 'word_control', 'live', 'history')},
               'removable': removable}
        rows.append(row)
        print(f"{k:2d}  {row['num_qubits']:6d} {row['reaction_depth']:5d} {row['ccx']:4d}  "
              f"{row['into_word']:9d} {row['into_work']:9d} {row['word_control']:9d}  "
              f"{row['live']:4d}  {row['history']:7d}", flush=True)

    total = {key: sum(row[key] for row in rows)
             for key in ('ccx', 'into_word', 'into_work', 'word_control', 'live', 'history')}
    print('total', json.dumps(total))
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps({
            'family': str(args.family), 'reference': str(reference),
            'submission_sha256': official['submission_sha256'], 'score': official['score'],
            'toffoli': resources['toffoli'], 'qubits': resources['qubits'],
            'word_mismatches': mismatches, 'total': total, 'circuits': rows}, indent=1) + '\n')
    if mismatches != 0:
        raise SystemExit('words differ from the reference')


if __name__ == '__main__':
    main()
