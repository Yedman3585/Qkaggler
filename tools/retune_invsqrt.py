"""Retune the rotation angles of an invsqrt circuit by linear programming.

The verifier prices every rotation from the smallest slack `tol(x) - |error(x)|`
over all inputs.  The tracked phase is linear in the angles,

    error(x) = error0(x) + sum_i delta_i b_i(x),

where b_i(x) says whether rotation i phases input x.  So the widest slack m is
the linear program  max m  s.t.  |error(x)| <= tol(x) - m  for every x, solved
here by constraint generation over all x.  No gate, qubit or Toffoli changes.
With --drop, rotations are also removed (angle -> nearest Clifford) one at a
time whenever the refit of the others still lowers the estimated score.

Rotations whose b_i depends on measurement outcomes are left untouched.  The
written circuit is a CANDIDATE: only the official verifier on all inputs scores it.

    python tools/retune_invsqrt.py IN.kmb OUT.kmb [--drop] [--json OUT]
"""
from __future__ import annotations

import argparse
import decimal
import hashlib
import io
import json
import math
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

import kickmix as km
from invsqrt.verify_submission_invsqrt import (half_turns_to_units, reference_values, rotation_t_count,
                                               z_pow_class)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_invsqrt import SPEC, column, parse, run  # noqa: E402

CHUNK = 1 << 18


def sha256(circuit) -> str:
    buffer = io.BytesIO()
    circuit.to_file(buffer, format='kmb')
    return hashlib.sha256(buffer.getvalue()).hexdigest()


def evaluate(program, x_ids, num_qubits, seed):
    """error0 (turns), tol (turns), b (inputs x rotations) and counts over every x."""
    size = SPEC.max_x
    error = np.empty(size)
    tol = np.empty(size)
    lines, b, counts = None, None, None
    for chunk, start in enumerate(range(0, size, CHUNK)):
        xs = np.arange(start + 1, min(start + CHUNK, size) + 1, dtype=np.uint64)
        record = {}
        phase, chunk_counts, _, _ = run(program, x_ids, num_qubits, xs, seed=seed + chunk,
                                        screen=set(), record=record)
        target, allowed = reference_values(SPEC, xs)
        where = slice(start, start + len(xs))
        error[where] = (phase - target).view(np.int64) / 2.0 ** 64
        tol[where] = allowed / 2.0 ** 64
        if lines is None:
            lines = list(record)
            b = np.zeros((size, len(lines)), dtype=np.uint8)
            counts = {key: 0.0 for key in ('toffoli', 'rotation', 't')}
        for i, number in enumerate(lines):
            b[where, i] = column(record[number], len(xs))
        for key in counts:
            counts[key] += chunk_counts[key] * len(xs) / size
        print(f'  evaluated {where.stop:>8d} / {size}', end='\r', flush=True)
    print()
    return error, tol, lines, b, counts


def score_of(margin, counts, rotations, qubits):
    """Score of a circuit with this worst slack (turns), as the verifier computes it."""
    if margin <= 0:
        return math.inf, math.inf
    t = counts['t']
    if rotations:
        eps = math.pi * margin / rotations
        t += rotations * rotation_t_count(eps)
    return qubits * (counts['toffoli'] + t / 4), (math.pi * margin / rotations if rotations else 0.0)


def solve(error, tol, b, free, active, batch=3000, rounds=60):
    """max m s.t. |error + b[:, free] delta| <= tol - m on all inputs.  Returns (delta, m, active)."""
    unit = float(tol.min())
    e, t = error / unit, tol / unit
    columns = b[:, free].astype(np.float64)
    n = len(free)
    objective = np.zeros(n + 1)
    objective[-1] = -1.0
    delta = np.zeros(n)
    for _ in range(rounds):
        a = columns[active]
        ones = np.ones((len(a), 1))
        matrix = np.vstack([np.hstack([a, ones]), np.hstack([-a, ones])])
        bound = np.concatenate([t[active] - e[active], t[active] + e[active]])
        result = linprog(objective, A_ub=matrix, b_ub=bound, bounds=[(None, None)] * n + [(None, 1.0)],
                         method='highs')
        if not result.success:
            return None, -math.inf, active
        delta, m = result.x[:n], float(result.x[-1])
        slack = t - np.abs(e + columns @ delta)
        worst = float(slack.min())
        if worst >= m - 1e-4:
            return delta * unit, worst * unit, active
        if m <= 0:
            return None, m * unit, active
        violators = np.flatnonzero(slack < m - 1e-4)
        if len(violators) > batch:
            violators = violators[np.argpartition(slack[violators], batch)[:batch]]
        active = np.union1d(active, violators)
    raise RuntimeError('constraint generation did not converge')


def decimal_text(value: Fraction) -> str:
    """Exact decimal of a dyadic fraction."""
    with decimal.localcontext() as context:
        context.prec = 200
        context.traps[decimal.Inexact] = True
        text = format(decimal.Decimal(value.numerator) / decimal.Decimal(value.denominator), 'f')
    return text


def nearest_clifford(h: Fraction) -> Fraction:
    return Fraction(round(h * 2), 2) % 2


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('circuit', type=Path)
    ap.add_argument('out', type=Path)
    ap.add_argument('--drop', action='store_true', help='also try removing rotations')
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--json', type=Path)
    args = ap.parse_args()

    circuit = km.Circuit.from_file(args.circuit, format='kmb')
    text = str(circuit)
    if sha256(km.Circuit(text)) != sha256(circuit):
        raise AssertionError('text round trip changes the circuit')
    x_ids = [q.id for q in circuit.register_data['x']]
    program = parse(text)
    qubits = circuit.num_qubits

    print('evaluating every input (first measurement draw)', flush=True)
    error, tol, lines, b, counts = evaluate(program, x_ids, qubits, args.seed)
    if np.any(np.abs(error) > tol):
        raise AssertionError('self-test failed: the unchanged circuit is out of tolerance here')
    ratio = np.abs(error) / tol
    print(f'self-test passed on all inputs; worst error/tol {ratio.max():.10f} at x={int(ratio.argmax()) + 1}')

    print('evaluating every input (second measurement draw)', flush=True)
    error2, _, lines2, b2, _ = evaluate(program, x_ids, qubits, args.seed + 1000)
    if lines2 != lines or not np.array_equal(error2, error):
        raise AssertionError('phase error depends on measurement outcomes; this method does not apply')
    stable = [i for i in range(len(lines)) if np.array_equal(b[:, i], b2[:, i])]
    del b2, error2

    margin0 = float((tol - np.abs(error)).min())
    rotations = counts['rotation']
    score0, eps0 = score_of(margin0, counts, rotations, qubits)
    print(f'rotations {len(lines)} ({rotations:.2f} executed), tunable {len(stable)}, tightest tol {tol.min():.3e}')
    print(f'before: margin {margin0:.3e} turns, eps {eps0:.3e}, score {score0:.1f}', flush=True)

    slack = tol - np.abs(error)
    rng = np.random.default_rng(args.seed)
    active = np.union1d(np.argpartition(slack, 6000)[:6000], rng.integers(0, len(tol), 6000))
    delta, margin, active = solve(error, tol, b, stable, active)
    score, eps = score_of(margin, counts, rotations, qubits)
    print(f'retuned: margin {margin:.3e} turns, eps {eps:.3e}, score {score:.1f} '
          f'({100 * (score / score0 - 1):+.3f}%)', flush=True)

    program_by_line = {g[0]: g for g in program}
    angles = {i: program_by_line[lines[i]][4] for i in range(len(lines))}
    free = list(stable)
    shift = np.zeros(len(lines))             # fixed phase changes of dropped rotations, per rotation (turns)
    shift[free] = delta
    dropped = {}
    current_error = error.copy()             # error including the dropped rotations' fixed changes
    if args.drop:
        def distance(i):
            d = (angles[i] - nearest_clifford(angles[i])) % 2
            return float(min(d, 2 - d))

        for i in sorted(stable, key=distance):
            h = angles[i]
            change = (nearest_clifford(h) - h) % 2
            if change > 1:
                change -= 2
            trial_error = current_error + b[:, i] * (float(change) / 2.0)
            trial_error -= np.round(trial_error)
            trial_free = [j for j in free if j != i]
            weight = float(b[:, i].mean())   # executed whatever its wire holds
            trial_counts = dict(counts)
            trial_rotations = rotations - 1.0
            d, m, active = solve(trial_error, tol, b, trial_free, active)
            if d is None:
                continue
            trial_score, _ = score_of(m, trial_counts, trial_rotations, qubits)
            if trial_score < score:
                print(f'  drop line {lines[i]} (angle {float(h):.3e}, wire set on {100 * weight:.1f}% of x): '
                      f'score {trial_score:.1f}', flush=True)
                free, current_error, rotations = trial_free, trial_error, trial_rotations
                score, margin = trial_score, m
                dropped[i] = nearest_clifford(h)
                shift[:] = 0.0
                shift[free] = d
        print(f'dropped {len(dropped)} rotations')

    new_angles = dict(dropped)
    for i in free:
        new = (angles[i] + 2 * Fraction(float(shift[i]))) % 2      # delta in turns -> half turns
        if z_pow_class(new) != 'rotation':
            new_angles[i] = new
        elif new != angles[i]:
            new_angles[i] = new
    out_lines = text.splitlines()
    for i, new in new_angles.items():
        parts = out_lines[lines[i]].split()
        parts[2] = decimal_text(new)
        out_lines[lines[i]] = ' '.join(parts)
    candidate = km.Circuit('\n'.join(out_lines) + '\n')
    args.out.parent.mkdir(parents=True, exist_ok=True)
    candidate.to_file(args.out, format='kmb')

    # Re-evaluate the written file from scratch, so rounding in the angles or the file is caught.
    print('re-evaluating the written circuit on every input', flush=True)
    reread = km.Circuit.from_file(args.out, format='kmb')
    error3, _, _, _, counts3 = evaluate(parse(str(reread)), x_ids, reread.num_qubits, args.seed + 2000)
    margin3 = float((tol - np.abs(error3)).min())
    score3, eps3 = score_of(margin3, counts3, counts3['rotation'], reread.num_qubits)
    print(f'candidate: margin {margin3:.3e} turns, eps {eps3:.3e}, rotations {counts3["rotation"]:.2f}, '
          f'score estimate {score3:.1f} ({100 * (score3 / score0 - 1):+.3f}% vs input)')
    print(f'written: {args.out}  sha256 {sha256(reread)}')

    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps({
            'input': str(args.circuit), 'input_sha256': sha256(circuit), 'output': str(args.out),
            'output_sha256': sha256(reread), 'margin_before': margin0, 'margin_after': margin3,
            'rotations_before': counts['rotation'], 'rotations_after': counts3['rotation'],
            'score_before_estimate': score0, 'score_after_estimate': score3,
            'changed_lines': {str(lines[i]): decimal_text(v) for i, v in new_angles.items()},
            'dropped': len(dropped)}, indent=1) + '\n')


if __name__ == '__main__':
    main()
