"""Live width of an invsqrt circuit around its rotations (Z_POW): is the width peak at the phase moment?

Read-only screen of a clean-room idea (25.12: "phase from a cyclic window", -9 qubits at the phase moment only).
Prints the live width at each non-Clifford Z_POW, the width peak of the whole circuit, and how many instructions
outside the rotation span sit at the peak.

    python rotwidth.py CIRCUIT.kmb [--samples N]      PYTHONPATH = kickmix : verifiers : tools : scratch/public_1223
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

import kickmix as km
from analyze_invsqrt import SPEC, parse
from invprofile import interpret

ap = argparse.ArgumentParser()
ap.add_argument('circuit', type=Path)
ap.add_argument('--samples', type=int, default=4096)
ap.add_argument('--seed', type=int, default=1)
a = ap.parse_args()
circuit = km.Circuit.from_file(str(a.circuit), format='kmb')
x_ids = [q.id for q in circuit.register_data['x']]
nq = circuit.num_qubits
program = parse(str(circuit))
rng = np.random.default_rng(a.seed)
edges = [v for k in range(22) for v in ((1 << k) - 1, 1 << k, (1 << k) + 1)]
xs = np.unique(np.array([v for v in edges if 1 <= v <= SPEC.max_x]
                        + rng.integers(1, SPEC.max_x + 1, size=a.samples).tolist(), dtype=np.uint64))
rows = interpret(program, x_ids, nq, xs, a.seed)
lives, last = [], 0
for r in rows:
    last = r[2] if r[2] is not None else last
    lives.append(last)
def costly(t):
    t = float(t) % 2.0
    return min(abs(t * 4 - round(t * 4)), 1.0) > 1e-9          # not a multiple of 1/4 (Clifford or T)


print('angle sample', [program[i][4] for i in range(len(program)) if program[i][1] == 'Z_POW'][:5])
rot = [i for i, (number, op, q, b, angle, cond) in enumerate(program) if op == 'Z_POW' and costly(angle)]
print('qubits', nq, 'instructions', len(program), 'Z_POW', len(rot))
if rot:
    lo, hi = rot[0], rot[-1]
    print('rotation span', lo, '..', hi, ' live at rotations:', sorted(set(lives[i] for i in rot)))
    peak = max(lives)
    inside = sum(1 for i in range(lo, hi + 1) if lives[i] >= peak)
    outside = sum(1 for i, l in enumerate(lives) if l >= peak and not (lo <= i <= hi))
    print('peak', peak, ' instructions at peak inside the span', inside, ' outside', outside)
    for w in range(peak, peak - 6, -1):
        print(f'  width >= {w}: outside the span {sum(1 for i, l in enumerate(lives) if l >= w and not (lo <= i <= hi))}')
