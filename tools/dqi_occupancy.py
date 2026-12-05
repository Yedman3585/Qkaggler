"""Where does a DQI circuit hold more than N qubits?

Read-only.  Draws 256 test cases with the verifier's own sampler, exports the
circuit as text (about 2 GB, temporary), compiles dqi_occupancy.cpp and runs it.
It counts the qubits that are not zero on every one of the 256 cases after each
instruction.  That is a LOWER bound on the qubits in use: a flag that is only
rarely set can read as free.

    python tools/dqi_occupancy.py CIRCUIT.kmb [--threshold 890]
"""
from __future__ import annotations

import argparse
import re
import subprocess
import tempfile
from pathlib import Path

import numpy as np

import kickmix as km
from dqi.verify_submission_dqi import (FieldTables, ProblemSpecDQI, optimal_dqi_weights, sample_shots, to_bits)

SHOTS = 256


def words(bits: np.ndarray) -> list[str]:
    value = int.from_bytes(np.packbits(bits.astype(np.uint8), bitorder='little').tobytes(), 'little')
    return [format((value >> (64 * i)) & (2 ** 64 - 1), 'x') for i in range(4)]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('circuit', type=Path)
    ap.add_argument('--threshold', type=int, default=890)
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()

    spec = ProblemSpecDQI.benchmark_instance()
    tables = FieldTables(km.GF2Field(spec.degree))
    weights = optimal_dqi_weights(spec.m, spec.max_errors, spec.degree, spec.r) ** 2
    syndromes, mbuc, phases = sample_shots(spec, tables, np.random.default_rng(args.seed), SHOTS, weights)

    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)
        binary = folder / 'occupancy'
        subprocess.run(['g++', '-O3', '-march=native', '-std=c++17', '-o', str(binary),
                        str(Path(__file__).with_name('dqi_occupancy.cpp'))], check=True)
        text = folder / 'circuit.kmx'
        circuit = km.Circuit.from_file(args.circuit, format='kmb')
        registers = circuit.register_data
        print(f'declared qubits {circuit.num_qubits}', flush=True)
        circuit.to_file(str(text), format='kmx')

        def ids(prefix: str, number: int):
            out = []
            for index in range(number):
                for item in registers[f'{prefix}{index}']:
                    out.append(int(re.sub(r'\D', '', str(item.id if hasattr(item, 'id') else item))))
            return out

        lines = []
        for kind, targets, values in (('q', ids('S', spec.n), to_bits(syndromes, spec.degree)),
                                      ('b', ids('E', spec.m), to_bits(mbuc, spec.degree))):
            for target, row in zip(targets, values):
                lines.append(' '.join([kind, str(target), *words(row)]))
        lines.append(' '.join(['phase', *words(phases)]))
        inputs = folder / 'inputs.txt'
        inputs.write_text('\n'.join(lines) + '\n')
        del circuit
        raise SystemExit(subprocess.run([str(binary), str(text), str(inputs), str(args.threshold)]).returncode)


if __name__ == '__main__':
    main()
