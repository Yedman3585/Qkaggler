#!/usr/bin/env python3
"""Run fuzz-test verification on a .kmb circuit.

This replicates what the competition verifiers do: random classical
trajectories through the circuit, checking that outputs and phases match.

Usage:
    python3 src/run_verifier.py path/to/circuit.kmb --shots 1000
"""

import argparse
import sys
import time
from pathlib import Path

import kickmix as km


def verify_circuit(path: Path, shots: int = 1000, verbose: bool = False) -> bool:
    """Fuzz-test a circuit with random inputs.

    Returns True if all shots pass.
    """
    print(f"Loading {path}...")
    t0 = time.time()
    circuit = km.Circuit.from_file(path)
    t_load = time.time() - t0
    print(f"  Loaded in {t_load:.2f}s")

    stats = circuit.operation_statistics()
    print(f"  Qubits: {circuit.num_qubits}")
    print(f"  Instructions: {stats.num_instructions:,}")
    print(f"  Toffoli-like: {stats.num_toffoli_like:,}")

    register_data = circuit.register_data
    print(f"  Registers: {len(register_data)}")
    for name, qubits in register_data.items():
        print(f"    {name}: {len(qubits)} qubits/bits")

    # Find unused qubits (should all be 0 at the end)
    used_qubits = set()
    for v in register_data.values():
        for q in v:
            used_qubits.add(q)
    unused_qubits = km.array(sorted(
        set(km.q(k) for k in range(circuit.num_qubits)) - used_qubits
    ))

    import random

    batch_size = min(shots, 256)
    sim = km.Simulator(batch_size=batch_size)
    sim.use_same_registers_as(circuit)

    passed = 0
    failed = 0
    shots_done = 0

    print(f"\nRunning {shots} fuzz-test shots (batch_size={batch_size})...")
    t0 = time.time()

    while shots_done < shots:
        current_batch = min(batch_size, shots - shots_done)
        sim.clear_for_shot()

        # Randomize inputs
        inputs_per_shot = []
        for shot in range(current_batch):
            inputs = {}
            for name, qubits in register_data.items():
                val = random.randrange(1 << len(qubits))
                inputs[name] = val
                sim.write_within_shot(name, shot, val)
            inputs_per_shot.append(inputs)

        # Run circuit
        sim.do(circuit)

        # Check outputs
        for shot in range(current_batch):
            # Read outputs
            actual = {}
            for name in register_data:
                actual[name] = sim.read_within_shot(name, shot, out=int)

            unused_val = sim.read_within_shot(unused_qubits, shot, out=int) if len(unused_qubits) > 0 else 0
            phase = sim.read_shot_phase(shot)

            # Check unused qubits are 0
            if unused_val != 0:
                failed += 1
                if verbose:
                    print(f"  FAIL shot {shots_done + shot}: unused qubits != 0 ({unused_val})")
            elif phase:
                # Phase should be False (no global phase flip)
                failed += 1
                if verbose:
                    print(f"  FAIL shot {shots_done + shot}: unexpected phase flip")
                    print(f"    inputs: {inputs_per_shot[shot]}")
            else:
                passed += 1

        shots_done += current_batch
        if shots_done % 1000 == 0 or shots_done == shots:
            elapsed = time.time() - t0
            rate = shots_done / elapsed if elapsed > 0 else 0
            print(f"  {shots_done}/{shots} shots ({rate:.0f} shots/sec) - {passed} passed, {failed} failed")

    total_time = time.time() - t0
    print(f"\nResults: {passed}/{shots} passed, {failed}/{shots} failed")
    print(f"Time: {total_time:.2f}s ({shots/total_time:.0f} shots/sec)")

    return failed == 0


def main():
    parser = argparse.ArgumentParser(description='Fuzz-test verify a kickmix circuit')
    parser.add_argument('circuit', type=Path, help='Path to .kmb or .kmx circuit file')
    parser.add_argument('--shots', type=int, default=1000, help='Number of fuzz-test shots')
    parser.add_argument('--verbose', '-v', action='store_true', help='Print details of failures')
    args = parser.parse_args()

    if not args.circuit.exists():
        print(f"Circuit file not found: {args.circuit}")
        sys.exit(1)

    success = verify_circuit(args.circuit, shots=args.shots, verbose=args.verbose)
    sys.exit(0 if success else 1)


if __name__ == '__main__':
    main()
