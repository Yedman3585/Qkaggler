"""Hypothesis B, step 1: what the DQI test draws and what simulating the circuit costs.

Read-only.  Prints the distribution of the error weight k in the verifier's test
(which cases are rare), the price of failures in the score, then loads the
circuit, simulates a few batches with the verifier's own shot sampler, and
reports failures, mean Toffolis, memory and the extrapolated full-run time.

    python tools/probe_dqi.py CIRCUIT.kmb [--batches 2] [--json OUT]
"""
from __future__ import annotations

import argparse
import json
import resource
import time
from pathlib import Path

import numpy as np

import kickmix as km
from dqi.verify_submission_dqi import (DEFAULT_NUM_SHOTS, FieldTables, ProblemSpecDQI,
                                       clopper_pearson_upper_bound, optimal_dqi_weights, repetition_overhead,
                                       sample_shots, to_bits, validate_registers)

BATCH = 256


def peak_gb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 ** 2


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('circuit', type=Path, nargs='?')
    ap.add_argument('--batches', type=int, default=2)
    ap.add_argument('--json', type=Path)
    args = ap.parse_args()

    spec = ProblemSpecDQI.benchmark_instance()
    weights = optimal_dqi_weights(spec.m, spec.max_errors, spec.degree, spec.r) ** 2
    cumulative = np.cumsum(weights)
    print(f'test error weight k in 0..{spec.max_errors}: mean {float(weights @ np.arange(len(weights))):.2f}')
    print('   k   P(weight=k)   P(weight<=k)')
    for k, (p, c) in enumerate(zip(weights, cumulative)):
        print(f'  {k:2d}   {p:.3e}     {c:.3e}')

    r0 = repetition_overhead(clopper_pearson_upper_bound(0, DEFAULT_NUM_SHOTS))
    print(f'\nfailures allowed in {DEFAULT_NUM_SHOTS} shots -> Toffoli saving needed to break even')
    prices = {}
    for k in (1, 10, 25, 50, 100, 200):
        ratio = repetition_overhead(clopper_pearson_upper_bound(k, DEFAULT_NUM_SHOTS)) / r0
        prices[k] = 1 - 1 / ratio
        print(f'  {k:4d}: {100 * (1 - 1 / ratio):5.2f}%   (probability {k / DEFAULT_NUM_SHOTS:.1e})')

    report = {'weight_probs': weights.tolist(), 'break_even_saving': prices}
    if args.circuit:
        start = time.time()
        circuit = km.Circuit.from_file(args.circuit, format='kmb')
        load = time.time() - start
        static = circuit.operation_statistics()
        print(f'\nloaded in {load:.0f} s, peak memory {peak_gb():.2f} GB', flush=True)
        print(f'qubits {circuit.num_qubits}, instructions {len(circuit)}, static Toffoli {static.num_toffoli_like}')

        tables = FieldTables(km.GF2Field(spec.degree))
        syndrome_qubits, mbuc_bits, ancillas = validate_registers(circuit, spec)
        rng = np.random.default_rng(0)
        sim = km.Simulator(batch_size=BATCH, debug_print=False, counting_operations=True, seed=1)
        failures, elapsed = 0, 0.0
        for batch in range(args.batches):
            syndromes, mbuc, phases = sample_shots(spec, tables, rng, BATCH, weights)
            start = time.time()
            sim.clear_for_shot()
            expected = to_bits(syndromes, spec.degree)
            sim.write_across_shots(km.array(syndrome_qubits), expected)
            sim.write_across_shots(km.array(mbuc_bits), to_bits(mbuc, spec.degree))
            sim.do(circuit)
            elapsed += time.time() - start
            bad = np.any(sim.read_across_shots(km.array(syndrome_qubits)) != expected, axis=0)
            if len(ancillas):
                bad |= np.any(sim.read_across_shots(ancillas), axis=0)
            bad |= sim.read_phase_flipped_across_shots() != phases
            failures += int(bad.sum())
            print(f'batch {batch + 1}: {elapsed / (batch + 1):.1f} s per batch, failures so far {failures}', flush=True)

        shots = args.batches * BATCH
        mean_toffoli = sim.operation_statistics().num_toffoli_like / shots
        batches_full = DEFAULT_NUM_SHOTS // BATCH
        hours = elapsed / args.batches * batches_full / 3600
        print(f'\nmean Toffolis {mean_toffoli:.0f}; failures {failures} of {shots}; peak memory {peak_gb():.2f} GB')
        print(f'full verification: {batches_full} batches = {hours:.1f} CPU-hours on one worker')
        print('Own random shots, not the official seed: not a score.')
        report.update({'qubits': circuit.num_qubits, 'instructions': len(circuit),
                       'static_toffoli': int(static.num_toffoli_like), 'mean_toffoli': mean_toffoli,
                       'failures': failures, 'shots': shots, 'seconds_per_batch': elapsed / args.batches,
                       'peak_gb': peak_gb(), 'load_seconds': load})
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(report, indent=1) + '\n')


if __name__ == '__main__':
    main()
