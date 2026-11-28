#!/usr/bin/env python3
"""Package optimized circuits into a submission.zip for Kaggle.

The submission format requires a ZIP file containing .kmb files
for each of the three tracks.

Usage:
    python3 src/make_submission.py \
        --invsqrt path/to/invsqrt.kmb \
        --dqi path/to/dqi.kmb \
        --dfthcsos path/to/dfthcsos.kmb \
        -o submission.zip
"""

import argparse
import sys
import zipfile
from pathlib import Path

import kickmix as km


REF_COSTS = {
    'invsqrt': 2_076_774.23,
    'dqi': 24_439_463_583_672.93,
    'dfthcsos': 3_355_599_588.32,
}


def estimate_cost(circuit: km.Circuit, track: str) -> float:
    """Estimate cost (approximate — actual cost from verifier may differ)."""
    stats = circuit.operation_statistics()
    Q = circuit.num_qubits
    T = stats.num_toffoli_like
    D = circuit.reaction_depth()

    if track == 'invsqrt':
        return Q * T
    elif track == 'dqi':
        return D * Q * Q * T
    elif track == 'dfthcsos':
        return Q * T  # Missing λ_eff
    return 0


def main():
    parser = argparse.ArgumentParser(description='Package submission.zip')
    parser.add_argument('--invsqrt', type=Path, help='Track 1 circuit')
    parser.add_argument('--dqi', type=Path, help='Track 2 circuit')
    parser.add_argument('--dfthcsos', type=Path, help='Track 3 circuit')
    parser.add_argument('-o', '--output', type=Path, default=Path('submission.zip'),
                        help='Output ZIP path')
    parser.add_argument('--verify', action='store_true',
                        help='Quick-verify circuits before packaging')
    args = parser.parse_args()

    tracks = {}
    for name in ['invsqrt', 'dqi', 'dfthcsos']:
        path = getattr(args, name)
        if path and path.exists():
            tracks[name] = path

    if not tracks:
        print("No circuit files provided. Use --invsqrt, --dqi, --dfthcsos")
        sys.exit(1)

    print(f"Packaging {len(tracks)} track(s) into {args.output}")

    costs = {}
    for name, path in tracks.items():
        circuit = km.Circuit.from_file(path)
        stats = circuit.operation_statistics()
        cost = estimate_cost(circuit, name)
        costs[name] = cost

        ref = REF_COSTS[name]
        ratio = ref / cost if cost > 0 else 0

        print(f"\n  {name.upper()}:")
        print(f"    File: {path}")
        print(f"    Qubits: {circuit.num_qubits}")
        print(f"    Toffoli-like: {stats.num_toffoli_like:,}")
        print(f"    Estimated cost: {cost:,.2f}")
        print(f"    Reference cost: {ref:,.2f}")
        print(f"    Improvement ratio: {ratio:.4f}x")

    # Compute overall score estimate
    if len(costs) == 3:
        ratios = [REF_COSTS[t] / costs[t] for t in ['invsqrt', 'dqi', 'dfthcsos'] if costs[t] > 0]
        if len(ratios) == 3:
            geo_mean = (ratios[0] * ratios[1] * ratios[2]) ** (1/3)
            print(f"\n  Estimated overall score: {geo_mean:.4f}")
            print(f"  (Geometric mean of improvement ratios)")

    # Package
    with zipfile.ZipFile(args.output, 'w', zipfile.ZIP_DEFLATED) as zf:
        for name, path in tracks.items():
            arcname = f"{name}.kmb"
            zf.write(path, arcname)
            print(f"  Added {arcname}")

    print(f"\nSubmission saved to {args.output}")
    print(f"Upload to: https://www.kaggle.com/competitions/google-verifiable-quantum-circuit-compilation/submit")


if __name__ == '__main__':
    main()
