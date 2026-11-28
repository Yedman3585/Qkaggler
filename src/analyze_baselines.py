#!/usr/bin/env python3
"""Analyze baseline circuits from the competition data.

Loads each track's reference circuit, computes cost metrics,
and identifies optimization opportunities.

Usage:
    python3 src/analyze_baselines.py --data-dir data/
"""

import argparse
import os
import sys
import zipfile
from pathlib import Path

import kickmix as km


def find_kmb_files(data_dir: Path) -> dict[str, Path]:
    """Find .kmb and .kmx files in data directory."""
    result = {}
    for ext in ('*.kmb', '*.kmx'):
        for f in data_dir.rglob(ext):
            result[f.stem] = f
    return result


def analyze_circuit(path: Path) -> dict:
    """Load a circuit and extract all relevant statistics."""
    circuit = km.Circuit.from_file(path)
    stats = circuit.operation_statistics()

    info = {
        'path': str(path),
        'num_qubits': circuit.num_qubits,
        'num_bits': circuit.num_bits,
        'num_registers': circuit.num_registers,
        'num_instructions': stats.num_instructions,
        'num_toffoli_like': stats.num_toffoli_like,
        'num_t_like': stats.num_t_like,
        'num_non_clifford': stats.num_non_clifford,
        'reaction_depth': circuit.reaction_depth(),
        'operation_counts': dict(stats),
        'z_pow_hierarchy': dict(stats.z_pow_clifford_hierarchy_counts),
        'register_data': {
            str(k): len(v) for k, v in circuit.register_data.items()
        },
    }

    # Track-specific cost computations
    name = path.stem.lower()

    if 'invsqrt' in name:
        # Cost = Q × C (qubits × Toffoli-equivalents)
        Q = circuit.num_qubits
        C = stats.num_toffoli_like  # Toffoli-equivalents
        info['track'] = 'invsqrt'
        info['cost'] = Q * C
        info['cost_formula'] = f'Q({Q}) × C({C})'
        info['ref_cost'] = 2_076_774.23

    elif 'dqi' in name:
        # Cost = R(ε⁺) × Q² × T
        # R = reaction_depth, Q = qubits, T = num_toffoli_like
        Q = circuit.num_qubits
        R = circuit.reaction_depth()
        T = stats.num_toffoli_like
        info['track'] = 'dqi'
        # Note: R(ε⁺) might be computed differently - need to check verifier
        info['cost'] = R * Q * Q * T  # This might not be exactly right
        info['cost_formula'] = f'R({R}) × Q²({Q}²={Q*Q}) × T({T})'
        info['ref_cost'] = 24_439_463_583_672.93

    elif 'dfthcsos' in name or 'dfthc' in name:
        # Cost = λ_eff × T_tot × Q_tot
        Q = circuit.num_qubits
        T = stats.num_toffoli_like
        info['track'] = 'dfthcsos'
        info['cost_formula'] = f'Q({Q}) × T({T}) (need λ_eff from verifier)'
        info['ref_cost'] = 3_355_599_588.32

    return info


def print_analysis(info: dict):
    """Pretty-print circuit analysis."""
    print(f"\n{'='*70}")
    print(f"Track: {info.get('track', 'unknown').upper()}")
    print(f"File: {info['path']}")
    print(f"{'='*70}")

    print(f"\n  Resources:")
    print(f"    Qubits:           {info['num_qubits']:>12,}")
    print(f"    Classical bits:   {info['num_bits']:>12,}")
    print(f"    Instructions:     {info['num_instructions']:>12,}")
    print(f"    Toffoli-like:     {info['num_toffoli_like']:>12,}")
    print(f"    T-like:           {info['num_t_like']:>12,}")
    print(f"    Non-Clifford:     {info['num_non_clifford']:>12,}")
    print(f"    Reaction depth:   {info['reaction_depth']:>12,}")

    print(f"\n  Registers:")
    for name, size in info['register_data'].items():
        print(f"    {name:20s} {size:>6} qubits/bits")

    print(f"\n  Operation breakdown:")
    for op, count in sorted(info['operation_counts'].items(), key=lambda x: -x[1]):
        print(f"    {op:20s} {count:>12,}")

    if info.get('z_pow_hierarchy'):
        print(f"\n  Z_POW Clifford hierarchy:")
        for level, count in sorted(info['z_pow_hierarchy'].items()):
            print(f"    Level {level}: {count:>12,}")

    if 'cost' in info:
        print(f"\n  Cost:")
        print(f"    Formula: {info['cost_formula']}")
        print(f"    Computed: {info['cost']:>20,.2f}")
        print(f"    Reference: {info['ref_cost']:>20,.2f}")
        if info['cost'] > 0:
            ratio = info['ref_cost'] / info['cost']
            print(f"    Improvement ratio: {ratio:.4f}x")


def main():
    parser = argparse.ArgumentParser(description='Analyze competition baseline circuits')
    parser.add_argument('--data-dir', type=Path, default=Path('data'),
                        help='Directory containing competition data')
    args = parser.parse_args()

    if not args.data_dir.exists():
        print(f"Data directory not found: {args.data_dir}")
        print("Download competition data from:")
        print("  https://www.kaggle.com/competitions/google-verifiable-quantum-circuit-compilation/data")
        print(f"Extract to: {args.data_dir}/")
        sys.exit(1)

    # Find all circuit files
    files = find_kmb_files(args.data_dir)

    if not files:
        print(f"No .kmb/.kmx files found in {args.data_dir}")
        print("Contents:")
        for item in sorted(args.data_dir.rglob('*')):
            print(f"  {item}")
        sys.exit(1)

    print(f"Found {len(files)} circuit files:")
    for name, path in sorted(files.items()):
        print(f"  {name}: {path}")

    # Analyze each circuit
    analyses = []
    for name, path in sorted(files.items()):
        try:
            info = analyze_circuit(path)
            analyses.append(info)
            print_analysis(info)
        except Exception as e:
            print(f"\nError analyzing {name}: {e}")

    # Summary
    if analyses:
        print(f"\n{'='*70}")
        print("SUMMARY — Optimization Priorities")
        print(f"{'='*70}")

        for info in analyses:
            track = info.get('track', '?')
            Q = info['num_qubits']
            T = info['num_toffoli_like']
            D = info['reaction_depth']
            print(f"\n  {track.upper()}:")
            print(f"    Q={Q}, T={T}, D={D}")
            print(f"    Key targets: reduce qubits (Q) and Toffolis (T)")

            # Identify biggest operation categories
            ops = info['operation_counts']
            top_ops = sorted(ops.items(), key=lambda x: -x[1])[:5]
            print(f"    Top operations: {', '.join(f'{op}({c:,})' for op, c in top_ops)}")


if __name__ == '__main__':
    main()
