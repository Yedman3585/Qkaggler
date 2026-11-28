#!/usr/bin/env python3
"""Universal circuit optimization framework.

Applies track-agnostic optimizations to kickmix circuits.
Track-specific builders will produce optimized circuits from scratch,
but this module handles post-processing optimizations.

Key optimization strategies:
1. Gate cancellation (consecutive inverse gates)
2. HMR-based uncomputation (replace compute-uncompute with HMR + phase fixup)
3. Scaffold-based uncomputation (keep intermediates to save Toffolis)
4. Approximate comparisons (btol parameter for less-than/greater-than)
5. Ancilla recycling (reuse freed qubits to reduce Q)
"""

import argparse
import sys
import time
from pathlib import Path

import kickmix as km


def get_cost(circuit: km.Circuit, track: str) -> float:
    """Compute the competition cost metric for a given track."""
    stats = circuit.operation_statistics()
    Q = circuit.num_qubits
    T = stats.num_toffoli_like
    D = circuit.reaction_depth()

    if track == 'invsqrt':
        # Cost = Q × C  (C = Toffoli-equivalents)
        return Q * T
    elif track == 'dqi':
        # Cost = R(ε⁺) × Q² × T
        # R is computed by the verifier; approximate with reaction_depth
        return D * Q * Q * T
    elif track == 'dfthcsos':
        # Cost = λ_eff × T_tot × Q_tot
        # λ_eff comes from the verifier; approximate with Q × T
        return Q * T
    else:
        raise ValueError(f"Unknown track: {track}")


def print_cost_comparison(original: km.Circuit, optimized: km.Circuit, track: str):
    """Print before/after comparison."""
    stats_orig = original.operation_statistics()
    stats_opt = optimized.operation_statistics()

    print(f"\n{'='*60}")
    print(f"Optimization Results ({track})")
    print(f"{'='*60}")

    metrics = [
        ('Qubits', original.num_qubits, optimized.num_qubits),
        ('Instructions', stats_orig.num_instructions, stats_opt.num_instructions),
        ('Toffoli-like', stats_orig.num_toffoli_like, stats_opt.num_toffoli_like),
        ('T-like', stats_orig.num_t_like, stats_opt.num_t_like),
        ('Reaction depth', original.reaction_depth(), optimized.reaction_depth()),
    ]

    for name, orig_val, opt_val in metrics:
        if orig_val > 0:
            reduction = (1 - opt_val / orig_val) * 100
            print(f"  {name:20s}: {orig_val:>12,} -> {opt_val:>12,}  ({reduction:+.1f}%)")
        else:
            print(f"  {name:20s}: {orig_val:>12,} -> {opt_val:>12,}")

    cost_orig = get_cost(original, track)
    cost_opt = get_cost(optimized, track)
    if cost_orig > 0:
        improvement = cost_orig / cost_opt
        print(f"\n  Cost: {cost_orig:,.2f} -> {cost_opt:,.2f}  ({improvement:.4f}x improvement)")


# ============================================================
# Track-specific circuit builders
# These build optimized circuits from scratch rather than
# trying to optimize the baseline post-hoc.
# ============================================================

def build_invsqrt_circuit() -> km.Circuit:
    """Build an optimized circuit for Track 1: exp(2πi·β/√x).

    Key optimizations:
    - Efficient inverse square root via Newton's method
    - Phase gradient for exp(2πi·β·y) where y ≈ 1/√x
    - HMR-based uncomputation of intermediate values
    - Scaffold-based uncomputation where beneficial
    - btol approximate comparisons
    """
    # TODO: Implement once we have the baseline to analyze
    raise NotImplementedError("Need competition data to build track-specific circuits")


def build_dqi_circuit() -> km.Circuit:
    """Build an optimized circuit for Track 2: Reed-Solomon syndrome decoder.

    Key optimizations (highest leverage due to Q² in cost):
    - Minimize qubit count (Q² scaling makes this critical)
    - Efficient GF(2^m) arithmetic using init_gf2_* operations
    - Scaffold-based uncomputation for GF division
    - Multi-controlled operations using unary_iteration
    - Ancilla recycling between decoder stages
    """
    raise NotImplementedError("Need competition data to build track-specific circuits")


def build_dfthcsos_circuit() -> km.Circuit:
    """Build an optimized circuit for Track 3: DF-THC block encoding.

    Key optimizations:
    - Efficient block encoding of FeMoCo Hamiltonian
    - Optimize λ_eff through better coefficient factorization
    - Minimize T count through rotation synthesis
    - Keep Q ≤ 128 constraint
    """
    raise NotImplementedError("Need competition data to build track-specific circuits")


def main():
    parser = argparse.ArgumentParser(description='Optimize a kickmix circuit')
    parser.add_argument('circuit', type=Path, nargs='?',
                        help='Path to baseline .kmb/.kmx circuit (optional if building from scratch)')
    parser.add_argument('--track', required=True, choices=['invsqrt', 'dqi', 'dfthcsos'],
                        help='Competition track')
    parser.add_argument('--output', '-o', type=Path,
                        help='Output path for optimized circuit')
    parser.add_argument('--build-from-scratch', action='store_true',
                        help='Build optimized circuit from scratch instead of optimizing baseline')
    args = parser.parse_args()

    if args.build_from_scratch:
        builders = {
            'invsqrt': build_invsqrt_circuit,
            'dqi': build_dqi_circuit,
            'dfthcsos': build_dfthcsos_circuit,
        }
        try:
            optimized = builders[args.track]()
        except NotImplementedError as e:
            print(f"Error: {e}")
            sys.exit(1)
    else:
        if not args.circuit or not args.circuit.exists():
            print("Need a baseline circuit file to optimize")
            sys.exit(1)

        print(f"Loading baseline from {args.circuit}...")
        original = km.Circuit.from_file(args.circuit)

        # For now, the baseline IS our circuit
        # Real optimizations will be implemented per-track
        optimized = original
        print_cost_comparison(original, optimized, args.track)

    if args.output:
        fmt = 'kmb' if args.output.suffix == '.kmb' else 'kmx'
        optimized.to_file(args.output, format=fmt)
        print(f"\nSaved optimized circuit to {args.output}")


if __name__ == '__main__':
    main()
