"""Read-only operation-level comparison of two DFTHC ANGLE loader families.

This complements ``profile_angle_family.py``.  Static Toffoli counts alone do
not reveal whether a lower-cost family achieved its result through a distinct
measurement/uncomputation schedule or a local Boolean rewrite.  The output is
structured evidence for choosing a compiler hypothesis; it does not simulate,
rewrite, or verify either submission.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from dfthcsos.scoreinfra.circuits import load_circuits


def describe(directory: Path) -> dict:
    circuits = load_circuits(directory)
    per_circuit = []
    aggregate: Counter[str] = Counter()
    for k, circuit in enumerate(circuits):
        stats = circuit.operation_statistics()
        ops = {str(name): int(count) for name, count in stats.items()}
        aggregate.update(ops)
        per_circuit.append(
            {
                "k": k,
                "qubits": circuit.num_qubits,
                "reaction_depth": circuit.reaction_depth(),
                "operations": ops,
            }
        )
    return {"path": str(directory), "aggregate_operations": dict(sorted(aggregate.items())), "circuits": per_circuit}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("incumbent", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--json", type=Path, required=True)
    args = parser.parse_args()

    incumbent = describe(args.incumbent)
    candidate = describe(args.candidate)
    keys = sorted(set(incumbent["aggregate_operations"]) | set(candidate["aggregate_operations"]))
    delta = {
        op: candidate["aggregate_operations"].get(op, 0) - incumbent["aggregate_operations"].get(op, 0)
        for op in keys
        if candidate["aggregate_operations"].get(op, 0) != incumbent["aggregate_operations"].get(op, 0)
    }
    result = {"incumbent": incumbent, "candidate": candidate, "candidate_minus_incumbent": delta}
    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps({"candidate_minus_incumbent": delta}, indent=1))


if __name__ == "__main__":
    main()
