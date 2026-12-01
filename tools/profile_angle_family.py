"""Compare static structure of two dfthcsos ANGLE circuit families.

This is a read-only profiler: it does not rebuild words or run a stochastic
verifier.  It exposes which ANGLE_k circuits account for the static loader gap
between an incumbent family and a candidate family.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from dfthcsos.scoreinfra.circuits import circuit_costs, load_circuits, register_layout


def describe(path: Path) -> dict:
    circuits = load_circuits(path)
    layout = register_layout(circuits)
    costs = circuit_costs(circuits)
    return {
        "path": str(path),
        "num_circuits": len(circuits),
        "batch_size": len(layout.words),
        "brot": len(layout.words[0]),
        "selection_qubits": len(layout.selection),
        "sum_static_toffoli": sum(row["max_magic"] for row in costs),
        "max_circuit_qubits": max(row["num_qubits"] for row in costs),
        "sum_instructions": sum(row["num_instructions"] for row in costs),
        "circuits": costs,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("incumbent", type=Path)
    ap.add_argument("candidate", type=Path)
    ap.add_argument("--json", type=Path, required=True)
    args = ap.parse_args()

    incumbent, candidate = describe(args.incumbent), describe(args.candidate)
    pairs = []
    for left, right in zip(incumbent["circuits"], candidate["circuits"], strict=True):
        pairs.append({
            "k": left["k"],
            "incumbent_static_toffoli": left["max_magic"],
            "candidate_static_toffoli": right["max_magic"],
            "delta_static_toffoli": right["max_magic"] - left["max_magic"],
            "incumbent_qubits": left["num_qubits"],
            "candidate_qubits": right["num_qubits"],
            "incumbent_depth": left["reaction_depth"],
            "candidate_depth": right["reaction_depth"],
        })
    result = {
        "incumbent": incumbent,
        "candidate": candidate,
        "per_circuit": pairs,
    }
    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
