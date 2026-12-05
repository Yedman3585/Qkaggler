#!/usr/bin/env python3
"""Screen one-gate conditional-Toffoli deletions in independent invsqrt branches.

Whole-branch deletion is phase-unsafe.  This finer experiment deletes each
individual conditional CCX/CCZ/CSWAP in the largest independent HMR branches,
while retaining all surrounding value and phase operations.  A KMB is emitted
only when a common-seed exploratory sample preserves x, scratch, and phase.
The resulting KMBs still require hash-seeded official verification.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from invsqrt_branch_census import (
    TOFFOLI_OPS,
    active_bits,
    find_branches,
    make_circuit,
    parse_line,
    phase_units,
    run_circuit,
    split_kmx,
    statistic,
)


def toffoli_indices(operations: list[str], bit: int) -> list[int]:
    stack: list[tuple[int, ...]] = []
    indices: list[int] = []
    for index, line in enumerate(operations):
        op, _, direct = parse_line(line)
        if op == "PUSH_CONDITION":
            stack.append(direct)
        elif op == "POP_CONDITION":
            if not stack:
                raise ValueError(f"Unmatched POP_CONDITION at operation {index}")
            stack.pop()
        elif op in TOFFOLI_OPS and bit in active_bits(stack, direct):
            indices.append(index)
    if stack:
        raise ValueError("Unclosed PUSH_CONDITION block")
    return indices


def replacement_variants(line: str) -> list[str]:
    """Cheap phase replacements for a conditional CCX, retaining its condition."""
    plain, marker, condition = line.partition(" if ")
    tokens = plain.split()
    if not tokens or tokens[0] != "CCX" or len(tokens) != 4:
        return []
    suffix = f" if {condition}" if marker else ""
    left, right, target = tokens[1:]
    return [
        f"CZ {left} {right}{suffix}",
        f"CZ {left} {target}{suffix}",
        f"CZ {right} {target}{suffix}",
        f"Z {target}{suffix}",
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("circuit", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--inputs", type=int, default=1024)
    parser.add_argument("--repeats", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--max-branches", type=int, default=16)
    parser.add_argument("--max-gates", type=int, default=64)
    parser.add_argument("--exclude-bit", type=int, action="append", default=[1408])
    parser.add_argument("--seed", type=int, default=1_613_041)
    args = parser.parse_args()
    domain = 3 * (2**10 - 2) ** 2
    if not 8 <= args.inputs <= domain:
        raise ValueError("--inputs is outside the invsqrt domain")
    if args.inputs * args.repeats % args.batch_size:
        raise ValueError("inputs * repeats must be divisible by batch-size")

    args.output.mkdir(parents=True, exist_ok=True)
    headers, operations = split_kmx(args.circuit)
    excluded = set(args.exclude_bit)
    all_branches = find_branches(operations)
    eligible = [
        row for row in all_branches
        if row.bit not in excluded and row.source_operation >= 0 and row.nested_hmr_operations == 0
    ][:args.max_branches]
    targets: list[tuple[int, int]] = []
    for branch in eligible:
        targets.extend((branch.bit, index) for index in toffoli_indices(operations, branch.bit))
    targets = targets[:args.max_gates]
    if not targets:
        raise RuntimeError("No eligible conditional Toffoli gates")

    markers = {
        row.source_operation: (row.bit, 36 + offset)
        for offset, row in enumerate(eligible)
    }
    baseline = make_circuit(headers, operations, markers)
    x_reg = baseline.register_data["x"]
    x_ids = {int(str(qubit)[1:]) for qubit in x_reg}
    scratch = [__import__("kickmix").q(index) for index in range(36) if index not in x_ids]

    rng = np.random.default_rng(args.seed)
    inputs = rng.choice(domain, size=args.inputs, replace=False).astype(np.uint64) + 1
    shots = np.repeat(inputs, args.repeats)
    batches: list[dict] = []
    from invsqrt.verify_submission_invsqrt import from_bits

    for batch_index, start in enumerate(range(0, len(shots), args.batch_size)):
        xs = shots[start:start + args.batch_size]
        seed = args.seed + 10_000_000 + batch_index
        sim = run_circuit(baseline, x_reg, xs, seed)
        if not np.array_equal(from_bits(sim.read_across_shots(x_reg)), xs):
            raise RuntimeError("Baseline value contract failed")
        if scratch and sim.read_across_shots(scratch).any():
            raise RuntimeError("Baseline scratch contract failed")
        batches.append({"xs": xs, "seed": seed, "phase": phase_units(sim, len(xs)), "toffoli": statistic(sim, "num_toffoli_like")})

    results: list[dict] = []
    candidates: list[str] = []
    for ordinal, (bit, target) in enumerate(targets, start=1):
        variants = [("delete", None)] + [(f"replace-{index}", replacement) for index, replacement in enumerate(replacement_variants(operations[target]))]
        for variant_name, replacement in variants:
            if replacement is None:
                altered_operations = [line for index, line in enumerate(operations) if index != target]
            else:
                altered_operations = [replacement if index == target else line for index, line in enumerate(operations)]
            altered = make_circuit(headers, altered_operations, markers)
            x_restored = True
            scratch_clean = True
            phase_equal = True
            phase_nonzero = 0
            saved = 0
            for batch in batches:
                sim = run_circuit(altered, x_reg, batch["xs"], batch["seed"])
                x_restored &= bool(np.array_equal(from_bits(sim.read_across_shots(x_reg)), batch["xs"]))
                scratch_clean &= not bool(scratch and sim.read_across_shots(scratch).any())
                delta = (phase_units(sim, len(batch["xs"])) - batch["phase"]).view(np.int64)
                phase_equal &= bool(np.all(delta == 0))
                phase_nonzero += int(np.count_nonzero(delta))
                saved += int(batch["toffoli"]) - statistic(sim, "num_toffoli_like")
            row = {
                "ordinal": ordinal,
                "bit": f"b{bit}",
                "operation_index": target,
                "operation": operations[target],
                "variant": variant_name,
                "replacement": replacement,
                "mean_executed_toffoli_saved": saved / len(shots),
                "x_restored": x_restored,
                "scratch_clean": scratch_clean,
                "phase_equal": phase_equal,
                "phase_nonzero_shots": phase_nonzero,
            }
            if x_restored and scratch_clean and phase_equal:
                candidate = args.output / f"candidate-{variant_name}-op-{target}-b{bit}.kmb"
                make_circuit(headers, altered_operations).to_file(candidate, format="kmb")
                row["candidate"] = str(candidate)
                candidates.append(str(candidate))
            results.append(row)
            print(json.dumps(row), flush=True)

    report = {
        "input": str(args.circuit),
        "source_sha256": hashlib.sha256(args.circuit.read_bytes()).hexdigest(),
        "inputs": args.inputs,
        "repeats": args.repeats,
        "sample_shots": len(shots),
        "tested_gates": len(targets),
        "candidate_count": len(candidates),
        "candidates": candidates,
        "gates": results,
    }
    (args.output / "toffoli-ablation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"tested_gates": len(targets), "candidate_count": len(candidates)}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
