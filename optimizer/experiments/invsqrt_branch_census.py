#!/usr/bin/env python3
"""Screen independent measured invsqrt branches for removable work.

The public 36-qubit invsqrt circuit has many HMR outcome branches.  The
expensive ``b1408`` branch has already been studied separately, so this tool
screens the other branches which contain Toffoli-like work but no nested HMR.
For each branch it disables every use of the measurement bit, then compares
value restoration, scratch cleanup, phase, and executed Toffoli count against
the same seeded baseline shots.

It writes a KMB only when deleting the branch is phase-identical on the
independent sample.  Such a KMB remains a hypothesis and needs the official
verifier.  Phase-only survivors are reported for a later semantic repair pass;
this script does not pretend that a phase discrepancy is harmless.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np


TOFFOLI_OPS = {"CCX", "CCZ", "CSWAP"}
VALUE_OPS = {"X", "CX", "CCX", "SWAP", "CSWAP"}
BIT_RE = re.compile(r"\bb(\d+)\b")


@dataclass
class Branch:
    bit: int
    source_operation: int
    conditional_toffoli_operations: int = 0
    conditional_value_operations: int = 0
    nested_hmr_operations: int = 0
    first_use: int | None = None
    last_use: int | None = None


def split_kmx(path: Path) -> tuple[list[str], list[str]]:
    import kickmix as km

    lines = str(km.Circuit.from_file(path)).splitlines()
    headers = [line for line in lines if line.startswith(("REGISTER", "APPEND_TO_REGISTER"))]
    operations = [line for line in lines if line and not line.startswith(("REGISTER", "APPEND_TO_REGISTER"))]
    return headers, operations


def parse_line(line: str) -> tuple[str, tuple[int, ...], tuple[int, ...]]:
    """Return opcode, source HMR bit(s), and direct condition bits."""
    plain, marker, condition = line.partition(" if ")
    tokens = plain.split()
    if not tokens:
        raise ValueError("empty operation")
    op = tokens[0]
    direct = tuple(int(value) for value in BIT_RE.findall(condition))
    if marker and not direct:
        raise ValueError(f"Unsupported condition syntax: {line}")
    produced: tuple[int, ...] = ()
    if op == "HMR":
        produced = tuple(int(token[1:]) for token in tokens[1:] if re.fullmatch(r"b\d+", token))
        if len(produced) != 1:
            raise ValueError(f"Expected one HMR result bit: {line}")
    return op, produced, direct


def active_bits(stack: list[tuple[int, ...]], direct: tuple[int, ...]) -> tuple[int, ...]:
    return tuple(bit for group in stack for bit in group) + direct


def find_branches(operations: list[str]) -> list[Branch]:
    """Describe branches whose source HMR and dependent gate window are known."""
    source_at: dict[int, int] = {}
    records: dict[int, Branch] = {}
    stack: list[tuple[int, ...]] = []
    for index, line in enumerate(operations):
        op, produced, direct = parse_line(line)
        if op == "PUSH_CONDITION":
            stack.append(direct)
            continue
        if op == "POP_CONDITION":
            if not stack:
                raise ValueError(f"Unmatched POP_CONDITION at operation {index}")
            stack.pop()
            continue
        enabled_by = active_bits(stack, direct)
        if op == "HMR":
            bit = produced[0]
            source_at[bit] = index
            for outer in enabled_by:
                if outer != bit:
                    records.setdefault(outer, Branch(outer, source_at.get(outer, -1))).nested_hmr_operations += 1
            continue
        for bit in enabled_by:
            record = records.setdefault(bit, Branch(bit, source_at.get(bit, -1)))
            record.first_use = index if record.first_use is None else record.first_use
            record.last_use = index
            if op in VALUE_OPS:
                record.conditional_value_operations += 1
            if op in TOFFOLI_OPS:
                record.conditional_toffoli_operations += 1
    if stack:
        raise ValueError("Unclosed PUSH_CONDITION block")
    for bit, operation in source_at.items():
        if bit in records:
            records[bit].source_operation = operation
    return sorted(records.values(), key=lambda row: (-row.conditional_toffoli_operations, row.source_operation, row.bit))


def disable_branch(operations: list[str], bit: int, zero_bit: int) -> list[str]:
    """Replace every condition on ``bit`` with a known implicit-zero bit."""
    token = re.compile(rf"\bb{bit}\b")
    output: list[str] = []
    for line in operations:
        plain, marker, condition = line.partition(" if ")
        if marker:
            output.append(plain + marker + token.sub(f"b{zero_bit}", condition))
        else:
            output.append(line)
    return output


def drop_conditioned_operations(operations: list[str], bit: int, drop_ops: set[str]) -> list[str]:
    """Delete only selected gates while a measurement-bit condition is active.

    Removing a gate outright is equivalent to disabling it for both outcomes:
    when ``b<bit>`` is zero the original gate did not execute, and when it is
    one the gate is the intended ablation.  Unlike ``disable_branch`` this
    retains the existing phase-repayment operations.
    """
    stack: list[tuple[int, ...]] = []
    output: list[str] = []
    for index, line in enumerate(operations):
        op, _, direct = parse_line(line)
        if op == "PUSH_CONDITION":
            stack.append(direct)
            output.append(line)
            continue
        if op == "POP_CONDITION":
            if not stack:
                raise ValueError(f"Unmatched POP_CONDITION at operation {index}")
            stack.pop()
            output.append(line)
            continue
        if op not in drop_ops or bit not in active_bits(stack, direct):
            output.append(line)
    if stack:
        raise ValueError("Unclosed PUSH_CONDITION block")
    return output


def make_circuit(headers: list[str], operations: list[str], markers: dict[int, tuple[int, int]] | None = None):
    """Render markers immediately after their source HMR; markers are analysis-only."""
    import kickmix as km

    lines = list(headers)
    for index, line in enumerate(operations):
        lines.append(line)
        if markers and index in markers:
            bit, qubit = markers[index]
            lines.append(f"X q{qubit} if b{bit}")
    return km.Circuit("\n".join(lines) + "\n")


def phase_units(sim, shots: int) -> np.ndarray:
    from invsqrt.verify_submission_invsqrt import half_turns_to_units

    return np.array([half_turns_to_units(sim.read_shot_phase(index)) for index in range(shots)], dtype=np.uint64)


def run_circuit(circuit, x_reg, xs: np.ndarray, seed: int):
    import kickmix as km
    from invsqrt.verify_submission_invsqrt import to_bits

    sim = km.Simulator(batch_size=len(xs), debug_print=False, counting_operations=True, seed=seed)
    sim.use_same_registers_as(circuit)
    sim.clear_for_shot()
    sim.write_across_shots(x_reg, to_bits(xs, 22))
    sim.do(circuit)
    return sim


def statistic(sim, name: str) -> int:
    return int(getattr(sim.operation_statistics(), name))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("circuit", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--inputs", type=int, default=1024, help="distinct uniformly sampled x values")
    parser.add_argument("--repeats", type=int, default=4, help="HMR draws per input value")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--max-branches", type=int, default=64)
    parser.add_argument("--min-toffolis", type=int, default=1)
    parser.add_argument("--exclude-bit", type=int, action="append", default=[1408])
    parser.add_argument("--zero-bit", type=int, default=2124, help="known implicit-zero guard in the public circuit")
    parser.add_argument("--seed", type=int, default=1_180_537)
    args = parser.parse_args()
    domain = 3 * (2**10 - 2) ** 2
    if not 8 <= args.inputs <= domain:
        raise ValueError("--inputs is outside the invsqrt domain")
    if args.inputs * args.repeats % args.batch_size:
        raise ValueError("inputs * repeats must be divisible by batch-size")

    args.output.mkdir(parents=True, exist_ok=True)
    headers, operations = split_kmx(args.circuit)
    branches = find_branches(operations)
    excluded = set(args.exclude_bit)
    eligible = [
        row for row in branches
        if row.bit not in excluded
        and row.source_operation >= 0
        and row.conditional_toffoli_operations >= args.min_toffolis
        and row.nested_hmr_operations == 0
    ][:args.max_branches]
    if not eligible:
        raise RuntimeError("No eligible independent measured branches")

    # Extra qubits are only in-memory markers and are not used in emitted KMBs.
    marker_qubit = {row.bit: 36 + offset for offset, row in enumerate(eligible)}
    markers = {row.source_operation: (row.bit, marker_qubit[row.bit]) for row in eligible}
    baseline = make_circuit(headers, operations, markers)
    x_reg = baseline.register_data["x"]
    public_x = {int(str(qubit)[1:]) for qubit in x_reg}
    public_scratch = [index for index in range(36) if index not in public_x]

    rng = np.random.default_rng(args.seed)
    inputs = rng.choice(domain, size=args.inputs, replace=False).astype(np.uint64) + 1
    shots = np.repeat(inputs, args.repeats)
    batches: list[dict] = []
    from invsqrt.verify_submission_invsqrt import from_bits
    import kickmix as km

    marker_array = [km.q(marker_qubit[row.bit]) for row in eligible]
    scratch_array = [km.q(index) for index in public_scratch]
    for batch_index, start in enumerate(range(0, len(shots), args.batch_size)):
        xs = shots[start:start + args.batch_size]
        run_seed = args.seed + 10_000_000 + batch_index
        sim = run_circuit(baseline, x_reg, xs, run_seed)
        if not np.array_equal(from_bits(sim.read_across_shots(x_reg)), xs):
            raise RuntimeError("Baseline value contract failed")
        if scratch_array and sim.read_across_shots(scratch_array).any():
            raise RuntimeError("Baseline scratch contract failed")
        batches.append({
            "xs": xs,
            "seed": run_seed,
            "phase": phase_units(sim, len(xs)),
            "markers": sim.read_across_shots(marker_array).astype(np.uint8),
            "toffoli": statistic(sim, "num_toffoli_like"),
        })
    print(json.dumps({"eligible_branches": len(eligible), "sample_shots": len(shots)}), flush=True)

    results: list[dict] = []
    direct_candidates: list[Path] = []
    half_turn = np.iinfo(np.int64).min
    for ordinal, branch in enumerate(eligible, start=1):
        source_one = 0
        for batch in batches:
            source_one += int(batch["markers"][marker_qubit[branch.bit] - 36].sum())
        variants = {
            "whole_branch": disable_branch(operations, branch.bit, args.zero_bit),
            "toffoli_only": drop_conditioned_operations(operations, branch.bit, TOFFOLI_OPS),
        }
        outcomes: list[dict] = []
        for name, altered_operations in variants.items():
            altered = make_circuit(headers, altered_operations, markers)
            x_restored = True
            scratch_clean = True
            phase_equal = True
            half_turn_only = True
            phase_nonzero = 0
            executed_saved = 0
            for batch in batches:
                sim = run_circuit(altered, x_reg, batch["xs"], batch["seed"])
                x_restored &= bool(np.array_equal(from_bits(sim.read_across_shots(x_reg)), batch["xs"]))
                scratch_clean &= not bool(scratch_array and sim.read_across_shots(scratch_array).any())
                delta = (phase_units(sim, len(batch["xs"])) - batch["phase"]).view(np.int64)
                phase_equal &= bool(np.all(delta == 0))
                half_turn_only &= bool(np.all((delta == 0) | (delta == half_turn)))
                phase_nonzero += int(np.count_nonzero(delta))
                executed_saved += int(batch["toffoli"]) - statistic(sim, "num_toffoli_like")
            outcome = {
                "variant": name,
                "mean_executed_toffoli_saved": executed_saved / len(shots),
                "x_restored": x_restored,
                "scratch_clean": scratch_clean,
                "phase_equal": phase_equal,
                "phase_half_turn_only": half_turn_only,
                "phase_nonzero_shots": phase_nonzero,
            }
            if x_restored and scratch_clean and phase_equal:
                candidate = args.output / f"candidate-{name}-b{branch.bit}.kmb"
                make_circuit(headers, altered_operations).to_file(candidate, format="kmb")
                outcome["candidate"] = str(candidate)
                direct_candidates.append(candidate)
            outcomes.append(outcome)
        result = {**asdict(branch), "source_one_rate": source_one / len(shots), "variants": outcomes}
        results.append(result)
        print(json.dumps({"branch": ordinal, "bit": f"b{branch.bit}", "variants": outcomes}), flush=True)

    report = {
        "input": str(args.circuit),
        "source_sha256": hashlib.sha256(args.circuit.read_bytes()).hexdigest(),
        "inputs": args.inputs,
        "repeats": args.repeats,
        "sample_shots": len(shots),
        "excluded_bits": sorted(excluded),
        "eligibility_rule": "HMR source, >= min-toffolis conditional Toffoli-like operations, no nested HMR",
        "candidate_count": len(direct_candidates),
        "direct_candidates": [str(path) for path in direct_candidates],
        "branches": results,
    }
    (args.output / "branch-census.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
