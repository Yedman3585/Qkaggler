#!/usr/bin/env python3
"""Exact reachable-domain simplification scan for a measured ``invsqrt`` circuit.

This experiment is deliberately narrower than a generic gate-rewrite pass.  It
simulates the *classical value* part of the circuit on every permitted input
``x = 1 .. max_x`` using packed uint64 vectors, and repeats the scan for
several independent HMR-outcome assignments.  A CCX/CCZ/CSWAP is promoted only
when its action is identically zero (or provably collapses to a lower-arity
gate) in every scanned measurement branch.

The candidate circuit still needs the official verifier: the scan proves the
value action, while the verifier also checks phase and scratch cleanup.  This
is useful specifically for the public 36-qubit invsqrt circuit because its
phase-repair provenance shows that reachability-aware edits can be material,
whereas a blind gate deletion is unsafe.

The script also emits a structural report for HMR measurement bits: how many
later phase-repayment and value operations each one controls.  That report is
input for a separate, semantic deferred-phase-repair search; it is not itself
a claim that a phase patch is valid.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np


VALUE_OPS = {"X", "CX", "CCX", "SWAP", "CSWAP"}
PHASE_OPS = {"Z", "CZ", "CCZ", "NEG", "Z_POW"}
TOFFOLI_OPS = {"CCX", "CCZ", "CSWAP"}
Q_RE = re.compile(r"^q(\d+)$")
B_RE = re.compile(r"^b(\d+)$")


@dataclass(frozen=True)
class Instruction:
    text: str
    op: str
    args: tuple[str, ...]
    direct_condition: tuple[int, ...]


def split_instruction(line: str) -> Instruction | None:
    """Parse one KMX line, keeping the textual condition for rewrite fidelity."""
    plain, marker, condition = line.partition(" if ")
    tokens = plain.split()
    if not tokens:
        return None
    op = tokens[0]
    condition_bits = tuple(int(value) for value in re.findall(r"\bb(\d+)\b", condition))
    if marker and not condition_bits:
        raise ValueError(f"Unsupported condition syntax: {line}")
    return Instruction(line, op, tuple(tokens[1:]), condition_bits)


def qid(name: str) -> int:
    match = Q_RE.fullmatch(name)
    if not match:
        raise ValueError(f"Expected quantum bit, got {name!r}")
    return int(match.group(1))


def bid(name: str) -> int:
    match = B_RE.fullmatch(name)
    if not match:
        raise ValueError(f"Expected classical bit, got {name!r}")
    return int(match.group(1))


def circuit_lines(path: Path) -> tuple[list[str], list[int], int]:
    """Read a KMB through kickmix and return KMX lines plus operation mapping."""
    import kickmix as km

    circuit = km.Circuit.from_file(path)
    lines = str(circuit).splitlines()
    operation_line_indices = [
        index
        for index, line in enumerate(lines)
        if line and not line.startswith(("REGISTER", "APPEND_TO_REGISTER"))
    ]
    return lines, operation_line_indices, int(circuit.num_qubits)


def normalise_operations(lines: list[str], operation_line_indices: list[int]) -> list[Instruction]:
    operations: list[Instruction] = []
    for line_index in operation_line_indices:
        instruction = split_instruction(lines[line_index])
        if instruction is None:
            continue
        if instruction.op not in VALUE_OPS | PHASE_OPS | {
            "HMR", "BIT_INVERT", "PUSH_CONDITION", "POP_CONDITION"
        }:
            raise ValueError(f"Unsupported KMX operation: {instruction.text}")
        operations.append(instruction)
    return operations


def condition_bits(instruction: Instruction, stack: list[tuple[int, ...]]) -> tuple[int, ...]:
    return tuple(bit for group in stack for bit in group) + instruction.direct_condition


def bit_last_uses(operations: Iterable[Instruction]) -> dict[int, int]:
    """Find the final read of each measurement bit so old packed masks can free."""
    stack: list[tuple[int, ...]] = []
    last: dict[int, int] = {}
    for index, instruction in enumerate(operations):
        if instruction.op == "PUSH_CONDITION":
            stack.append(instruction.direct_condition)
            for bit in instruction.direct_condition:
                last[bit] = index
            continue
        if instruction.op == "POP_CONDITION":
            if not stack:
                raise ValueError(f"Unmatched POP_CONDITION at operation {index}")
            stack.pop()
            continue
        for bit in condition_bits(instruction, stack):
            last[bit] = index
        if instruction.op == "BIT_INVERT":
            # BIT_INVERT reads and then changes its target bit.
            last[bid(instruction.args[0])] = index
    if stack:
        raise ValueError("Unclosed PUSH_CONDITION block")
    return last


def packed_inputs(count: int, width: int, words: int) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray]]:
    """Create q0..q(width-1) for x=1..count and a retained input copy."""
    values = np.arange(1, count + 1, dtype=np.uint32)
    quantum: dict[int, np.ndarray] = {}
    original: dict[int, np.ndarray] = {}
    for index in range(width):
        raw = np.packbits(((values >> index) & 1).astype(np.uint8), bitorder="little")
        padded = np.zeros(words * 8, dtype=np.uint8)
        padded[: len(raw)] = raw
        packed = padded.view(np.uint64)
        quantum[index] = packed
        original[index] = packed.copy()
    return quantum, original


def is_zero(value: np.ndarray) -> bool:
    return not bool(np.any(value))


def same(left: np.ndarray, right: np.ndarray) -> bool:
    return bool(np.array_equal(left, right))


def phase_window_report(operations: list[Instruction]) -> list[dict]:
    """Describe measurement-bit dependencies without asserting semantic equivalence."""
    stack: list[tuple[int, ...]] = []
    hmr_at: dict[int, int] = {}
    details: dict[int, dict] = defaultdict(lambda: {
        "phase_operations": Counter(),
        "value_operations": Counter(),
        "toffoli_operations": Counter(),
        "first_use": None,
        "last_use": None,
    })
    for index, instruction in enumerate(operations):
        if instruction.op == "PUSH_CONDITION":
            stack.append(instruction.direct_condition)
            continue
        if instruction.op == "POP_CONDITION":
            stack.pop()
            continue
        if instruction.op == "HMR":
            hmr_at[bid(instruction.args[1])] = index
            continue
        for bit in condition_bits(instruction, stack):
            record = details[bit]
            record["first_use"] = index if record["first_use"] is None else record["first_use"]
            record["last_use"] = index
            if instruction.op in PHASE_OPS:
                record["phase_operations"][instruction.op] += 1
            if instruction.op in VALUE_OPS:
                record["value_operations"][instruction.op] += 1
            if instruction.op in TOFFOLI_OPS:
                record["toffoli_operations"][instruction.op] += 1
    rows = []
    for bit, record in details.items():
        phase_count = sum(record["phase_operations"].values())
        value_count = sum(record["value_operations"].values())
        toffoli_count = sum(record["toffoli_operations"].values())
        rows.append({
            "measurement_bit": f"b{bit}",
            "hmr_operation": hmr_at.get(bit),
            "first_use": record["first_use"],
            "last_use": record["last_use"],
            "span_after_hmr": None if bit not in hmr_at or record["last_use"] is None else record["last_use"] - hmr_at[bit],
            "phase_repayment_operations": phase_count,
            "phase_by_kind": dict(record["phase_operations"]),
            "conditional_value_operations": value_count,
            "conditional_toffoli_operations": toffoli_count,
            "value_by_kind": dict(record["value_operations"]),
        })
    return sorted(rows, key=lambda row: (
        -row["conditional_toffoli_operations"],
        -row["phase_repayment_operations"],
        row["measurement_bit"],
    ))


def replacement_for(
    instruction: Instruction,
    mask: np.ndarray,
    quantum: dict[int, np.ndarray],
) -> dict | None:
    """Return a local exact value rewrite on the current reachable states, if any."""
    if instruction.op == "CCX":
        a, b, target = (qid(name) for name in instruction.args)
        effective = mask & quantum[a] & quantum[b]
        if is_zero(effective):
            return {"kind": "delete", "reason": "effective CCX control is identically zero"}
        if same(effective, mask):
            return {"kind": "replace", "op": "X", "args": [f"q{target}"], "reason": "both CCX controls are one"}
        if same(effective, mask & quantum[a]):
            return {"kind": "replace", "op": "CX", "args": [f"q{a}", f"q{target}"], "reason": f"q{b} is one whenever q{a} and the condition are one"}
        if same(effective, mask & quantum[b]):
            return {"kind": "replace", "op": "CX", "args": [f"q{b}", f"q{target}"], "reason": f"q{a} is one whenever q{b} and the condition are one"}
        return None
    if instruction.op == "CCZ":
        a, b, c = (qid(name) for name in instruction.args)
        effective = mask & quantum[a] & quantum[b] & quantum[c]
        if is_zero(effective):
            return {"kind": "delete", "reason": "effective CCZ phase is identically zero"}
        pairs = ((a, b, c), (a, c, b), (b, c, a))
        for left, right, redundant in pairs:
            if same(effective, mask & quantum[left] & quantum[right]):
                return {
                    "kind": "replace", "op": "CZ", "args": [f"q{left}", f"q{right}"],
                    "reason": f"q{redundant} is one whenever the remaining phase controls are one",
                }
        return None
    if instruction.op == "CSWAP":
        control, left, right = (qid(name) for name in instruction.args)
        swap_mask = mask & quantum[control]
        effect = swap_mask & (quantum[left] ^ quantum[right])
        if is_zero(effect):
            return {"kind": "delete", "reason": "controlled swap never changes a reachable state"}
        if same(swap_mask, mask):
            return {
                "kind": "replace", "op": "SWAP", "args": [f"q{left}", f"q{right}"],
                "reason": f"q{control} is one whenever the condition is one",
            }
    return None


def simulate_seed(
    operations: list[Instruction],
    *,
    num_qubits: int,
    max_x: int,
    seed: int,
    last_uses: dict[int, int],
) -> tuple[dict[int, dict], dict]:
    """Run one packed reachable-domain pass and return safe local rewrites."""
    words = (max_x + 63) // 64
    quantum, original_input = packed_inputs(max_x, 22, words)
    zero = np.zeros(words, dtype=np.uint64)
    for index in range(22, num_qubits):
        quantum[index] = zero
    full = np.full(words, np.iinfo(np.uint64).max, dtype=np.uint64)
    tail_bits = max_x % 64
    if tail_bits:
        full[-1] = (np.uint64(1) << np.uint64(tail_bits)) - np.uint64(1)
    rng = np.random.default_rng(seed)
    classical: dict[int, np.ndarray] = {}
    stack: list[tuple[int, ...]] = []
    findings: dict[int, dict] = {}
    implicit_zero_bits: set[int] = set()

    def mask_for(bits: tuple[int, ...]) -> np.ndarray:
        if not bits:
            return full
        value = full
        for bit in bits:
            if bit not in classical:
                # kickmix classical bits begin at zero.  The public circuit
                # contains one such never-written guard (b2124); treating it
                # as an error would conceal a legitimate dead-control case.
                # Keep it in the receipt so a future circuit cannot silently
                # depend on the assumption.
                classical[bit] = zero
                implicit_zero_bits.add(bit)
            value = value & classical[bit]
        return value

    for index, instruction in enumerate(operations):
        if instruction.op == "PUSH_CONDITION":
            stack.append(instruction.direct_condition)
            continue
        if instruction.op == "POP_CONDITION":
            if not stack:
                raise ValueError(f"Unmatched POP_CONDITION at operation {index}")
            stack.pop()
            continue
        active_bits = condition_bits(instruction, stack)
        mask = mask_for(active_bits)

        if instruction.op == "X":
            target = qid(instruction.args[0])
            quantum[target] = quantum[target] ^ mask
        elif instruction.op == "CX":
            control, target = (qid(name) for name in instruction.args)
            quantum[target] = quantum[target] ^ (mask & quantum[control])
        elif instruction.op == "CCX":
            candidate = replacement_for(instruction, mask, quantum)
            if candidate is not None:
                findings[index] = candidate
            left, right, target = (qid(name) for name in instruction.args)
            quantum[target] = quantum[target] ^ (mask & quantum[left] & quantum[right])
        elif instruction.op == "SWAP":
            left, right = (qid(name) for name in instruction.args)
            delta = mask & (quantum[left] ^ quantum[right])
            quantum[left] = quantum[left] ^ delta
            quantum[right] = quantum[right] ^ delta
        elif instruction.op == "CSWAP":
            candidate = replacement_for(instruction, mask, quantum)
            if candidate is not None:
                findings[index] = candidate
            control, left, right = (qid(name) for name in instruction.args)
            delta = mask & quantum[control] & (quantum[left] ^ quantum[right])
            quantum[left] = quantum[left] ^ delta
            quantum[right] = quantum[right] ^ delta
        elif instruction.op == "HMR":
            target, out_bit = qid(instruction.args[0]), bid(instruction.args[1])
            # A conditional HMR is active only on ``mask``.  Outside it the
            # quantum target remains untouched and the fresh classical result
            # is zero.  This is the value-level action of the operation; its
            # branch phase is deliberately delegated to the official verifier.
            quantum[target] = quantum[target] & (~mask)
            value = rng.bit_generator.random_raw(words) & mask
            if tail_bits:
                value[-1] &= full[-1]
            classical[out_bit] = value
        elif instruction.op == "BIT_INVERT":
            target = bid(instruction.args[0])
            classical[target] = classical.get(target, zero) ^ mask
        elif instruction.op in PHASE_OPS:
            # Phase operations do not alter computational-basis values.  Their
            # correctness remains the official verifier's job after promotion.
            pass
        else:  # Guard against a silent model mismatch after a kickmix update.
            raise ValueError(f"Unhandled operation: {instruction.text}")

        for bit in [bit for bit, last in last_uses.items() if last == index]:
            classical.pop(bit, None)

    if stack:
        raise ValueError("Unclosed PUSH_CONDITION block")
    contract = {
        "input_restored": all(same(quantum[index], original_input[index]) for index in range(22)),
        "scratch_clean": all(is_zero(quantum[index]) for index in range(22, num_qubits)),
        "implicit_zero_condition_bits": sorted(implicit_zero_bits),
        "num_findings": len(findings),
    }
    return findings, contract


def intersection(seed_findings: list[dict[int, dict]]) -> dict[int, dict]:
    if not seed_findings:
        return {}
    common = dict(seed_findings[0])
    for findings in seed_findings[1:]:
        common = {index: candidate for index, candidate in common.items() if findings.get(index) == candidate}
    return common


def rewrite_line(line: str, candidate: dict) -> str | None:
    if candidate["kind"] == "delete":
        return None
    _, marker, condition = line.partition(" if ")
    rewritten = " ".join([candidate["op"], *candidate["args"]])
    return rewritten + (f" if {condition}" if marker else "")


def write_candidate(
    lines: list[str],
    operation_line_indices: list[int],
    candidates: dict[int, dict],
    output: Path,
) -> None:
    import kickmix as km

    rewritten = list(lines)
    deleted: set[int] = set()
    for operation_index, candidate in candidates.items():
        line_index = operation_line_indices[operation_index]
        line = rewrite_line(rewritten[line_index], candidate)
        if line is None:
            deleted.add(line_index)
        else:
            rewritten[line_index] = line
    kmx = "\n".join(line for index, line in enumerate(rewritten) if index not in deleted) + "\n"
    circuit = km.Circuit(kmx)
    circuit.to_file(output, format="kmb")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("circuit", type=Path, help="input invsqrt .kmb")
    parser.add_argument("output", type=Path, help="directory for reports and an optional candidate")
    parser.add_argument("--max-x", type=int, default=3 * (2**10 - 2) ** 2)
    parser.add_argument("--seeds", type=int, default=8, help="independent HMR branch assignments")
    parser.add_argument("--seed-base", type=int, default=731_000)
    args = parser.parse_args()
    if args.max_x < 1:
        raise ValueError("--max-x must be positive")
    if args.seeds < 1:
        raise ValueError("--seeds must be positive")

    args.output.mkdir(parents=True, exist_ok=True)
    lines, operation_line_indices, num_qubits = circuit_lines(args.circuit)
    operations = normalise_operations(lines, operation_line_indices)
    last_uses = bit_last_uses(operations)
    phase_report = phase_window_report(operations)
    (args.output / "phase-windows.json").write_text(json.dumps(phase_report, indent=2), encoding="utf-8")

    print(json.dumps({
        "circuit": str(args.circuit), "qubits": num_qubits, "operations": len(operations),
        "max_x": args.max_x, "measurement_seeds": args.seeds,
        "phase_windows": len(phase_report),
    }), flush=True)
    seed_findings: list[dict[int, dict]] = []
    contracts: list[dict] = []
    for offset in range(args.seeds):
        seed = args.seed_base + offset
        print(f"=== reachable-domain seed {seed} ({offset + 1}/{args.seeds}) ===", flush=True)
        findings, contract = simulate_seed(
            operations, num_qubits=num_qubits, max_x=args.max_x, seed=seed, last_uses=last_uses,
        )
        seed_findings.append(findings)
        contracts.append({"seed": seed, **contract})
        print(json.dumps({"seed": seed, **contract}), flush=True)
        if not contract["input_restored"] or not contract["scratch_clean"]:
            raise RuntimeError("value-model contract failed; refusing to emit a candidate")

    common = intersection(seed_findings)
    detailed = []
    for operation_index, candidate in sorted(common.items()):
        detailed.append({
            "operation": operation_index,
            "source": operations[operation_index].text,
            **candidate,
        })
    (args.output / "candidates.json").write_text(json.dumps(detailed, indent=2), encoding="utf-8")
    summary = {
        "input": str(args.circuit),
        "qubits": num_qubits,
        "operations": len(operations),
        "max_x": args.max_x,
        "seeds": args.seeds,
        "contracts": contracts,
        "per_seed_findings": [len(item) for item in seed_findings],
        "common_candidates": len(detailed),
        "static_toffoli_savings": len(detailed),
        "candidate_requires_official_verifier": bool(detailed),
    }
    if common:
        target = args.output / "candidate.kmb"
        write_candidate(lines, operation_line_indices, common, target)
        summary["candidate"] = str(target)
        print(f"wrote candidate {target}", flush=True)
    else:
        print("no safe local rewrite survived every reachable-domain branch", flush=True)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
