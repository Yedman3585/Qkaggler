#!/usr/bin/env python3
"""Mine a time-indexed deferred-phase repair for an invsqrt HMR branch.

For a selected measurement bit, the experiment builds two circuits in memory:
the public circuit and one with every condition on that bit disabled.  Their
value outputs can agree while their phases differ by a half turn.  The script
samples that discrepancy, observes quantum wires at several later legal
insertion points in the disabled circuit, and solves over GF(2) for a repair
using only conditional Z/CZ gates.

A fitted expression is only a hypothesis.  It is held out on unseen inputs,
written as a KMB candidate only after the holdout passes, and must still pass
the official verifier.  This avoids treating a sample fit as a circuit proof.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def split_kmx(path: Path) -> tuple[list[str], list[str]]:
    import kickmix as km

    lines = str(km.Circuit.from_file(path)).splitlines()
    header = [line for line in lines if line.startswith(("REGISTER", "APPEND_TO_REGISTER"))]
    operations = [line for line in lines if line and not line.startswith(("REGISTER", "APPEND_TO_REGISTER"))]
    return header, operations


def hmr_index(operations: list[str], bit: int) -> int:
    suffix = f" b{bit}"
    hits = [index for index, line in enumerate(operations) if line.startswith("HMR ") and suffix in line.split(" if ")[0]]
    if len(hits) != 1:
        raise ValueError(f"Expected exactly one HMR producing b{bit}, found {hits}")
    return hits[0]


def disabled_branch(operations: list[str], bit: int, zero_bit: int) -> list[str]:
    """Turn only conditions on ``bit`` off; retain its source HMR intact."""
    needle = f"if b{bit}"
    replacement = f"if b{zero_bit}"
    output: list[str] = []
    for line in operations:
        if line.startswith("HMR ") and f" b{bit}" in line.split(" if ")[0]:
            output.append(line)
        elif needle in line:
            output.append(line.replace(needle, replacement))
        else:
            output.append(line)
    return output


def nesting_before(operations: list[str]) -> list[int]:
    """Depth of PUSH_CONDITION nesting before each operation index."""
    depth = 0
    before: list[int] = []
    for index, line in enumerate(operations):
        before.append(depth)
        if line.startswith("PUSH_CONDITION"):
            depth += 1
        elif line == "POP_CONDITION":
            depth -= 1
            if depth < 0:
                raise ValueError(f"Unmatched POP_CONDITION at {index}")
    if depth:
        raise ValueError("Unclosed PUSH_CONDITION block")
    return before


def choose_cuts(operations: list[str], start: int, max_cuts: int) -> list[int]:
    depth = nesting_before(operations)
    legal = [index for index in range(start + 1, len(operations)) if depth[index] == 0]
    if not legal:
        raise ValueError("No legal post-HMR insertion points")
    # Uniform coverage of the suffix, retaining the first available point.
    sample_indices = np.linspace(0, len(legal) - 1, min(max_cuts, len(legal)), dtype=int)
    return sorted({legal[int(index)] for index in sample_indices} | {legal[0]})


def make_circuit(header: list[str], operations: list[str], bit: int, *, marker: bool = True):
    import kickmix as km

    # q36 is analysis-only.  It exports b<bit> as a quantum value without
    # touching the public 36-qubit candidate or its phase.
    lines = header + operations
    if marker:
        lines = lines + [f"X q36 if b{bit}"]
    return km.Circuit("\n".join(lines) + "\n")


def phase_units(sim, shots: int) -> np.ndarray:
    from invsqrt.verify_submission_invsqrt import half_turns_to_units

    return np.array([half_turns_to_units(sim.read_shot_phase(index)) for index in range(shots)], dtype=np.uint64)


def run_circuit(circuit, x_reg, xs: np.ndarray, seed: int):
    import kickmix as km
    from invsqrt.verify_submission_invsqrt import to_bits

    sim = km.Simulator(batch_size=len(xs), debug_print=False, counting_operations=False, seed=seed)
    sim.use_same_registers_as(circuit)
    sim.clear_for_shot()
    sim.write_across_shots(x_reg, to_bits(xs, 22))
    sim.do(circuit)
    return sim


def marker_values(sim) -> np.ndarray:
    import kickmix as km

    return np.asarray(sim.read_across_shots([km.q(36)])).reshape(-1).astype(np.uint8)


def quantum_values(sim) -> np.ndarray:
    import kickmix as km

    qubits = [km.q(index) for index in range(36)]
    values = np.asarray(sim.read_across_shots(qubits))
    return values.reshape(36, -1).T.astype(np.uint8)


def column_as_int(values: np.ndarray) -> int:
    packed = np.packbits(values.astype(np.uint8), bitorder="little")
    return int.from_bytes(packed.tobytes(), "little")


def add_to_basis(basis: dict[int, tuple[int, int]], vector: int, expression: int) -> None:
    """Add a GF(2) column, retaining its feature-combination provenance."""
    while vector:
        pivot = vector.bit_length() - 1
        existing = basis.get(pivot)
        if existing is None:
            basis[pivot] = (vector, expression)
            return
        vector ^= existing[0]
        expression ^= existing[1]


def reduce_with_basis(basis: dict[int, tuple[int, int]], target: int) -> tuple[bool, int]:
    expression = 0
    while target:
        pivot = target.bit_length() - 1
        existing = basis.get(pivot)
        if existing is None:
            return False, 0
        target ^= existing[0]
        expression ^= existing[1]
    return True, expression


def feature_column(values: np.ndarray, feature: tuple[str, int, int | None]) -> np.ndarray:
    kind, left, right = feature
    if kind == "z":
        return values[:, left]
    assert right is not None
    return values[:, left] & values[:, right]


def feature_catalog(cuts: list[int]) -> list[tuple[int, tuple[str, int, int | None]]]:
    local: list[tuple[str, int, int | None]] = [("z", index, None) for index in range(36)]
    local.extend(("cz", left, right) for left, right in itertools.combinations(range(36), 2))
    return [(cut, feature) for cut in cuts for feature in local]


def build_expression(
    values_by_cut: dict[int, np.ndarray],
    labels: np.ndarray,
    train: np.ndarray,
    validation: np.ndarray,
    cuts: list[int],
) -> tuple[dict, list[tuple[int, tuple[str, int, int | None]]]]:
    catalog = feature_catalog(cuts)
    basis: dict[int, tuple[int, int]] = {}
    for feature_index, (cut, feature) in enumerate(catalog):
        vector = column_as_int(feature_column(values_by_cut[cut][train], feature))
        add_to_basis(basis, vector, 1 << feature_index)
    solved, combo = reduce_with_basis(basis, column_as_int(labels[train]))
    report = {"train_rows": int(train.sum()), "validation_rows": int(validation.sum()), "rank": len(basis), "solved": solved}
    if not solved:
        return report, []
    selected = [catalog[index] for index in range(len(catalog)) if (combo >> index) & 1]
    predicted_train = np.zeros(int(train.sum()), dtype=np.uint8)
    predicted_validation = np.zeros(int(validation.sum()), dtype=np.uint8)
    for cut, feature in selected:
        predicted_train ^= feature_column(values_by_cut[cut][train], feature)
        predicted_validation ^= feature_column(values_by_cut[cut][validation], feature)
    report.update({
        "terms": len(selected),
        "train_exact": bool(np.array_equal(predicted_train, labels[train])),
        "validation_exact": bool(np.array_equal(predicted_validation, labels[validation])),
    })
    return report, selected


def write_candidate(
    header: list[str],
    disabled: list[str],
    bit: int,
    selected: list[tuple[int, tuple[str, int, int | None]]],
    output: Path,
) -> None:
    import kickmix as km

    insertions: dict[int, list[str]] = defaultdict(list)
    for cut, feature in selected:
        kind, left, right = feature
        if kind == "z":
            insertions[cut].append(f"Z q{left} if b{bit}")
        else:
            assert right is not None
            insertions[cut].append(f"CZ q{left} q{right} if b{bit}")
    lines = list(header)
    for index, line in enumerate(disabled):
        lines.extend(insertions[index])
        lines.append(line)
    lines.extend(insertions[len(disabled)])
    km.Circuit("\n".join(lines) + "\n").to_file(output, format="kmb")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("circuit", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--bit", type=int, default=1408)
    parser.add_argument("--zero-bit", type=int, default=2124, help="known implicit-zero guard in the public c04 circuit")
    parser.add_argument("--inputs", type=int, default=1536, help="distinct uniformly sampled x values")
    parser.add_argument("--repeats", type=int, default=8, help="HMR draws per sampled x")
    parser.add_argument("--max-cuts", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--max-terms", type=int, default=96, help="do not emit an unmanageably dense candidate")
    parser.add_argument("--seed", type=int, default=1_408_268)
    args = parser.parse_args()
    if args.inputs < 8 or args.inputs > 3 * (2**10 - 2) ** 2:
        raise ValueError("--inputs is outside the invsqrt domain")
    if args.inputs * args.repeats % args.batch_size:
        raise ValueError("inputs * repeats must be divisible by batch-size")

    args.output.mkdir(parents=True, exist_ok=True)
    header, operations = split_kmx(args.circuit)
    source_hmr = hmr_index(operations, args.bit)
    disabled = disabled_branch(operations, args.bit, args.zero_bit)
    cuts = choose_cuts(operations, source_hmr, args.max_cuts)
    base = make_circuit(header, operations, args.bit)
    altered = make_circuit(header, disabled, args.bit)
    prefixes = {cut: make_circuit(header, disabled[:cut], args.bit) for cut in cuts}
    x_reg = base.register_data["x"]

    rng = np.random.default_rng(args.seed)
    values = rng.choice(3 * (2**10 - 2) ** 2, size=args.inputs, replace=False).astype(np.uint64) + 1
    train_values = set(int(value) for value in values[: (3 * args.inputs) // 4])
    shots = np.repeat(values, args.repeats)
    labels: list[np.ndarray] = []
    sampled_x: list[np.ndarray] = []
    observed: dict[int, list[np.ndarray]] = {cut: [] for cut in cuts}
    half_turn = np.iinfo(np.int64).min

    for batch_index, start in enumerate(range(0, len(shots), args.batch_size)):
        xs = shots[start:start + args.batch_size]
        run_seed = args.seed + 10_000_000 + batch_index
        base_sim = run_circuit(base, x_reg, xs, run_seed)
        altered_sim = run_circuit(altered, x_reg, xs, run_seed)
        from invsqrt.verify_submission_invsqrt import from_bits
        if not np.array_equal(from_bits(base_sim.read_across_shots(x_reg)), xs):
            raise RuntimeError("baseline value contract failed during phase sampling")
        if not np.array_equal(from_bits(altered_sim.read_across_shots(x_reg)), xs):
            raise RuntimeError("disabled branch changed value output; not a phase-only lead")
        marker = marker_values(base_sim)
        delta = (phase_units(altered_sim, len(xs)) - phase_units(base_sim, len(xs))).view(np.int64)
        if not np.all((delta == 0) | (delta == half_turn)):
            bad = int(np.flatnonzero((delta != 0) & (delta != half_turn))[0])
            raise RuntimeError(f"phase effect is not a half-turn at x={xs[bad]}")
        keep = np.flatnonzero(marker)
        labels.append((delta[keep] != 0).astype(np.uint8))
        sampled_x.append(xs[keep])
        # Prefix simulators are native objects.  Run and discard each one so a
        # long time-indexed scan does not retain all cuts in WSL memory.
        for cut, circuit in prefixes.items():
            sim = run_circuit(circuit, x_reg, xs, run_seed)
            if not np.array_equal(marker, marker_values(sim)):
                raise RuntimeError(f"b{args.bit} mismatch at prefix cut {cut}")
            observed[cut].append(quantum_values(sim)[keep])
        print(json.dumps({"batch": batch_index + 1, "b_one_rows": int(sum(len(item) for item in labels))}), flush=True)

    label_array = np.concatenate(labels)
    x_array = np.concatenate(sampled_x)
    values_by_cut = {cut: np.vstack(parts) for cut, parts in observed.items()}
    train = np.array([int(value) in train_values for value in x_array], dtype=bool)
    validation = ~train
    expression, selected = build_expression(values_by_cut, label_array, train, validation, cuts)
    report = {
        "input": str(args.circuit),
        "source_sha256": hashlib.sha256(args.circuit.read_bytes()).hexdigest(),
        "measurement_bit": f"b{args.bit}",
        "source_hmr_operation": source_hmr,
        "disabled_condition_bit": f"b{args.zero_bit}",
        "inputs": args.inputs,
        "repeats": args.repeats,
        "b_one_rows": int(len(label_array)),
        "half_turn_rows": int(label_array.sum()),
        "cuts": cuts,
        "expression": expression,
    }
    report["selected_features"] = [
        {"cut_before_operation": cut, "gate": feature[0], "qubits": [feature[1]] if feature[2] is None else [feature[1], feature[2]]}
        for cut, feature in selected
    ]
    can_emit = bool(expression.get("solved") and expression.get("train_exact") and expression.get("validation_exact") and len(selected) <= args.max_terms)
    report["candidate_emitted"] = can_emit
    report["candidate_requires_official_verifier"] = can_emit
    if can_emit:
        candidate = args.output / "candidate.kmb"
        write_candidate(header, disabled, args.bit, selected, candidate)
        report["candidate"] = str(candidate)
        print(f"wrote candidate {candidate}", flush=True)
    elif not (expression.get("solved") and expression.get("train_exact") and expression.get("validation_exact")):
        report["decision"] = "no held-out exact Z/CZ representation in the selected time-indexed feature library"
    elif len(selected) > args.max_terms:
        report["decision"] = f"held-out fit needs {len(selected)} terms; withheld above --max-terms"
    else:
        report["decision"] = "no held-out exact Z/CZ representation in the selected time-indexed feature library"
    (args.output / "phase-miner.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
