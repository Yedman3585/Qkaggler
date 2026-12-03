#!/usr/bin/env python3
"""Find provably-cleanup CCX gates in a DFTHC ANGLE loader family.

For each ANGLE_k, DFTHC invokes the circuit on its complete reachable domain:
every address both in the forward and reverse traversal.  This tool bit-parallel
simulates exactly those inputs.  It models all classical HMR branches, repeating
the scan for independent outcomes.  A reported gate has a target equal to the
AND of its controls on every tested reachable state in every branch, so it is a
candidate for the standard measurement-based uncompute replacement::

    CCX a b t      ->      HMR t m ; CZ a b if m

The tool is deliberately analysis-only.  A candidate still needs a copied
submission and the official verifier before it is considered real.

Usage:
    python tools/scan_angle_cleanup.py DFTHCSOS_DIR --json RUN/cleanup-scan.json
"""
from __future__ import annotations

import argparse
import io
import json
from collections import Counter
from pathlib import Path

import numpy as np


def parse_kmx(text: str):
    """Yield (source_line, operation, qubits, classical_bit, condition_bit)."""
    for number, line in enumerate(text.splitlines()):
        parts = line.split()
        if not parts or parts[0] in {"APPEND_TO_REGISTER", "REGISTER"}:
            continue
        condition = None
        if "if" in parts:
            at = parts.index("if")
            condition = int(parts[at + 1][1:])
            parts = parts[:at]
        op = parts[0]
        qubits = [int(x[1:]) for x in parts[1:] if x.startswith("q")]
        bits = [int(x[1:]) for x in parts[1:] if x.startswith("b")]
        yield number, op, qubits, (bits[0] if bits else None), condition


def vector_bits(values: np.ndarray, bit: int) -> int:
    """Pack one Boolean column into a Python integer truth table."""
    raw = np.packbits(((values >> bit) & 1).astype(np.uint8), bitorder="little")
    return int.from_bytes(raw.tobytes(), "little")


def assign_register(state: list[int], qubits: list[int], values: np.ndarray) -> None:
    for bit, qubit in enumerate(qubits):
        state[qubit] = vector_bits(values, bit)


def unpack_register(state: list[int], qubits: list[int], size: int) -> np.ndarray:
    answer = np.zeros(size, dtype=np.int64)
    for bit, qubit in enumerate(qubits):
        raw = state[qubit].to_bytes((size + 7) // 8, "little")
        values = np.unpackbits(np.frombuffer(raw, dtype=np.uint8), count=size, bitorder="little")
        answer |= values.astype(np.int64) << bit
    return answer


def circuit_lines(circuit) -> list[str]:
    out = io.StringIO()
    circuit.to_file(out, format="kmx")
    return out.getvalue().splitlines()


def scan_one(program, *, num_qubits: int, selection: list[int], words: list[list[int]],
             addresses: np.ndarray, word_in: np.ndarray, word_out: np.ndarray, seed: int):
    """Interpret one loader circuit on all reachable inputs and return cleanup CCX lines."""
    size = len(addresses)
    all_mask = (1 << size) - 1
    rng = np.random.default_rng(seed)
    state = [0] * num_qubits
    assign_register(state, selection, addresses.astype(np.int64))
    for column, register in enumerate(words):
        assign_register(state, register, word_in[:, column])

    measured: dict[int, int] = {}
    candidates = []
    operations = Counter()
    for source_line, op, qubits, bit, condition in program:
        mask = all_mask if condition is None else measured.get(condition, 0)
        operations[op] += 1
        if op == "CCX":
            a, b, target = qubits
            product = state[a] & state[b]
            # It must be an actual cleanup, not a no-op gate, and must hold in every
            # active branch of the current measurement history.
            if (product & mask) and (((state[target] ^ product) & mask) == 0):
                candidates.append({
                    "line": source_line,
                    "controls": [a, b],
                    "target": target,
                    "condition": condition,
                    "active_states": (product & mask).bit_count(),
                    "domain_states": mask.bit_count(),
                })
            state[target] ^= product & mask
        elif op == "CX":
            control, target = qubits
            state[target] ^= state[control] & mask
        elif op == "X":
            state[qubits[0]] ^= mask
        elif op == "HMR":
            target = qubits[0]
            outcome = int.from_bytes(rng.bytes((size + 7) // 8), "little") & all_mask
            if bit is not None:
                old = measured.get(bit, 0)
                measured[bit] = (old & (all_mask ^ mask)) | (outcome & mask)
            state[target] &= all_mask ^ mask
        elif op in {"CZ", "Z", "NEG", "Z_POW"}:
            # Phase-only operation: it cannot affect future Boolean values.
            continue
        else:
            raise ValueError(f"unsupported instruction at line {source_line}: {op}")

    ok_selection = np.array_equal(unpack_register(state, selection, size), addresses)
    got_words = np.stack([unpack_register(state, register, size) for register in words], axis=1)
    ok_words = np.array_equal(got_words, word_out)
    public = set(selection) | {q for register in words for q in register}
    dirty = [q for q, values in enumerate(state) if q not in public and values]
    return candidates, operations, ok_selection, ok_words, dirty


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dfthcsos", type=Path)
    parser.add_argument("--seeds", type=int, default=8,
                        help="independent HMR branches; defaults to 8")
    parser.add_argument("--json", type=Path, required=True)
    args = parser.parse_args()

    # These imports intentionally happen after argument parsing so --help works without
    # the local verifier environment.
    import kickmix as km
    from dfthcsos.scoreinfra.circuits import read_circuit_family, recover_words_from_circuits, register_layout

    root = args.dfthcsos.resolve()
    circuits = read_circuit_family(root)
    layout = register_layout(circuits)
    selection = [q.id for q in layout.selection]
    words_registers = [[q.id for q in register] for register in layout.words]
    packed = np.load(root / "submission.npz", allow_pickle=False)
    ranks, blocks, _ = packed["W"].shape
    vectors = 76 + ranks * blocks
    words, _, traverse_toffoli = recover_words_from_circuits(
        circuits, num_vectors=vectors, num_angles=75, shots_per_address=1, seed=0
    )
    batch_width = len(words_registers)
    batches = [np.zeros((vectors, batch_width), dtype=np.int64) for _ in circuits]
    joined = np.zeros((vectors, len(circuits) * batch_width), dtype=np.int64)
    joined[:, :75] = words
    for k in range(len(circuits)):
        batches[k] = joined[:, k * batch_width:(k + 1) * batch_width]
    zero = np.zeros_like(batches[0])
    addresses = np.concatenate([np.arange(vectors, dtype=np.int64)] * 2)

    print(f"{len(circuits)} circuits; {vectors} vectors; {len(addresses)} exact reachable states; "
          f"{args.seeds} HMR branches")
    print(f"official word traversal succeeded; mean forward+reverse Toffoli {traverse_toffoli:.1f}")
    all_results = []
    for k, circuit in enumerate(circuits):
        program = list(parse_kmx("\n".join(circuit_lines(circuit))))
        incoming = np.concatenate([batches[k - 1] if k else zero, batches[k]])
        outgoing = np.concatenate([batches[k], batches[k - 1] if k else zero])
        common = None
        contract = []
        operations = None
        for offset in range(args.seeds):
            found, operations, ok_sel, ok_words, dirty = scan_one(
                program, num_qubits=circuit.num_qubits, selection=selection, words=words_registers,
                addresses=addresses, word_in=incoming, word_out=outgoing, seed=1009 + offset
            )
            found_by_line = {entry["line"]: entry for entry in found}
            common = found_by_line if common is None else {
                line: entry for line, entry in common.items()
                if line in found_by_line and found_by_line[line] == entry
            }
            contract.append({"seed": 1009 + offset, "selection": ok_sel, "words": ok_words, "dirty": dirty})
        if not all(item["selection"] and item["words"] and not item["dirty"] for item in contract):
            raise SystemExit(f"ANGLE_{k}: interpreter contract mismatch: {contract}")
        ccx = operations["CCX"]
        result = {
            "k": k,
            "qubits": circuit.num_qubits,
            "static_ccx": ccx,
            "hmr": operations["HMR"],
            "cleanup_candidates": list(common.values()),
            "contract": contract,
        }
        all_results.append(result)
        print(f"ANGLE_{k:2d}: {ccx:3d} CCX, {operations['HMR']:3d} HMR, "
              f"{len(common):2d} cleanup candidates")

    output = {
        "submission": str(root),
        "vectors": vectors,
        "reachable_states": len(addresses),
        "hmr_branch_seeds": args.seeds,
        "circuits": all_results,
        "total_static_ccx": sum(item["static_ccx"] for item in all_results),
        "total_cleanup_candidates": sum(len(item["cleanup_candidates"]) for item in all_results),
        "note": "Analysis only. Every candidate must be rewritten in a copied submission and pass the official verifier.",
    }
    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {args.json}")


if __name__ == "__main__":
    main()
