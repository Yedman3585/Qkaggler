#!/usr/bin/env python3
"""Nightly search over *shared-product* DFTHC loader topologies.

Unlike the closed generic Tensor/Four sweep, this program keeps the public
33.40 7-bit word table fixed and varies the GF(2) compiler's actual topology:
the split of address bits, grouping and order of output bits, random search
seed, and the amount of earlier-product fanout permitted between groups.

Every configuration is first priced from generated circuits.  Only a family
strictly below the public 3,304 static-CCX loader is rebuilt into a separate
submission and passed to the official one-shot DFTHC verifier.
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np


PUBLIC_STATIC_CCX = 3304


def output_permutation(words_per_batch: int, brot: int, order: str) -> list[int]:
    bits = brot - 1
    if order == "native":
        return list(range(words_per_batch * bits))
    if order == "bitplane":
        return [word * bits + bit for bit in range(bits) for word in range(words_per_batch)]
    if order == "zigzag":
        return [word * bits + bit for bit in range(bits)
                for word in (range(words_per_batch) if bit % 2 == 0 else range(words_per_batch - 1, -1, -1))]
    raise ValueError(f"unknown output order {order}")


def group_sizes(spec: str, outputs: int) -> list[int]:
    """Parse compact forms such as 6x5 or 10x3; they must cover every output."""
    if "x" not in spec:
        raise ValueError(f"invalid group spec {spec!r}")
    width, count = (int(x) for x in spec.split("x", 1))
    sizes = [width] * count
    if sum(sizes) != outputs:
        raise ValueError(f"{spec} covers {sum(sizes)} outputs, expected {outputs}")
    return sizes


def presets(name: str) -> list[dict]:
    # Each plan is intentionally a different compiler topology, not just a
    # nearby random seed.  Seeds are reproducibility knobs for shared().
    safe = [
        dict(id="native-l4-g6-m2-s0", order="native", lowbits=4, groups="6x5", margin=2, seed=0),
        dict(id="bitplane-l4-g6-m2-s0", order="bitplane", lowbits=4, groups="6x5", margin=2, seed=0),
        dict(id="zigzag-l4-g6-m2-s0", order="zigzag", lowbits=4, groups="6x5", margin=2, seed=0),
        dict(id="native-l4-g10-m2-s0", order="native", lowbits=4, groups="10x3", margin=2, seed=0),
        dict(id="bitplane-l4-g10-m2-s0", order="bitplane", lowbits=4, groups="10x3", margin=2, seed=0),
        dict(id="native-l3-g6-m2-s0", order="native", lowbits=3, groups="6x5", margin=2, seed=0),
        dict(id="native-l5-g6-m2-s0", order="native", lowbits=5, groups="6x5", margin=2, seed=0),
        dict(id="native-l4-g5-m2-s0", order="native", lowbits=4, groups="5x6", margin=2, seed=0),
    ]
    explore = [
        dict(id="native-l4-g6-m0-s17", order="native", lowbits=4, groups="6x5", margin=0, seed=17),
        dict(id="bitplane-l4-g6-m0-s17", order="bitplane", lowbits=4, groups="6x5", margin=0, seed=17),
        dict(id="zigzag-l4-g6-m0-s17", order="zigzag", lowbits=4, groups="6x5", margin=0, seed=17),
        dict(id="native-l4-g10-m0-s17", order="native", lowbits=4, groups="10x3", margin=0, seed=17),
        dict(id="bitplane-l4-g10-m0-s17", order="bitplane", lowbits=4, groups="10x3", margin=0, seed=17),
        dict(id="native-l3-g5-m0-s17", order="native", lowbits=3, groups="5x6", margin=0, seed=17),
        dict(id="native-l5-g10-m0-s17", order="native", lowbits=5, groups="10x3", margin=0, seed=17),
        dict(id="bitplane-l4-g5-m0-s71", order="bitplane", lowbits=4, groups="5x6", margin=0, seed=71),
    ]
    deep = [
        # A second, disjoint random-search budget for the topologies that did
        # not appear in the completed safe lane.  It concentrates on l=4: the
        # safe run already showed l=3 violates the qubit cap and l=5 is much
        # more expensive before any sharing benefit appears.
        dict(id="native-l4-g6-m0-s71", order="native", lowbits=4, groups="6x5", margin=0, seed=71),
        dict(id="bitplane-l4-g6-m0-s71", order="bitplane", lowbits=4, groups="6x5", margin=0, seed=71),
        dict(id="zigzag-l4-g6-m0-s71", order="zigzag", lowbits=4, groups="6x5", margin=0, seed=71),
        dict(id="native-l4-g10-m0-s71", order="native", lowbits=4, groups="10x3", margin=0, seed=71),
        dict(id="bitplane-l4-g10-m0-s71", order="bitplane", lowbits=4, groups="10x3", margin=0, seed=71),
        dict(id="zigzag-l4-g10-m0-s71", order="zigzag", lowbits=4, groups="10x3", margin=0, seed=71),
        dict(id="native-l4-g5-m0-s71", order="native", lowbits=4, groups="5x6", margin=0, seed=71),
        dict(id="zigzag-l4-g5-m0-s71", order="zigzag", lowbits=4, groups="5x6", margin=0, seed=71),
    ]
    if name == "safe":
        return safe
    if name == "explore":
        return explore
    if name == "max":
        return explore + deep
    raise ValueError(name)


def compile_one(payload: tuple[np.ndarray, int, int, dict, int, int]) -> dict:
    """Build one circuit in a worker; only JSON-safe resource data returns."""
    delta, n_sel, brot, plan, batch, trials = payload
    import tensorqrom
    from dfthcsos.scoreinfra.circuits import circuit_costs

    outputs = delta.shape[1] * (brot - 1)
    perm = output_permutation(delta.shape[1], brot, plan["order"])
    sizes = group_sizes(plan["groups"], outputs)
    tensor = tensorqrom.anf_tensor(delta, brot, plan["lowbits"])
    changed = tensor[:, :, perm]
    inverse = {new: old for new, old in enumerate(perm)}

    def decompose(groups):
        terms = tensorqrom.shared(changed, sizes, trials=trials,
                                   seed=plan["seed"] + batch, margin=plan["margin"], groups=groups)
        return [(a1, b1, a2, b2, sum(1 << inverse[index] for index in range(outputs) if target >> index & 1))
                for a1, b1, a2, b2, target in terms]

    # Start with the full low-monomial cache.  If it violates the cap, use the
    # tensor builder's grouped low cache and borrow signed-gauge top bits.
    terms = decompose(None)
    circuit = tensorqrom.build_circuit(delta, terms, n_sel, brot, plan["lowbits"])
    grouped = False
    if circuit.num_qubits > 128:
        groups = tensorqrom.low_groups(plan["lowbits"])
        terms = decompose(groups)
        circuit = tensorqrom.build_circuit(delta, terms, n_sel, brot, plan["lowbits"],
                                            groups=groups, scratch=True)
        grouped = True
    costs = circuit_costs([circuit])[0]
    return {
        "batch": batch,
        "static_toffoli": int(costs["max_magic"]),
        "qubits": int(costs["num_qubits"]),
        "reaction_depth": int(costs["reaction_depth"]),
        "terms": len(terms),
        "grouped_low_cache": grouped,
    }


def build_family(words: np.ndarray, brot: int, plan: dict, trials: int):
    """Rebuild a static-winning plan in-process so it can be officially screened."""
    from fourqrom import batch_deltas
    deltas = list(batch_deltas(words, 5))
    n_sel = max(1, (len(words) - 1).bit_length())
    # The worker returns only stats, so use the same deterministic construction
    # here and retain circuits.  This is intentionally rare: static winners only.
    import tensorqrom
    family = []
    for batch, delta in enumerate(deltas):
        outputs = delta.shape[1] * (brot - 1)
        perm = output_permutation(delta.shape[1], brot, plan["order"])
        sizes = group_sizes(plan["groups"], outputs)
        tensor = tensorqrom.anf_tensor(delta, brot, plan["lowbits"])
        changed = tensor[:, :, perm]
        inverse = {new: old for new, old in enumerate(perm)}

        def decompose(groups):
            terms_ = tensorqrom.shared(changed, sizes, trials=trials,
                                        seed=plan["seed"] + batch, margin=plan["margin"], groups=groups)
            return [(a1, b1, a2, b2, sum(1 << inverse[index] for index in range(outputs) if target >> index & 1))
                    for a1, b1, a2, b2, target in terms_]

        terms = decompose(None)
        circuit = tensorqrom.build_circuit(delta, terms, n_sel, brot, plan["lowbits"])
        if circuit.num_qubits > 128:
            groups = tensorqrom.low_groups(plan["lowbits"])
            terms = decompose(groups)
            circuit = tensorqrom.build_circuit(delta, terms, n_sel, brot, plan["lowbits"],
                                                groups=groups, scratch=True)
        family.append(circuit)
    return family


def write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="signed-gauge NPZ with angle_words")
    parser.add_argument("output", type=Path)
    parser.add_argument("--preset", choices=("safe", "explore", "max"), default="safe")
    parser.add_argument("--brot", type=int, default=7)
    parser.add_argument("--trials", type=int, default=1)
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--target-static", type=int, default=PUBLIC_STATIC_CCX)
    parser.add_argument("--screen", action="store_true")
    args = parser.parse_args()

    with np.load(args.input, allow_pickle=False) as loaded:
        arrays = {key: np.array(loaded[key]) for key in loaded.files}
    words = np.asarray(arrays["angle_words"], dtype=np.int64)
    if np.any(((words >> (args.brot - 1)) ^ (words >> (args.brot - 2))) & 1):
        raise ValueError("input must be signed-gauge words")
    from fourqrom import batch_deltas
    deltas = list(batch_deltas(words, 5))
    n_sel = max(1, (len(words) - 1).bit_length())
    plans = presets(args.preset)
    report = {"input": str(args.input), "preset": args.preset, "brot": args.brot,
              "trials": args.trials, "public_static_ccx": args.target_static, "plans": []}
    args.output.mkdir(parents=True, exist_ok=True)

    for plan in plans:
        print(f"=== {plan['id']} ===", flush=True)
        tasks = [(delta, n_sel, args.brot, plan, batch, args.trials) for batch, delta in enumerate(deltas)]
        results, failures = [], []
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            future_map = {pool.submit(compile_one, task): task[4] for task in tasks}
            for future in as_completed(future_map):
                batch = future_map[future]
                try:
                    results.append(future.result())
                except Exception as exc:
                    failures.append({"batch": batch, "error": str(exc)})
        results.sort(key=lambda item: item["batch"])
        entry = {"plan": plan, "circuits": results, "failures": failures}
        if not failures and len(results) == len(deltas):
            entry["sum_static_toffoli"] = sum(item["static_toffoli"] for item in results)
            entry["max_qubits"] = max(item["qubits"] for item in results)
            print(json.dumps({"id": plan["id"], "sum_static_toffoli": entry["sum_static_toffoli"],
                              "max_qubits": entry["max_qubits"]}, indent=2), flush=True)
            if args.screen and entry["sum_static_toffoli"] < args.target_static and entry["max_qubits"] <= 128:
                from dfthcsos.example_submission.angle_k_reference_circuit import write_kmx_family
                from dfthcsos.verify import verify
                candidate = args.output / ("winner-" + plan["id"])
                candidate.mkdir(exist_ok=True)
                np.savez(candidate / "submission.npz", **arrays)
                write_kmx_family(build_family(words, args.brot, plan, args.trials), candidate, format="kmb")
                scored = verify(candidate, shots_per_address=1)
                entry["screen"] = {key: float(scored[key]) for key in ("score", "toffoli_count", "lambda_eff")}
                entry["screen"]["qubits"] = int(scored["num_qubits"])
                print(json.dumps(entry["screen"], indent=2), flush=True)
        report["plans"].append(entry)
        write_json(args.output / "shared-topology-report.json", report)
    write_json(args.output / "shared-topology-report.json", report)
    print("=== shared topology sweep complete ===", flush=True)


if __name__ == "__main__":
    main()
