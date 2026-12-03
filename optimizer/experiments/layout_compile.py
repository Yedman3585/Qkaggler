#!/usr/bin/env python3
"""Search physics-preserving DFTHC row layouts before compiling a word table.

The two-body contribution is a sum over the B rows of each rank rho.  Therefore
the triplet (U[rho, b], W[rho, b, :], angle_words[N + rho*B + b]) may be
permuted together without changing the represented Hamiltonian.  The lookup
table's Boolean functions *do* change, however, so a structured compiler can
become cheaper.

This is deliberately a compiler experiment, not a chemistry refit:

* it starts from a finite-bit table that already passes;
* it evaluates the transformed table against the synchronously permuted
  factorisation before compiling;
* it reports only static ANGLE resources unless ``--screen`` is requested.

The `deal` layout spreads high-weight rows across 16-address blocks.  That
targets low-degree/RM-style address coding; `random-N` is a reproducible
control for whether the heuristic has signal.

Example (run from optimizer/ with verifier paths on PYTHONPATH)::

    python experiments/layout_compile.py INPUT.npz RUN_DIR --layouts original,deal
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from dfthcsos.example_submission.angle_k_reference_circuit import write_kmx_family
from dfthcsos.scoreinfra.circuits import circuit_costs
from dfthcsos.verify import evaluate_words, load_inputs, verify

import tensorqrom
from fourqrom import batch_deltas


N_ORBITALS = 76
METRIC_KEYS = ("error_1", "error_2", "Lambda", "E_gap", "lambda_eff")


def dealt_permutation(strength: np.ndarray, block: int = 16) -> np.ndarray:
    """Place strongest rows round-robin over address blocks (old index per new slot)."""
    count = len(strength)
    blocks = -(-count // block)
    order = np.argsort(-strength, kind="stable")
    answer = np.empty(count, dtype=np.int64)
    sizes = [min(block, count - start * block) for start in range(blocks)]
    slots = [0] * blocks
    cursor = 0
    for row in order:
        while slots[cursor] >= sizes[cursor]:
            cursor = (cursor + 1) % blocks
        answer[cursor * block + slots[cursor]] = row
        slots[cursor] += 1
        cursor = (cursor + 1) % blocks
    return answer


def parse_layouts(spec: str) -> list[tuple[str, int | None]]:
    layouts = []
    for raw in (part.strip() for part in spec.split(",")):
        if raw == "original" or raw == "deal":
            layouts.append((raw, None))
        elif raw.startswith("random-") and raw[7:].isdigit():
            layouts.append(("random", int(raw[7:])))
        else:
            raise ValueError(f"unknown layout {raw!r}; use original, deal, or random-N")
    if not layouts:
        raise ValueError("at least one layout is required")
    return layouts


def make_layout(base: dict[str, np.ndarray], mode: str, seed: int | None) -> tuple[dict[str, np.ndarray], list[list[int]]]:
    """Return a factorisation/table with rows permuted within each rank only."""
    out = {key: np.array(value, copy=True) for key, value in base.items()}
    u, weights = out["U"], out["W"]
    ranks, bases, _ = weights.shape
    if u.shape[:2] != (ranks, bases):
        raise ValueError("U/W shape mismatch")
    words = np.array(out["angle_words"], dtype=np.int64, copy=True)
    if words.shape[0] != N_ORBITALS + ranks * bases:
        raise ValueError(f"unexpected word rows {words.shape[0]} for U shape {u.shape}")
    original_native_W = np.asarray(base["H2_I"], dtype=np.float64) - np.sum(base["W"], axis=1)
    rng = np.random.default_rng(seed)
    permutations: list[list[int]] = []
    for rho in range(ranks):
        if mode == "original":
            perm = np.arange(bases, dtype=np.int64)
        elif mode == "deal":
            perm = dealt_permutation(np.sum(weights[rho] ** 2, axis=1))
        elif mode == "random":
            perm = rng.permutation(bases)
        else:  # pragma: no cover - parser prevents this
            raise ValueError(mode)
        start = N_ORBITALS + rho * bases
        u[rho] = u[rho, perm]
        weights[rho] = weights[rho, perm]
        words[start:start + bases] = words[start:start + bases][perm]
        permutations.append([int(x) for x in perm])
    # Preserve the *native* W exactly up to one floating addition/subtraction
    # roundoff after reordering w.  H2_I is an optimisation coordinate, not an
    # independently fixed physical tensor.
    out["H2_I"] = original_native_W + np.sum(weights, axis=1)
    out["U"], out["W"], out["angle_words"] = u, weights, words
    return out, permutations


def metrics(arrays: dict[str, np.ndarray], words: np.ndarray, brot: int) -> dict[str, float]:
    values = evaluate_words(load_inputs(arrays), words, arrays["tree_edges"], brot)
    return {key: float(values[key]) for key in METRIC_KEYS}


def static_resources(family) -> dict[str, int | list[int]]:
    costs = circuit_costs(family)
    return {
        "sum_static_toffoli": int(sum(row["max_magic"] for row in costs)),
        "max_qubits": int(max(row["num_qubits"] for row in costs)),
        "per_circuit_static_toffoli": [int(row["max_magic"]) for row in costs],
        "per_circuit_qubits": [int(row["num_qubits"]) for row in costs],
    }


def anf_preflight(words: np.ndarray, brot: int, lowbits: int) -> dict[str, int | list[int]]:
    """Exact, cheap table features to rank layouts before randomised synthesis.

    The mixed ANF tensor is the part a tensor/GF(2) loader has to cover.  For
    one output bit, half its matrix rank (rounded up) is the number of paired
    products it needs without cross-output sharing.  This is deliberately not
    called a circuit cost; it is a deterministic reject filter.
    """
    per_batch_rank: list[int] = []
    per_batch_products: list[int] = []
    per_batch_nnz: list[int] = []
    for delta in batch_deltas(words, 5):
        table = tensorqrom.anf_tensor(delta, brot, lowbits)
        low, _, outputs = table.shape
        ranks = []
        for output in range(outputs):
            rows = [int(sum(int(value) << bit for bit, value in enumerate(table[1 + m, 1:, output])))
                    for m in range(low - 1)]
            basis, _ = tensorqrom.rank_factor(rows)
            ranks.append(len(basis))
        per_batch_rank.append(sum(ranks))
        per_batch_products.append(sum((rank + 1) // 2 for rank in ranks))
        per_batch_nnz.append(int(np.count_nonzero(table[1:, 1:, :])))
    return {
        "sum_per_output_mixed_rank": int(sum(per_batch_rank)),
        "sum_unshared_product_bound": int(sum(per_batch_products)),
        "sum_mixed_anf_nonzero": int(sum(per_batch_nnz)),
        "per_circuit_mixed_rank": per_batch_rank,
        "per_circuit_unshared_product_bound": per_batch_products,
        "per_circuit_mixed_anf_nonzero": per_batch_nnz,
    }


def json_dump(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="7-bit signed-gauge factorization carrying angle_words")
    parser.add_argument("output", type=Path)
    parser.add_argument("--layouts", default="original,deal")
    parser.add_argument("--brot", type=int, default=7)
    parser.add_argument("--lowbits", type=int, default=4)
    parser.add_argument("--trials", type=int, default=6)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--preflight-only", action="store_true",
                        help="report deterministic ANF/rank features without randomized synthesis")
    parser.add_argument("--screen", action="store_true", help="run 1-shot official verifier for a static winner")
    parser.add_argument("--target-static", type=int, default=3304,
                        help="only screen candidates strictly below this per-pass ANGLE total")
    args = parser.parse_args()

    with np.load(args.input, allow_pickle=False) as loaded:
        base = {key: np.array(loaded[key]) for key in loaded.files}
    words = np.asarray(base.get("angle_words"), dtype=np.int64)
    if words.ndim != 2:
        raise ValueError("input needs a two-dimensional angle_words array")
    limit = 1 << args.brot
    if np.any(words < 0) or np.any(words >= limit):
        raise ValueError(f"angle_words must be unsigned {args.brot}-bit values")
    if np.any(((words >> (args.brot - 1)) ^ (words >> (args.brot - 2))) & 1):
        raise ValueError("tensor compiler requires signed-gauge words; run gauge_words.py first")

    # A preflight compares Boolean table structure only.  The launcher has
    # already written a gauge-equivalence receipt, and re-evaluating the full
    # FeMoCo metric for every rejected row order is needlessly expensive.
    # A non-preflight run keeps the stricter per-candidate metric check below.
    baseline_metrics = None if args.preflight_only else metrics(base, words, args.brot)
    report: dict = {
        "input": str(args.input),
        "brot": args.brot,
        "baseline_metrics": baseline_metrics,
        "layouts": [],
        "method": "within-rank row permutation of (U, W, angle_words) followed by tensor/GF(2) compilation",
    }
    args.output.mkdir(parents=True, exist_ok=True)
    for mode, seed in parse_layouts(args.layouts):
        label = mode if seed is None else f"random-{seed}"
        candidate, permutations = make_layout(base, mode, seed)
        candidate_words = candidate["angle_words"]
        if args.preflight_only:
            delta = None
        else:
            candidate_metrics = metrics(candidate, candidate_words, args.brot)
            delta = {key: candidate_metrics[key] - baseline_metrics[key] for key in METRIC_KEYS}
            # The public b7 chemistry margin is tiny.  A layout is not allowed
            # to hide a numerical/physical change behind a compiler result.
            if max(abs(value) for value in delta.values()) > 1e-10:
                raise AssertionError(f"{label}: metric mismatch after row permutation: {delta}")
        variant_dir = args.output / label
        variant_dir.mkdir(parents=True, exist_ok=True)
        np.savez(variant_dir / "submission.npz", **candidate)
        entry = {
            "layout": label,
            "metric_delta": delta,
            "metric_status": ("not re-evaluated in preflight; row permutation is exact in real arithmetic"
                              if args.preflight_only else "checked"),
            "preflight": anf_preflight(candidate_words, args.brot, args.lowbits),
            "permutations": permutations,
        }
        print(json.dumps({"layout": label, "preflight": entry["preflight"]}, indent=2), flush=True)
        if args.preflight_only:
            report["layouts"].append(entry)
            json_dump(args.output / "layout-report.json", report)
            continue
        print(f"=== {label}: compiling tensor/GF(2) loader ===", flush=True)
        family = tensorqrom.build_family(candidate_words, brot=args.brot, lowbits=args.lowbits,
                                         trials=args.trials, jobs=args.jobs, seed=0)
        resources = static_resources(family)
        entry["resources"] = resources
        print(json.dumps({"layout": label, **resources}, indent=2), flush=True)
        if args.screen and resources["sum_static_toffoli"] < args.target_static and resources["max_qubits"] <= 128:
            screen_dir = variant_dir / "screen-submission"
            screen_dir.mkdir(exist_ok=True)
            np.savez(screen_dir / "submission.npz", **candidate)
            write_kmx_family(family, screen_dir, format="kmb")
            result = verify(screen_dir, shots_per_address=1)
            entry["screen"] = {
                "score": float(result["score"]),
                "toffoli": float(result["toffoli_count"]),
                "qubits": int(result["num_qubits"]),
                "lambda_eff": float(result["lambda_eff"]),
            }
            print(json.dumps(entry["screen"], indent=2), flush=True)
        report["layouts"].append(entry)
        json_dump(args.output / "layout-report.json", report)
    json_dump(args.output / "layout-report.json", report)
    print(f"wrote {args.output / 'layout-report.json'}")


if __name__ == "__main__":
    main()
