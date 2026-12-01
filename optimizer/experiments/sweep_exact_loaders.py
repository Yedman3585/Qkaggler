"""Screen exact-word ANGLE loader hypotheses with the official verifier.

Every candidate receives the same already-validated signed-gauge angle table.
Only its reversible lookup circuit changes.  This deliberately separates
loader work from factorisation, quantisation, and weight-refit effects.
"""
from __future__ import annotations

import argparse
import json
import sys
import traceback
from pathlib import Path

import numpy as np

# This file lives in optimizer/experiments while the loader modules live one
# directory above it.  The launcher deliberately invokes this file directly,
# so make that sibling module location explicit instead of relying on the
# caller's current directory.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dfthcsos.example_submission.angle_k_reference_circuit import write_kmx_family
from dfthcsos.verify import verify

import fourqrom
import tensorqrom


BASELINE_SCORE = 253_286_626.95667428
KEYS = ("U", "W", "H2_I", "H1_I", "Hsym_lower")

# These are circuit-only hypotheses; none re-encodes or edits angle_words.
CONFIGS = {
    "short": [
        ("tensor-j5-l4-s0-control", "tensor", {"j": 5, "lowbits": 4, "seed": 0}),
        ("tensor-j5-l4-s101", "tensor", {"j": 5, "lowbits": 4, "seed": 101}),
        ("tensor-j4-l3", "tensor", {"j": 4, "lowbits": 3, "seed": 0}),
        ("four-j3-control", "four", {"j": 3}),
        ("four-j4", "four", {"j": 4}),
    ],
    "full": [
        ("tensor-j5-l4-s0-control", "tensor", {"j": 5, "lowbits": 4, "seed": 0}),
        ("tensor-j5-l4-s101", "tensor", {"j": 5, "lowbits": 4, "seed": 101}),
        ("tensor-j4-l3", "tensor", {"j": 4, "lowbits": 3, "seed": 0}),
        ("tensor-j4-l4", "tensor", {"j": 4, "lowbits": 4, "seed": 0}),
        ("tensor-j6-l3", "tensor", {"j": 6, "lowbits": 3, "seed": 0}),
        ("tensor-j6-l4", "tensor", {"j": 6, "lowbits": 4, "seed": 0}),
        ("four-j2", "four", {"j": 2}),
        ("four-j3-control", "four", {"j": 3}),
        ("four-j4", "four", {"j": 4}),
    ],
}


def result_from_verified(verified: dict) -> dict:
    metrics, resources = verified["metrics"], verified["resources"]
    return {
        "score": float(verified["score"]),
        "improvement": float(BASELINE_SCORE / verified["score"]),
        "lambda_eff": float(verified["lambda_eff"]),
        "toffoli": float(verified["toffoli_count"]),
        "qubits": int(verified["num_qubits"]),
        "brot": int(verified["brot"]),
        "J": int(verified["batch_size"]),
        "K": int(verified["num_circuits"]),
        "error_1_mHa": 1e3 * float(metrics["error_1"]),
        "error_2_mHa": 1e3 * float(metrics["error_2"]),
        "Lambda": float(metrics["Lambda"]),
        "E_gap": float(metrics["E_gap"]),
        "angles_toffoli": float(resources["angles_toffoli"]),
    }


def write_candidate(output: Path, arrays: dict[str, np.ndarray], family) -> None:
    output.mkdir(parents=True, exist_ok=False)
    np.savez(output / "submission.npz", **arrays)
    write_kmx_family(family, output, format="kmb")


def make_family(kind: str, words: np.ndarray, brot: int, params: dict):
    if kind == "tensor":
        return tensorqrom.build_family(words, brot=brot, trials=8, jobs=1, **params)
    if kind == "four":
        return fourqrom.build_family(words, brot=brot, **params)
    raise ValueError(f"unknown builder: {kind}")


def save_report(path: Path, report: dict) -> None:
    path.write_text(json.dumps(report, indent=2) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("input", type=Path, help="signed-gauge NPZ carrying exact angle_words")
    ap.add_argument("output", type=Path)
    ap.add_argument("--lane", choices=sorted(CONFIGS), default="full")
    ap.add_argument("--control-dir", type=Path, help="known-good circuit family to score as an environment control")
    ap.add_argument("--target-score", type=float, default=BASELINE_SCORE)
    ap.add_argument("--promote-shots", type=int, default=64)
    args = ap.parse_args()

    with np.load(args.input, allow_pickle=False) as z:
        arrays = {key: np.array(z[key]) for key in KEYS}
        words = np.asarray(z["angle_words"], dtype=np.int64)
        brot = int(z["brot"])
        if "tree_edges" not in z.files:
            raise ValueError("input has no tree_edges")
        arrays["tree_edges"] = np.asarray(z["tree_edges"], dtype=np.int64)
        arrays["angle_words"] = words
    if np.any(((words >> (brot - 1)) ^ (words >> (brot - 2))) & 1):
        raise ValueError("input is not in signed gauge; run gauge_words.py first")

    args.output.mkdir(parents=True, exist_ok=False)
    report: dict = {
        "input": str(args.input), "lane": args.lane, "brot": brot,
        "rows": int(len(words)), "target_score": args.target_score, "candidates": [],
    }
    if args.control_dir:
        try:
            report["reference_control"] = result_from_verified(verify(args.control_dir, shots_per_address=1))
            print("=== reference control passed ===", flush=True)
            print(json.dumps(report["reference_control"], indent=2), flush=True)
        except Exception as exc:  # preserve the rest of a long sweep for diagnosis
            report["reference_control"] = {"error": str(exc)}
            print(f"=== reference control rejected: {exc} ===", flush=True)

    for name, kind, params in CONFIGS[args.lane]:
        item: dict = {"name": name, "builder": kind, "params": params}
        report["candidates"].append(item)
        print(f"=== {name} ===", flush=True)
        try:
            family = make_family(kind, words, brot, params)
            out = args.output / name / "screen-submission"
            write_candidate(out, arrays, family)
            screen = result_from_verified(verify(out, shots_per_address=1))
            item["screen"] = screen
            print(json.dumps(screen, indent=2), flush=True)
            if screen["score"] < args.target_score:
                full_out = args.output / name / "full-submission"
                write_candidate(full_out, arrays, family)
                item["full"] = result_from_verified(verify(full_out, shots_per_address=args.promote_shots))
                print(f"=== {name} promoted to {args.promote_shots}-shot verification ===", flush=True)
                print(json.dumps(item["full"], indent=2), flush=True)
            else:
                item["decision"] = "not promoted: screen did not beat target"
        except Exception as exc:  # one failed builder must not abort the independent hypotheses
            item["error"] = str(exc)
            item["traceback"] = traceback.format_exc()
            print(f"=== {name} failed: {exc} ===", flush=True)
        save_report(args.output / "results.json", report)

    save_report(args.output / "results.json", report)
    print("=== exact loader sweep complete ===", flush=True)


if __name__ == "__main__":
    main()
