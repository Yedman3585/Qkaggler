"""Build and officially screen one external exact-word ANGLE loader primitive.

The supplied module must expose::

    build_family(words: numpy.ndarray, brot: int, **kwargs) -> list[kickmix.Circuit]

``words`` are already in signed Givens gauge and are otherwise the immutable
milestone table.  A primitive cannot silently change chemistry: this runner
writes the same angle_words and tree_edges into the candidate submission, then
lets the official verifier recover and check the words from its circuits.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import traceback
from pathlib import Path

import numpy as np

# External primitives commonly import sibling helpers from optimizer/.
OPTIMIZER = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(OPTIMIZER))

from dfthcsos.example_submission.angle_k_reference_circuit import write_kmx_family
from dfthcsos.verify import verify


BASELINE_SCORE = 253_286_626.95667428
KEYS = ("U", "W", "H2_I", "H1_I", "Hsym_lower")


def load_module(path: Path):
    spec = importlib.util.spec_from_file_location("external_loader_primitive", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load module from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    build_family = getattr(module, "build_family", None)
    if not callable(build_family):
        raise TypeError(f"{path} must export callable build_family(words, brot, **kwargs)")
    return build_family


def result(verified: dict) -> dict:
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


def write_submission(out: Path, arrays: dict[str, np.ndarray], family) -> None:
    out.mkdir(parents=True, exist_ok=False)
    np.savez(out / "submission.npz", **arrays)
    write_kmx_family(family, out, format="kmb")


def save(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("input", type=Path, help="signed-gauge factorisation with exact angle_words")
    ap.add_argument("output", type=Path)
    ap.add_argument("--builder-module", type=Path, required=True)
    ap.add_argument("--builder-args-file", type=Path, required=True)
    ap.add_argument("--control-dir", type=Path, required=True)
    ap.add_argument("--target-score", type=float, default=BASELINE_SCORE)
    ap.add_argument("--promote-shots", type=int, default=64)
    args = ap.parse_args()

    kwargs = json.loads(args.builder_args_file.read_text())
    if not isinstance(kwargs, dict):
        raise TypeError("builder argument JSON must be an object")
    with np.load(args.input, allow_pickle=False) as z:
        arrays = {key: np.array(z[key]) for key in KEYS}
        words = np.asarray(z["angle_words"], dtype=np.int64)
        arrays["angle_words"] = words
        arrays["tree_edges"] = np.asarray(z["tree_edges"], dtype=np.int64)
        brot = int(z["brot"])
    if np.any(((words >> (brot - 1)) ^ (words >> (brot - 2))) & 1):
        raise ValueError("input words are not in signed gauge")

    args.output.mkdir(parents=True, exist_ok=False)
    report: dict = {
        "input": str(args.input), "builder_module": str(args.builder_module),
        "builder_args": kwargs, "brot": brot, "rows": int(len(words)),
        "target_score": args.target_score,
    }
    try:
        report["reference_control"] = result(verify(args.control_dir, shots_per_address=1))
        print("=== reference control passed ===", flush=True)
        print(json.dumps(report["reference_control"], indent=2), flush=True)
        build_family = load_module(args.builder_module)
        family = build_family(words, brot=brot, **kwargs)
        screen_dir = args.output / "screen-submission"
        write_submission(screen_dir, arrays, family)
        report["screen"] = result(verify(screen_dir, shots_per_address=1))
        print("=== primitive 1-shot screen ===", flush=True)
        print(json.dumps(report["screen"], indent=2), flush=True)
        if report["screen"]["score"] < args.target_score:
            full_dir = args.output / "full-submission"
            write_submission(full_dir, arrays, family)
            report["full"] = result(verify(full_dir, shots_per_address=args.promote_shots))
            print(f"=== primitive promoted to {args.promote_shots} shots ===", flush=True)
            print(json.dumps(report["full"], indent=2), flush=True)
        else:
            report["decision"] = "not promoted: screen did not beat target"
    except Exception as exc:
        report["error"] = str(exc)
        report["traceback"] = traceback.format_exc()
        print(f"=== primitive failed: {exc} ===", flush=True)
        save(args.output / "result.json", report)
        raise
    save(args.output / "result.json", report)
    print("=== primitive screen complete ===", flush=True)


if __name__ == "__main__":
    main()
