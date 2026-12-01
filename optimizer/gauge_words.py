"""Convert an existing angle-word table to signed Givens gauge without re-quantising it.

Every decoded vector may change only by a global sign.  The script proves that
property numerically and compares the official DFTHC word metrics before it
writes the transformed factorisation.  It is intended for circuit builders
that require the signed-gauge top-bit invariant.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import encode
import onebody
from dfthcsos.verify import evaluate_words, load_inputs


def plain_metrics(metrics: dict) -> dict[str, float]:
    keys = ("error_1", "error_2", "Lambda", "E_gap", "lambda_eff")
    return {key: float(metrics[key]) for key in keys}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("input", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--brot", type=int, required=True)
    ap.add_argument("--report", type=Path)
    args = ap.parse_args()

    with np.load(args.input, allow_pickle=False) as z:
        if "angle_words" not in z.files or "tree_edges" not in z.files:
            raise ValueError("input must carry angle_words and tree_edges")
        arrays = {key: np.array(z[key]) for key in z.files}
    words = np.asarray(arrays["angle_words"], dtype=np.int64)
    edges = np.asarray(arrays["tree_edges"], dtype=np.int64)
    limit = 1 << args.brot
    if np.any(words < 0) or np.any(words >= limit):
        raise ValueError(f"angle_words are not {args.brot}-bit unsigned integers")

    gauged = onebody.signed_gauge(words, edges, args.brot)
    before_vectors = encode.decode(words, edges, args.brot)
    after_vectors = encode.decode(gauged, edges, args.brot)
    minimum_overlap = float(np.min(np.abs(np.sum(before_vectors * after_vectors, axis=1))))
    if minimum_overlap < 1.0 - 1e-12:
        raise AssertionError(f"gauge changed a vector beyond sign: minimum |overlap|={minimum_overlap:.16g}")
    if np.any(((gauged >> (args.brot - 1)) ^ (gauged >> (args.brot - 2))) & 1):
        raise AssertionError("signed-gauge top-bit invariant was not established")

    inputs = load_inputs(args.input)
    before = plain_metrics(evaluate_words(inputs, words, edges, args.brot))
    after = plain_metrics(evaluate_words(inputs, gauged, edges, args.brot))
    delta = {key: after[key] - before[key] for key in before}
    if max(abs(value) for value in delta.values()) > 1e-10:
        raise AssertionError(f"official metrics changed after gauge conversion: {delta}")

    arrays["angle_words"] = gauged
    arrays["brot"] = np.asarray(args.brot, dtype=np.int64)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.output, **arrays)
    report = {
        "input": str(args.input),
        "output": str(args.output),
        "brot": args.brot,
        "rows": int(len(words)),
        "minimum_absolute_overlap": minimum_overlap,
        "before": before,
        "after": after,
        "delta": delta,
    }
    print(json.dumps(report, indent=1))
    if args.report:
        args.report.write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main()
