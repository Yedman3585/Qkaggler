#!/usr/bin/env python3
"""Compile one signed-gauge DFTHC batch with the shared-product tensor primitive.

This is a cheap gate before a whole-family compile.  It measures whether the
existing GF(2) decomposition can exploit sharing *between* output bits on a
specific batch.  It does not claim word equivalence or an official score; the
full family and verifier remain mandatory for any static winner.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from dfthcsos.scoreinfra.circuits import circuit_costs

import tensorqrom
from fourqrom import batch_deltas


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--batch", type=int, required=True)
    parser.add_argument("--brot", type=int, default=7)
    parser.add_argument("--lowbits", type=int, default=4)
    parser.add_argument("--trials", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()

    with np.load(args.input, allow_pickle=False) as loaded:
        words = np.asarray(loaded["angle_words"], dtype=np.int64)
    if np.any(((words >> (args.brot - 1)) ^ (words >> (args.brot - 2))) & 1):
        raise ValueError("input words are not in signed gauge")
    deltas = list(batch_deltas(words, 5))
    if not 0 <= args.batch < len(deltas):
        raise ValueError(f"batch must be in [0, {len(deltas) - 1}]")
    delta = deltas[args.batch]
    n_sel = max(1, (len(words) - 1).bit_length())
    _, sizes = tensorqrom.coded_layout([], delta.shape[1], args.brot)
    terms, grouped = tensorqrom._one((delta, n_sel, args.brot, args.lowbits, sizes,
                                      args.trials, args.seed + args.batch, None))
    circuit = (tensorqrom.build_circuit(delta, terms, n_sel, args.brot, args.lowbits,
                                        groups=tensorqrom.low_groups(args.lowbits), scratch=True)
               if grouped else tensorqrom.build_circuit(delta, terms, n_sel, args.brot, args.lowbits))
    costs = circuit_costs([circuit])[0]
    result = {
        "input": str(args.input),
        "batch": args.batch,
        "rows": int(len(words)),
        "lowbits": args.lowbits,
        "trials": args.trials,
        "grouped_low_cache": bool(grouped),
        "terms": len(terms),
        "static_toffoli": int(costs["max_magic"]),
        "qubits": int(costs["num_qubits"]),
        "reaction_depth": int(costs["reaction_depth"]),
    }
    print(json.dumps(result, indent=2), flush=True)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
