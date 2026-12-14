"""Sample forward-EEA register occupancy and affine rank on small instances.

Diagnostic circuits expose internal registers and are not valid submissions.
Sampled zeros and low rank do not establish a reversible compression.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "kickmix"), str(ROOT / "verifiers")]
import kickmix as km
from dqi import dqi_reference_circuit as ref
from dqi import verify_submission_dqi as verifier


def prefix(n, degree, steps):
    b = km.CircuitBuilder()
    syn = [b.create_quantum_register(degree, name=f"S{i}") for i in range(n)]
    m = n + 3
    a = [b.create_quantum_register(degree, name=f"A{i}") if i < 3 else syn[i-3] for i in range(m)]
    bb = [b.create_quantum_register(degree, name=f"B{i}") for i in range(m)]
    width = m.bit_length()
    nA, nB, na, nb, nq = [b.alloc_qubits(width) for _ in range(5)]
    flag = b.alloc_qubits(1)[0]
    counter = b.alloc_qubits(2)
    halt = b.alloc_qubits(n.bit_length())
    decoder = ref.ProosAndZalkaDecoder(n, km.GF2Field(degree), compact_counters=True, compact_halting=True)
    b.x(km.array([a[0][0], bb[-1][0], na[0], flag]))
    b.gf2_iadd(n, target=nA)
    b.gf2_iadd(n + 1, target=nB)
    decoder._initial_shift_loop(b, a, nA, is_adjoint=False)
    decoder._synchronized_eea(b, a, bb, nA, nB, na, nb, nq, flag, counter, halt, n_iters=steps, is_adjoint=False)
    return b.finish_circuit()


def gf2_rank(data):
    x = data.copy().astype(np.uint8)
    rank = 0
    for col in range(x.shape[1]):
        candidates = np.flatnonzero(x[rank:, col])
        if not len(candidates): continue
        pivot = rank + int(candidates[0])
        x[[rank, pivot]] = x[[pivot, rank]]
        for row in range(rank + 1, len(x)):
            if x[row, col]: x[row] ^= x[rank]
        rank += 1
        if rank == len(x): break
    return rank


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--degree", type=int, default=4)
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--m", type=int, default=15)
    ap.add_argument("--shots", type=int, default=512)
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--steps", default="0,6,12,18,24,30")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if not (2 <= args.n < args.m <= (1 << args.degree) - 1) or args.shots < 8:
        ap.error("invalid field dimensions or fewer than 8 shots")
    total = ref.default_n_iters(args.n)
    steps = [int(x) for x in args.steps.split(",")]
    if any(x < 0 or x > total for x in steps): ap.error("steps must lie between zero and the default iteration count")
    spec = verifier.ProblemSpecDQI(m=args.m, n=args.n, degree=args.degree,
                                  r=verifier.default_num_accepted_values(args.degree), num_shots=args.shots)
    tables = verifier.FieldTables(km.GF2Field(args.degree))
    syndromes, _, _ = verifier.sample_shots(spec, tables, np.random.default_rng(args.seed), args.shots)
    rows = []
    for count in steps:
        c = prefix(args.n, args.degree, count)
        sim = km.Simulator(batch_size=args.shots, seed=args.seed)
        sim.use_same_registers_as(c)
        for i in range(args.n):
            for shot, value in enumerate(syndromes[:, i]): sim.write_within_shot(f"S{i}", shot, int(value))
        sim.do(c)
        vals = np.empty((args.shots, 2 * (args.n+3)), dtype=np.int64)
        names = [f"A{i}" if i < 3 else f"S{i-3}" for i in range(args.n+3)] + [f"B{i}" for i in range(args.n+3)]
        for idx, name in enumerate(names):
            for shot in range(args.shots): vals[shot, idx] = sim.read_within_shot(name, shot, out=int)
        bits = ((vals[:, :, None] >> np.arange(args.degree)) & 1).reshape(args.shots, -1)
        affine = np.column_stack([np.ones(args.shots, dtype=np.uint8), bits])
        split = args.shots // 2
        words_per_array = args.n + 3
        counts_a = np.count_nonzero(vals[:, :words_per_array], axis=1)
        counts_b = np.count_nonzero(vals[:, words_per_array:], axis=1)
        counts_total = counts_a + counts_b
        def spans(values):
            occupied = values != 0
            any_set = occupied.any(axis=1)
            first = occupied.argmax(axis=1)
            last = occupied.shape[1] - 1 - occupied[:, ::-1].argmax(axis=1)
            return np.where(any_set, last - first + 1, 0)
        span_a = spans(vals[:, :words_per_array])
        span_b = spans(vals[:, words_per_array:])
        span_total = span_a + span_b
        # Optimistic variable-length encoding: two endpoints per array, even
        # though fixed capacity, empty flags, operations and scratch cost more.
        endpoint_bits = 4 * (words_per_array - 1).bit_length()
        interval_bits = args.degree * span_total + endpoint_bits
        # A set of k occupied slots among m needs at least ceil(log2(C(m,k)))
        # bits to distinguish its positions. This is a per-state ideal lower
        # bound, not a fixed-width reversible circuit or a proven achievable Q.
        def position_bits(k):
            return (math.comb(words_per_array, int(k)) - 1).bit_length()
        ideal_cost = np.array([
            args.degree * int(ka + kb) + position_bits(ka) + position_bits(kb)
            for ka, kb in zip(counts_a, counts_b)
        ])
        row = {"steps": count, "sample_zero_words": [names[i] for i in range(len(names)) if not vals[:, i].any()],
               "affine_rank_train": gf2_rank(affine[:split]), "affine_rank_all": gf2_rank(affine),
               "word_count": len(names), "state_bits": bits.shape[1],
               "nonzero_words_total": {"min": int(counts_total.min()), "median": float(np.median(counts_total)),
                                       "p99": float(np.quantile(counts_total, .99)), "max": int(counts_total.max())},
               "ideal_payload_position_bits": {"median": float(np.median(ideal_cost)), "max": int(ideal_cost.max())},
               "interval_span_words": {"median": float(np.median(span_total)), "p99": float(np.quantile(span_total, .99)), "max": int(span_total.max())},
               "interval_bits_optimistic": {"median": float(np.median(interval_bits)), "max": int(interval_bits.max()), "endpoint_bits": endpoint_bits}}
        rows.append(row)
        print(json.dumps(row), flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"configuration": vars(args) | {"out": str(args.out)}, "rows": rows,
        "caveat": "sampled affine rank is not a proof of invariants, reversible compression or full-size behavior"}, indent=2) + "\n")


if __name__ == "__main__": main()
