"""Recolour clean scratch lifetimes and schedule independent operations in invsqrt."""
import argparse
from collections import defaultdict
import hashlib
import heapq
import json
import os
from pathlib import Path
import random
import re
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / p) for p in ("optimizer/experiments", "kickmix", "verifiers")]
from invsqrt_branch_census import make_circuit, split_kmx

Q = re.compile(r"\bq(\d+)\b")
BIT = re.compile(r"\bb\d+\b")
CONTROL = {"PUSH_CONDITION", "POP_CONDITION", "BIT_INVERT"}
SUPPORTED = CONTROL | {"X", "CX", "CCX", "SWAP", "CSWAP", "Z", "CZ", "CCZ", "NEG", "Z_POW", "HMR"}


def analyse(headers, ops):
    pins = {int(q) for line in headers for q in Q.findall(line)}
    epochs = defaultdict(int)
    first, release, wires, blocks = {}, {}, [], []
    depth = start = 0
    for i, line in enumerate(ops):
        op = line.split()[0]
        if op not in SUPPORTED:
            raise ValueError(f"Unknown gate {op}")
        physical = [int(q) for q in Q.findall(line)]
        ids = [(q, epochs[q]) for q in physical]
        wires.append(ids)
        for key in ids:
            if key[0] not in pins:
                first.setdefault(key, i)
        if op == "HMR" and not depth and " if " not in line and physical[0] not in pins:
            release[i] = ids[0]
            epochs[physical[0]] += 1
        if op in CONTROL:
            blocks.extend([(start, i), (i, i + 1)])
            start = i + 1
            depth += int(op == "PUSH_CONDITION") - int(op == "POP_CONDITION")
    blocks.append((start, len(ops)))
    pred = [set() for _ in ops]
    succ = [[] for _ in ops]
    for start, end in blocks:
        previous = {}
        for i in range(start, end):
            resources = [*wires[i], *BIT.findall(ops[i])]
            if ops[i].startswith("HMR "):
                resources.append("measurement-order")
            for key in resources:
                if key in previous and previous[key] != i:
                    pred[i].add(previous[key])
                previous[key] = i
            for j in pred[i]:
                succ[j].append(i)
    births = [0] * len(ops)
    for i in first.values():
        births[i] += 1
    return pins, wires, release, blocks, pred, succ, births


def compile_order(ops, model, seed):
    pins, wires, release, blocks, pred, succ, births = model
    rng = random.Random(seed)
    remaining = [len(p) for p in pred]
    order = []
    if seed == 0:
        order = range(len(ops))
    else:
        # Small windows preserve arithmetic locality; wider ones explore more
        # simultaneous lifetimes. Seed zero keeps the control schedule.
        window = (8, 32, 128, 512, len(ops))[seed % 5]
        for start, end in blocks:
            queue = []
            def enqueue(i):
                heapq.heappush(queue, ((i-start) // window, births[i] - int(i in release), rng.random(), i))
            for i in range(start, end):
                if remaining[i] == 0:
                    enqueue(i)
            while queue:
                i = heapq.heappop(queue)[-1]
                order.append(i)
                for j in succ[i]:
                    remaining[j] -= 1
                    if remaining[j] == 0:
                        enqueue(j)
    if len(order) != len(ops):
        raise RuntimeError("Incomplete schedule")
    assigned, free, rendered = {}, [], []
    next_id = 0
    for i in order:
        mapping = {}
        for key in wires[i]:
            q = key[0]
            if q in pins:
                mapping[q] = q
                continue
            if key not in assigned:
                if free:
                    assigned[key] = heapq.heappop(free)
                else:
                    while next_id in pins:
                        next_id += 1
                    assigned[key] = next_id
                    next_id += 1
            mapping[q] = assigned[key]
        rendered.append(Q.sub(lambda m: f"q{mapping[int(m[1])]}", ops[i]))
        if i in release:
            heapq.heappush(free, assigned.pop(release[i]))
    return max(next_id, max(pins, default=-1) + 1), rendered


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--circuit", type=Path, default=ROOT / "data/external/imports/public-33.40294-fffb91fe/invsqrt.kmb")
    ap.add_argument("--seeds", type=int, default=256)
    ap.add_argument("--hours", type=float, default=6)
    args = ap.parse_args()
    if args.hours <= 0 or args.seeds < 1:
        ap.error("positive hours and seeds required")
    deadline = time.monotonic() + 3600 * args.hours
    headers, ops = split_kmx(args.circuit)
    model = analyse(headers, ops)
    width = int(make_circuit(headers, ops).num_qubits)
    out = ROOT / "runs" / f"width-{time.strftime('%Y%m%d-%H%M%S')}-{os.getpid()}"
    out.mkdir(parents=True)
    print(out, flush=True)
    (out / "source.json").write_text(json.dumps(dict(sha256=hashlib.sha256(args.circuit.read_bytes()).hexdigest(), width=width, seeds=args.seeds, hours=args.hours)))
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(str(ROOT / p) for p in ("kickmix", "verifiers")))
    best = width
    with (out / "results.jsonl").open("x", buffering=1) as log:
        for seed in range(args.seeds):
            if time.monotonic() >= deadline:
                break
            q, rewritten = compile_order(ops, model, seed)
            print(json.dumps(dict(seed=seed, width=q)), file=log)
            if seed % 16 == 0:
                print(f"seed {seed}, width {q}, passing best {best}", flush=True)
            if q >= best:
                continue
            path = out / f"s{seed}.kmb"
            circuit = make_circuit(headers, rewritten)
            if circuit.num_qubits != q:
                raise RuntimeError("Width mismatch")
            circuit.to_file(path, format="kmb")
            for label, flags in (("fast", ["--max-x", "16384"]), ("default", []), ("s1", ["--salt", "s1"]), ("s2", ["--salt", "s2"])):
                try:
                    result = subprocess.run([sys.executable, str(ROOT/"verifiers/invsqrt/verify_submission_invsqrt.py"), str(path), "--max-workers", "1", *flags], env=env, capture_output=True, text=True, timeout=max(.01, deadline-time.monotonic()))
                except subprocess.TimeoutExpired:
                    print(f"Time budget reached during {path.name} {label}", flush=True)
                    return
                (out / f"s{seed}-{label}.log").write_text(result.stdout + result.stderr)
                receipt = json.loads(result.stdout)
                if receipt["status"] == "FAIL":
                    break
                if result.returncode or receipt["status"] != "PASS":
                    raise RuntimeError(f"Unexpected verifier result for {label}")
            else:
                best = q
                print(f"Passed three full salts at width {q}: {path}", flush=True)


if __name__ == "__main__":
    main()
