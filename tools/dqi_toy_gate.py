"""Exact small-field gate for clean-slate DQI schedule hypotheses.

The first implemented hypothesis is an in-place EEA schedule with fewer or
more synchronized iterations. Each toy circuit is emitted and checked with
the repository's official DQI verifier at matching toy parameters.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "verifiers"))
sys.path.insert(0, str(ROOT / "kickmix"))

import kickmix as km  # noqa: E402
from dqi import dqi_reference_circuit as reference  # noqa: E402


def build(path: Path, m: int, n: int, degree: int, n_iters: int,
          *, compact_counters: bool = False,
          compact_halting: bool = False, tower42: bool = False,
          tower42_shared: bool = False, shared_quotient: bool = False) -> dict:
    builder = km.CircuitBuilder()
    syndromes = [
        builder.create_quantum_register(degree, name=f"S{i}") for i in range(n)
    ]
    error_mbuc = [
        builder.create_classical_register(degree, name=f"E{j}") for j in range(m)
    ]
    decoder = reference.ProosAndZalkaDecoder(
        n, km.GF2Field(degree), compact_counters=compact_counters,
        compact_halting=compact_halting,
        tower42=tower42,
        tower42_shared=tower42_shared,
        shared_quotient=shared_quotient,
    )
    decoder.build_syndrome_decoding_mbuc(
        builder,
        syndromes=syndromes,
        error_mbuc=error_mbuc,
        n_iters=n_iters,
    )
    circuit = builder.finish_circuit()
    circuit.to_file(str(path), format="kmb")
    stats = circuit.operation_statistics()
    return {
        "path": str(path),
        "m": m,
        "n": n,
        "degree": degree,
        "n_iters": n_iters,
        "compact_counters": compact_counters,
        "tower42": tower42,
        "tower42_shared": tower42_shared,
        "shared_quotient": shared_quotient,
        "counter_bits": (n + 3).bit_length() if compact_counters else (n + 3).bit_length() + 1,
        "halting_bits": n.bit_length() if compact_halting else n_iters.bit_length(),
        "toffoli_static": stats.num_toffoli_like,
        "num_qubits": circuit.num_qubits,
        "reaction_depth": circuit.reaction_depth(),
        "num_ops": len(circuit),
    }


def verify(path: Path, m: int, n: int, degree: int) -> dict:
    verifier = ROOT / "verifiers" / "dqi" / "verify_submission_dqi.py"
    env = __import__("os").environ.copy()
    env["PYTHONPATH"] = f"{ROOT / 'kickmix'}:{ROOT / 'verifiers'}"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    command = [
        sys.executable,
        str(verifier),
        str(path),
        "--m",
        str(m),
        "--n",
        str(n),
        "--degree",
        str(degree),
        "--num-shots",
        "256",
        "--batch-size",
        "16",
        "--max-workers",
        "1",
        "--seed",
        "7",
        "--log2-delta",
        "0",
    ]
    proc = subprocess.run(command, capture_output=True, text=True, env=env, cwd=ROOT)
    text = proc.stdout.strip()
    try:
        result = json.loads(text[text.index("{") : text.rindex("}") + 1])
    except (ValueError, json.JSONDecodeError):
        result = {"status": "ERROR", "stdout_tail": text[-2000:], "stderr_tail": proc.stderr[-2000:]}
    result["returncode"] = proc.returncode
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--degrees", default="4,5", help="Toy field degrees.")
    ap.add_argument("--shorten", default="0,2,4", help="EEA iterations removed.")
    ap.add_argument("--full", action="store_true",
                    help="Use the full competition parameters m=4095,n=70,degree=12.")
    ap.add_argument("--no-verify", action="store_true",
                    help="Emit circuits and metrics without invoking the toy verifier.")
    ap.add_argument("--compact-counters", action="store_true",
                    help="Use the compact EEA counter allocation hypothesis.")
    ap.add_argument("--compact-halting", action="store_true",
                    help="Use the compact halting-counter allocation hypothesis.")
    ap.add_argument("--tower42", action="store_true", help="Use experimental controlled GF(2^12) multiplier in EEA.")
    ap.add_argument("--tower42-shared", action="store_true", help="Use shared-control GF(2^12) EEA multiplier.")
    ap.add_argument("--shared-quotient", action="store_true", help="Experimental inverse plus shared-control quotient accumulation.")
    ap.add_argument("--m", type=int, help="Custom codeword length; requires --n and --degree.")
    ap.add_argument("--n", type=int, help="Custom syndrome count; requires --m and --degree.")
    ap.add_argument("--degree", type=int, help="Custom field degree; requires --m and --n.")
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    custom = (args.m, args.n, args.degree)
    if any(x is not None for x in custom) and (args.full or any(x is None for x in custom)):
        ap.error("--m, --n, --degree must be given together and without --full")
    cases = [custom] if args.m is not None else [(4095, 70, 12)] if args.full else [
        ((1 << degree) - 1, degree + 2, degree)
        for degree in (int(x) for x in args.degrees.split(",") if x.strip())
    ]
    for m, n, degree in cases:
        default = reference.default_n_iters(n)
        for removed in (int(x) for x in args.shorten.split(",") if x.strip()):
            n_iters = default - removed
            suffix = "-compact" if args.compact_counters else ""
            if args.compact_halting:
                suffix += "-halt"
            if args.tower42:
                suffix += "-tower42"
            if args.tower42_shared:
                suffix += "-tower42shared"
            if args.shared_quotient:
                suffix += "-quotientshared"
            path = args.out / f"toy-gf{degree}-minus{removed}{suffix}.kmb"
            row = build(
                path, m, n, degree, n_iters,
                compact_counters=args.compact_counters,
                compact_halting=args.compact_halting,
                tower42=args.tower42,
                tower42_shared=args.tower42_shared,
                shared_quotient=args.shared_quotient,
            )
            row["removed_iters"] = removed
            (args.out / f"metrics-minus{removed}.json").write_text(
                json.dumps(row, indent=2) + "\n"
            )
            print(
                f"built GF(2^{degree}) iters={n_iters} "
                f"T={row['toffoli_static']} Q={row['num_qubits']}",
                flush=True,
            )
            row["verifier"] = (
                {"status": "SKIPPED"} if args.no_verify else verify(path, m, n, degree)
            )
            rows.append(row)
            print(
                f"GF(2^{degree}) m={m} n={n} iters={n_iters} "
                f"T={row['toffoli_static']} Q={row['num_qubits']} "
                f"status={row['verifier'].get('status')}",
                flush=True,
            )
    report = {
        "hypothesis": "shortened-synchronized-eea",
        "compact_counters": args.compact_counters,
        "compact_halting": args.compact_halting,
        "tower42": args.tower42,
        "tower42_shared": args.tower42_shared,
        "shared_quotient": args.shared_quotient,
        "rows": rows,
    }
    (args.out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"wrote {args.out / 'report.json'}")


if __name__ == "__main__":
    main()
