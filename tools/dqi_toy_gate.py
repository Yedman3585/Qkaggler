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


def build(path: Path, m: int, n: int, degree: int, n_iters: int) -> dict:
    builder = km.CircuitBuilder()
    syndromes = [
        builder.create_quantum_register(degree, name=f"S{i}") for i in range(n)
    ]
    error_mbuc = [
        builder.create_classical_register(degree, name=f"E{j}") for j in range(m)
    ]
    decoder = reference.ProosAndZalkaDecoder(n, km.GF2Field(degree))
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
        "toffoli_static": stats.num_toffoli_like,
        "num_qubits": circuit.num_qubits,
        "reaction_depth": circuit.reaction_depth(),
        "num_ops": len(circuit),
    }


def verify(path: Path, m: int, n: int, degree: int) -> dict:
    verifier = ROOT / "verifiers" / "dqi" / "verify_submission_dqi.py"
    env = dict(
        **__import__("os").environ,
        PYTHONPATH=f"{ROOT / 'kickmix'}:{ROOT / 'verifiers'}",
        PYTHONDONTWRITEBYTECODE="1",
    )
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
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for degree in (int(x) for x in args.degrees.split(",") if x.strip()):
        # Keep the toy instances small but retain the same l=n//2 decoder shape.
        n = degree + 2
        m = (1 << degree) - 1
        default = reference.default_n_iters(n)
        for removed in (int(x) for x in args.shorten.split(",") if x.strip()):
            n_iters = default - removed
            path = args.out / f"toy-gf{degree}-minus{removed}.kmb"
            row = build(path, m, n, degree, n_iters)
            row["removed_iters"] = removed
            row["verifier"] = verify(path, m, n, degree)
            rows.append(row)
            print(
                f"GF(2^{degree}) m={m} n={n} iters={n_iters} "
                f"T={row['toffoli_static']} Q={row['num_qubits']} "
                f"status={row['verifier'].get('status')}",
                flush=True,
            )
    report = {"hypothesis": "shortened-synchronized-eea", "rows": rows}
    (args.out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"wrote {args.out / 'report.json'}")


if __name__ == "__main__":
    main()
