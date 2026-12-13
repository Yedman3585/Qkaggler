"""Clean-slate DQI architecture budget sweep.

This is a model-level hypothesis filter. It does not reuse a submitted KMB and
does not claim an official score. Each row describes an architectural budget:
how much extractor/converter/return work a new in-place decoder would have to
remove, and how many workspace qubits it would save.

The purpose is to reject impossible plans before writing a full reversible
KMB circuit. A row becomes a real candidate only after a separate builder
implements and verifies the proposed schedule.
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import time
from pathlib import Path

BASELINE_OVERALL = 33.63202
REF_DQI = 24_439_463_583_672.93
R_FLOOR = 1.1912604648115832
Q0 = 900

# Mean Toffolis from the tracked frontier receipt.
STAGES = {
    "extractor_forward": 58_659.0,
    "extractor_return": 67_491.0,
    "synthesis_forward": 27_768.0,
    "synthesis_return": 35_339.0,
    "converter_forward": 40_350.0,
    "converter_return": 42_351.0,
    "scan": 44_196.0,
}
T0 = sum(STAGES.values())


def dqi_cost(q: int, t: float, repetition: float = R_FLOOR) -> float:
    return repetition * q * q * t


def overall_for(q: int, t: float) -> float:
    return BASELINE_OVERALL * (dqi_cost(Q0, T0) / dqi_cost(q, t)) ** (1.0 / 3.0)


def candidate(
    q_save: int,
    ext_save: float,
    div_save: float,
    ret_save: float,
    scan_save: float,
    recompute_per_q: float,
) -> dict:
    """Build one explicitly parameterised architecture budget.

    ext_save applies to both extractor directions. div_save is a reduction of
    the combined converter budget. ret_save applies to both synthesis returns.
    The q-recompute penalty makes a qubit reduction pay for itself in T.
    These are hypotheses, not measured reductions.
    """
    extractor = STAGES["extractor_forward"] + STAGES["extractor_return"]
    synthesis = STAGES["synthesis_forward"] + STAGES["synthesis_return"]
    converter = STAGES["converter_forward"] + STAGES["converter_return"]
    scan = STAGES["scan"]
    t = (
        extractor * (1.0 - ext_save)
        + synthesis * (1.0 - ret_save)
        + converter * (1.0 - div_save)
        + scan * (1.0 - scan_save)
        + q_save * recompute_per_q
    )
    q = Q0 - q_save
    cost = dqi_cost(q, t)
    return {
        "q": q,
        "t_mean": t,
        "dqi_cost": cost,
        "overall_proxy": overall_for(q, t),
        "q_saved": q_save,
        "extractor_save": ext_save,
        "converter_save": div_save,
        "return_save": ret_save,
        "scan_save": scan_save,
        "recompute_t_per_q": recompute_per_q,
        "beats_34_proxy": overall_for(q, t) >= 34.0,
        "beats_35_proxy": overall_for(q, t) >= 35.0,
    }


def run(args: argparse.Namespace) -> dict:
    q_saves = [0, 5, 10, 15, 20, 30, 40]
    extractor_saves = [0.00, 0.03, 0.05, 0.08, 0.10, 0.15, 0.20]
    converter_saves = [0.00, 0.03, 0.05, 0.08, 0.10, 0.15, 0.20]
    return_saves = [0.00, 0.03, 0.05, 0.08, 0.10, 0.15]
    scan_saves = [0.00, 0.01, 0.03, 0.05]
    recompute = [0.0, 100.0, 200.0, 400.0, 700.0]

    rows = [
        candidate(*values)
        for values in itertools.product(
            q_saves, extractor_saves, converter_saves, return_saves, scan_saves, recompute
        )
        if values[0] <= Q0 - 840
    ]
    rows.sort(key=lambda row: (-row["overall_proxy"], row["dqi_cost"], row["q"]))

    # Keep a compact Pareto frontier: lowest cost for each Q bucket.
    pareto = []
    best = float("inf")
    for row in sorted(rows, key=lambda x: (x["q"], x["dqi_cost"])):
        if row["dqi_cost"] < best:
            pareto.append(row)
            best = row["dqi_cost"]

    report = {
        "kind": "clean-slate-dqi-budget-sweep",
        "measured_baseline": {
            "overall": BASELINE_OVERALL,
            "q": Q0,
            "mean_toffoli": T0,
            "dqi_cost": dqi_cost(Q0, T0),
            "reference_dqi_cost": REF_DQI,
            "stages": STAGES,
        },
        "rows": len(rows),
        "pareto_rows": pareto[: args.max_pareto],
        "top_rows": rows[: args.top],
        "interpretation": (
            "Proxy budgets only. A row is not a submission until a reversible "
            "builder emits it and the official verifier passes."
        ),
    }
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--json", type=Path, required=True)
    ap.add_argument("--top", type=int, default=50)
    ap.add_argument("--max-pareto", type=int, default=100)
    ap.add_argument("--hours", type=float, default=0.0,
                    help="Metadata only; exhaustive model sweep finishes when its grid is complete.")
    args = ap.parse_args()
    started = time.time()
    report = run(args)
    report["elapsed_seconds"] = time.time() - started
    report["hours_budget"] = args.hours
    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"baseline: Q={Q0} T={T0:.0f} DQI_cost={dqi_cost(Q0, T0):.3e}")
    print(f"rows: {report['rows']}  pareto: {len(report['pareto_rows'])}")
    for row in report["top_rows"][:10]:
        print(
            "Q={q:3d} T={t_mean:9.1f} cost={dqi_cost:10.3e} "
            "overall_proxy={overall_proxy:.4f} "
            "qsave={q_saved:2d} ext={extractor_save:.0%} conv={converter_save:.0%} "
            "ret={return_save:.0%} scan={scan_save:.0%} recomp={recompute_t_per_q:.0f}".format(**row)
        )
    print(f"wrote {args.json}")


if __name__ == "__main__":
    main()
