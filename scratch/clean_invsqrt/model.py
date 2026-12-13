"""Track A (invsqrt phase oracle): ledger of live wires and Toffoli-class gates, stage by stage.

A design is a list of forward Steps.  The circuit is: forward steps -> rotation block -> mirror (the forward list run
backwards).  The mirror returns every scratch wire to |0>, so the profile below already includes the uncompute.

Wire accounting
* `persist` wires live across steps (the 22 x wires, flags, registers).  Step.d_persist is the net change.
* `temps` live only inside one step (carries, AND trees, compare bits).
* Peak inside a step = max(persist before, persist after) + temps.  The mirror has the same peaks.

Gate accounting (verifier `verify_submission_invsqrt.py`)
* Tof = CCX/CCZ/CSWAP per shot.  Each step has a forward and a mirror (reverse) cost.
* Rotation angles in turns: multiples of 1/4 are Clifford (free), odd multiples of 1/8 cost 1 T, the rest cost
  0.56 log2(1/eps) + 5.3 T with eps = pi * margin / n_rot (margin = min_x(tol - |err|) in turns).
* C = Tof + T/4, score = Q * C.

Primitive costs (all assumptions are explicit here, so a design can be re-priced by editing one place)
* AND of t bits into a new wire: t-1 Toffoli with t-2 temps; the tree is erased by measurement (HMR + CZ fix-ups,
  0 Toffoli).  Each temp we cannot afford costs +1 Toffoli (pairwise recompute).
* In-place add/sub of an n-bit register: n Toffoli forward with 2 live carries (old carry dropped by HMR, its CZ
  fix-up paid when the mirror recomputes the same carry).  Calibrated on the frontier: MAIN rows cost one Toffoli
  per divisor bit, reverse/forward = 724/613 = 1.18.
* Compare (flag <- [a > b]): n Toffoli forward, 2 temps, same mirror rule.
* Controlled add of a register with n_var non-constant bits over n positions: n (carry chain) + n_var (ANDs).
* CSWAP: 1 Toffoli-class gate each.
"""
from __future__ import annotations

import dataclasses
import math

REF_INV = 2_076_774.23
FRONTIER = dict(Q=36, tof=1433.25, C=1670.2, score=60127.79, overall=33.632)
REV_FACTOR = 724.0 / 613.0          # frontier mirror / forward Toffoli ratio
GATES = {                           # (max Q, max C) for the target overall with the other tracks fixed
    "35.0": dict(w=10, Q=32, C=1667.0, score=53349.0),
    "36.0": dict(w=8, Q=30, C=1634.0, score=49026.0),
}


@dataclasses.dataclass
class Step:
    name: str
    stage: str
    tof_fwd: float
    tof_rev: float | None = None     # None -> REV_FACTOR * tof_fwd
    d_persist: int = 0
    temps: int = 0
    rotations: tuple = ()            # angles in turns, applied once (forward only)
    note: str = ""

    @property
    def rev(self) -> float:
        return REV_FACTOR * self.tof_fwd if self.tof_rev is None else self.tof_rev


# ---------------------------------------------------------------------------------------------------- primitives
def and_tree(t: int, temps_avail: int) -> tuple[int, int]:
    """(Toffoli, temps) for the AND of t bits into one new wire, within temps_avail scratch wires."""
    if t <= 1:
        return 0, 0
    need = t - 2
    use = min(need, max(temps_avail, 0))
    return (t - 1) + (need - use), use


def add_inplace(n: int) -> float:
    return float(n)


def compare(n: int) -> float:
    return float(n)


def ctrl_add(n: int, n_var: int) -> float:
    return float(n + n_var)


# ---------------------------------------------------------------------------------------------------- rotations
def rot_class(turns: float) -> str:
    f = turns % 1.0
    q = f * 8.0
    if abs(q - round(q)) < 1e-12:
        return "clifford" if int(round(q)) % 2 == 0 else "t"
    return "rotation"


def rotation_cost(angles, margin_turns: float) -> dict:
    n_t = sum(1 for a in angles if rot_class(a) == "t")
    n_rot = sum(1 for a in angles if rot_class(a) == "rotation")
    if n_rot == 0:
        return dict(n_rot=0, n_t=n_t, eps=None, t_per_rot=0.0, T=float(n_t), tof_eq=n_t / 4.0)
    if margin_turns <= 0:
        return dict(n_rot=n_rot, n_t=n_t, eps=0.0, t_per_rot=math.inf, T=math.inf, tof_eq=math.inf)
    eps = math.pi * margin_turns / n_rot
    tpr = 0.56 * math.log2(1.0 / eps) + 5.3
    T = n_t + n_rot * tpr
    return dict(n_rot=n_rot, n_t=n_t, eps=eps, t_per_rot=tpr, T=T, tof_eq=T / 4.0)


# ---------------------------------------------------------------------------------------------------- ledger
class Ledger:
    def __init__(self, name: str, base: int = 22):
        self.name = name
        self.base = base
        self.steps: list[Step] = []
        self.rot_temps = 0

    def add(self, *steps: Step) -> None:
        self.steps.extend(steps)

    def profile(self) -> list[dict]:
        """Forward rows, then the rotation block, then the mirror rows (same peaks, reverse costs)."""
        rows, live = [], self.base
        for s in self.steps:
            after = live + s.d_persist
            rows.append(dict(phase="fwd", stage=s.stage, name=s.name, before=live, after=after,
                             peak=max(live, after) + s.temps, tof=s.tof_fwd, note=s.note))
            live = after
        rows.append(dict(phase="rot", stage="ROT", name="rotations", before=live, after=live,
                         peak=live + self.rot_temps, tof=0.0, note=""))
        for s in reversed(self.steps):
            before = live
            live = live - s.d_persist
            rows.append(dict(phase="rev", stage=s.stage, name=s.name, before=before, after=live,
                             peak=max(before, live) + s.temps, tof=s.rev, note=""))
        assert live == self.base, "mirror does not return to the x register"
        return rows

    def summary(self, margin_turns: float) -> dict:
        rows = self.profile()
        peak = max(r["peak"] for r in rows)
        where = [r for r in rows if r["peak"] == peak]
        tof = sum(r["tof"] for r in rows)
        angles = [a for s in self.steps for a in s.rotations]
        rc = rotation_cost(angles, margin_turns)
        C = tof + rc["tof_eq"]
        score = peak * C
        overall = FRONTIER["overall"] * (FRONTIER["score"] / score) ** (1.0 / 3.0) if math.isfinite(score) else 0.0
        by_stage: dict[str, list[float]] = {}
        for r in rows:
            v = by_stage.setdefault(r["stage"], [0.0, 0.0, 0])
            v[0 if r["phase"] != "rev" else 1] += r["tof"]
            v[2] = max(v[2], r["peak"])
        return dict(rows=rows, Q=peak, w=peak - 22, peak_at=where, tof=tof, rot=rc, C=C, score=score,
                    overall=overall, by_stage=by_stage)


def gate_verdict(Q: int, C: float) -> str:
    out = []
    for tag, g in GATES.items():
        ok_q, ok_c = Q <= g["Q"], C <= g["C"]
        out.append(f"{tag}: Q {Q} {'<=' if ok_q else '>'} {g['Q']}, C {C:,.1f} {'<=' if ok_c else '>'} {g['C']:,.0f}"
                   f" -> {'PASS' if ok_q and ok_c else 'FAIL'}")
    return "; ".join(out)


def print_profile(summary: dict, title: str) -> None:
    print(f"\n=== {title} ===")
    print(f"{'phase':5} {'stage':8} {'step':34} {'live in':>7} {'out':>4} {'peak':>5} {'Tof':>8}  note")
    for r in summary["rows"]:
        print(f"{r['phase']:5} {r['stage']:8} {r['name'][:34]:34} {r['before']:7d} {r['after']:4d} {r['peak']:5d} "
              f"{r['tof']:8.1f}  {r['note']}")
    print(f"peak Q = {summary['Q']} (w = {summary['w']}) at: "
          + ", ".join(sorted({f'{r['phase']}:{r['stage']}' for r in summary['peak_at']})))
    print("Toffoli by stage (fwd / rev / peak):")
    for st, (f, rv, pk) in summary["by_stage"].items():
        print(f"  {st:8} {f:8.1f} {rv:8.1f}   peak {pk}")
    rc = summary["rot"]
    print(f"rotations: {rc['n_rot']} arbitrary + {rc['n_t']} T; eps = {rc['eps']}; T/rot = {rc['t_per_rot']:.2f}; "
          f"Toffoli-eq {rc['tof_eq']:.1f}")
    print(f"Tof {summary['tof']:.1f}  C {summary['C']:.1f}  score {summary['score']:,.0f}  "
          f"overall(other tracks fixed) {summary['overall']:.3f}")
