# invsqrt micro-edits on 064a11bf (V30) — fork INVSQRT, 25.12

Goal: ≥ 0.25 Toffoli-eq saving on 064a11bf at Q 36, exact on all 3,133,452 x.  Result: **no saving found**; every
screen below came back empty.  Data and logs in WSL `~/ds/medal/invm/`.

Baseline (`invsim`, all x): Toffoli 1,388.652115, T-like 5.4996, 33 rotations, margin 44,650,115 units
(eps 2.304e-13), C 1,627.703, score 58,597.31.  f242c802 (V29): Toffoli 1,391.134, T 4.50, margin 41,195,356,
C 1,630.472.

| file | what | result on 064a11bf |
| --- | --- | --- |
| `invsim_oc.cpp` | copy of `tools/invsim.cpp` with `--opcount` (executed shots per op) | per-op weights |
| `kmxops.py` | kmx parser (ops, conditions, read/write sets) | — |
| `tools/analyze_invsqrt.py --confirm` | erase / live / history on all x | 0 / 0 / 591 |
| `samemerge.py` | runs of CCX into one target, rank of the summed product | 9 runs, 0 reducible |
| `clusterdep.py` | linearly dependent products inside a CCX burst (exact, symbolic) | 344 bursts, 0 (f242: 350, 0) |
| `histreuse.py`, `histreuse2.py` | recompute = erased product + affine(wires), incl. recomputes inside fix-ups | 10, every gap 36 wide |
| `mergescreen.py` | fix-up family values in span(other families) + Quad(t) | 0 of 66 (residual rank = number of families at every moment) |
| `factormerge.py` | conditional CCX/CCZ under different bits sharing a product A*B | 151 gates, 0 classes |
| `atomuse.py` | uses of every Toffoli product | 1,209 have a nonlinear use, 32 + 1 only feed a rotation; no S/T-only product |
| `tools/retune_invsqrt.py --drop` | angle LP and rotation drops | 0 (angles already LP-optimal) |
| `tpair.py`, `tpair2.py` | the two unconditional T (ops 210, 32707) | together = global ω · ω^[x ∈ E], E = {1..7, 16..63}: 2 T needed |
| `anfwin.py`, `enddirty.py` | ANF of a window; dirty wires of a candidate | used on the V30 diff |

Per-x margins: the minimum is shared by ≥ 10 inputs, 172 inputs are within 2× and 1,567 within 4× of it, so no
special-case fix doubles the margin.  The 1,595 S/S† gates are all Clifford fix-ups (S·S·CX·S†·CX = CZ patterns).

What V30 changed against f242c802 (aligned diff, executed weights): phase block 12583–13133 −2.0 Toffoli and −1 T
(products moved into data wires, rotations on parities); 13270–14030 −0.5 (product schedule rebuilt around a
repeated `CCX q17 q25 q21`); uncompute window 32204 4 → 3 products (wire roles changed, not a local equivalence);
end MBU tree +1.03 (it also clears q27 = a flag for k ∈ {6, 7, 8}: V30 with f242's end tree leaves q27 dirty on
258,048 = 4^9 − 4^6 inputs); two T gates +0.5, margin +8.4 % (−0.54 Toffoli-eq).  None of these is a local pattern
that can be repeated elsewhere by a screen.

## 36 → 35 qubits on 064a11bf: live-width profile (26.12, `liveprof.py`)

Worth it if C rises by less than 46.5 (break-even 58,597 / 35 = 1,674.2); +31 would give +0.105, i.e. a D1 that
survives one private DQI failure.  `liveprof.py` (value simulation on 196,608 inputs, random HMR outcomes, a wire
is live where it is non-constant on the sample) on V30: **339 runs at live width 36, 4,750 ops, 456 Toffolis
inside**; width 36 occurs in every 1,000-op window from op 1,000 to 30,000 (a 12-op run per MAIN row, 278-op runs in
END, 374 ops in the phase block, the mirror in the reverse).  With no affine or quadratic wire redundancy at the
width-36 points (12-10 screen), a local spill costs ≥ 1 recompute per run, far over the 46.5 budget.  A 35-wire
build needs a regenerated MAIN adder, END and k code, not a patch: closed for the medal track.  Data:
WSL `~/ds/medal/live/v30_live.npz`.
