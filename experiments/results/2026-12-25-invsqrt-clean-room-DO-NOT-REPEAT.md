# 25 December: invsqrt from a clean room (isolated agent) — stage 1 not passed (не повторять без новой идеи)

An isolated agent (`C:\Users\user\Desktop\cr_invsqrt`, only the official files and invsim; no public circuits, no
closed notes) designed invsqrt architectures from scratch against the plank Q·C = 58,597.44 (Q 36, C ≈ 1,627.7).
Its log, models and primitive costs: `cr_invsqrt/work/README.md`, `gate_models.py`, `prim_costs.py`.

**Verdict:** no architecture reaches Q·C ≤ 58,000 on paper; the best are about 110k.  No prototype.

| family | Q | C | Q·C | dies on |
| --- | ---: | ---: | ---: | --- |
| normalise → table + Horner out of place → shift by k → phase → undo | 80–110 | 1,550–1,750 | 130–190k | x + k + G(27) + Horner registers live together |
| the same with the phase from a cyclic window | 70–90 | ≈1,600 | 110–150k | the width peak is in Horner, not at the phase |
| G out of place, d cleared by the inverse polynomial (Feistel) | ≥ 60 | ≈2,350 | ≥ 140k | +≈300 partial products per pass for d(G) |
| the same on 1-ancilla arithmetic | 45–50 | ≈3,550 | ≥ 160k | 2 Toffolis per partial product |
| measure d after G, restore it from G on the way back | ≥ 60 | ≈2,050 | ≥ 120k | M + G + work registers at the forward peak |
| multiplicative (CORDIC-like) normalisation in place | ~35 | > 4,200 | > 140k | ~14 steps of 3 controlled shift-adds |
| digit recurrence for 1/√M | ~100 | ≈3,250 | > 300k | state (M, M·y, remainder, y) |

* Exact contradiction for out-of-place designs: the data alone need Q ≥ 22 + 4 + 27 = 53, so 55,000 needs C ≤ 1,038,
  while Horner (two passes, 800–970) + table (≈150) + normalisation (≈150) + shift by k (≈210) + rotations (≈240)
  give C ≥ 1,550.
* "R += R >> s" in place with one carry ancilla is not reversible: (sum, carry-out) = (1, 0) has two preimages.
* The plank implies an in-place x → frame transform at about 1 Toffoli per partial product with ≤ 14 ancillas; the
  agent could not build one from known techniques.
* Its transferable idea, the phase from a cyclic window (27-qubit window + 4-bit k instead of a 37-position frame,
  checked exact on all x; −9 qubits at the phase moment for +~30 Toffolis and +1 rotation), **does not apply to the
  frontier**: in 064a11bf the 29 costly rotations sit at instructions 12,456–13,102 (live 35–36), while 4,509
  instructions outside that window are at the full width 36 and 19,608 at ≥ 33
  (`scratch/public_1223/rotwidth.py`).  Narrowing only the phase moment cannot lower Q.

## Same day: Q 35 on 064a11bf by re-pebbling its width-36 peaks — closed

The 12-23 note left "a 35-qubit V30 by re-pebbling the four-carry-wire adders" unpriced (break-even +46.5
Toffoli-eq).  `scratch/public_1223/segprobe.py` (per-wire liveness, 1,090 sampled x) on the 340 full-width segments:

* 312 of 340 open with a CCX into a fresh wire and close with the HMR of that wire (13 CX→HMR, 10 CX→CX, 4 X→HMR,
  1 CCX→CX).  The typical segment (12 instructions) is one carry step on a 35-wide base:
  `CCX(21, k, 35)` (35 = (a⊕c)(b⊕c)), `CX(34, 35)` (the next carry), `CCX(35, k', k'+1)` under X conjugation,
  then `HMR(35)` with its conditional fix-up.  Wire 35 is a Gidney temporary AND, so the 36th wire is the
  measurement-uncomputed carry of each step, not a fourth carry register.
* Doing the step without the temporary wire means the carry in place in wire 34 and an explicit uncompute:
  +1 Toffoli per step (+0.5 if the measured fix-up currently pays ½), i.e. ≥ +156 against the +46.5 allowed.
* The only other way is a 34-wide base through every carry step, one persistent wire fewer across all adders.
  That is the closed width floor (24 word + 7 root + 3 k flags + 2 carry wires, 12-21 note, and the clean-room
  contradictions above).  Only 34 of the 340 segments have an affinely redundant wire (12-23).

## Same day, medal track: automated micro-moves on 064a11bf — closed

Full record in `scratch/medal_track/README.md`.  Duplicate-product reuse: 14 duplicates, all blocked by a
36-wide gap.  Fix-up relocation: 0 of 66 paid families at any top-level moment (stride 1, 4,081 x); the one
stride-24 hit failed the exact simulator (2,361 wrong phases).  Phase-only CCZ terms: 0 of 2.  The 64 other paid
families recompute a carry whose predecessor is never live again (12-23), so a two-moment split cannot help.
What is left on V30 is hand rewriting of blocks, in the way of the public author's V29/V30.
