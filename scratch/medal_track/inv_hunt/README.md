# invsqrt block rewrites on 064a11bf (V30) — inv_hunt, 26.12

Goal: block rewrites of the public V30 phase oracle (064a11bf) that lower C = Tof + T/4 at Q 36 and stay exact on
all 3,133,452 x.  Data in WSL `~/ds/medal/invh/`.  Base (invsim, all x): Toffoli 1,388.652115, T-like 5.4996,
33 rotations, margin 44,650,115 units (eps 2.304e-13), C 1,627.703, score 58,597.31.  Coordinator threshold
(26.12 03:00): a verified expected saving of at least 0.03 Toffoli-eq counts.

## Tools (all new, this folder)

| file | what |
| --- | --- |
| `prof.py` | Toffoli weight by gate and PUSH depth over an op range (from `invm/v30.oc`) |
| `tofmap.py` | Toffoli clusters (gap 30) with weight and wires → `tofmap30.txt` |
| `invstate.cpp` (+`patch_hash.py`) | `live` (nonzero masks per op), `dump OP` (full state), `hash` (value hash of every written target) |
| `qdump.cpp` | qubit values before a list of ops, all x (14 MB per op) |
| `degen.cpp`, `degen_rep.py` | degenerate CCX / CCZ / CSWAP on all x (control implications, no-op swaps) |
| `windows.py` | CX-target-only windows of each wire (where a "phase debt" HMR could free the wire) |
| `qspan.py`, `spantest.py` | is a wire value in span(1, wires) / span(1, wires, pairwise products)? sample + exact |
| `spanscan.cpp`, `spanscan2.py` | at every op: is a target function of x in span(1, wires)? |
| `tlist.py`, `tmerge.py`, `rotcols.py` | T gates and weights; T target vs rotation columns; rotation columns |
| `wireid.py`, `wirestat2.py`, `rotmap.py`, `livemap.py`, `idle.py`, `wireuse.py`, `align.py` | wire identities by hash, value classes, phase-block map, liveness |

## Block map (executed Toffoli weight)

forward 0–12,400: 617 (NORM 16, shift 28, ROOT 98, 3090–5361 98, MAIN rows 80, END-first-part ~82, END rows 172);
phase block 12,416–13,150: 79.5 + routing undo 18; reverse 13,150–end: 692.15 (reverse END rows 12 × 9.5,
reverse ROOT rows at 5.5 = 4 + 1.5, product-schedule block 13,382–14,030 10.5, recompute 17,140–17,331 9,
end MBU tree ~6).  The reverse pays ~75 more than the forward, all of it pebble shortage (every peak is at 36).

## Ideas tried (all exact over all x unless said otherwise)

| # | idea | result |
| --- | --- | --- |
| 1 | degenerate Toffoli-like gates (a⇒b, ab = 0, CSWAP no-op or always-SWAP), 1,543 gates, seeds 1 and 2 | **0 hits** |
| 2 | reverse END rows: 5th pebble by a "phase debt" on q27 (HMR at 12,294, CX targets → `Z ctrl if bD`, restore at the window end) — worth 0.5 × 12 rows | **closed**: q27 is used as a control at 21,123; its value is not in the quadratic span at any of 18 tested moments 17,095–21,121, and its MAJ operands from forward op 8,594 never reappear (hash) → restore ≥ 2 Toffolis of unknown structure |
| 3 | same debt trick on the other CX-target-only wires over the reverse END rows (word bits q8–q14, q25, q26, q28 at their window ends; remainder q29–q31, q0–q5 at 21,114–21,465; q7) | **closed**: none of the 20 end values is in span(1, wires) or the quadratic span |
| 4 | reverse END row schedule with 4 pebbles (c1..c7 + final): DP over erase orders | 1.5 per row is optimal for 4 pebbles (5 → 1.0, 6 → 0.5); same for the reverse ROOT rows (3 free pebbles, 1.5) |
| 5 | final CCX of a row replaced by a CZ phase after an early HMR | not new: those CCX are not uncomputes (the `erase` screen already converts every pure uncompute to MBU) |
| 6 | T gates: 209 (q1), 32706 (q1), 12365 (T† on q20 = [x ∈ {1,3}]) give ω^(1+[x∈E']), E' = {2, 4..7, 16..63}; one T† on a parity [x∉E'] plus a free S would save 2 T | **closed**: [x∈E], [x∈E'] are never in span(1, wires) (spanscan, all ops); a, b, c are each in span only near their own op (200–232, 32,687–32,714, 12,365–12,380 / 12,860–12,892), a⊕c and b⊕c never |
| 7 | T gates merged into an LP rotation (same column) | **closed**: no rotation column equals or complements q1@209, q20@12365, q1@32706 |
| 8 | conditional T family b667 (5 T at 0.5): telescoping chain T(b1) + T(a_i) per CCZ + final T† | no pair of T targets has equal or complementary values (hash) → no merge |
| 9 | rotation columns: duplicates / constants | none equal; the 7 coarse rotations (2^-4..2^-10 turn) are nearly constant (they double as class offsets for the LP); none removable |
| 10 | margin: 34 inputs share the minimum (LP vertex, classes 0–6), next at 1.00019× | no free LP freedom found (every extra basis function costs a rotation, ~7.3 Toffoli-eq, worth it only at margin ×3) |

| 11 | **product in the linear span** (`prodspan.cpp`, all 1,543 Toffoli-like gates, on the rows where each acts): CCX a·b or t⊕a·b ∈ span(1, wires∖t) → CX fan-in / HMR+CZ; CCZ ab, ac, bc, abc ∈ span → CZ / Z; CSWAP c(a⊕b) | 78 sample hits, **0 exact** on all x |
| 12 | **deferred fix-up to a quadratic moment** (`quadscan.cpp`, positive control passes): for all 71 HMRs that carry conditional Toffoli weight, is the erased value a quadratic polynomial of the live wires at any later moment (then the fix-up is CZ only)? | **0 of 71** (6,059 test points each) |
| 13 | the "16.1" conditional weight on b399 | not a fix-up: an if/else (`BIT_INVERT b399`), both branches recompute a row (8.13 + 8.00), the fix-up rides along |
| 14 | dead targets (`deadtgt.py`): Toffoli target whose next read is its HMR | none; 10 same-target pairs/chains without a read; the 3 pairs (9714/9746, 12050/12092, 12949/12959) have no rank-1 form (`paircmp.py`, exact); the 6-chain into q25 (26386–26799) has a changing q28 |
| 15 | free pebbles from idle wires: q22–q24 (k code) idle 21,087–32,355; q6, q7, q8, q10, q11 idle over the reverse ROOT rows | **closed**: none is in the lin or quad span of the others at its window end (k is not a function of the shifted x) |
| 16 | product block 13,382–13,902 (11 × `CCX q17 q25 q21`) | not an erasure: it maps q32–q35 to new values that are not quadratic in the block inputs (higher-degree map); q18/q21/q27 outputs are moves |
| 17 | shifter blocks (e.g. 199–232, 251–254): 3 Toffolis per bit pair implement A^(k mod 3) ∈ GL(2,2) | optimal: the two quadratic forms have rank 4 each and their sum has rank 4, so 2 products cannot span them |
| 18 | b667 T family (5 T at 0.5): S/S† around the 3 unconditional `CCX a_k q3 q4` gives (−1)^(u·a·q3)·i^(∓a·q3); the T's cancel the i-residue, q3 telescopes (c, c⊕a1, c⊕a1⊕a2) | optimal for any S orientation: the residue's parity expansion over (c, a1, a2, a3) always keeps 5 odd terms (a1, a2, a3, c, c⊕a1⊕a2⊕a3); odd coefficients are invariant under Clifford |
| 19 | unconditional Toffoli whose value is read only under one fixed bit b (`condonly.py`) → compute it under b (half cost) | **0** candidates |

No candidate circuit was built: every idea failed its paper gate before code.

## Next (not done)

* Branch blocks such as b399 (19,705–20,894, ~16 Toffolis per branch), b632 (9.25) and b666 (7.75): rewrite one branch
  by hand; this needs the semantics of the reverse row recomputation.
* A 5th pebble for the reverse END rows (−0.5 × 12) needs a recomputable idle wire; none exists in V30's layout, so it
  needs a different word/remainder layout.
