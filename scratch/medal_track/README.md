# Medal track (since 25.12)

Two separate tracks from 25 December:

* **Medal track (this folder and `scratch/setA2_1225/`).**  Leaderboard sets built on the best public bases, with
  our own verified edits on top and CREDITS per the Apache-2.0 NOTICE files.  Patching public circuits is allowed
  here.  Every edit gets its priced gain before any work starts and a time box with a stop criterion.
* **R&D track (clean rooms, `C:\Users\user\Desktop\cr_*`).**  Own architectures, isolated from public code.
  Briefs carry one narrow hypothesis (one block or one invariant), not a whole track.  After a clean room fails,
  its agent may read public ideas, but not copy public code.

## Current sets (zips in `quantum_kaggle/submissions/`, CREDITS next to them)

| set | role | DQI | clean score |
| --- | --- | --- | ---: |
| A' `submission_A2_deb7_chemsq.zip` | public display | deb7a173 (1.30 failures / 102,400) | 33.9468 |
| D1 `submission_D1_a217rh1_chemsq.zip` | final pick 1 | a2171054 rehash 1 (1.10 / 102,400) | 33.95330 |
| D2 `submission_D2_a217rh2_chemsq.zip` | final pick 2 | a2171054 rehash 2 | 33.95330 |

All three: invsqrt 064a11bf (58,597.44), chemistry npz 5c13661a + Atakan Aldemir's loaders (243,995,920.05).
P(at least one of D1, D2 clean on the private salt) = 0.55.

## What an edit is worth (from 33.9533; overall = (Π REF/cost)^(1/3))

| edit | Δ cost | Δ overall |
| --- | ---: | ---: |
| invsqrt −1 Toffoli-eq (C 1,627.71 at Q 36) | −0.0614% | +0.0069 |
| DQI −100 Toffolis per shot (315,393) | −0.0317% | +0.0036 |
| chemistry −1 Toffoli per loader pass (T = 2P + 6,422 = 12,856) | −0.0156% | +0.0018 |

The margin of D1/D2 over the 25.12 07:16 UTC silver line (33.95305) is +0.00025, so one invsqrt Toffoli-eq is
28× that margin.  A gain counts only on top of the newest public version: the copy crowd moves with each release.

## Step 1 (25.12): automated micro-screens on 064a11bf (`screen_v30.sh`, logs in WSL `~/ds/medal/`)

The 23.12 screens ran on f242c802 (V29); V30 differs by merged additions and a temporary-basis phase read.
* `fixscreen.py`: HMR fix-up families that can become CZ-only at a later moment.
* `dupreuse.py`: duplicate products that could stay alive in a free wire.
Success: ≥ 1 Toffoli-eq of candidates that survive the exact simulator.  Stop: none → automated micro-edits on
V30 closed; hand block rewrites are a separate decision.

### Step 1 results (25.12) — automated fix-up and reuse moves on V30 closed

* `dupreuse.py`: 14 duplicate computes of an erased product, all with a 36-wide gap → 0 reusable.
* `fixscreen.py` stride 24, 1,090 x: one hit (HMR [21315] q25 b630, 0.5 Toffoli).  Patched
  (`patch_fix21315.py`): invsim gives Toffoli 1,388.152, C 1,627.203, score 58,579.31, but **2,361 of 3,133,452 x
  get a wrong phase** (first x = 1173).  The sample representation was spurious.
* `fixscreen.py` stride 1, 4,081 x: **0 of 66** paid closed families (weight 38.50) have their value in
  Quad(t) at any top-level moment.
* `cczscreen.py` (each CCZ term alone at a later moment, the rest kept as CZ/Z): only 2 of the 66 families are
  phase-only (Z/CZ/CCZ), 0 of their 2 CCZ terms are representable later.  The other 64 recompute a carry into the
  measured wire (41 share one shape: 1 CCX, 14 CX, 2 CZ, 1 Z, an inner HMR).  Splitting their phase across two
  moments needs that carry affine in the wires of a later moment, and the 12-23 note found that these carries'
  predecessors are never live again, so no later moment holds it.

## Step 2 (25.12 evening): loaders and DQI screens — closed, nothing to patch

**Chemistry loaders (Atakan Aldemir's 24.12 family = lightningv08 V22, 3,217 a pass).**  `loader_struct.py`
(tensor-rank anatomy over the 1,219 addresses, lb = 3; `loader_anatomy.py` is the cruder first version and its
first run missed SWAP — fixed, it now fails on unknown ops) and `analyze_loader_swap.py` (copy of
`tools/analyze_loader.py` with SWAP):
* exact redundancy: live 0, history 0 in all 15 loaders;
* wide loaders are still the 12-09 tensor scheme, one step tighter:

  | k | high caches | low caches | products | total (12-09) |
  | --- | ---: | ---: | ---: | --- |
  | 0 | 142 | 4 + 2 mixed | 95 | 243 (245) |
  | 1 | 142 | 1 | 95 | 238 (240) |
  | 5 | 143 | 1 | 95 | 239 (240) |
  | 7 | 142 | 1 mixed | 95 (controls of rank ≤ 3) | 238 (240) |
  | 11 | 143 | 1 | 94 | 238 (238) |

* the 142nd-cache saving uses scratch values parked on selection wires and on the bit-6 word wires (bit 6 ≡ bit 5
  in every delta, so those wires are free slots); the incoming words themselves are full rank (7 of 7 in every bit),
  so no free direction comes from them;
* carrying the trick to k5/k11 (−1 each, +0.0036 together) needs a loader compiler with the streamed 82-slot
  schedule — not a patch.  Not started.

**DQI a2171054** (`dqi_uncompute_screen.py`, `dqi_opview.py`, `dqi_dead_merge.py`, dqisim `--stats`):
* pure uncompute CCX (target = a·b on every active shot, would become HMR + CZ): 182 on 1,024 shots, but all of
  them have a·b = 0 on those shots — none is a real MBU candidate;
* never-firing Toffolis: 304 on 1,024 shots (AND chains of zero tests at ops 118.3M–119.3M, single products with
  the rare flags q816/q817 at 125M–133M), 43 on 102,400 shots, **0 with `--stress`**.  36 fire on < 0.1 % of their
  active shots: rare-case handlers, not removable.

**Rechecked against the registry, already closed:** invsqrt angle LP (12-06: optimum = current margin), Q 37
(12-10: older template 60,640; the current one would need C ≤ 1,583), DQI R (Clopper–Pearson at fixed N), chemistry
inner QROAM temporary 287 (12-05/06: chosen by the cost model for any B ≥ 76).

**DQI a2171054 failures (`dqi_euclid.cpp`, `dqisim_dbg.cpp`, 25.12):**
* the decoder supports only k ≥ 18: with `--stress` it fails every shot with k = 1..17 (and half of k = 0).
  P(k ≤ 17) = 7.7e-7, 0.08 failed shots per 102,400.  Dropping k = 18 too would add 0.28 per 102,400
  (≈ 400 Toffoli-equivalents by the 12-23 rule), k = 19 another 1.11 (≈ 1,600): not a lever unless the k = 18
  support costs more than that;
* the other ~1.0 per 102,400 sit at k = 28–34 at a roughly k-independent ≈ 1.5e-5 per shot.  All 11 failing shots
  of seed 101 have a normal classical Euclid sequence (every quotient of degree 1), while shot 20610 with a
  degree-3 quotient and 765 of 102,400 shots with a degree-2 quotient decode fine.  The failing shot 100463 ends
  with ~60 syndrome qubits wrong, last written at ops 164.5M–165.3M (the final re-synthesis of S): the decoding
  itself is wrong, from a degeneracy internal to the decoder's algorithm, not of the syndrome sequence;
* the whole public line has such failures (d856 0.58, M15 0.83, a2171054 1.07 per 102,400; never fixed in
  public).  A failure-free variant pays off as a final pick only at ≤ ~180 extra Toffolis (it must stay above the
  33.94667 block); a guard per Half-GCD step would cost hundreds.  Closed.

**Public check 25.12 17:05 local:** Atakan Aldemir's notebook re-ran at 12:02 UTC with the same output
(`submission.zip` 1a495916…, byte-identical); gatewood's "How to Hit 33.95330" ships the same zip.  The copy crowd
moves to the exact a2171054 file (one shared private draw); D1/D2 stay the final pair.

## Step 3 (25.12 night): DQI a2171054 — reuse, width and Chien screens closed

`dqi_dupscan.cpp` (one 1,024-shot block of dqisim, value-hash of every wire; `--dump` writes full states at listed
ops), `dqi_opsdump.py` (prints ops in a range).  Six runs (seeds 7, 11, 13 and three `--stress` seeds):
* **live redundancy** (a Toffoli-like product affine-equal to a wire that is alive): 111–196 hits per run, but only
  3 are the same in all six runs; the rest sit in zero-test AND chains and match a different sparse wire on every
  seed (sample coincidences).  The 3 robust ones are degenerate gates (one control implies the other: CCZ at
  153091233 and 154207057, CCX at 153184358), ≈ 2.0 Toffolis a shot in total (+0.00007) — kept as a footnote;
* **history** (a product computed earlier by an unconditional pure-compute CCX, erased, computed again): 6,392 ops,
  6,392 Toffolis a shot, identical in all six runs — but every gap (median 24.8M ops, min 114) crosses the 900-wire
  peak, so keeping the product alive costs a qubit (≈ 700 Toffolis each).  Closed;
* **live profile**: ops 0–112.4M (two thirds of the file) hold 840 live wires and contain no Toffoli at all; the
  Toffoli part (112.4M–165.3M) touches 900 in 4,722 intervals (2.75M ops);
* **width 900 → 899 by linear compression**: GF(2) rank of the 900 wire vectors plus the constant over 4,096 shots
  at 220 peak points (3 points in each of the 60 longest intervals and 40 random): 63 points have real dependencies
  (1–39, all among dense wires), but 157 have full rank, spread over the whole Toffoli part including both
  330k-op intervals.  A freed wire would need a recompute in each of ~4,700 intervals (≥ 1 Toffoli each > 700).  Closed;
* **Chien search** (4,095 positions, ≈ 3,973 ops each): 10 CCX AND tree over the 12 negated bits of Λ(α^i), the
  linear form L(E(α^i)) routed into q590 by classically controlled SWAP/CX, one CCZ.  The phase is a degree-13
  monomial, 13 − 2 = 11 Toffoli-like gates, and neighbouring positions share no AND.  Closed.

Chemistry non-loader T (6,422) is `heuristic_costs(N, R, B, C, brot)` in the verifier — a formula of the form and
brot, not of the circuits.  Only the loaders and λ_eff depend on what we ship.
* **dead computes** (`dqi_dupscan` `.uses.tsv`: a pure-compute unconditional CCX, then every use of its target until
  it is measured): none is unused.  1,650 are used by exactly one CCZ and then erased — the phase (−1)^{abxy} of
  4 literals needs 2 Toffoli-like gates, which is what they pay; the ones used only by CZ (3 to 325 CZs) cost 1,
  the same as one CCZ on the XOR of the partners.  The 1,362 "never read" hits are accumulations (the next write is
  a CX into the same wire), not dead.  Closed.

## Step 4 (25.12 night): final pair → E1 + D1

The 15:17 UTC board (5,632 teams): rank 21 35.162 (gold), rank 278 33.95315, rank 282 ≈ silver line; 240 teams
strictly above 33.9537; [33.9533, 33.9537) 17 teams, [33.9530, 33.9533) 42 teams (copies of Atakan Aldemir's zip
1a495916, DQI a2171054, also shipped by gatewood), 454 teams in [33.9466, 33.947).
* D1 + D2 (two independent re-hashes): P(at least one clean) 0.55, but when the a2171054 block is clean
  (p ≈ 0.33) and both our copies fail (0.45), we fall below the whole block (≈ 0.15).
* **E1** (`submissions/submission_E1_a217pub_chemsq.zip`, `setE/build_E1.py`) = D1 with the exact public a2171054
  bytes: the block's own draw with our better chemistry, so it is never below the block.  E1 + D1 keeps
  P(at least one clean) = 1 − 0.67 · 0.67 = 0.55 and removes that 15% case.  Recommended final pair: **E1 + D1**
  (D2 becomes a spare).  Same members otherwise (sha256-checked), CREDITS next to the zip.

## Step 3 (25.12 night): loaders k5 / k11 −1 — the k0/k1 mechanism provably does not apply

Tools in `loaders_k5k11/` (`sched.py`, `moderank.py`, `cparts.py`, `outside.py`, `phisys.py`, `annih.py`, `slp.py`,
`uses.py`, `crossterm.py`, `anddiff.py`); data in WSL `~/ds/medal/ldk5/` (Moran Zavdi's three kmb decoded from his
notebook as data, sha256 = his `revised_hashes`; the 3,220 family from `submission_public_33.63202.zip`).

* **Provenance.**  D1's k1/k7 compute the same 238 AND values as Moran's k1/k7 (only the CX were compressed); D1's
  k5/k11 are the 3,220-family k5/k11 unchanged.  Moran's k0/k1/k7 are full recompiles (2 of 239 AND values shared
  with the 3,220 k1, 7 of 244 for k0), not local edits.
* **Planted resources.**  bit5 ⊕ bit6 of every word is the same function in every batch (all deltas have
  bit6 = bit5).  After the opening `CX bit5 bit6` the bit-6 wires q17, q24, q31, q38, q45 hold c0 = l0l1, c1 = l0l2,
  c2 = l1l2 (plus linear h terms) and the rank-1 functions c3 = l0·a3, c4 = l1·a3 (a3 = h bit 0 = q3).
* **Pure-tensor bound.**  The h-mode rank of the delta tensor (lb = 3, full rows) is 151 = full for every k, so with
  separable controls the cache span must be all 152 full-row functions: ≥ 143 caches.  k5/k11 sit exactly there
  (143 caches, no redundant one; 3,220 k0/k1/k7 too).
* **k0/k1 mechanism** (142 caches): the missing direction comes from products with c3/c4 in a control, whose new
  h-direction a3·δ always carries the low factor l0 or l1.  Needed: a functional φ on full-row h functions, zero on
  1 and the 8 h bits, with every output's φ-profile in span{l0, l1} (150 + 9 equations, 152 unknowns).  Nullspace:
  k1 1 (it is the annihilator of Moran's cache span, profiles only l0, l1), **k5 0, k11 0** (k7 0).  The cross term
  c3·c4 = l0l1·a3 has a linear h-direction, so it adds nothing.  Contradiction: no k5/k11 build with 142 caches
  exists in this class.
* **k7 mechanism** (142 caches): the low cache is replaced by a rank-2 product t140 into a work wire, reused in
  about 90 later controls; its annihilator profile uses all six low monomials.  This route is not excluded for k5/k11
  (the unconstrained system has a 143-dimensional solution space), but it is a recompile: each cache is an XOR atom
  of ≥ 25 (median 118) later Toffoli controls, the low cache of ~40, so no cache can be dropped by local repairs.
  It needs a compiler that builds the cache chain, the 95 products and the 82-slot schedule together.
* Secondary (k0/k1/k7 −1 more): k1's span{l0, l1} solution space is exactly the one direction already used; any
  further step is the same compiler problem.  Not started.  No new kmb, nothing to verify.

## Step 5 (25.12 night): where a2171054 fails (`dqisim_dbg.cpp` mode `one` writes `ccz_trace.tsv`)

The Chien search is the CCZ with q590 as third control, one per position, in position order (Chien index =
error position; ~75 of 4,095 position blocks are skipped per shot by a classical condition on the MBUC word — normal,
clean shots have them too).  A position is "found" when both AND-tree controls are 1 and the block is active.
Six failing shots of seed 101 against their true error positions (`dqi_euclid --idx`, file format "index k"):

| shot | k | active true positions found | spurious | verdict |
| --- | ---: | ---: | ---: | --- |
| 100463 | 30 | 29 / 29 (position 41 in a skipped block) | 0 | Λ right, fails later |
| 183500 | 28 | 28 / 28 | 0 | Λ right, fails later |
| 611765 | 31 | 31 / 31 | 0 | Λ right, fails later |
| 159530 | 34 | 0 / 32 | 1 | Λ wrong (Half-GCD) |
| 417450 | 30 | 0 / 29 | 1 | Λ wrong |
| 737501 | 30 | 0 / 30 | 1 | Λ wrong |

Clean controls 100464 (k 33): 33 / 33, 0 spurious.  So the ~1.1 failures per 102,400 are two different rare events
of about equal weight, one in the forward key-equation solver (S1) and one after the Chien search (re-synthesis /
return path).  A failure-free variant needs both found and guarded coherently within ~180 Toffolis; without the
generator source this is a multi-day reverse-engineering job.  Not started.
* All 11 seed-101 failures (`dqi_chienclass.py`): Λ wrong in 7 (159530, 417450, 737501, 854245, 861657, 931074,
  1005013: 0 of 29–33 active true positions found), Λ right in 4 (100463, 183500, 611765 and the unsupported k = 17
  shot 322943).  The main mechanism is the forward Half-GCD.
* `dqi_euclid_mine.py`: classical Euclid of the 7 Λ-wrong shots against 1,500 clean shots, single 12-bit
  coincidences (zero, one, equality, inverse) of quotient, remainder and cofactor coefficients at the same or
  neighbouring steps, forward and reversed polynomial: no type occurs in more than 2 of the 7.  The rare event is
  not in the Euclid itself but in the decoder's representation — consistent with deb7a173 ("cyclic frame") failing
  on a different input set than the f49a1192 → a2171054 line at the same rate.  A guard needs the generator's
  internals; closed for patching.

## invsqrt micro-edits on 064a11bf, fork INVSQRT (25.12 evening) — no saving, closed

Target ≥ 0.25 Toffoli-eq at Q 36, exact on all x.  Folder `inv_micro/` (its README has the table), data in WSL
`~/ds/medal/invm/`.  All screens empty on 064a11bf: erase/live on all x 0/0 (history 591); same-target CCX runs 0 of
9; linearly dependent products inside CCX bursts 0 of 344 (exact symbolic); recompute = erased product + affine 10,
all with a 36-wide gap; fix-up families merged through other families' values 0 of 66 (the 66 values stay
independent modulo Quad(t) at every moment); conditional CCX/CCZ under different bits sharing a product 0 of 151;
no Toffoli product exists only for S/T phases (all 1,595 S/S† are Clifford fix-ups); angle LP and rotation drops 0.
The two unconditional T gates of V30 make a global ω times ω on x ∈ {1..7, 16..63}: both needed.  The V30 gains
over f242c802 (−2.48 Toffoli, +1 T, margin +8.4 %) are block rewrites (phase block, a product schedule, an uncompute
window 4 → 3 with new wire roles), not patterns a screen can repeat.  What is left is hand rewriting of whole
blocks (phase block, end MBU tree), the work the public authors are doing.

## Step 4 correction (25.12, 22:30 local): the shared block is 33.94667, not 33.9533 — final pair D1 + X1

gatewood's "Quantum Exact Lab DQI a2171054 Measured 33.78209" (14:16 UTC): the exact Atakan Aldemir zip 1a495916
(DQI a2171054) scored **33.78209** on the public board (≈ 3 failures on the board salt).  So the teams showing
33.9530–33.9537 are not exact copies but re-hashes that drew a clean public sample (lottery winners); their private
draws are independent (each clean with p ≈ 0.34).  E1's premise was wrong: E1 is just another independent draw,
with a bad public display — dropped.
The real shared block is **33.94667 (443 teams)**: dosssi4nzk's, damoonshahhosseini's and kalidenaiarys' notebooks
all ship DQI f49a11922191ac96 byte for byte (gatewood measured that composition at 33.94667); the main variant has
invsqrt 064a11bf, chemistry 0fd9ad9c (243,995,920.30) and Atakan Aldemir's loaders.
* **X1** (`submissions/submission_X1_f49apub_chemsq.zip`, `setE/build_X1.py`) = D1 with the exact f49a1192 bytes;
  it differs from the public 33.94667 zip only in `submission.npz` (ours, 243,995,920.05): the block's own private
  draw, always just above the block.
* Rough private outcome (p_clean a2171054 copy 0.34, f49a1192 block 0.33; silver if ≲ 240 teams end clean above
  33.9533, which is likely because most of the 240 public leaders run public decoders too):

  | pair | P(silver) | P(bronze) | P(no medal) |
  | --- | ---: | ---: | ---: |
  | D1 + D2 | ≈ 0.57 | ≈ 0.29 | ≈ 0.14 (block clean, both ours fail → below 443 teams) |
  | **D1 + X1** | ≈ 0.56 | ≈ 0.44 | ≈ 0 |

* Rule for later public releases: one pick = the exact DQI bytes of the biggest byte-identical block with our better
  chemistry; the other = our best independent re-hash.

## Step 6 (25.12 night): DQI a2171054 decoder reversed — failures are GF(2^24) chart singularities; no cheap fix

Tools in `dqi_rev/`: `ops_profile.py`, `cfgreedy_a217.py`, `cf_zero_test2.py`, `dqisim_lane.cpp` (one-lane state dumps),
`lane_check.py`, `lane_check_ab.py`; data WSL `~/ds/medal/rev/` (8,192-shot snapshots `t8a217_*`, `allnodes_a217.txt`,
4,096,000-shot run `sim_s202.log` / `fails_s202.txt` / `true_s202.txt`, `zt_s202.txt`).

* **Layout** (165,292,445 ops): 0–112.4M classical prefix (no Toffoli); 112.4M–118.8M extractor; 118.8M–124.9M
  synthesis + converter; 124.9M–141.0M scan (2,761 Toffoli per 1M ops); 141.0M–165.3M return.
* **Nodes** (`allnodes.py`): 17 double nodes q = x^2 + x + gamma, gamma near delta = 2048 (t + theta nodes, t = 2i),
  plus 3104; a different set from 4b572141.  **Slot order** (`cfgreedy_a217.py` at op 118.8M, all 24/24 bits):
  2048 2054 2068 2066 2120 2126 2140 2138 2320 2326 2308 2306 2392 2398 2380 2378 3104, each node twice in a row.
  The exact model of `tools/dqi_decode/cfmodel.py` (CF of Lambda/Omega, c_j = e_j X_j U(X_j)) holds unchanged.
* **Failure rate**: seed 202, 4,096,000 shots: 28 failures (2 with k <= 17), with seed 101 (11 in 1,024,000)
  0.78 per 102,400, i.e. P(clean private run) = exp(-0.78) = 0.46 for one a2171054 copy.
* **Mechanism** (`cf_zero_test2.py`: zero tests of num_m, den_m and the Wronskian W_m at every node and every m):
  20 of the 26 supported seed-202 failures and 4 of the 7 Lambda-wrong seed-101 failures are a value equal to 0
  in GF(2^24) that the circuit divides by:
  * W_4(nu) = 0 or W_12(nu) = 0 at an unconsumed node (window conversion in, chart (N, D)/sqrt(W)): 5 + 2;
  * den_m(nu) = 0 at an unconsumed node, m in {8, 9, 16, 21, 22, 26} (conversion out to (f, S/D)): 10;
  * den_m(nu) = 0 at the node of slot m (pole of the CF remainder at its own slot): 7.
  Clean shots: 0 such events in 1,500.  Lane checks confirm it: in 854245 (W_4 = 0 at node 2320) the circuit's
  quotients equal the model up to P_15 and are wrong from P_16 (node 2320) on; in 417450 (no extractor event) all
  quotients are right and A[0] goes wrong between 121.9M and 124.7M, i.e. in the converter.  The remaining failures
  (6 + 3 Lambda-wrong after the extractor, 3 Lambda-right in the return) occur at about 30 and about 50 x 2^-24 per
  shot: also 24-bit events, i.e. divisions in the converter and the return.
* **Why it cannot be patched cheaply.**  An unconsumed node is a point (N : D : S) of a projective plane over
  GF(2^24): 2^48 + 2^24 + 1 points, all reachable, held in 48 qubits.  Every 48-bit chart misses at least
  2^24 + 1 points, hit with probability about 2^-24 per node per conversion: about 130 risky divisions per shot
  give the observed rate.  Removing them needs, per division, at least a zero test of the 12-bit norm (11 Toffolis)
  plus a chart switch carried through the batched window updates and derivative fixes: at least about 1.4k T for the
  tests alone (0.45% of DQI cost, the whole expected gain of R = 1.19126), plus the corrections, plus a regenerated
  extractor.  Changing the node set or slot order only moves the failing inputs (as deb7a173 shows).  Closed for
  patching; the pick rule of Step 4 stays (D1 + X1).

## invsqrt block rewrite, fork INVSQRT BLOCK (25.12 night) — end k-flag erasure is optimal in the erasure model; phase block not rewritten

Tools in `inv_block/`, data in WSL `~/ds/medal/invb/`:

* `endflags.py`, `endtrace.py`, `kscan.py`: k-wire views of 064a11bf.
* `erase_dp4.cpp`: exact DP over erasure trees. Variants are generated by:
  * `mk_dp5.py`: persistent digit ancillas;
  * `mk_dp6.py`: node digit ancillas;
  * `mk_dp7.py`, `mk_dp8.py`: new-top helpers only;
  * `mk_dump.py`: plan dump.
* `gen_end.py`: emits a plan as kmx in place of ops 32829–end.
* `ctrl7.py`, `blockw.py`, `zerowires.py`.

* **State at op 32829.**
  * q24..q30 hold 7 k-flags: {0..9}, {0..3}, {0..7}, {6,7,8}, {0..4,7,8}, {0,1,2}, {2..8}. Everything else is zero, and x is
    restored.
  * Together with 1 they span V8: 8 dims, containing e10 = x20⊕x21.
  * V30 erases them for 5.7829 Toffoli-eq (executed weight).
* **Model** (`erase_dp4.cpp`). A state is the alive span W plus the pending phase debt. Moves:
  * measure a hyperplane of W (HMR, both branches at p = 1/2);
  * add a helper: the product of two alive functions, 1 Toffoli, erased later by MBU for free;
  * pay phases with atoms: CCZ products of alive functions, and signed digit atoms p_j or ¬p_j from x-bit pairs at
    1 Toffoli per digit ancilla.

  Z, CZ and pairwise products are free. Debts carry across measurements, so fix-ups are merged. The model reproduces
  V30's tree exactly: 2 + ½(4.125 + 3.4375) = 5.78125.
* **Optimum C(V8)**, by helpers allowed per path:

  | Helpers per path | 0 | 1 | 2 | 3 |
  | --- | ---: | ---: | ---: | ---: |
  | C(V8) | 6.5 | 6.125 | **5.78125** | **5.78125** |

  The h = 3 run had 919k states. Other extensions:
  * persistent digit ancillas (A = {7}, {9}, {7,9}, …): 5.0–6.0 plus the ancilla's cost, never below;
  * node digit ancillas (up to 2): no gain on V30's sub-states (4.125 and 3.4375) or on V8 at h = 0 (6.5);
  * T-phases do not help: CCZ = 1 < 7 T = 1.75.
* **Generator check.** `gen_end.py` with the h = 0 plan, run through invsim on all 3,133,452 x: 0 value errors,
  0 phase fails. Toffoli 1389.371 = 1388.652 − 5.783 + 6.5, so model costs are real costs.
* **Co-design check** (`ctrl7.py`). The 16 distinct controls of the unshift network (29 Toffolis, ops 32432–32714)
  span 7 dims with 1. The 4-wire code spans 5 dims. Code plus controls span 8 dims, which is V8. So at least 3 products
  are needed and the 3-CCX expansion (ops 32358–32371) is minimal.
* **Bound for target 1.** With these moves the end erasure cannot go below 5.78125, so V30 is optimal. A gain would
  need one of:
  * a different k-code: q29 = {0,1,2} is in the code but in no control;
  * erasing k-bits inside the unshift network.
* **Target 2 (phase block).**
  * Ops [12449, 13110) weigh 60.5 Toffoli for 33 rotations.
  * Routing costs 18 more: 12 CCX controlled by q23 plus 6 CSWAP controlled by q22, ops 12416–12447. Undoing it costs
    another 18 (from op 13148).
  * Out-of-place routing (mux into zero wires, undone by MBU for free) would remove the 18-Toffoli undo. But only q19
    and q20 are zero during the block (`zerowires.py`), and both are the rotation scratch. At Q = 36 this is not
    possible; one more qubit costs +2.8%.
  * Not rewritten within the time box.

## Step 7 (26.12): OpenSalt V11 block, set X2, private-board Monte Carlo — final pair D1 + X2

* **The 33.95316 block (64 teams, board 25.12 19:19 UTC) is Svanik Kolli's OpenSalt VQCC V11 zip byte for byte**
  (`625fcbfc…`, downloaded with `kaggle kernels output svanikkolli/opensalt-vqcc` into WSL `~/pub1226b/opensalt/`).
  * Members: invsqrt 064a11bf (ours), DQI d2f29d7d, chemistry npz c51abff3 with loaders k0 8270fee2, k1 7a58751f,
    k7 947eb7e7 and the older twelve.
  * Official chemistry verifier on its dfthcsos: 243,995,920.0541506 (3,217 Toffolis a pass, λ_eff 46.86209255305696).
    Ours is 243,995,920.05313462, i.e. 4e-12 relative better.
  * **d2f29d7d = e00da566 + one X pair.** The dqisim op streams without X ops are identical (sha 67d623f68c6c7187). The
    two extra ops are `X q899; X q899`, adjacent, after non-X op 171,584,375. So it fails on the same inputs as e00da566
    and a2171054 (rate ≈ 0.78 per 102,400). Scripts: `setE/cmp_d2f2.sh`, `setE/noxhash.py`, `setE/xpos.py`; MC output `setE/medal_mc_20k_1226.txt`.
* **Set X2** = D1 with the exact d2f29d7d bytes (`setE/build_X2.py`): `submissions/submission_X2_d2f2pub_chemsq.zip`,
  sha256 `cbad7b22a5f9ca8e206342885ef6fb75ea34606a901b7ea16ce0f14d032da9d2`.
  * Its other 17 members are byte-identical to D1.
  * It shares the 64-team block's private draw. With our chemistry it ranks strictly above that block, because ties
    are ranked by the unrounded score.
* **Board structure (25.12 19:19 UTC, 5,651 teams).**
  * Lines: silver = rank 282 = 33.95317, right above the OpenSalt block; bronze = rank 565 = 33.94667, which is the
    408-team f49a1192 block.
  * Teams above us: 246 strictly above 33.9537, 7 in [33.9536, 33.954), and 45 lottery re-hashes in
    [33.9531, 33.9536) besides the block.
  * Improved teams by margin above public: 25 within +0.006, 63 within +0.05, 156 within +0.2.
* **Monte Carlo** (`setE/medal_mc.py LB.csv [--second] [--lam-other L] [--ties-lose]`).
  * Private draws are Poisson failures, priced with the verifier's R(eps+): one failure = −0.052, two = −0.096.
  * Byte-identical blocks share one draw. `--second` gives every rival a second pick.
  * 20,000 trials:

  | pair | silver | bronze | none |
  | --- | ---: | ---: | ---: |
  | D1 + X1 (pick of 25.12) | 0.46–0.57 | 0.19–0.36 | 0.08–0.35 |
  | **D1 + X2** | **0.71** | 0.01–0.17 | 0.12–0.28 |
  | D1 + D2 | 0.70–0.71 | 0.01–0.17 | 0.13–0.29 |
  | X1 + X2 | 0.46–0.64 | 0.20–0.31 | 0.05–0.34 |

  The ranges span three rival models: λ 0.9 with and without second picks, and λ 0.5 with second picks.
* **Decision: final pair D1 + X2.**
  * It matches D1 + D2 on silver and is slightly safer on bronze.
  * It beats D1 + X1 by 0.14–0.25 on silver: the silver line now sits on the OpenSalt block, not on the f49a1192 block.
  * Rerun `medal_mc.py` on the final board (19–20.01) with the then-current candidates. The crowd moves with every
    public release, and silver at a clean 33.9533 holds only while fewer than ~280 teams pass it.

## Step 8 (26.12 morning): X2's place inside the block — set X2b, invsqrt draw noise

* **Inside the 33.95316 block the private order is chemistry cost, then submission time** (same DQI and invsqrt
  bytes, same draws).  Seen on 26.12: ac97465f (Kaliden v18; alex chilton, manwithacat — 228 votes) above our
  5c13661a, c51abff3 (goodpjw2008, gatewood, Kaliden v20, OpenSalt V11) and avazaku's 7cbec331 (0.29) below.
* `setE/medal_mc_k.py` (X2 with K block members above it): D1+X2 silver 0.70 for K ≤ 30, 0.66 at K = 40, 0.46 at
  K = 60 (`--second`).
* **Our weights cannot beat ac97465f at its margins** (`setE/sq_ac97/`): squeezed to its e1/e2/E_gap margins our point
  is 8.1e-10 worse in lambda_eff; a projected-gradient valley descent from ac97465f gains 1.3e-7 only by flipping the
  error_1 assignment (official error_1 20.25 mHa), and −6e-11 with the assignment guarded but official error_2 then
  exceeds 20 mHa.  ac97465f already sits at every edge: e1, e2 margins 4e-13 Ha, E_gap 2.7e-12 Ha (below one ULP of
  E_SOS ≈ −22,144), assignment-cycle margins 6.5e-8 and 1.0e-7.
* **Set X2b** = X2 with npz ac97465f (`setE/build_X2b.py`): `submissions/submission_X2b_d2f2pub_ac97.zip`,
  sha256 `0e38f4da556338224dcbd850e8da19545c12ee0a422ac89aedfeb44f8f943aa2`; chemistry official PASS
  243,995,920.04753435 on our 15 loaders.  It ties exactly with every ac97465f block member, so an early upload ranks
  above all later copies; X2 ranks below all of them.  X2b dominates X2 once uploaded.
* **invsqrt draw noise measured** (invsim, V30, seeds 1–8): mean Toffoli 1388.6446–1388.6661, std ≈ 0.0067 per file
  draw.  A different invsqrt file with an expected saving s ranks above the block with probability Φ(s / 0.0095):
  0.85 at s = 0.01, 0.98 at 0.02, 0.999 at 0.03 Toffoli-eq.  So any verified invsqrt saving ≥ 0.03 puts X2 on top of
  the block whatever K is (fork INVSQRT HUNT was told so).

## invsqrt block hunt on 064a11bf, fork INVSQRT HUNT (26.12) — no saving, closed

Log of all 19 ideas with numbers: `inv_hunt/README.md` (tools `prodspan.cpp`, `quadscan.cpp`, `spanscan.cpp`,
`qdump.cpp`, `degen.cpp`, `condw.py`, `condonly.py`; data WSL `~/ds/medal/invh/`).  Exact screens on all x: degenerate
CCX/CCZ/CSWAP 0 of 1,543; products in the linear span of live wires (on firing rows) 0 exact; deferred fix-ups that
become quadratic after their HMR 0 of 71; "phase debt" for a 5th pebble in reverse END/ROOT rows (q27, q22–q24,
q6–q8, q10, q11) not recoverable linearly or quadratically; 4-pebble erasure 1.5 per row optimal in END and ROOT,
NORM's 16 CCX optimal; the three T gates cannot merge; the conditional b667 family (5 T at 0.5) is optimal; shifter
blocks 3 Toffolis per bit pair (A^(k mod 3) in GL(2,2), quadratic rank 4) optimal; no rank-1 merges of same-target
products; no CCX read under a single bit only; rotations: no duplicates or constants, margin is an LP vertex with 34
active inputs.  Left (non-local): hand-rewrite one branch of the large if/else blocks (b399 16.1, b632 9.25, b666 7.75
conditional weight), or a new word/remainder layout that frees a recoverable wire for a 5th pebble in the reverse END
rows (up to −6 Toffolis).

## Step 9 (26.12, 04:00 local): the 33.95328 block (f05f4d57), set X3, Monte Carlo with draw noise — final pair X3 + D1

* **Board 25.12 22:53 UTC** (`~/lb_20261225_2253/`, `setE/refresh.sh`): 5,662 teams, silver = rank 283 (33.95325),
  bronze 566 (33.94667), gold 21 (35.17962), rank 1 37.857.  New block **B0 = 33.95328** (8 teams, incl. Atakan
  Aldemir): his "QCC: Phase Checks and Shorter XOR Networks" zip, re-shipped byte for byte by gatewood ("How to Hit
  33.95328") and youdai0429.  Members: DQI **f05f4d57** = a2171054 rebuilt and field-conjugated (static 317,265,
  0 Toffoli change; official default 315,395.53 a shot), npz 0fd9ad9c (243,995,920.29603), our 15 loaders, 064a11bf.
  298 teams now sit above the 33.95316 block, so X2b is below silver on the public board.
* **Set X3** = X2b with dqi.kmb = exact f05f4d57 (`setE/build_X3.py`, streamed, deflate):
  `submissions/submission_X3_f05fpub_ac97.zip`, sha256 `2a650678e32c3cc0f7e25984d73fb4ebcf044cb361351edb7d622bc60cc03c3e`.
  ac97465f beats 0fd9ad9c, so X3 is the top of B0 whatever the time; it ties only with later f05f4d57 + ac97465f
  copies (ranked by submission time) — upload early.
* **`setE/medal_mc3.py`** (two blocks, B0 growth `--grow`, X2b depth `--k2`, DQI mean-Toffoli draw noise `--tnoise`
  6.4e-5 per distinct DQI file = √2 × 1.25 Toffolis a shot; the invsqrt draw is shared by all 064a11bf teams and cancels):

  | pair (`--second`, k2 50, 6,000 trials) | B0 = 8 | B0 = 108 | B0 = 208 |
  | --- | --- | --- | --- |
  | X3 + D1 / X3 + D2 | 0.68–0.69 silver | 0.68–0.69 | 0.67–0.69 |
  | D1 + D2 | 0.69 | 0.57 | 0.58 |
  | any pair with X2b | 0.47–0.48 | 0.39–0.47 | 0.38–0.48 |

  D1 sits only 0.00002 above B0, inside the draw noise, so a big clean B0 pushes it down in ~40% of draws; X3 shares
  B0's draw and stays on top.  X2b is dead once ~50 ac97465f copies of the 33.95316 block were uploaded before it.
* **What would change this:** any strict gain ≥ ~0.0002 (3σ of the draw noise) puts a pick above every block member
  regardless of time or chemistry ties: 1 loader Toffoli a pass (+0.0018), invsqrt −0.03 Toffoli-eq, DQI −6 a shot.
  Surviving one private DQI failure needs +0.055 (P(silver) would go to ~0.95).  None is available (registry, Steps
  1–8, inv_hunt).
* f05f4d57 failure set: `setE/cmp_f05f.sh` reruns the 4,096,000-shot seed-202 panel to compare with a2171054.
* **f05f4d57 failure panel (`setE/cmp_f05f.sh`, dqisim, seed 202, the same 4,096,000 shots as a2171054):** 32 value
  failures, 0 phase (a2171054: 28); mean Toffoli 315,393.2752 (a2171054 315,393.2689).  Only 2 failing shots are common
  (449796 k = 16 and 835600 k = 17, which fail in every public decoder); the field conjugation moved all the k ≥ 23
  failures to other inputs, as a node-set change does.  Rate ≈ 0.80 per 102,400 (pooled with a2171054: 0.73), so
  lambda 0.78 for B0 in `medal_mc3.py` stands.

## Step 10 (26.12 morning): kirilltym's loaders, the 33.96564 block, sets X4 and D4

* **Board 26.12 06:17 UTC** (`~/lb_20261226_0617/`, `setE/refresh.sh`): 5,684 teams; silver rank 284 = **33.95762**,
  above every 33.953x set; bronze 568; gold 21 = 35.20728; rank 1 37.99796.  Teams above 33.9537: 307 (249 at 22:53),
  above 34.0: 169 (158), above 34.1: 104 (96).  No identical scores above 33.9537 except the new public blocks: every
  team there has its own improvement.  Trend 24.12 20:51 → 26.12 06:17: > 34.0 +19/day, > 34.1 +9/day, > 34.2 +4/day.
* **New public components** (downloads in WSL `~/pub1226e/`, `~/pub1226f/`):
  * Kirill Tymchishin (kirilltym), "Quantum Circuits | Exact Gauge + 5-Word QROM", re-shipped by youdai0429 ("33.96564
    Quantum Verified Public Lab"): **15 new loaders**, one CCX fewer in batches 2, 3, 4, 6, 8, 9, 12 (3,210 a pass
    instead of 3,217; T 12,842).  Trick: in those batches the XOR of the two top bits of each incoming word equals the
    address products a0a1, a0a2, a1a2, a0a3, a1a3 in both directions; four group indicators replace five stored
    selectors and free one work wire.  Block **A = 33.96564** (12 teams): DQI 316ce3d9, npz 0fd9ad9c (243,730,212.23).
  * Mingkang Yan, "Fewer gates, same failed shot": DQI **316ce3d9** (a2171054 with 6,397 fewer instructions, same
    Toffolis; kirilltym's audit: 0 failures on the default salt, 304,327,279,526.42).
  * manwithacat ("The Real $150K…"): f05f4d57 + ac97465f + kirilltym's 7 changed loaders + 8 older ones of the same
    counts; mizeroluckygall: 316ce3d9 + ac97465f + older loaders (33.95330); kozykappa: 316ce3d9 + ac97465f.
* **Our check:** kirilltym's 15 loaders + ac97465f, official dfthcsos verifier PASS **243,730,211.98276573**
  (λ_eff 46.86209255178623, T 12,842, Q 405), i.e. below block A's 243,730,212.23.
* **Sets** (`setE/compose.py`, member-by-member with sha prefix checks; CREDITS
  `submissions/submission_X4_D4_kt_ac97.CREDITS.txt`):
  * **X4** `submission_X4_316cpub_ac97_kt.zip` sha256 `70e96daa…9662171`: 316ce3d9 (exact public bytes) + ac97465f +
    kirilltym loaders + 064a11bf.  Top of block A against every 0fd9ad9c member; ties (by time) only with exact copies
    of the same four members — upload early.
  * **D4** `submission_D4_a217rh1_ac97_kt.zip` sha256 `3e3dadf3…0afb3c29`: D1's DQI f4a863fb (own draw) + the same
    chemistry and invsqrt, about 33.9656 when clean.
  * X3, D1, D2, X2b are superseded (the same draws, 0.0123 lower).
* **`setE/medal_mc4.py`** (board 06:17, λ 0.78 public family, λ_other 0.9, second picks, 2,000 trials):

  | genuine teams added above 33.966 by the deadline | X4 + D4 silver | bronze | none |
  | --- | --- | --- | --- |
  | 0 or 100 (block A 12 or 212) | 0.70–0.71 | 0 | 0.29–0.30 |
  | 200 or 400 | 0 | 0.71 | 0.29 |

  "none" is the double private failure (0.54²); the silver/bronze split is set by the board growth alone.
* **Loader redundancy screen, both directions (`scratch/loader_sym/symspan.py`):** every wire simulated on the 1,219
  addresses with W_{k-1} and again with W_k.  Each batch k ≥ 1 has a 5-dimensional space of symmetric incoming-word
  functions (kirilltym's five MSB-XORs, nothing more); batch 0 has none.  **0 of 3,210 CCX** are in the span of the
  other wires in both runs, 0 in span(1, address bits, symmetric functions, earlier products), 0 in span(live wires,
  symmetric functions).  So no CCX is removable by a linear rewrite; a further loader saving needs a restructuring
  of the kirilltym "four selectors" kind (wire budget), not redundancy.
* **Re-checked and still closed (exact reasons):** chemistry B=111 (continuous 23.41 mHa against 13.67), J ≠ 5
  (the ~143 high caches per loader are a fixed cost: J=4 is +420 a pass for −7 Q), Givens tree change (all words
  change, the planted relations worth ~350 a pass are lost), DQI repetition factor (R(eps+) fixed by 102,400 shots
  and delta = 2^-128), invsqrt 35Q (the next garbage wire is not quadratically determined: price > +31.4 against the
  +46 break-even).

## Step 11 (26.12 noon): kozykappa's parity carry reuse, sets X5 and D5

* **Board 26.12 07:11 UTC** (5,689 teams): silver rank 284 = 33.96561; 224 teams above 33.9674; block A
  (33.96564) has 36 teams.  Teams above 33.9537: 350 (307 one hour earlier).
* **New public components** (WSL `~/pub1226g/`): Kydyrbek Kozykorpesh (kozykappa) "VQCC | 33.96738 | Parity Carry
  Reuse" V36 — invsqrt **4638f8b9** (064a11bf with record-parity carry reuse: in two adder paths b78 is compared with
  b680/b681; when they agree two equal sign corrections cancel and one carry recomputation is skipped; Toffoli
  1,388.656 -> 1,388.406) and chemistry npz **91462ab8** (coefficient refit, words fixed: 243,730,211.98258543, below
  our ac97465f by 1.8e-7).  Kaliden Aiarys re-ships the inverse with npz 0fd9ad9c.
* **Checks:** 4638f8b9 official PASS 58,588.4610 (invsim all x: 0 failures); kirilltym loaders + 91462ab8 official
  PASS 243,730,211.98258543.
* **Sets** (CREDITS `submissions/submission_X5_D5_kz_4638.CREDITS.txt`): **X5**
  `submission_X5_316cpub_9146_kt_4638.zip` (017f3526…) = kozykappa's members exactly (ties by time inside that block:
  upload early); **D5** `submission_D5_a217rh1_9146_kt_4638.zip` (6ed842a5…) = f4a863fb + the same.  Supersede X4/D4.
* **Screens closed today:**
  * DQI a2171054 a => b implications (`scratch/dqi_cse/dqicse.cpp`, `degcheck2.cpp`): 66 CCX hold a => b on 5 x 1,024
    shots, but under `--stress` the zero-test tails break at common weights (k = 28, 30, 32; ~1.4e-4 a shot): rare-case
    handlers, as on 25.12.
  * invsqrt 064a11bf pure conditional phase blocks (`invphase/blockdep.py`): only 5 blocks with Toffolis are pure
    phase; 2 look free on random x but `dropops.py` + invsim breaks 8 / 36 small x (they guard rare small-x cases).
    The other conditional Toffolis sit in blocks with inner HMR (recomputed carries), outside this screen.
* **Tie edge:** inside the kozykappa block only a strictly better member helps: λ squeeze from 91462ab8
  (`setE/sq_ac97/run5.sh`), or −1 CCX in loader k5/k11 (142-cache schedule, step 2), or an invsqrt saving.

## Step 12 (26.12 afternoon): pair-A parity carry reuse (our invsqrt c7a2d44f), sets X6 and D6

* **Where V36 stopped.** `invphase/samefix.py` screen of 4638f8b9 for equal phase fix-ups under two
  records with no wire change between: besides V36's two pair-B sites, the only one that guards a materialised carry
  is pair A, path b666 (`Z q25 / CZ q12 q4` under b86 and under b681, ops 21695–21698).  The other pairs (b313/b321,
  b326/b276/b324/b323, b329/b325/b315, b317/b327, b2/b4) are Clifford phase-debt payments on long-lived wires: no CCX
  behind them.
* **Rewrite** (`invphase/parA_parity.py`, checks the replaced text exactly).  If b86 = b681: c6 is added straight into
  q4 (`CCX q11 q3 q4` + `CX q32 q4`, its b85 phase paid as `CZ q11 q3; Z q32`), q25 stays free at the peak, c2 moves
  to q25, c0 stays in q27 to the end, and the b660 branch no longer recomputes c0.  Parity kept in b1033 (restored to
  0 before V36's first use).  Expected saving P(b666)/4 = 0.127 Toffoli.
* **Checks.** invsim all 3,133,452 x: 0 value / 0 phase failures, Toffoli 1,388.2806, 58,583.94.  Official verifier
  PASS **58,583.96889975344** (Toffoli 1,388.28145, sha c7a2d44f…).  WSL `~/ds/parA/`.
* **No more room in pairs A/B:** `invphase/liveness.py` shows 0 free wires at the peaks of every branch of pair B
  (also V36's parity-0 branches), so its remaining c2 recompute (b673) cannot be kept; pair A path b632 has no parity
  pair (its c7 also pays the unconditional MAJ phase and feeds q27).
* **Conditional mass of 4638f8b9** (`invphase/condmass.py`, 8,192 random shots): 93.18 of 1,388.18 expected
  Toffolis are conditional: b399 if/else 16.1, pair A 8.5, pair B 8.2, b642/b643 6.8, b996 4.8, b482 2.0, 42
  single-recompute rows of the multiplier ≈ 21, the b749–b765 rows ≈ 10.
* **Sets** (CREDITS `submissions/submission_X6_D6_parA.CREDITS.txt`, builder `setE/build_X6.sh`): **X6**
  `submission_X6_316cpub_9146_kt_parA.zip` (e41e9546…) = X5 with invsqrt c7a2d44f (public ≈ 33.9682, strictly above the
  33.96738 block, same DQI draw as that block); **D6** `submission_D6_a217rh1_9146_kt_parA.zip` (51f47440…) = D5 with
  the same invsqrt.  Supersede X5/D5.
* **Keep-instead-of-recompute screen (`invphase/keepscan.py`, every x < 1,024 in the sample):** for each of the 264
  conditional CCX/CCZ of c7a2d44f, the recomputed product (or its CX-conjugated carry) was alive on some wire earlier;
  min free wires between its destruction and the recomputation, on the decision mask.  Outside the end k-flag
  erasure every hit has 0 free wires.  The apparent extra pebble in the ROOT rows (ops 27,557–32,773, 12.44
  expected conditional Toffolis) is q29 = [x < 64] (`freespan.py`, `wireval.py`): the k3 flag.  `flagspan.py`: it is
  not a linear or quadratic function of the other wires anywhere there, and it cannot be: x in [64, 256) with
  x = 0 mod 4 (k = 7) and x/4 in [16, 64) (k >= 8) give the same normalised word and the same saturated k code
  (1, 1, 1), so f is independent information.  A 5th ROOT pebble needs a new word layout (e.g. a marker bit for
  k >= 8), as the fork said.  End-region hits with free wires (`replops.py` + invsim, all x): CCX 33332 -> CX
  3,038 phase failures; CCZ 33411 / 33511 / 33662 -> CZ 280 / 492 / 259: rare-case k-boundary guards.
* **λ squeeze run5 stopped:** `EXTRA="--e2 0.0199999999976"` was in Ha while `valley2.py --e2` takes mHa (target
  0.02 mHa, infeasible).  Not rerun: X6/D6 are already strictly above the V36 block through invsqrt (+0.0009 against
  ~1e-9 from λ), so the λ tie insurance has no use now.
* **Board 26.12 08:14 UTC** (5,694 teams): rank 200 = 33.98036, 250 = 33.96735, silver 284 inside the 33.96564 block
  (60 teams); 231 teams above X6's ≈ 33.96825 (X6 ≈ rank 232); > 34.0: 177 (169 at 06:17).  New public sets add
  nothing (goodpjw2008 V41 = kt loaders + 4638f8b9; Atakan Aldemir's run is the 25.12 V13 output).

## Step 13 (26.12 afternoon): c7a2d44f patch-level screens exhausted (all in `invphase/`, every x < 1,024 sampled)

* `tofprofile.py`: forward [0, 12,470) **638.0** (all unconditional), END rotations [12,470, 13,130) 57.5, reverse
  [13,130, end) **692.6** (≈ 93 of it conditional phase payments).  The reverse's multiplier-row payments already pay
  two carry debts per Toffoli (recompute c_i, Z c_i, then the next carry's debt as CZ((a+c)(a+b)) = MAJ + a).
* `blockmerge.py` (each top-level conditional block forced twice, phase function g compared across records):
  61 blocks with Toffolis, 0 pairs with equal or affinely related g under different records.
* `debtmove.py` (49 pure payment blocks, ≈ 28 expected Toffolis): g is never in span(1, wires) at any of the 12,170
  top-level ops where the block's record holds its value (quadratic span every 250 ops: none).  No payment can move
  to a free Clifford spot.
* `mbuscan.py` (1,559 Toffoli-like gates): 0 gates whose target holds a·b (MBU), 0 constant or linear products,
  0 trivial CSWAPs.
* b399 if/else (24 / 22 static, 8.04 + 8.04 expected): two variants of the same work chosen by a random record,
  not a removable debt.
* END: each rotation bit is a 4-way shift multiplexer of stored word bits (controls q24, q18), with the products
  shared between neighbours, ≈ 1.7 Toffolis per rotation; the 33 rotations are one per turn position 2^-4 … 2^-36
  (tol at x_max = 2^-34.8), so the count is fixed by the fixed-point phase.
* `widthruns.py`: 343 runs at width 36 (4,848 ops, 135 Toffolis inside), mostly 6–16-op temporary carries on the
  36th wire; 35 qubits needs a global rewrite (registry: > +31.4 Toffolis against +46 break-even).
* Chemistry: ANGLE_k circuits are capped at QUBIT_CAP = 128 (six loaders already at 128), so loaders cannot take
  the 287 − 82 idle temporary qubits; the verifier counts mean executed Toffolis per shot, but every loader
  product is unconditional and its HMR erasure is Clifford, so this rule gives the loaders nothing.
* Public check 08:46 UTC: kalidenaiarys "Phase Blocks" = V36 (33.96738 projected); guoxiangwangs "Commuting Gate
  Cancellation" removes cancelling CX/X pairs (33,731 → 29,749 ops, Toffolis unchanged).  X6 ≈ rank 240 of 5,699
  (silver rank 284 = 33.96683); WuShiyang12138 33.96827.

## Step 14 (26.12 afternoon): the medal hinges on the private DQI draw (`setE/medal_mc5.py`)

* `medal_mc5.py` = medal_mc4 with block A = V36 (33.96738, shared draw with X6), X6 = A + 0.00087, D6 own draw,
  `--lam-d` / `--dcost` for a modified D pick.  Board 08:46 UTC, 2,000 trials, λ 0.78 (public family), 0.9 above:
  * X6 alone: silver 0.46, **none 0.54** — one private failure (−0.052 → 33.916) drops X6 out of the medals:
    1,213 teams are above 33.916 and about half of them stay clean.  X6 + D6: **silver 0.71, none 0.29** (with
    +100 genuine teams above: the same, +200: bronze 0.72).
  * A failure-free D pick: dcost 0 → medal 1.00; −0.0065 (≈ +180 Toffolis a shot) → silver 0.76 + bronze 0.24;
    −0.015 (≈ +420) → silver 0.46 + bronze 0.54; −0.030 → none 0.52.  λ_D = 0.3 at no cost: medal 0.86.
  * So any Toffoli-level gain matters far less than the decoder's failure rate; a failure-free variant pays off up to
    ≈ +400 Toffolis a shot (−0.015), not the ≈ 180 of Step 2's block comparison.
* Older public decoders with lower λ do not help: d856de9b (λ 0.58) costs +0.23 % DQI = −0.026 overall, which is
  below the bronze line when X6 fails.  manwithacat's own r51 (λ 0.283, documented zero-denominator classes of
  1e-7–9e-7 a shot each) costs 331.1e9 (+8.8 %).
* **Return-path failures (Λ right, 3 of 11): mirror localisation closed.**  Shot 100463 (seed 101) on dqi_a217.ops:
  ~60 S qubits dirty, last written at ops 164.55M–164.91M and 165.2916M (the final synthesis of S, n = 165,292,445).
  `dqifail/mirror.py`: 0.0 % of 12-op windows of the first 3M ops occur reversed among the last 3M ops, so the return
  path is not an op-level mirror of the forward pass and a forward/return state comparison cannot localise the step.
  Localising it needs a reference implementation of the decoder's synthesis (multi-day).  Stopped.

## Step 15 (26.12, 09:21 UTC board): our pair-A carry reuse is now public (Atakan Aldemir V6)

* Board 09:21 UTC (5,700 teams): rank 21 35.20728, rank 200 33.98471, ranks 250–300 = 33.96738 (the V36 block
  straddles the silver line, rank 285), bronze ≈ 33.95328.  "Yang Kuang Ou" moved 33.93702 → **33.96825** = X6's
  public score exactly (ask the user whether that is the team's upload).
* Atakan Aldemir, "QCC: Phase Checks and Shorter XOR Networks" V6 (running at 09:25 UTC, output not yet out):
  "earlier carry window … on the b666 = 1 path, two copies of the same phase with coefficients b86 and b681" =
  **the same site and the same −0.125 Toffoli per shot as our parA (c7a2d44f)**; his build computes
  d = maj(x, y, c) straight into q4 and frees q25 for carry three.  His own set uses his V5 DQI (≈ 33.956 public),
  but copies of 316ce3d9 + V36 npz + kt loaders + his invsqrt will tie with X6 up to invsqrt draw noise (±4.6e-5).
  X6 shares their DQI draw (316ce3d9), so its private place inside that block is a coin flip; nothing to change.
  To do: hash and invsim his invsqrt when the output appears; if his variant differs from ours, test whether the two
  combine.
* Other new notebooks: alexchilton "33.97 LB" ships the V36 set (v156 = 33.96738); goodpjw2008 v41 = V36-level
  (33.9674); jday96314/QuantumAI-archive (GitHub, round 6, 25.10) is the early ancestor of the public DQI decoder
  (534k T at Q 892, same extract → synthesise → convert → scan → mirror layout) — no lever for today's frontier.
* kt loader static CCX a pass: k0 243, k1 238, k5 239, k7 238, k11 238 (lb = 3 heads); k2/k4/k6/k8/k12 204;
  k3/k9/k10/k13/k14 198–199.  Coding the heads on the fixed public words stays closed (+10 mHa per head, 12-25 note).

## Step 16 (26.12 evening): new public datasets, chemistry shape lever (`chemshape/`)

**codrin18/vqcc-private-circuits** (1,711 downloads; the owner's description calls these their own circuits):
invsqrt `56b9819f` 57 qubits, 1,962 Toffolis, 125,959; DQI `c8d62721` 927 qubits, 417,411 Toffolis a shot on 4,096
dqisim shots (0 failures), 4.27e11; chemistry 9x143x44, brot 8, keep 10, 19 loaders (J=4): T 18,884, Q 420,
lambda_eff 48.02, 380.9M (official verifier).  Worse than X6 on all three tasks.

**qweqasd/vqcc-dfthc-16x63x28-init** (10 views, 235 downloads, probably pulled by the owner's own notebooks): an init
for R16 x B63 x C28 at error_2 3,522 mHa (16 local groups: 8 metal d-shells with 7-8 effective orbitals, 8 ligand or
bridge groups, no global group) and a Gauss-Newton fitter (`--target-mha 17.5` by default).  We did not run the
downloaded fitter.  `chemshape/gnfit.py` is our own LM/PCG fitter in float64 (CPU, 6.7 s a step at 9x127x45).

**Why the shape matters.**  In the verifier model the inner QROAM costs `R*C*ceil((B+1)/16) + 16*b2` Toffolis and
`15*b2` temporary qubits, with `b2 = ceil(log2 B) + 11`.  So B = 63 halves the price of a column and frees 17
temporary qubits.  Prices with lambda_eff 46.862 and X6's invsqrt and DQI (`scratchpad shape_grid.py`):

| Shape | T | Q | Overall, public-quality loaders (3,210 per 1,219 rows) | ThemBones compiler (3,612) | ours (4,143) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 9x127x45 (X6) | 12,842 | 405 | 33.94 | | 32.44 |
| 18x63x28 | ~11,480 | 388 | ~35.7 | ~34.9 | ~34.3 |
| 16x63x28 | 10,576 | 388 | 36.73 | ~35.9 | 34.99 |
| 15x63x24 | 9,808 | 386 | 37.73 | ~36.9 | 35.92 |

The shape needs a continuous fit of about 12-13 mHa (rounding to b7 costs ~14.6 mHa in quadrature for the public
pipeline and ~16.5 for ours).  Rank is no limit: the best PSD rank-K approximation of T' gives 3.9 mHa at K = 405
and 2.35 at K = 448 (`scratchpad ey_bound.py`).

**Measured (18x63x28 from the public 13.67 fit):**

| Start | Method | error_2 |
| --- | --- | ---: |
| abrupt split (`split.py`, spectral halves, top-28 eigenpairs of each block of M) | none | 3,256 |
| same | 4 exact ALS weight sweeps | 1,430 |
| same | Adam 10k (lr 3e-3) | 38.47 |
| 38.47 | Adam 60k + L-BFGS 20k, kappa 1e-5 (22 min, GPU) | **25.97** (D 1.61, -0.1 mHa per 1k at the end) |
| 38.47 | our GN, 120 steps (15 min, CPU, no D term) | 29.81 (D 147) |

The cross blocks hold only 5.3% of the squared weight, yet cutting them costs 3.5 Ha: the Coulomb part ((pp|qq)
is 12.03 of 12.18 Ha) lives on nearly positive columns that span the whole group, so the lost cross terms add up
coherently.  ThemBones' notebook says their public table came from "GPU fits (many GPU-hours)" with hard sign
constraints; our runs are tens of minutes on a GTX 1650.  Running: a 2.5-hour continuation of the 25.97 fit
(`c18`) and a continuation split (`fade_split.py`: cross blocks faded by a growing penalty before the cut).

**Result (closed, `experiments/results/2026-12-26-chem-b63-shapes-DO-NOT-REPEAT.md`).**  The continuation split is
worse than the abrupt one (in-model 42.0 mHa when the cross blocks reach zero, cut 272, 41 after 5k).  A calibration
(9x127x45, public vectors perturbed to the same post-ALS error of 1,377 mHa, same schedule) reaches 21.38 after
Adam 10k, 16.50 after Adam 60k and 14.57 after L-BFGS 20k, against 38.47, 28.69 and 25.97 for 18x63x28.  So the shape is 1.6-1.8x worse at equal
effort; its limit is about 21 mHa, while the price needs about 12-13.  qweqasd's init after ALS: 1,566 mHa,
no better than our split.

## Step 17 (26.12 evening, board 12:24 UTC): X6's level is public; picks become two independent draws (D6 + D7)

* **Board 12:24 UTC** (5,712 teams): rank 1 38.085, rank 21 (gold line) 35.207, rank 100 34.128, rank 282-336 =
  **33.96825** (55 teams), rank 565 = 33.9537 (bronze line 571).  270 teams are strictly above 33.96825.
* **The 33.96825 block is X6's cost.**  It is kalidenaiarys' "Phase Blocks" archive (scriptVersionId 388366377, zip
  59487c37…): invsqrt 6e067667 (V36 + Atakan Aldemir's earlier carry window), DQI 316ce3d9, npz 0fd9ad9c, kt loaders.
  `tools/invsim` on all x: 6e067667 and our c7a2d44f both give Toffoli 1,388.280593, margin 44,650,115 units at
  x = 2,156,114, 58,583.9376.  Same site, same saving: the two edits do not combine.  Our npz 91462ab8 is 0.25 cheaper
  than 0fd9ad9c (+1e-8 overall), far below the invsqrt draw noise.  kozykappa's new notebook (shared XORs in the DQI,
  CNOT only, plus a λ refit) starts from the same archive.
* **`setE/medal_mc6.py`** (blocks A1 33.96825 and A0 33.96738 share the 316ce3d9 DQI draw with X6; options `--delta`,
  `--lam-d`, `--dcost`; pair D6 + D7 of two independent draws):
  * X6 + D6: silver 0.50-0.68, none **0.29**.  The medal is decided by the private DQI draw (λ 0.78: P(clean) 0.46).
  * a failure-free D pick pays only if it is nearly free: dcost −0.005 → none 0-0.26, −0.01/−0.015 → 0-0.25, −0.02 →
    0.25, −0.03 → 0.55 (worse than the risky pair).  The guard costs ≥ 1.4k T (−0.05): closed again.
  * a private gain on both picks: +0.02 → none 0.28-0.30 (no change), +0.035 → 0.11-0.17, **+0.055 → 0.03** (one
    failure, −0.052, is then survivable), +0.08 → 0.01-0.02.  So +0.055 is the medal-insurance target.
  * **D6 + D7 (two independent draws) against X6 + D6:** the same none (0.27-0.30) and silver +0.04-0.06 when the
    block grows (grow 100: 0.579 vs 0.527; grow 300: 0.557 vs 0.517, none 0.433 vs 0.470).  With X6 our private draw
    is the block's: when it is clean we only tie the block.
* **D7** `submissions/submission_D7_316rh3_9146_kt_parA.zip` (b4a1fe0f…, CREDITS `submission_D7_316rh3.CREDITS.txt`,
  builder `setE/build_D7.sh`): DQI 509f6a93 = 316ce3d9 + 3 × `X q377; X q377`, the rest byte-identical to D6.
  **Final pair: D6 + D7.**  X6 stays a valid upload (same cost, the block's draw).
* Rechecked, still closed: λ_eff is pinned (X6 metrics: E_gap 3.914898000003 at its limit 3.914898, error_1 and
  error_2 both 0.02 − 4e-13); END margin (binding in k = 0, 12-10 note); DQI R (Clopper–Pearson at fixed shots);
  kickmix `R` on a data qubit randomises the phase (tested), so the verifiers have no Z-measurement path.
* Top-team sources: jday96314/QuantumAI-archive (Entangled Team, #1) is a 25.10 snapshot at 15.2 overall; Tony Li's
  public notebooks stop at 32.85 (21.11).  No new lever.
* **D7 checks.**  Official DQI verifier: `std::bad_alloc` in `reaction_depth()` (1 GB circuit, WSL 11 GB), as on
  23.12, so the check is dqisim on D7's own official default-salt shots (`setE/check_D7.sh`): 102,400 shots,
  1 value failure (k = 32, shot 95641), 0 phase failures, mean 315,391.31 (316ce3d9 level; dqisim reads 1.4–2.2
  below the official mean).  The default salt is not the board or the private salt: informative only, P(clean on
  the private salt) stays 0.46 like any copy.  D7's public score is unknown until it is uploaded; a public failure
  says nothing about its private draw (independent salts), so select D6 + D7 by hand whatever their public scores.
* **Board 26.12 13:11 UTC** (5,715 teams): 33.96825 block 77 teams (55 at 12:24), 272 teams above it; new strict
  gains just above the block (Grigoryan Sergey 33.96911 = +0.00086, i.e. one more −0.125-Toffoli-size saving, not
  public; YALICKJ 33.97521, Tatu Helander 33.97017).  New public notebooks add nothing (Sabreen Elkamash's audit of
  the 9.12 33.62524 portfolio, two copies of the 33.96825 sets).
* **medal_mc6 on the 13:11 board (D6 + D7, 2,000 trials):** at block level silver 0.55–0.58, none 0.28–0.30
  (0.40–0.46 if the block grows by 400); with a strict gain of **+0.0009**: silver **0.70–0.72**, none 0.23–0.31.
  So any verified gain above the block's draw noise (≥ ~2e-4: σ ≈ 9e-5 for the difference of two files) is worth
  about +0.15 silver; +0.007 adds nothing more.
* **Screens for such a gain (closed today):**
  * DQI "isolated degenerate" CCX 118297191 (and its return mirrors 152.56M–154.30M): the last AND of a 24-bit zero
    test, a = 16 bits zero, b = 8 bits zero.  b without a: 88 of 21.9k nonzero shots (1/256, random); a without b:
    expected 0.33 there, so the 0 seen is luck.  CCX → CX would fail at ~1.5e-5 a shot (~1.6 per 102,400).  The
    chained "zero-violation" candidates decay ×2 a link (171, 95, 37, 25, 10, …): rare cases, not identities.
  * `scratch/dqi_cse/condmerge.cpp` (exact merge G^c1 … G^c2 = G^(c1 xor c2) for CCX/CCZ/CSWAP with syntactic
    commutation): 316ce3d9 has 217,200 repeats of an identical gate, every one blocked by a flipped control (4 by a
    read CCX target): 0 merges.  Conditional mass: 43,555 CCX + 4,126 CCZ inside conditional pushes, executed in ~96 %
    of shots (static 317,265 against mean 315,391): no 50/50 records to pair, unlike the invsqrt parity sites.
  * Chemistry C = 44 (Sabreen Elkamash's audit 2 idea, −78 state-prep T): closed on 12-06 (error_2 minimum 20.57 mHa
    at the loader words, λ ignored).
* **c18 finished** (18x63x28, Adam 400k + L-BFGS 100k from the 25.97 fit, 2.9 h on the GTX 1650): best error_2
  **24.143 mHa** (D 1.08), flat over the last 10k L-BFGS steps; checkpoint `~/chemshape/c18_fit.npz` (WSL).  Far above
  the ~12–13 mHa continuous fit the shape needs; confirms the 12-26 closure.
* **Zero-test chains, exact risk model** (a2171054 ops 118,867,401–419, `scratch/dqi_cse/opwin.awk`): a linear AND of
  20 negated bits into q245; the intermediate ANDs are erased by HMR with `CZ a b if b106023` fix-ups and read
  nowhere else.  CCX → CX at link j (plus Z instead of CZ in its fix-up) drops one bit from the AND: wrong only when
  the tested value is exactly that bit, ≈ 2^-20 a shot ≈ +0.05 failures per evaluation for each Toffoli saved.
  +0.0002 (6 links) would cost λ +0.3 (P(medal) −0.08 for silver +0.07).  Closed.
* **Chemistry error budget vs λ_eff** (`setE/sq_ac97/kkt_mult.py`, at 91462ab8, sign face, JAX x64): the point is
  stationary (relative residual 1.5e-4); multipliers μ_e1 = −0.0013 /mHa, **μ_e2 = −0.0397 /mHa**, μ_gap = +5.92 /Ha
  (= (Λ − E_gap)/λ_eff).  One more copy (C = 46: +78 T, +0.6 %) would need ~14 mHa of e2 slack to pay; the extra
  rank gives < 1 (C = 45 → 44 moved the error_2 minimum by 1.0).  λ_eff ≈ √(2 E_gap Λ) is pinned by the E_gap floor,
  not by the fit's accuracy: better fits pay only through smaller shapes.
* **Larger groups at the same words** (1,143 = 3 × 381, verifier formula by hand): b2 = ceil(log2 B) + 11 grows
  18 → 20, inner temporary qubits 287 → 319, Q 405 → 437 (+7.9 %), T +10.  Paying that needs ≈ 14 fewer copies
  (C 45 → 31) on 381-vector groups whose current content is three rank-45 blocks with no spectral gap below 46.
  B = 127 (the last b2 = 18 size below 128) stays the optimum; smaller groups were closed on 12-05 / 12-26.
* Also re-checked today: pair A path b632 has one sign correction per carry (b79–b86), no second record to pair
  (Step 12 stands); kali's 6e067667 vs our c7a2d44f differ only in the parity bit name (b1035/b1033) and the order of
  a few Clifford ops — the same rewrite.

## Step 18 (26.12 evening, board 14:18 UTC): four more screens closed; a strict gain is now worth +0.15 of P(medal)

* **Board 14:18 UTC** (`~/lb_20261226_1418/`): 5,719 teams, silver ≤ 285, bronze ≤ 571, gold 21 = 35.20728,
  rank 1 38.08534.  Block **33.96825 = 101 teams** (77 at 13:11), **278 teams strictly above it** (7 silver places of
  slack inside the block).  Best public notebook is still 33.96825 (no new public component).  New private
  improvements just above the block: Kunal Aarse 34.11559 (+0.142), tomo2677 33.98558, Anubisyy 33.98030, Anh Lam
  33.97617, yu_kuo14 33.97329, Subin An 33.97221, Mark Conway 33.97001 (+0.0018 = one loader Toffoli or two
  invsqrt sites), sarfaraz mulla 33.96899.
* **medal_mc6 on 14:18, D6 + D7, 2,000 trials** (λ 0.78):

  | scenario | delta 0 | delta +9e-4 |
  | --- | --- | --- |
  | board as is | silver 0.558, bronze 0.136, none 0.306 | silver 0.695, none 0.305 |
  | block +300 copies | silver 0.549, none **0.451** | silver 0.701, none 0.299 |
  | +100 genuine, block +300 | silver 0.492, bronze 0.054, none 0.453 | silver 0.699, none 0.298 |
  | +200 genuine, block +300 | bronze 0.543, none 0.457 | bronze 0.710, none 0.290 |

  With a growing block, a clean pick that falls below the block (draw noise, 50 %) lands below bronze; a strict gain
  ≥ 2e-4 removes that coin flip.  So any exact gain ≥ 2e-4 is now worth ≈ +0.15 of P(medal) and +0.14 of P(silver).
* **DQI never-firing Toffolis are low-k handlers, not dead** (`scratch/dqi_kfire/`: `cands.py`, `dqikfire.cpp` =
  dqisim_dbg + `--watch/--khist`): the 43 gates of a2171054 that never fire in 102,400 normal shots (43 T a shot)
  fire in stress mode at max k 18 (2), 19 (24), 20 (2), 21 (13), 32 (2), and in **every** shot of their k class
  (e.g. tid 239773 on all odd k ≤ 19, 261276 / 270187 on all even k ≤ 18).  Removing any of them breaks all shots
  with k = 18 or 19 (+0.28 / +1.11 failures an evaluation).  None is confined to the unsupported k ≤ 17.  Closed.
* **DQI scan skip rule** (ops 129,999,880–130,000,240 of a2171054): the 12 mask bits b98347–b98358 are an invertible
  linear image of the position's MBUC word (b15324–b15335); a priority chain picks the pivot, b98346 = OR, and the
  block (10 CCX + CCZ) runs iff M_j ≠ 0 (P 4095/4096).  The parity ⟨u, M'⟩ is gathered into the pivot by
  conditional CX and swapped into q590; the zero test is two 6-input ANDs + CCZ = 11, the minimum for a 13-input
  phase.  No wider skip exists (with M_j ≠ 0 the phase depends on quantum data).  Closed.
* **Chemistry: Givens tree adapted to localized vectors** (`scratch/chem_tree/deadgate.py`): the public u are
  localized (participation ratio median 2.6, top 5 components 96.8 % of the weight) but carry long tails (28
  components to leave < 1e-3).  At the brot-7 rounding threshold sin²(π/128) = 6.0e-4 for an empty subtree:

  | tree | live | zero | dead (free) | dropped weight median |
  | --- | ---: | ---: | ---: | ---: |
  | public (depth 3, root degree 7) | 91.8 % | 5.7 % | 2.5 % | 0 |
  | MST on co-occurrence | 87.9 % | 7.4 % | 4.7 % | 1.6e-4 |
  | star, heavy first | 47.2 % | 52.8 % | 0 % | 1.9e-3 (above rounding noise) |

  +2.2 % free words ≤ 0.5 % of loader information, for a full re-rounding and new loaders.  Closed.
* **Chemistry KKT** (Step 17) and **C = 44** (12-06 continuous refit: ~14.9 mHa continuous + 14.8 mHa rounding in
  quadrature ≈ 21.0 > 20) re-checked: closed.
* DQI failure guards re-checked against Step 6 (projective node charts miss 2^24 + 1 points; ≥ 1.4k T for the tests
  alone against a 400 T budget): closed.
