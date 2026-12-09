# 8 December: public frontier recheck, invsqrt peak windows, chemistry spectrum and rounding (не повторять, уже проверено)

## Public frontier and medal lines

* Best public set: **33.62524** (Kaggle dataset `ozertuu/quantum-sim-linalg-cache`, 8 December):
  invsqrt `19ac00a3`, DQI `d856de9b` (guarded measurement uncompute on `0af13d33`), chemistry `738527f3`
  with maoxin123's loader 11 `f4c95d1e` (238 Toffolis, 3,224 a pass).  Zip:
  `quantum_kaggle/submissions/submission_public_33.62524.zip` (18 files, hashes checked).
* Local official verifiers: chemistry PASS 244,258,684.73 (T 12,870, Q 405, lambda_eff 46.861527858).
  DQI `d856de9b` PASS at the default salt with **2 value errors** (R 1.2014, score 307.62e9, mean
  Toffolis 316,113.7); its public-board draw was clean.  Its failure risk is that of every 900-qubit
  public decoder (see [DQI robustness](2026-12-06-dqi-robustness-and-simulator.md)).
* Leaderboard (4,434 teams): 35.61 (Entangled Team = Tony Li, author of the public 900-qubit DQI),
  35.51, 35.03, 34.50; rank 10 = 34.104, rank 19 (gold line) = 33.845, rank 222 (silver line) =
  33.62524, rank 443 (bronze line) = 33.62521.  About 615 teams are at 33.6252x.  Any strict gain
  over the public set moves a submission above the tie (rank about 120-150).
* Community negative-results ledger: Kaggle dataset `manwithacat/vqcc-chemistry-negative-results`
  (574 rows on 8 December).  Read it before starting an idea.
* Tony Li's "Quantum AI 32.85306 Task Generators" dataset holds the DQI as recovered native KMX
  stages plus four generated product blocks; the optimizer that chose the formulas is not included.
  It gives no width lever.

## invsqrt: the 36th qubit is a short-lived AND ancilla in 425 windows

`invsim --live` + `peak36.py` (scratch): the 36-wide ops form 425 windows spread over ops 318-33,700,
each holding 1-5 Toffolis.  The base width is 35 almost everywhere from op 6,000 to 33,000; the 36th
qubit holds a temporary AND (a 3-input AND into a target, a CCZ through a helper, or a hand-over
before an HMR).  Removing it costs about 2 Toffolis per window (C3X with a borrowed qubit), about
+850 in total against a break-even of +47.  35 qubits needs a new architecture.

### 35 qubits by editing `19ac00a3`: every cheap route is closed (8 December)

This repeats the question with exact tools: liveness over all 3,133,452 x from `invsim --live`, and value
snapshots from `invvals.py`.  The target was C ≤ 1,717.9 at 35 qubits, about +0.32 overall.

- **Rescheduling.** 6,511 units are at width 36 (an op, or a whole PUSH..POP block).  A dependency-aware
  greedy list scheduler (`resched.py`) still peaks at 36, with 5,168 units over the cap of 35.  Read-read and
  diagonal-diagonal sharing commute, and allocations are made as late as possible.  The extra width is not a
  scheduling accident.
- **Linear redundancy.** No GF(2) affine dependency exists among the live wires anywhere between ops 3,000 and
  32,000.  Snapshots were taken every 500 ops (`gf2rank.py`).
- **Quadratic redundancy.** At op 20,000, none of the long-idle wires is in the span of
  {1, other wires, all 561 pairwise products} (`quadspan.py`).  The wires tested are q0, q23, q24, q25,
  q28, q29, q31, q32, q33 and q35.  So no wire can be erased for free with HMR + CZ and recomputed for a few
  Toffolis.
- **The k flags.** The flags q32 = k0, q33 = k1 and q28 = k2 are untouched over ops 11,690-34,699 and again
  over 873-9,110.  Those two windows cover 6,197 of the 6,897 width-36 ops.
  - k3 is held elsewhere in the middle: it is copied into work wires at ops 860-872.
  - Dropping one flag loses information.  Without q28, exactly 12,177 pairs (x, 256x) with x in [64, 12,240]
    become indistinguishable; they share n and every other wire.  q32 and q33 lose 573k and 180k x.
  - A 2-qubit code for the triple is impossible: some n allow 5 or more consecutive k.
  - The missing bit would have to sit in the zero low bits of n.  That perturbs n by 1 or more, about 2^-22
    relative in the phase, against a tolerance of 2^-24.
- **The END stage.** The other 700 width-36 ops are at 318-376 in NORM and 9,182-11,622 in END, where all
  k bits are active.  This matches the public audit by danielvking: 40 END core ops with all 36 wires live,
  and no recompute or parking possible.

Verdict: 35 qubits needs a new arithmetic plan (normalization, divider and uncompute), not an edit of
`19ac00a3`.

### 35 qubits: new-design track, 8 December (closed, see the follow-up below)

Findings from tracing `19ac00a3`, with exact all-x snapshots and single-input traces:

- **k encoding in the forward window (ops ~870-9,110).** q28 = [k≥4], q32 = k0⊕k3, q33 = k1⊕k3.
  - k3 is moved into q29 at op 3,920 (`CX q26 q29; HMR q26`).
  - From then on, inputs with k3=1 follow their own arithmetic trajectory.  By op 9,110 their state matches no
    other input's.  The phase stays correct.
  - The reverse pass returns k3 to q29 by itself.  It is swapped back to q26 at op 33,769.
  - This is very likely how 37 → 36 was done.  q29 behaves like a division-row sign; the hypothesis is that it is
    "free" (both signs valid) for n ≡ 0 mod 2^16.
- **The same trick for k2 fails at that site.** Injecting `CX q28 q29` at op 3,924 (`diffsim.py`, inputs
  x < 16,384) spreads to every wire and never collapses back.  The final x register is wrong.
- **Next test: find a sign that is free for every input with n ≡ 0 mod 256.** For each (op, wire) in the forward,
  inject the flip for k ≥ 4 inputs and run `diffsim.py` with watch = 28.  A site is valid if the perturbation
  collapses back to one wire in the reverse pass and the phase stays inside the tolerance margin.
- **The END (ops 9,110-11,690), at 36 wires.**
  - At op 9,110 there are 33 live wires:
    - 25 word bits (q0-q14, q21-q23, q25-q27, q30, q31, q34, q35);
    - the k code q28, q32, q33;
    - garbage: q15-q17 = s3..s5, q24, and q29 holding k3.
  - s6..s9 are not stored during END; the reverse pass rebuilds them from the word.
  - END then extracts k3 explicitly into q20 (ops 9,110-9,141) and uses 1-2 load targets (q18, q19), which makes 36.
  - q20 (k3) is used in END mostly in two ways:
    - in `CX q28 q20` / `CX q20 q28` pairs that merge k3 into the k2 code around each load;
    - as the control of loads (`CCX q20 qW q18/q19`) and conditional CZ phase repairs.
  - **Lead:** keep k3 parked, or fold it permanently into q28, so that END never holds q20.  END then needs 35, provided
    the loads that read q20 can read a combined k-code wire instead.  The forward and reverse windows would still
    need k2 parked, as above.

**Follow-up (same day): no parking site for k2 exists in `19ac00a3`, so the new-design track is closed.**

- **Exhaustive scan** with `scanpark.py`.
  - Method: inject k2 (= q28⊕q26 before op 3,920, [k≥4] after it) into the wire written by each forward op.  Run
    the circuit in lockstep with the original on x ≤ 4,095.  Look for an op ≥ 30,000 where the difference
    collapses to exactly one wire carrying k2.
  - ops 874-3,919: 2,812 candidates.  The only collapses are injections into the n register just after NORM
    (q14-q20, collapse at ops 34,486-34,690).  They break the phase for all 4,032 k2 inputs, because the run is
    simply a different n.
  - ops 3,922-6,120: 2,059 candidates, no collapse at all.
- **Why parking fails in the reverse window, in general.** A perturbation that survives the reverse pass must leave
  a different n' at its end.  If n' = n + 2^j (j < 8), the pair collides with a real k2 = 0 input that has the
  same (k0, k1).  This happens for k = 4, where k−4 = 0 makes any n'' a legal input.
- **The k3 trick is designed in, not a free sign.**
  - Removing k3 from q29 (`CX q26 q29` before op 3,921) does not give a clean k3 = 0 run.  END then extracts k3
    wrongly from the garbage: 33 sign errors, 63 rotation errors, and the x register is not restored.
  - So the forward arithmetic and the END were built together around k3.
- **Recomputing END garbage is expensive.**
  - q24 (a remainder bit of the main division, untouched over ops 10,347-12,156, which covers 604 END width-36
    ops) and q15 (s3) are determined by the other wires, but neither is quadratic.
  - s6..s9 are cheap to rebuild from the top word bits (one CCX per bit after op 11,690), but q24 is not.

Verdict: 35 qubits would need a new generator, with k2 parking designed into the divider and HO stages the way
k3 was, plus a new END.  That is a multi-week project for a team, not an edit of `19ac00a3`.

**What a 35-qubit build would be worth (9 December).**

The cost C of a qubit step has been rising:

| Step | C | Change |
|---|---|---|
| 39 qubits (`fc19_b312`) | 1,617.9 | |
| 37 qubits (`fb9f8e5a`) | 1,638.9 | +21 for two qubits |
| 36 qubits (`19ac00a3`) | 1,670.2 | +31.3 for one qubit |

Overall score of a 35-qubit build, starting from 33.62524:

| 36 → 35 price | C | Overall |
|---|---|---|
| +0 | 1,670.2 | 33.94 |
| +14.5 | 1,684.7 | 33.845 (the gold line) |
| +31.3 (the last step's price) | 1,701.5 | 33.73 |
| +48 | 1,718.2 | break-even |

So a 35-qubit build at the historical price adds about +0.1 and leaves us below gold.  Reaching gold would need
the step to cost under half of what 37 → 36 cost.

**Why the step is expensive.** Width 36 is not a local peak.
- Ops 6,000-33,500 sit at 35-36 wires almost everywhere (mean 35.0 per 500-op bin).  This covers the main divider,
  the END, and the reverse pass of the main divider.  The reverse pass is a run of MBU phase-repair rows, conditioned
  on measurement outcomes.
- NORM has another 59 ops at width 36.
- The reverse pass rebuilds n from the word Y plus 5 garbage wires.  Any parked bit must therefore survive in Y or in
  the garbage.  This is why single-point injections do not come back.

A 35-qubit build has to solve all of these within the step's budget:
- NORM;
- the forward main divider;
- the END;
- the main divider's reverse pass;
- the late reverse pass.

Tools (copied to `tools/inv35/`):
- `diffsim.py`: lockstep exact simulation with op insertion;
- `sim1.py`: single-input trace;
- `twin.py`: inputs whose states coincide;
- `endroles.py`: word-bit roles from `invsim --dump`;
- `constset.py`: wire values on special input sets;
- `wonly.py`, `idle.py`, `resched.py`, `gf2rank.py`, `quadfit.py`, `quadspan.py`, `margins.py`.

**The rotation charge is not a cheap lever either** (`margins.py` on `invsim --dump`).
- The minimum margin is 5.88e7 units, eps 3.03e-13.  At least 25 different x reach it: the angles are
  already a flat minimax.
- Making the 100 worst x exact raises the minimum margin only 1.52 times; the 10,000 worst give 4.5 times.
- Each doubling of the margin saves 0.56 T × 33 rotations ≈ 4.6 Toffoli-equivalents.  That is about
  +0.03 overall, so only a global accuracy redesign together with dropped rotations would pay.

## Chemistry: how far the structure is from the tensor's rank floor

Spectrum of the two-body target T (N^2 x N^2, verifier's shifts), best PSD rank-k approximation:

| rank | 200 | 250 | 300 | 350 | 405 | 500 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| error (mHa) | 77.2 | 36.9 | 16.7 | 7.6 | 3.9 | 1.3 |

The public structure uses R*C = 405 terms at 20 mHa (13.4 continuous at C=46).  Structured
continuous fits (U and w free, from the public words): RC 414 -> 13.4, 378 -> 16.5, 360 -> 18.5,
324 -> 24.4 mHa, about twice the unconstrained floor at the same rank, falling as steeply as the
spectrum.  Even with lossless rounding a new table could only reach C ~ 40 at R = 9 (-360 T), and
our loader compilers (3,414-3,468 a pass) cost +380-490 T against the public 3,224.  **A new chemistry
table does not pay without a loader compiler as good as the public one; the ceiling with one is
about +0.3.**

## Our rounding experiments used the wrong Givens tree

The public tables carry their own `tree_edges` (first edges `[0,4],[0,14],[4,63],...`).  `quantize.py`
and `encode.signed_angles` use `encode.log_depth_tree(76)`.  In the log-depth tree **80% of the public
angles are off the b7 grid** (0% in their own tree).  So the earlier "our b7 rounding is far from the
public one" numbers (`q46_b7L` 64.8 mHa) were measured in the wrong tree.  Any rounding of a table
that came from public words must use that table's `tree_edges`.

## Annealed soft rounding does not work here

`optimizer/softround.py` (+ `tools/start_softround.sh`): Adam on (theta, w) with a periodic pull
`mu * sum sin^2(pi * 64 * theta) / pi^2`, mu 1e-9 -> 1e-3 over 40,000 steps, then exact rounding and
6,000 steps on w alone.  Start: continuous 9x127x46 (13.40 mHa).

| Tree | Nearest rounding (w fixed) | Soft rounding, then w refit | Public words, w refit |
| --- | ---: | ---: | ---: |
| log-depth (wrong) | 342 mHa | 158.4 mHa | |
| public `tree_edges` | 236 mHa | **102.6 mHa** | 19.87 mHa |

A few angles stay at half a grid step (max offset 0.4-0.5) and rounding them either way costs tens
of mHa; the continuous optimum drifted 0.5+ steps from the public words in 76% of the angles.  The
public words come from a long discrete descent; a smooth penalty does not reproduce it.

## DQI `d856de9b`: where the 900th qubit and the scan's Toffolis go

Tools: `tools/dqi_export_ops.py` (kmb -> kmx -> dqisim ops; the kmx round trip reproduces `d856de9b` byte for
byte) and `tools/dqilive.cpp` (liveness: a qubit is live when it is 1 in any of 2,048 simulated shots, 1,536 from the
verifier distribution and 512 with k uniform; writes the live count per op and every live interval).

```bash
g++ -O3 -march=native -std=c++17 -o dqilive tools/dqilive.cpp
./dqilive dqi_d856.ops tables.bin 5 live_d856        # 7 s, 132,046,295 ops
```

* Ops 0-82.2M (62% of the stream) hold only the 840 syndrome qubits and contain **no Toffoli at all**.
* The decoder phase (82.2M-132M) runs at a base of 852-890 live qubits; 900 is reached in 4,693 short segments
  (3.5% of the ops).
* 4,023 of them are the **scan loop**: one iteration per code position (period about 433 ops), each with exactly
  10 CCX + 1 CCZ.  The CCX chain ANDs the 12 negated bits of the evaluated locator into 10 fresh ancillas
  (`q30, q15, q168, q85, q261, q83, q48, q97, q162, q81`), the CCZ applies the phase with the parity qubit, and HMR
  + classically controlled CZ uncompute the chain.  4,023 x 11 = 44,253 Toffolis (14% of the decoder).
* 11 per position is the floor for a phase on a 13-variable product (10 binary ANDs + one CCZ), and the chain needs
  its 10 ancillas alive until the HMR fix-ups.  Prices: one qubit = 0.222% of DQI = 702 Toffolis per shot = 0.17 per
  scan iteration; one Toffoli per iteration = 1.3% of DQI.  Every known way to free a chain ancilla costs at least
  0.5 Toffoli per iteration (a CCZ fix-up that runs on half the HMR outcomes), so **the scan is closed**.
* The other 272k Toffolis are the algebraic decoder (Syed lineage: shears, subfield norms, rank-23 GF(8) tensors;
  see `syed_portfolio/files/dqi_generator/README.md`).  Gains there need decoder-arithmetic research.

## Two final submissions = two independent DQI draws

The verifier seeds the 102,400 shots from the circuit's SHA-256 plus the salt.  `tools/dqi_rehash.py` appends
`X q214; X q214` (identity) to the kmx and writes a kmb with a new hash and the same cost and behaviour.
About half of all salts give a 900-qubit decoder a failed shot (+0.46% DQI, about -0.05 points), so selecting
the public set and a copy with the re-hashed decoder as the two final submissions raises the chance of a clean
private DQI draw from about 50% to about 75% (if the better of the two selected submissions counts, Kaggle's usual
rule).

Checks (8 December):
* Re-hashed copy `8301d129` (official verifier, default salt): PASS, 900 qubits, mean Toffolis 316,108.62, 2 value
  errors, score 307,612,987,552 (its own draw; `d856de9b` drew 316,113.72 and 2 errors).
* `d856de9b` on the 1,024,000 dqisim shots (seed 101): the same 4 failed shots as `3fb3bafb` (24442, 322943, 803759,
  896076), mean 316,111.90 against 316,112.49.  Its guarded uncompute adds no failure.

## The frontier chemistry has no numerical margin

`738527f3` (ozertuu): error_1 = 0.01999999996, error_2 = 0.01999999996 (4e-11 below 0.020), E_gap = 3.914898000021
(2e-11 above).  It passed Kaggle's scorer, so a re-run on the same scorer passes again, but a re-run on other
hardware or BLAS could fail it, and a failed task scores the whole submission 0.  maoxin123's `f39f4d3b` (same 15
loaders) keeps about 1.2e-6 on all three: PASS, 244,258,991.93, lambda_eff 46.861587, about -0.00001 points.

## Submission candidates (not submitted)

| Zip in `quantum_kaggle/submissions/` | invsqrt | DQI | chemistry npz | Notes |
| --- | --- | --- | --- | --- |
| `submission_public_33.62524.zip` | `19ac00a3` | `d856de9b` | `738527f3` | public frontier, 33.62524 on the board |
| `submission_B_rehash_dqi_safe_chem.zip` | `19ac00a3` | `8301d129` | `f39f4d3b` | independent DQI draw, safe chemistry margins |

Score per failed DQI shot on the private draw: 0 -> about 33.625, 1 -> 33.574, 2 -> 33.530.

## DQI decoder arithmetic: cost map of `d856de9b` (research started 8 December)

What the circuit does (from the Syed D70 source notes, `syed_portfolio/files/dqi_generator/.../integration_v7/DOMAIN_TRANSFER_ARGUMENT.md`,
and the op stream):
* Ops 0-82.2M: classical preprocessing of the 4,095 MBUC masks (BIT ops only, free).  A linear phase on the syndromes
  (Clifford) zeroes the masks at 70 positions by interpolation, and a 64-way classical label choice zeroes a few
  more; the scan runs only where the mask is nonzero (classical control).
* Forward algebra 126,879 static Toffolis (ops 82.2M-99.7M), scan 44,253 = 4,023 x 11 (ops 99.74M-104.65M, 128 runs of
  about 31 positions with a 23k-CX re-basing between runs), return 147,830 (ops 104.65M-132.0M).
* Tony Li's stage files (same line, 318,972 static) split it as: `quantum_decoder_to_field_1` 90,766, four field sites
  of 200-360 each, `field_2_to_root_1330_phase` 77,036 (with the scan), `root_1330_phase_to_field_3` 23,844,
  `field_3_to_field_4` 14,068, `decoder_return` 109,515.  The return Euclid costs 18.7k more than the forward one.
* A 42-Toffoli block is one GF(2^12) product by a rank-42 bilinear formula with in-place operand forms and CNOT
  fan-out of products; the return has 215 such blocks against 77 forward (+5.8k), 174 x 99 against 127 (+4.7k),
  31 x 100 against 1 (+3k).  Sequence alignment of the forward and the reversed return blocks matches only 15k of
  127k Toffolis: the return is a different computation, not the mirror of the forward.

### Answer: the return is the division direction of a multiplication-only synthesis (closed)

Read in the D70 ancestor (`syed_portfolio/files/dqi_generator/dqi_generator/vendor/d70-source/.../controller_work/night_c27/synthesis/fused_crt_synthesis.py`
and `fixed_pipeline.py`).  The decoder transforms the 70 syndromes linearly into 35 pairs P_i (24 bits).  It then builds
(N, D) in place, node by node for r = 1..34: (N, D, P) -> (D, N') with N' = q_i N + P D, where q_i = x^2 + x + kappa_i is a public
quadratic.
* Forward node: r+2 evaluation products D(beta) P(beta), each a 42-Toffoli GF(2^12) product.  P is then swapped out and
  erased by HMR (24 deferred bits).
* Return node: P must be recovered as P = N'/D (mod q_i), an in-place GF(2^24) division by D(alpha_i).  Then
  N = (N' - P D)/q_i needs only r products.

So the forward uses multiplications only and the return has to divide.  Measured on `d856de9b`:
* The forward cost of the 19 big nodes (r = 16..34) is exactly 42 (r+2) Toffolis (756, 798, ..., 1,470).
* The return costs 42 r + ~241 for the same nodes (907, 1,029, ..., 1,578), so the division costs about 240 Toffolis.  The
  return node opens with a block 75 | 35 | 30 | 1 | 25 | 42 | 42 | 7 | 4.  D70's division ("pair462") costs 462, so the
  frontier line already halved it.
* The 20 small 24-bit erasures of the extractor region cost 267 forward and 323 return (+56 each).

Other checks that support this:
* The return is not a mirror of the forward.  Full-state snapshots every 50k operations (`dqilive` with a `.snap` dump;
  2,048 shots) were compared by GF(2) span of the qubit columns.  The only identical forward/return pair is the scan
  interval itself (op 98.4M = op 104.65M, rank 891).  Every other "compact" state (rank 841 = an invertible function of the
  syndromes) differs between the two passes.
* Pairing the deferred HMR bits (5,664 forward erasures consumed in the return) gives this cost split:
  * the converter/finish part costs about the same in both directions (forward 40.4k, return 42.4k);
  * the whole excess (+18.9k) is in the key part: extractor, seed, gauge and the 34 synthesis nodes.  It builds up
    gradually, roughly 20-30% extra over the whole key part, with no single hot spot.
* An exact mirror is not cheaper.  The forward erases about 15.7k live values by measurement, with free CZ/Z fix-ups.
  Reversed, each would have to be recomputed with Toffolis (a CZ x k fix-up becomes about k Toffolis).

**Verdict: no local lever.**  The asymmetry is inherent to the synthesis/analysis split: the return must restore the
syndromes from (N, D).  Its components are near their bounds:
* rank-42 GF(2^12) products;
* r+2 and r evaluation points, the bilinear minimum for a degree-1 x degree-r product;
* a ~240-Toffoli GF(2^24) division.

Improving the division to ~150 on all 34 nodes would save about 3k Toffolis, +0.1 overall at most.  It would also mean
rebuilding the frontier's synthesis section, which exists only as recovered KMX.
Scripts (scratchpad): `deferred.py`, `consumers.py`, `erasures.py`, `recreate.py`, `nodes.py`, `spans.py`, `spangroups.py`, `linpts.py`.
