# 23 December: the public 33.918 set — what improved, verified locally, and what it teaches

Question (user, 23.12): download the new public set, find what was improved, learn how to improve further.
Scripts and outputs: `scratch/public_1223/` (README there).  Downloaded files: `quantum_kaggle/external/public_1223/`.

## Source and local verification

* Notebook lijiancheng123/33-91788-lb-one-toffoli-two-jobs-in-36-qubits (V24, 23 Dec), output `submission.zip`
  sha256 `7087a4f0…`; public board 33.91788.
* Official verifiers, run locally under `python -I`:
  * invsqrt `f242c802`: **PASS 58,696.668** (Q 36, Toffoli 1,391.125, 33 rotations at eps 2.126e-13, T 4.5,
    worst error 0.9998 of tolerance; 200,540,928 shots, 3.5 min).  Byte-identical to the author's report.
  * chemistry: the 15 loaders are byte-identical to ours (`5bca5b7a` … `0c795ad2`); only `submission.npz`
    changes (`0fd9ad9c`): **PASS 244,109,795.18** (lambda_eff 46.8620926, e1 = e2 = 0.019999999).
  * DQI `a245d193` (maoxin123 "M15"): dqisim on the exact official default-salt shots, 0 failures (below).

| track | ours (33.632) | public (33.918) | cost | overall |
| --- | --- | --- | ---: | ---: |
| invsqrt | `19ac00a3` 60,127.79 | `f242c802` 58,696.67 | −2.38% | +0.27 |
| DQI | `d856de9b` ≈305.03e9 (board) | `a245d193` 304.627e9 (default salt, 0 fails) | −0.13% | +0.015 (private: +0.003) |
| chemistry | `acbd480e` 244,111,063.57 | `0fd9ad9c` 244,109,795.18 | −5e-6 | +0.00002 |

## invsqrt: where the 42 Toffolis came from

Resources: Toffoli 1,433.25 → 1,391.125 (−42.1); rotations + T 236.97 → 239.34 (+2.4); Q 36 both.

**Layer 1, a new template (maoxin123 R24-1, 22 Dec, `bb1ada0b`, 1,410.12 Toffoli, cost 59,357).**  Stages at
Q 36 (their README): NORM (to [1,2) plus a 4-bit exponent s4) → ROOT_K9 (exact 9-bit seed, 88 T) → DIV1 + DIV2
(restoring division with HMR uncompute) = FE 754.9; H1 (second-order correction on the top 10 bits of u20) 130.7;
BM (exact odd multiplier) + END_W26 (33 LP rotations + 1 T) 537.9; rotations 238.4 Toffoli-equivalents.  The
architecture holds x transformed in place (s4 + v6 + u20 = 30 wires) plus 6 clean ancillas.

**Layer 2, about 25 local edits by six authors on 22–23 Dec, 1,410.12 → 1,391.125.**  Each gives 0.25–1.5
Toffoli; all are schedule-level, none is a gate-level redundancy:
* carry pebbling on borrowed wires: an idle wire is measured, serves as a fourth carry wire in 17 additions and is
  rebuilt from a shared product, its sign repaid by later Z/CZ (Atakan V6: −1.75); one qubit holds the
  intermediate products of the adders, 13 ripple adders rescheduled (wellkilo V11);
* measurement placement so that the sign fix-up is a CZ on wires that are still alive: low carries measured
  later and corrected on the spot (V12), three penultimate carry measurements moved just past the last one of
  their rows, so "the old majority becomes a quadratic on the updated sum wires" (V17: −1.19);
* qubit multiplexing: one qubit records different small-input conditions in turn (V6–V8: −3.5 together);
* flags: small-input flag from two products; the <16 and <4096 flags paired; the final shift compressed to
  eight flags; CNOT basis changes so a paid CSWAP acts on a parity (kalidenaiarys);
* product reuse: a product computed twice 508 instructions apart kept on a borrowed wire (areebbb V47: −1);
  DIV2 products moved through an idle data line with CNOTs via two local linear identities (V18–V24: −5);
* phase: complementing a rotation's control adds a constant, so 33 angles + 1 constant are fitted by an LP over
  all 3,133,452 inputs (spare tolerance 2.16 → 2.43e-12 turns); refit after every structural change (V3: −28 cost).

Profile (`invprofile.py`, 16,885 inputs; Toffoli by part):

| part | ours `19ac00a3` | public `f242c802` | Δ |
| --- | ---: | ---: | ---: |
| compute (before the first rotation) | 645.5 | 635.0 | −10.5 |
| phase block | 64.0 | 62.5 | −1.5 |
| uncompute | 723.8 | 693.7 | −30.1 |
| conditional (measurement-dependent) weight | 172.3 | 92.2 | −80.1 |
| static Toffoli-like gates | 1,762 | 1,513 | −249 |

Most of the gain is in the uncompute: conditional fix-up Toffolis (probability 1/2 each) were replaced by CZ on
live wires or by unconditional products (+38).  Our redundancy screen on `f242c802`: erase 0, live 0,
history 592 gates of weight 586.  "History" (an AND already computed earlier) is 42% of all executed Toffolis;
the public realised a few of them through idle wires.  The 1 December note dismissed "history" as needing extra
wires; borrowed and idle wires make some of it usable.

Closed in this template by maoxin123's own audit (consistent with our 8 and 19–21 December notes): Q 35 (width
tax above the 45.8 T break-even), W25/W24 phase width, m = 8 BM, Newton, division-free QROM.  DIV1_UNDO and DIV2
are within 0–1 T of pebbling bounds at 6 clean ancillas, BM_UNDO within +0.0065 T per row.  Their m = 7 U19
prototype is +218 worse.  Their stated target for a new paradigm: below 57,000–58,000.

## DQI: M15 trades a few failures for 415 Toffolis; on the private draw it is a tie with d856

M15 (maoxin123, `a245d193`, 900 qubits, 1.165 GB): a coherent Half-GCD decoder for RS(4095, 70) in four stages
(their README, numbers for their larger M28 variant): S1 122,342 T, S2 67,361, S3 82,789, S4 Chien search 45,045.
All stages sit on fixed field primitives, GF(2^12) multiplication at 42 T and GF(2^24) at 99 T.

dqisim on identical shots (`dqi_a245.sh`, `dqi_long.sh`; kmb → ops 3 min at 5.2 GB, 4.2 GB ops file):

| shots (dqisim sampler) | M15 `a245d193` failed | `d856de9b` failed |
| --- | ---: | ---: |
| seed 101, 1,024,000 (the shots of the 6 Dec runs) | 11 | 4 |
| seed 202, 3,072,000 | 22 | 19 |
| **pooled, per 102,400** | **0.83** (33 / 4,096,000) | **0.58** (23 / 4,096,000) |
| mean Toffoli per shot | 315,697.7 | 316,112.5 |

* M15 fails at k = 25–34 like the old line, on different shots.  The first run alone (11 vs 4) overstated the gap.
* Official draws of M15 seen so far: 0 at the default salt (the board), 2 at lijiancheng123's "-alt" salt, 0 and 0 on
  maoxin123's two 4,096-shot salts.
* Expected overall on an unknown salt (`dqi_risk.py`: Poisson count, the verifier's R(eps_plus), public invsqrt and
  chemistry): **M15 33.8777 (P(0 failures) 0.44), d856 33.8745 (P(0) 0.56)**.  A tie within the noise; the
  public 33.918 itself needs a clean draw.
* Rule for any approximate decoder: one expected failed shot per 102,400 costs +0.459% of DQI ≈ 1,450 Toffolis per
  shot, so an approximation adding failure probability p per shot pays only if it saves more than ~150 Toffolis per
  10⁻⁶ of p.

Simulator check on this decoder (`dqi_official.sh`): the exact 102,400 shots the official verifier draws for
`a245d193` at the default salt give 0 failed shots and 315,697.2 Toffolis per shot in dqisim, against 0 and about
315,700.7 implied by the official 304.626e9 (the gap is the noise of random HMR outcomes).

## Chemistry: weights only; maoxin123's anatomy of 3,220 CCX per pass

* The public moved only by weight refits (λ_eff 46.862336 → 46.862093).
* Loaders (their DISCOVERY_REPORT): five lb = 3 batches (k = 0, 1, 5, 7, 11) at 238–244 CCX and ten lb = 4
  batches at 199–205.  Converting k = 11 to 199 needs a rank compression that costs +10 mHa (closed).  An H = 64
  bit-folding loader at 2,790 per pass is verified on circuits, but the fit under that constraint stalls at
  27.9 mHa.
* Forms (their calibrated shape table, quantizer loss 212.5 mHa²): passing needs a continuous e2 ≤ 13.69 mHa.
  (8,127,50) reaches 14.25 continuous and 20.38 after quantization, **0.38 mHa short**.  Priced with the official
  `heuristic_costs` (`form8.py`, loaders per row like the frontier):

  | form | T | Q | T·Q | overall from 33.918 |
  | --- | ---: | ---: | ---: | ---: |
  | (9,127,45) | 12,862 | 405 | 0 | 33.918 |
  | (8,127,50) | 12,145 | 404 | −5.8% | 34.60 |
  | (8,127,48) | 12,004 | 404 | −6.9% | 34.74 |
  | (9,111,45) | 11,664 | 405 | −9.3% | 35.04 |
  | (8,111,56) | 11,425 | 406 | −11.0% | 35.26 |

  With our own loader compiler (3,620 per pass for 1,219 rows, `form8_ours.py`) the same forms give:
  (8,127,50) −0.25% (33.95, the form gain is eaten by the loaders), (9,111,45) −3.8% (34.36),
  (8,111,56) −6.0% (34.63).  So a form shrink needs all three parts at public quality at once: continuous fit
  ≤ 13.7–14.2 mHa, quantizer loss ≤ ~200 mHa², and co-designed loaders near 2.64 CCX per row per pass.

* **Correction (same evening, from their `FALSIFICATION_LEDGER.md` §3A).**  The table above overstates the gain.
  * The public 3,220 per pass rests on 63 relations planted in the public word table; a fresh table loses them
    and costs about +350 per pass.  Their own "unwired" prices: (8,127,50) **+1.1%** (worse than the frontier),
    (8,111,56) −3.0%, (22,63,19) −3.9%, (12,79,48) −2.3%.  Only with planting re-done in the new fit ("wired",
    their estimate): (8,127,50) −4.3%, (8,111,56) −8.4%.
  * "14.25 mHa" for (8,127,50) is an extrapolation, not a converged fit: e2 at 240 iterations relative to the
    control (ratio 1.076) times the control's best 13.24.  (8,111,56) is 1.230× (≈ 16.3 continuous), and the
    ratios widen with iterations.
  * So no form shrink reaches gold, and with our loaders and our quantizer none of them passes.  What remains
    open is the co-training of fit, rounding and planted relations — their open challenge (3).
* **Information in the public word table** (`wordinfo.py`, words recovered from the 15 loaders): per-angle
  entropy 6.49 of 7 bits (one-body rows 5.53, two-body 6.47), the XOR deltas the loaders write 5.97 bits; every
  single bit is balanced (0.993–0.998).  The skew sits in the joint value distribution, which a loader cannot use
  cheaply: linear re-encodings of the outputs do not change the AND count.

## Leaderboard 23 December

* Gold (rank 20) 35.09971, rank 10 35.45, leader 37.20 (Entangled Team, with tonylica, the author of the original
  public DQI decoder).  syed3000 (original builder of all three public generators) is in rank 22 at 35.03.
  The other public authors sit at 33.88–33.94.
* Rank 20 moved 34.76 → 35.10 from 19 to 23 December, the public 33.64 → 33.92.
* Several teams jumped by ×0.85–0.92 in the cost product with one or two submissions (33.84 → 35.30,
  33.34 → 35.26, 33.89 → 35.22).  That size equals one track −8…−15%: for example invsqrt at Q 32 with the same
  C, DQI at Q ≈ 850, or a chemistry form one step smaller.
* Gold with two public tracks needs one track at: invsqrt ≤ 52,965, DQI ≤ 274.9e9 or chemistry ≤ 220.3M.

## Update 23 December evening: V30, 33.93702 (only invsqrt changes)

* lijiancheng123 "33.93702 LB | #1 Public Notebook · 33 Rotations": invsqrt `064a11bf`, DQI `a245d193` and
  chemistry `0fd9ad9c` + loaders unchanged.  Official verifier locally (`verify_v25.sh`): **PASS, 58,597.4386**,
  36 qubits, set 33.93701.

  | | f242c802 | 064a11bf | change in Toffoli-eq |
  | --- | ---: | ---: | ---: |
  | Toffoli (mean) | 1,391.125 | 1,388.656 (44,437/32) | −2.469 |
  | T/4 | 1.125 | 1.375 | +0.250 |
  | rotations/4 (33 at ε) | 238.213 (2.126e-13) | 237.676 (2.304e-13) | −0.537 |
  | C | 1,630.463 | 1,627.707 | **−2.756** (−99.2 cost) |
  | max Toffoli | 1,513 | 1,543 | |

* Their notes: V29 rewrites one arithmetic block with 11 products instead of 12 plus one CCZ conditioned on an
  unbiased measurement (two neighbouring wires as extra controls in a basis change); V30 merges the first and sixth
  conditional additions of the middle lane, reads the least significant phase in that temporary basis, and refits
  all 33 angles by a linear program under absolute error bounds (integer margin 44,650,118).  The pattern holds:
  one to three Toffoli-equivalents a day from hand rewrites of single blocks, plus the angle LP after each rewrite.

* **Our A set above the copy crowd** (`scratch/chem_refit_v25/`): the public chemistry weights are a KKT point of
  their sign face, and the public point lies on the edge of the error_1 row–eigenvector assignment (cycle margins
  2.4e-9 and 1.8e-7 in summed |overlap|; a naive 1e-9 refit step flips it to error_1 = 20.05 mHa).  A Newton step
  that holds both cycle margins, e1 and E_gap at the public values and moves only e2 to 20 mHa − 1e-10 Ha gives
  lambda_eff −3.54e-8, official PASS, chemistry 244,109,794.9967 (−0.184).  Zip
  `submissions/submission_A_v30_chemsq2.zip` = V30 invsqrt + M15 DQI + this npz + public loaders.

* **Width of V30 (`widthprof.py`, 4,869 sampled x):** instructions by live width 32: 4,091, 33: 4,513, 34: 5,563,
  35: 5,402, **36: 4,777** (14%), in 340 short segments (longest 278 instructions), with 431 of the 1,389 Toffolis
  inside them; 34 segments have an affinely redundant wire at some probe.  Unlike `19ac00a3` (35-36 solid on ops
  6,000-33,500), the 36th wire is needed only at the peaks of the four-carry-wire adders.  A 35-qubit V30 means
  re-pebbling those adders with three carry wires; break-even +46.5 Toffoli-eq, not priced yet.

## Lessons

1. The public gains are schedule-level: where an erased AND's factors are alive when it is measured, which
   wire is borrowed, which value is kept versus recomputed.  Gate-level screens (erase / live / history) do not
   see them; an exact search over measurement placement and fix-up monomials would.
2. In measurement-based uncompute the hidden cost is the conditional fix-up (½ Toffoli each).  Schedule every
   erasure where its fix-up is a CZ.  On `f242c802` the public compiler has already done this: `fixscreen.py`
   finds 74 top-level HMRs whose fix-up family pays Toffolis (weight 55.1 of the 92.2 conditional), 69 of them
   self-contained, and for only **one** (0.5 Toffoli) is the measured value a quadratic form of the live wires
   at some later moment (every top-level moment tested, 1,010 sampled x, two HMR seeds).  The paid families
   recompute a carry whose predecessor is never live again.
3. A mean-Toffoli saving that raises the failure rate is worth only what is left after the failure price (DQI
   above: M15's −0.13% is mostly eaten, leaving +0.003 in expectation).  Rate estimates need millions of shots;
   one million gave a misleading 11 vs 4.
4. In chemistry the loader price belongs to the table, not to the form: a fresh fit loses the ~350 per pass of
   planted relations, which erases most of any form shrink (correction above).

## Paths from here, with their exact conditions (from 33.918)

| path | gain | condition | conflict |
| --- | ---: | --- | --- |
| invsqrt micro-edits on `f242c802` | ≤ +0.07 (≤ −10 Toffoli) | free-wire product reuse is empty at Q 36 (`dupreuse.py`: 15 duplicates, all with a 36-wide gap); fix-up relocation is empty (`fixscreen.py`: 0.5 Toffoli); left: hand-found dirty-wire and linear-identity tricks, ~1 Toffoli each | patches a public circuit |
| chemistry (8,127,50) | none unwired (+1.1% cost); +0.48 only wired | planting re-done inside the new fit, continuous ≤ 13.7 mHa (extrapolated 14.25), quantizer ≤ 212 mHa² | public basin and loader co-design |
| chemistry (8,111,56) | +0.33 unwired (−3.0%) … +0.95 wired | continuous ≤ 13.7 mHa against an extrapolated ≈ 16.3 | as above |
| invsqrt, k-free arithmetic at Q 33 | up to ~+2.0 (21.12 bound: C 1,484–1,509) | gold needs C ≤ 1,605; no mechanism known, 8 closed on 20–21 Dec | none |
| DQI field primitives | rough +0.1 per −1 T of mul12 (thousands of calls) | mul12 < 42 T or mul24 < 99 T; ~820M flip-graph moves and 1,200 UNSAT proofs by maoxin123 | none |
| final set: M15 vs d856 | ±0.003 | tie in expectation (above) | none |
