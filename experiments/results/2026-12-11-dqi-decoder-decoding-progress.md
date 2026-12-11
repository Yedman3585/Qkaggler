# 11 December: long-term DQI rewrite — decoding the frontier decoder (in progress)

The user decided on a long-term DQI rewrite: the division and "other things", weeks or months if needed, because
public harvests do not reach a medal.  Target: about -10.2k mean Toffolis at 900 Q (-3.2% DQI cost), which alone moves
33.63 to 34.  Tools: `tools/dqi_decode/` (see its README).

## 1. The division in the synthesis return has a small ceiling

Frontier synthesis nodes:
* forward: 42 (r+2) Toffolis per node;
* return: 42 r + about 241 per node.

The 34 divisions cost about 8.2k in total.  A naive in-place GF(2^24) division via the norm would cost about
42 + 67 + 99 + 84 = 292 before any uncomputation:
* the norm, about 42;
* a GF(2^12) inverse by tower, about 67;
* v times the conjugate of u, 99;
* two scalar products, 84.

So the frontier's 241 is already beyond the textbook construction.  A realistic gain is 10–25% per node, which is
1–2k Toffolis or +0.03–0.07 overall.  On its own it cannot reach 34.

## 2. The D70 source structure (Syed, `night_c27`) and the D70 census

* Public linear map: the 70 syndromes become the values of R(x) = sum_j c_j / (x + X_j) at 35 nodes
  alpha_i = t_i + theta.
  * c_j = e_j X_j U(X_j) and U = prod q_i, with q_i = x^2 + x + kappa_i, t_i = 2i and delta = 2048.
  * Verified exactly: the formula equals the geometry matrix.
* Extractor: a column-wise Thiele continued fraction in projective form, one GF(2^24) product per (slot, later node).
* Synthesis: Horner from the innermost quotient outward, (N, D) -> (D, q_i N + P_i D).
* Converter: a half-Euclid on the even and odd parts of the locator, then a finish.
  * It produces the monic locator and the Forney preimage, so that the scan is linear.

**D70 census.**  The plain variant built locally in `--census` mode (`tools/dqi_decode/d70census.py`, 117 s).  It
gives 359,293 static T at 890 Q, which matches its official receipt.  Per-stage static T:

| D70 stage | T |
| --- | ---: |
| repeated first3 / axis / local prefix (extractor forward) | 1,171 + 55,657 + 6,354 = 63,182 |
| odd border + elimination, odd full preimage (synthesis + converter forward) | 29,577 + 53,189 = 82,766 |
| finish prefix + scan + finish return | 1,752 + 51,559 = 53,311 |
| seam undo + restored raw inputs (synthesis + converter return) | 1,470 + 54,206 = 55,676 |
| repeated local / first3 return (extractor return) | 37,193 + 67,165 = 104,358 |

The frontier is 40k T cheaper in total.  The extractor pair accounts for most of it: about 126k in the frontier
against about 168k in D70.  No D70 component is cheaper than its frontier counterpart.

## 3. The frontier (`4b572141`) extractor: exact function recovered

### 3.1 Nodes and input data

Linear functionals at 8,192-shot snapshots, with their gcd factored over K, give the nodes:
* 17 double quadratic nodes q_i^2 (q_i = x^2 + x + gamma_i), plus the node at infinity to order 2.
* 17 x 4 + 2 = 70.  U = prod q_i^2, degree 68.
* The data is R mod q_i^2 per node, plus the two Laurent coefficients of R at infinity: sum c_j and sum c_j X_j.
  These 24 bits stay linear until the synthesis.

### 3.2 The extractor computes the inverse continued fraction

**Finding.**  The extractor computes the continued fraction of R_0 = 1/R = Lambda/Omega:
* P_k = R_k mod q_{s_k}, a linear polynomial a_k + b_k x;
* R_{k+1} = q_{s_k} / (R_k - P_k).

Each node's two slots are consecutive.  The slot order in gamma:

`3169 3169 3257 3257 3134 3134 3302 3302 3727 3727 3671 3671 3792 3792 3592 3592 3431 3431 3519 3519 3384 3384 3977
3977 3552 3552 3921 3921 4054 4054 3854 3854 3633 3633`

This differs from the order in which the raw data leaves the linear span (3169, 3257, 3633, 3854, ...).

**Evidence** (`cfmodel.py`, `cfprobe2.py`, `cfgreedy.py`):
* At op 29.85M, the first 33 quotients P_0..P_32 are each stored in plain form, 24/24 bits, as GF(2)-linear functions
  of the qubits.
* Each slot is tested on the shots where it is well defined.  Slot k needs weight >= k + 1: 8,192 shots for slots up
  to 19, 2,216 shots for slot 32.
* Slot 33 cannot be tested with 8,192 shots, since only about 800 have weight >= 34.
* The CF of R itself (not 1/R) matches nothing, in any of the six orders tried.

### 3.3 Interface consequence

Right before the synthesis, the state holds exactly P_0..P_33 and the 24 infinity bits, in a linear encoding.  CNOT
re-encodings are free.  So an independent extractor that produces the same quotients could in principle be spliced
in, provided it also undoes itself in the return.

### 3.4 Quotient timeline

From `4b57_cf_quotient_timeline.txt`, with static T counted from the decoder entry, op 19,984,073:

| T | quotients present |
| ---: | --- |
| 713 | P_0, P_1 |
| 1,340 | P_0..P_3 |
| 6,334 | P_0..P_7 |
| 18,824 | P_8, after a 12.5k block with no new quotient |
| 24,322 | P_0..P_11 |
| 31,605 | P_12, after a 7.3k block |
| 43,142 | P_0..P_22 |
| 48,574 | P_23..P_25, after a 5.4k block |
| 55,795 | P_0..P_32 (op 29.8M) |

The synthesis then consumes the quotients from P_32 downward, starting at op 29.85M.

**Interpretation.**  The extractor works in windows of nodes: 4, 2, 6 and 5 nodes.  Between windows, a block updates
every remaining node by the window's quotients.  Those blocks cost about 960 T per remaining node after the 8-slot
window, which is close to 8 rank-99 products.

Inside the blocks, the remaining nodes are not stored in any of the following forms (`rprobe.py`):
* R_m value or derivative at the node;
* the reciprocal 1/R_m;
* projective (den_m, num_m) scaled by 1/Lambda or by 1/Omega.

### 3.6 The node representation inside the extractor (decoded 11 December, late)

Probes: `rcheck2.py`, `rcheck3.py`, `rcheck4.py`, `kmeval.py`, `kmchunks.py` (8,192-shot snapshots, all
candidates tested as 24-bit GF(2)-affine functions of the qubits).  Notation: R = Omega/Lambda, f_m = num_m/den_m the
CF remainder after m slots, W_m = num_m' den_m + num_m den_m' its Wronskian (a perfect square in characteristic 2),
gamma an unconsumed node.

| op | what an unconsumed node holds (48 bits) |
| --- | --- |
| entry 19.99M | r0 = R(gamma), r1 = R'(gamma) |
| 20.4M-20.6M | r1 leaves the span (small blocks build a degree-4 polynomial from P_0..P_3) |
| 21.68M-21.90M | r0 (unchanged) and W_4/Lambda^2 at gamma |
| 22.23M, after 13 conversions in | Lambda/sqrt(W_4) and Omega/sqrt(W_4) at gamma (a projective pair whose scale carries the derivative) |
| 22.40M-23.06M, 8 update blocks | num_m/sqrt(W_4), den_m/sqrt(W_4) for m = 1..8 |
| 23.32M, after 13 conversions out | f_8(gamma) and sqrt(W_4)/den_8(gamma) |

* The 1,326-T block at 20.60M multiplies a 5-coefficient polynomial (X span 60, 32 distinct 12-dim X subspaces) by the
  CRT polynomial of the 15 values r0 (Y span = exactly the 15 r0's, 360 dims).  It is an evaluation/interpolation
  product over K.  It turns r1 into W_4/Lambda^2 with one batched product for all nodes, using the char-2 identity
  W' = det(C) W + c1 N^2 + det(C)' N D + c3 D^2 (c1, c3 are squares of polynomials from the 4-slot composite C).
* Each 1,134-T update block is 27 K-products = rank of (P_k, 2 coefficients) x (26-coefficient array): it applies
  (N, D) -> (q D, N + P D) to all 13 nodes at once.  No division happens inside the 8 updates.
* The quotients applied in phase A are P_0..P_7, i.e. those of the PREVIOUS window (timeline: P_8 appears only at
  23.1M, after the conversions out).
* The 1,176-T block at 23.35M (X 48, Y 312) is the matching derivative fix for slots 4..7 on the 13 f_8 values.
* Why: a projective pair needs 48 bits per node, and the node only has 48.  Scaling the pair by 1/sqrt(W) stores the
  derivative in the scale, so the pair fits.  The price is 2 divisions per node per update phase (267 T each):
  26 for phase A alone, out of 86 divisions in the forward extractor.
* Later windows (after P_12) switch to one update per consumed node, with per-node conversions out only (D2 per
  node) and derivative fixes with growing X span (952-T and 868-T blocks, X 59).

Stage totals from the component dumps (static T): extractor fwd 58.6k, synthesis fwd 27.8k, converter fwd 37.0k,
conv_ret1 + conv_ret2 37.3k, synthesis return 36.9k, extractor return 65.9k.  (The scan window 39.47M-41.47M has no
lintrack records, so the scan is missing from the dumps.)

### 3.5 Return timeline

From snapshots of the decoder_return stage (T counted inside that stage):
* the 24 infinity qubits are linear again from T 42.5k;
* the per-node data is restored from about T 95k (second copies) and T 105k (first copies);
* the stage ends at T 109.5k.

So the extractor return costs about 67k, against about 56k for the forward.

## 4. Why the design is tight

* **Width.**  At 900 qubits, the decoder holds the 840 data bits plus 60 workspace qubits.  A projective column for a
  node of multiplicity mu needs 24 mu extra bits: 48 for mu = 2.
  * With mu = 3 or 4, the column chain would be cheaper per K-value.  A rough model gives about 15-25% fewer chain
    Toffolis.
  * But it needs 72-96 bits of workspace, i.e. 925+ qubits, which costs at least +5.4% before any saving.
  * So mu = 2 is the largest multiplicity that fits the 60-qubit workspace.
* **Bilinear ranks.**  The frontier uses 42 per GF(2^12) product, 99 per GF(2^24) product (9 x 11 via GF(16)^6) and
  70 per K x GF(2^24) product.
  * The literature has no published bound below 42 for GF(2^12) multiplication.  The general tables are loose:
    https://arxiv.org/abs/1003.1864, https://arxiv.org/abs/1906.07456.
  * A lower rank would need a new tensor-rank result.  That is a research gamble, parked.
* **Classical gauge.**  The selector removes 72 of the 4,095 scan positions for free (Tony Li's README).  It does this
  by adding a dual-code word to the masks, which uses the 70-dimensional row space.  The scan is at 11 T per position.

## 5. Revised next steps

1. Pin the synthesis start and end normalization: how the infinity data seeds (N, D), and the quantum scale of
   D = lambda Lambda.  This needs about 32k shots (several seeds) for weight-35 statistics.
2. Decode the converter: probe Euclid quantities on the even and odd parts of Lambda, and the cofactors, with the
   exact model.  The converter pair is about 85k T, the second-largest target.
3. Build a per-component cost model with the frontier's real per-step prices, then look for a component above its
   bound by several thousand T.
4. Only then design and splice a replacement (dqisim, then the official verifier).

## 6. Converter decoded (11 December, late) and where the remaining slack is

Tools: `convprobe3.py`, `convcf.py`, `convmult.py`, `convmult2.py`, `findF.py`, `rhsnode.py`, `rowprobe.py`,
`affinetest.py`, `tcount.py`, `opcount.py` (all in `tools/dqi_decode/`), 8,192-shot snapshots `trC8` (seed 11).

**Interface.**
* Input at 30.72M: Lambda_pad = A^2 + x B^2 (B monic, degree 17) and Omega_pad = C^2 + x D^2.
* Output at 37.474M: A, B and (Y, Z), where Y = Q + x P', Z = P + Q', with P A + Q B = N C and P' A + Q' B = N D.
* N = x prod_{g in {3168,3256,3340,3341,3540,3541,3594}} (x^2 + x + g), degree 15.  `findF.py` recovers N exactly
  (up to a K scalar) as the only multiplier of degree <= 16 that makes Y affine at 37.47M.
* No classical multiplier (degree <= 20) makes P, Q, Y or Z affine at 35.33M or 35.60M, in either the A basis or the
  r1 = A mod B basis.  So the end of phase 2 still carries a non-classical factor (likely a quantum scalar from the
  end-game), removed in the final 3.1k-T stage.

**Algorithm.**
1. A <- A + a17 B, C <- C + c17 B (1,173 T).  a17 and c17 stay stored.
2. Phase 1: a q-adic Euclid at the single node q = x^2 + x + 3169 on (B, r1), 14 steps.
   * Digits P_k = (u_k / w_k)(nu) are confirmed 24/24 for k = 0..13.
   * The RHS digits Pc_k, Pd_k (k odd) are confirmed 24/24.  `rhsnode.py` scans all 2,048 irreducible quadratics:
     only 3169 fits.
   * The stored RHS rows differ from the exact q-adic rows by lambda x^2 q^(7-j), with lambda a non-affine scalar.
     This matches every partial-match pattern (c2: even positions >= 2; c4: positions 2,3,4,6,7,8,10,11,12; c6:
     positions 2 mod 4).  The RHS is carried only modulo x^2 q^m; the digits are unaffected.
3. End-game, about 1.5k T.
4. Phase 2: the reverse Euclid with back-substitution, 18.4k T.
5. Final stage: 3.1k T, where N appears.

**Cost check.** An idealised model of the same scheme gives about 39k against the frontier's 40.3k (component dumps).
The converter is near-tight for this structure.  The D16 sites are only better bilinear formulas (70- and 84-term),
not algorithmic changes.

**Forward chain against return chain** (mean Toffolis per shot, 1,024 shots, `meantof.py` on a `dqitrace` run with
snapshots at the stage boundaries; the tracer stores the running Toffoli sum at each snapshot):

| Stage | Forward | Return | Return - forward |
| --- | ---: | ---: | ---: |
| extractor (19.98M-29.85M / 52.83M-69.78M) | 58,659 | 67,491 | +8,832 |
| synthesis (29.85M-30.72M / 51.0M-52.83M) | 27,768 | 35,339 | +7,571 |
| converter (30.72M-37.47M / 42.45M-51.0M) | 40,350 | 42,351 | +2,001 |
| total | 126,777 | 145,181 | +18,404 |

The scan (37.47M-42.45M) is 44,196.  Whole decoder: 316,153 mean.

* An earlier count of "217 K-inversions in the extractor return" was wrong: it counted runs of small components
  (1-T conditional pieces, 15-T and 73-T chains) as inversions.  Counting only the 56/57-T chains gives about 86 in
  the forward and about 80 in the return.  The division counts are nearly symmetric.
* Extractor return against forward, phase by phase:
  * the 8 batched update blocks are identical (9,073 against 9,074);
  * window 1 is +2.0k;
  * the conversions out plus derivative fix after window 1 are +1.9k;
  * window 2 is +4.25k;
  * windows 3-4 are +0.7k.
* A return conversion is inv56 + 70 + 114 + inv15 + 43 (about 298), against inv56 + 70 + 141 (267) in the forward.
  The return windows also hold conditional CCZ gates and heavy classical control (PUSH/POP, conditional BINV/SWAP),
  i.e. measurement-based fixups.
* **The synthesis asymmetry is inherent to the map.**  The forward step (N, P) -> qN + PD is polynomial and
  division-free: 42(r+2) per slot.  The inverse must recover P = D'(gamma)/D(gamma); its determinant is the resultant
  of q and D, so it needs a division per slot.  The frontier's return slot is 42r + about 287, already below a naive
  42r + 351.
* **No reordering helps.**  The synthesis return peels P_0 first, but the extractor return needs P_33 first.  So all
  34 quotients must sit in memory between them, and a projective quotient (48 bits) cannot fit.
* **Conversions: the asymmetry is the price of deferred erasure (closed, 11 December night).**
  * Every conversion is the map (x, y) -> (x/y, 1/y), but the forward and return circuits are not interchangeable.
  * `bituse.py` follows the classical bits written in a window to their first later read:
    * the forward conversion at 22.01M leaves 24 HMR outcomes that are first read at 67.4M (the return of window 1);
    * the conversion out at 23.06M leaves 24 HMR outcomes read at 66.2M;
    * a return conversion (61.19M) leaves none (325 bits written, 1 read nearby).
  * So the forward conversion erases a 24-bit register by X measurement and defers the phase fixup to the return,
    where the erased value is recomputed and the fixup becomes free Z gates.
  * The return conversion has no later point to defer to.  It pays about 31 Toffolis plus 25 conditional CCZ
    (about 43 mean) to apply its erasure phase on the spot, using measurement-dependent classical control (conditional
    SWAP and CX, PUSH/POP).
  * The pair costs about 267 + 310 against 2 x 267 with free erasure.  A phase Tr(mu/y) has algebraic degree 23, so
    about 23 Toffolis is a floor; the frontier pays about 43.  At most about 20 x 50 = 1k is left, not 1.5k.
  * Stage-level map of deferred HMR bits: window 1 to 65.7M-69.6M, window-2 region to 61.0M-65.7M, windows 3-4 to
    52.8M-61.6M, synthesis to 50.9M-52.8M.  The extractor's +8.8k is mostly this price, spread over the return.
* **Converter-return tail (49.98M-51.0M): symmetric.**  It undoes Euclid step 1 (1,837), step 0 (99 + 30 + 715 + 99 + 30)
  and the A, C shift (1,216): about 4.0k static, against 4.2k for the forward's shift plus steps 0-1.  No gain.

**Assessment.**
* Component by component, the frontier decoder is near-tight:
  * converter about 39k ideal against 40.3k;
  * scan 11 T per position, the multiplicative-complexity minimum for a 12-bit zero test;
  * bilinear ranks 42/70/99.
* The 18.4k return asymmetry is the largest structural item, but most of it looks inherent (divisions in the inverse
  direction).
* Realistic recoverable pieces: at most about 1k (the return erasure phases, 43 against a floor near 23).  The
  converter tail is symmetric and the conversion asymmetry is inherent to deferral.  Option 1 (small return-chain
  edits) is closed.

## 7. Option 2 (a new extractor without window conversions): blocked by width (11 December, night)

**Why the conversions exist.**
* At an unconsumed double node nu, the CF remainder is described by (N, D, S) = (num(nu), den(nu), sqrt(W)(nu)), with
  f = N/D and f' = S^2/D^2.  These are coordinates of a weighted projective plane: (N, D, S) ~ (lam N, lam D, lam S).
* The CF update f -> q/(f - P) acts on them without any division:
  * N1 = q D;
  * D1 = N + P D;
  * S1 = sqrt(q) S + sqrt(N) sqrt(D) + sqrt(P + q b) D, where q = q_s(nu) is classical, q' = 1, and P = a + b x.
  * Derivation: W(qD, N + PD) = q W + q' N D + (qP)' D^2, and square roots are linear in characteristic 2.
* The node has only 48 bits, which is one affine chart of this plane: (N, D)/S (the frontier's choice) or (f, S/D).
  * No chart is preserved by the update.  Renormalising after an update costs a division per node.
  * Carrying all three coordinates needs 24 more bits per node: 312 bits for 13 nodes, against 60 workspace qubits.
* The frontier batches instead: it fixes the scale at a window start, rebuilds the true S at the window end from the
  composite's derivative terms (c1, c3, one product per node), and divides once at each boundary.  Later windows
  already let the composite grow (no conversion in, X span 59).
* So "removing the conversions" is not possible at 900 qubits.  Only the window schedule is left to tune, with
  expected gains of a few k at most, and realising it would need a new extractor generator (multi-week).

**Berlekamp-Massey does not fit.**  BM needs all 70 syndromes plus sigma and tau: about 140 K-values of state against
the 70 that fit.  The nodal CF is information-tight (node data plus stored quotients is always 70 K-values).

**Literature (October 2026).**
* Gu, Kemeny, Yelin, Lukin, "Discovering state-of-the-art quantum circuits with large language models",
  arXiv:2610.22367 (Harvard / Anthropic), studies exactly this instance.
  * A BM locator solve takes about 140k Toffolis.  The full decoder is (T, Q) = (4.4e5, 1,837), a G_TQ of 12 over
    Khattar et al.  Under Q^2 T it is about 5.8 times worse than the Kaggle frontier (316k at 900).
  * Their scan is 11 + 12 = 23 Toffolis per position.  It computes Psi = 1/sigma' mod sigma with the same half-degree
    Euclid on the even/odd parts that the frontier's converter uses, then pays 12 Toffolis per position for the
    bilinear phase Tr(nu omega(b) Psi(b)).
  * The frontier precomputes the value polynomial (Y, Z) and pays 11 per position.  That is about 48k Toffolis
    cheaper per scan, for roughly 36k of converter work in both directions.
* Khattar, Rubin, Gidney, Broughton, Low, Babbush, arXiv:2610.23832 (Google Quantum AI), is the competition paper.
  Its reference decoder is EEA with a Karatsuba multiplier (1,893 qubits, 5.73M Toffolis); it has no newer decoder.
* No published construction beats the public frontier.  The leaders' (35.66) improvements are private.

**Failures** (re-checked against `2026-12-06-dqi-robustness-and-simulator.md`): about 0.55 per evaluation, about
+0.25% of DQI cost on average.  Not a lever.

**Status of the 34 plan in DQI.**  Every component checked is at or near its bound for 900 qubits:
* scan: 11 Toffolis per position;
* bilinear ranks: 42, 70 and 99;
* update blocks: rank 27 for 13 nodes;
* converter: about 39k ideal against 40.3k;
* the return asymmetry is the price of deferred erasure;
* conversions are forced by the 48-bit node.
No path to -10.2k mean Toffolis was found.
