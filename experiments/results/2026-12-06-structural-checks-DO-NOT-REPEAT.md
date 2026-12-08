# DO NOT REPEAT — structural shortcuts checked on 6 December (не повторять, уже проверено)

None of these gives a gain.  The public frontier circuits have no cheap waste left, and the
chemistry cost model's qubit cliff cannot be reached.

## 1. Measurement-based uncomputation and dead Toffolis: none in any public circuit

`tools/mbu_scan.cpp` tracks every qubit as a GF(2)-linear combination of variables: inputs, one
variable per distinct AND, and a fresh variable per untracked conditional write.  It uses 64-bit
labels, and CX, X and SWAP are followed exactly.  It reports unconditional Toffolis that uncompute
an AND the target already holds (replaceable by HMR + CZ), and Toffolis with a control known to be
0 or 1.

```bash
g++ -O2 -std=c++17 -o mbu_scan tools/mbu_scan.cpp
./mbu_scan dqi.kmx S;  ./mbu_scan invsqrt.kmx x;  ./mbu_scan angle_k_2.kmx selection word
```

| Circuit (public 33.40 set) | Toffoli-like | Candidates | Dead / CX-like |
| --- | ---: | ---: | ---: |
| DQI `3bfc0146` (85M operations, 30 s) | 312,246 CCX (44,999 conditional), 6,716 CCZ | 0 | 0 / 0 |
| invsqrt `446917c9` | 1,757 CCX + CSWAP (496 conditional) | 0 | 0 / 0 |
| chemistry loaders k2 (public and milestone) | 213 / 216 | 0 | 0 / 0 |

## 2. The chemistry qubit cliff at small groups B cannot be used

`Q = 83 persistent + 35 word registers + max(outer 90, inner 287, angle 82)`.  The 287 is the
inner QROAM temporary register.  The verifier picks its block size itself, and it is 4 for every
B >= 16.  With the verifier's `heuristic_costs`, B = 7 shapes reach Q = 220.  For example,
100x7x2 would be x3.4 chemistry (x1.5 overall) at the same lambda_eff and loader efficiency.

The target cannot be fit with such groups.  Truncated double factorization (shape R x B x 1),
error_2 in mHa:

| R | B=7 | B=15 | B=31 | B=63 | B=76 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 100 | 9,825 | 9,125 | 7,300 | 2,656 | 374 |
| 300 | 9,812 | 9,118 | 7,292 | 2,630 | 16.7 |

The target `tei + (S x I + I x S)/2` has leaves of full rank 76: a component like I (x) I needs one
X with at least 76 vectors.  Sums of squares of lower-rank X cannot make its cross terms.  So
B >= 76, where the inner temporary is always about 287.

## 3. Public sources

* The competition paper (arXiv 2610.23832) gives the organizers' baselines only.  These are
  invsqrt 260 qubits / 7,735 Toffolis and DQI 1,893 qubits / 5.73M.  It reports no agent results
  or tricks.
* Public GitHub repositories of other teams (December 6): best stated 33.17 (leejianrong).  Their own
  DQI at 889 qubits is 3.63e11, worse than the public 3.05e11.
* Local generator trees (`syed_portfolio/files`, ThemBones) are behind the public frontier:
  invsqrt 63,058 vs 60,159, DQI 3.33e11 vs 3.05e11, chemistry loaders 3,468 vs 3,304.
* The public 33.40300 notebook only copies files from the dataset `ozertuu/quantum-sim-linalg-cache`.
  Its credits: invsqrt maoxin123 and evgendvorkin; DQI tonylica, LogicLab and konradbhopenottaken;
  chemistry goodpjw2008 and maoxin123.  Their generators, if public, are on Kaggle.

## 4. Fixed constants of the scoring (no lever)

* **Chemistry keep bits.** The inner QROAM temporary register is `ceil(log2(R C ceil((B+1)/16))) + 15 b2 + 5`
  with `b2 = ceil(log2 B) + chi + 1`.  `keep_bits = 9` would give Q 405 -> 388.  But `chi = KEEP_BITS = 10` is a
  constant in `verifiers/dfthcsos/verify.py`, not a submission parameter.
* **DQI repetition factor.** `R(eps) = ln 2 / -ln(1/2 + 2 sqrt(eps))`, where eps is the Clopper-Pearson upper
  bound (delta 2^-128) on failed shots out of 102,400.  With 0 failures eps = 0.000866 and R = 1.1912, the
  minimum.  The decoder cannot lower it.

## 5. invsqrt width (frontier `19ac00a3`, 36 qubits = x 22 + 14 ancillas)

Ancilla busy profile (busy from the first touch to the unconditional R/HMR): the peak of 14 holds on 9,867 of
35,426 operations, in 424 separate windows spread over the whole circuit.  Most of them are 7-op temporary-AND
windows with one Toffoli each.  Freeing one qubit means a redesign, not a local rewrite.
Script: scratchpad `liveness.py circuit.kmx 22`.

## 6. Public Kaggle frontier on 6 December (Kaggle API)

* The best public set is 33.62344 (dataset `ozertuu/quantum-sim-linalg-cache`).  It was verified here with the
  official verifiers:
  * chemistry 244,296,642.57 (9x127x45, T 12,872, Q 405, lambda_eff 46.8615, Aaron Flouro's loaders at
    3,225 per pass);
  * invsqrt `19ac00a3` 60,127.79 (36 qubits, 1,433.25 Toffoli);
  * DQI `3fb3bafb` 305.02e9 (taken from public receipts).
* No public notebook or dataset beats it.  The newer ones only re-weight W (about +0.00001).
  kozykappa and avazaku found 0 removable Toffolis in the 15 loaders.
* Leaderboard (6 December): 35.36, 35.27 and 35.03 at the top, then a group of about seven teams at 34.09-34.16,
  and ThemBones at 33.86.  None of these circuits are public.
* The Kaggle discussion API (`kagglesdk` DiscussionApiService) returns 403 with a user token.
