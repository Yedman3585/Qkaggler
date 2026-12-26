# 20 December: DQI from a clean slate — 13 decoding and phase-removal schemes, none passes the paper gate (не повторять)

Question (user, 20 December): a DQI point (w, T) below the gold boundary at Q = 840 + w, with our own in-place RS
decoder.  The public traces 4b57/d856 stay closed.  Reference: Q 900, T 316,059, scan 44.2k.

Targets:

| boundary | w = 60 | w = 30 | w = 17 | w = 10 |
| --- | ---: | ---: | ---: | ---: |
| gold now | T ≤ 286.6k | T ≤ 306.7k | T ≤ 316k | |
| forecast 35.2 | T ≤ 276.0k | T ≤ 295.3k | | T ≤ 309.4k |

**Verdict: no scheme passes; no prototype was built.**
Model: `scratch/clean_dqi/gate.py`; derivations and the full table are in `scratch/clean_dqi/README.md`.

* The decode round-trip budget at w = 60 is 234.0k (gold) and 223.4k (forecast).  The frontier spends 263.5k.

| scheme | dies on | exact contradiction |
| --- | --- | --- |
| E: coefficient Euclid, recycling the zeroed top slots | width | (r1, r2) + q1 = 138 K-values at step 1 (w = 816) |
| C: Euclid in convergent form, S kept | width | 70 + 2k = 140 K-values at k = 35 |
| N: normalized Laurent CF at infinity (information-tight) | T | series inversions: 26,775 K-products one way, so T ≥ 2.30M |
| L: lazy nodal CF (Horner per node only at consumption, no conversions) | T | extractor 188.6k against 124.5k eager (816 node-steps x 210 T + 68 divisions) |
| G: lazy CF with a global convergent matrix | width | 4m coefficients against 2m quotients: +70 K-values |
| F1: simple quadratic nodes, projective | width | 48 bits per 24 bits of information, x35 nodes |
| F2: (N0, D0, W) per double node | width | +24 bits for each of 13 nodes (w = 372); this is Option 2 of 12-11 |
| F3: Wronskian-covariant CF (q' = 0 and P' = 0) | algebra | f - P = O(x^2) needs b = f'(node) ≠ 0 |
| P1: bilinear scan with W = x u² + v², no Forney preimage | width | Λ + Ω + (u, v) = 104 K-values; the scan is 23 per position |
| P2: phase as a residue sum, rational β | T | at least 1,978 poles x 254 T; a pole covers at most 2 positions for 254 T, against 22 T of scan |
| P3: frequency domain, LFSR extension | T | 4,025 syndromes x 35 K-products |
| P4: converter as an out-of-place modular product | width | 460 K-products (19.3k one way, against 37k), but 68 K-values of workspace |
| P5: gauge plus S_0 through R(0) | T | 2 K-divisions (196 T) against at most 66 T saved |

## Facts derived on the way (reuse them; do not re-derive)

* **Why the node data is linear in S.**  Weight the errors as c_j = e_j X_j U(X_j), with U = ∏ q_i^μ.  Then
  R mod q_i^μ is a polynomial of degree ≤ 69 in X_j.
  * Every node outside K* (and 0, and ∞) gives free linear input.
  * Nodes in K* are positions.
* **The eager node update is at its floor.**  An update block is a length-2 by length-2n polynomial product in CRT
  form, of rank 2n + 1.  That is about 1 K-product per K-value per step, ≈ 26.5k forward in total.
  * The rest of the forward extractor is division-driven: 86 conversions x 254 ≈ 22k.
* **Conversions are forced, not a schedule choice.**  The update moves the Wronskian chart:
  W' = q0 W + q' N0 D0 + (qP)' D0².  Keeping the chart needs q' = 0 and P' = 0 together, which contradicts
  consumption (F3).
* **1/Λ' needs no reduction.**  With Λ = A² + x B² and u A + v B = 1, 1/Λ' ≡ x u² + v² (mod Λ), and its degree is
  ≤ 33 < 35, so it is free from (u, v).
  * The expensive part of the converter is carrying Ω into Y = Ω W mod Λ in place.
* **Price of width.**  One qubit at Q = 900 is worth 701 T.  The two items below are what the frontier pays above
  its Toffoli floor:

  | item | saving (round trip) | qubits needed | T per qubit |
  | --- | ---: | ---: | ---: |
  | conversions | ≈ 48k | +312 | 154 |
  | converter, against its out-of-place floor | ≈ 35.7k | +816 | 44 |

  Both are bound by width.  Neither can be bought with qubits, because both are far below 701 T per qubit.
* **So under Q²·T the frontier sits at a Pareto point in every family we could build.**

## Formerly open, both closed on 20.12

1. **In-place multiplication by a unit of K[x]/Λ.**
   * The 460-product floor took W as given.  (u, v) cost 544 products plus 34 inversions, i.e. 24.75k T one way.
   * The converter floor is then 32.9k-44.1k, against 37.0k for the frontier, and the ceiling is ≤ −8k round trip.
   * The earlier "−18k" figure was inconsistent.  Closed; see `gate.py`, row P4+.
2. **A node chart that the update preserves.**  Closed for every (d, μ), including 0/∞ at high multiplicity and
   triple nodes: see `2026-12-20-dqi-node-chart-dmu-DO-NOT-REPEAT.md`.
