# DQI: a node chart preserved by the CF update, generalised to (d, mu) -- closed (20.12.2026)

Brief (user, 20.12): nodes at 0, ∞ and points of GF(2^{12d}) with multiplicities mu_i, sum d_i mu_i = 70,
workspace <= 5 K-values.  Find the (d, mu) for which the update keeps the node chart; gate the decoder round trip
against 234.0k (gold now, w = 60).  If every (d, mu) gives a contradiction: close and stop.

Verdict: **contradiction for every (d, mu)**.  The proof is algebraic, below.  It is confirmed numerically by
`scratch/clean_dqi/chart_dmu.py`: random data over GF(2^12), seeds 1-3.

| Test (6 configs: 2x2; 0^10+2x2; 0^6+3x2; 4x2+3x2; 2x3; 0^4+2x4+5x2) | live pairs | stationary | trace ok |
| --- | ---: | ---: | ---: |
| A: elementary Thiele steps, full run | 316 | 0 | 0 (odd consumption, Lemma B) |
| B: balanced block per whole node (entry degree up to 5) | 208 | 0 | all with even mu, 0 for mu = 3 |
| C: square blocks s = r^2, d = 1..5 | 208 | 0 | all (the sl2 part fails: Lemmas C, D) |
| Positive control: gauge step at node 0, h' = 1/x^2 at the live nodes | 27 | 27 | -- |

* The detector does fire on a truly stationary step.
* The gauge step's P~ has degree 25 for 6 quadratic nodes and 69 for 17 nodes, against degree 1 for a plain step.
  That is the degree blow-up of the loophole.

## Setting
* Live node: local ring L = F[e]/e^mu, F = GF(2^{12d}).  The tail is a projective pair v = (N, D) in L^2 with jets
  v_0, ..., v_{mu-1}, modulo scaling by L^*.
* A CF block acts as M(x) in K[x]^{2x2}, with det M = c * (consumed factor).
* A chart is tight and division-free when it holds d*mu K-values and is restored after M with no F-inversion.

## Lemma A (weight).
* The rescale factor lambda_0 must be classical.  Otherwise restoring the chart costs an F-inversion per node per
  update (a conversion), or the scale has to be stored (+d K-values per node: F2).
* The constant parts of the step family [[P, q], [1, 0]], as P varies, generate PGL_2.  So the weight function g
  must be a bracket polynomial in det(v_i, v_j) that is invariant under the unipotent scaling.
* mu = 1: only constants, so there is no chart (F1).
* mu >= 2: the only option is W = det(v_0, v_1), with W(Mv) = det(M_0) W + det(M_0 v_0, M_1 v_0).  The multiplier is
  classical iff M_1 ∥ M_0, i.e. iff M is projectively stationary at every geometric point of the node.
* mu >= 3: even a stationary step leaves the slice det(v_0, v_1) = 1, which is SL_2(F).  Storing it in 3 F-values
  needs d = (1 + bc)/a, a division.  So the chart costs +d K-values per node.  Only mu = 2 can be tight.

## Lemma B (trace, char 2).
* tr(M^{-1} M') = (det M)'/det M, and scalars are traceless.  So stationarity at a live point needs
  (det M)' = 0 there.
* Hence the block must consume a square: x^{2k} at 0, the same at ∞, or r^{2k}.
* A step that consumes an odd multiplicity is never stationary, whatever the data and whatever the unimodular gauge,
  since tr(G'G^{-1}) = 0.

## Lemma C (degree).
* Write M = M_e(x^2) + x M_o(x^2); then M' = M_o(x^2).  Stationarity means M_o(y) ∥ M_e(y) at y = zeta^2.
* The minors have degree <= e - 1, where e is the degree of M's entries.  If the number of live geometric points
  n_live >= e, then M is projectively even, M ~ V(x^2).
* Even blocks act on the consumed node as a constant rank-1 map modulo e^2, so they only reach jets with f' = 0.
  Generic data is not consumed.  F3 is the case d = 1, P = a.
* This holds for every block whose live nodes carry at least as many points as its degree.  In any configuration with
  two or more nodes, that is the majority of the blocks (for d <= 17 consumed first; larger nodes stay live during
  the small blocks).

## Lemma D (generic data, the remaining blocks).
* For a block ending in an elementary step [[P_r, q_r], [1, 0]]: S = M_r^{-1} S' M_r + L_r, where S' does not depend
  on P_r.
* S is scalar only if P_r'(zeta) + (q_r'/q_r)(zeta) P_r(zeta) does not depend on P_r.
* It does depend on P_r: a constant P_r needs q_r' = 0, and a linear P_r then gives 1 ≠ 0.  So the block is not
  stationary.
* This covers every factorisation over K (d <= 2).  For d >= 3 only Lemma C applies; the remaining blocks have a few
  live points, i.e. a few conversions.

## Gauge loophole (closed).
* Example: P~ = P + b x^2 h(x), with h classical and h'(zeta) = 1/zeta^2 at the live points.  This makes the step
  stationary everywhere.
* But a non-constant unimodular gauge breaks degree-tightness of the partial products.  The convergents leave
  degree 35, so the synthesis needs a lattice reduction or more width.
* Constant gauges do not change stationarity.

## Conclusion
* No (d, mu) has an update-preserved chart.  Every non-stationary update of a live node needs a division or
  +d K-values, which is the frontier's window batching.
* High mu makes it worse: conversion and rescale cost O(mu^2) products per live node, and mu >= 3 adds the SL_2
  overhead.
* The hypothetical T ≈ 268k (conversions removed) is unreachable.

## Also corrected (open item 1 of the 20.12 note)
* P4's floor of 460 products assumed W = x u^2 + v^2 as given.  (u, v) take an extended Euclid on (B, A), deg 17:
  * 204 products plus 34 inversions for the remainders;
  * 340 for the cofactors.  The squared recursion W_{k+1} = W_{k-1} + q_k^2 W_k gives the same 340, so it is not
    cheaper.
* Total: 24.75k T (the user's estimate was 13.6k).
* Out-of-place converter floor: 32.9k-44.1k against the frontier's 37.0k.  Ceiling: <= -8k round trip, even before
  the in-place overhead.
* The earlier "1.2x floor, -18k" was inconsistent.  Item 1 is closed.  See `scratch/clean_dqi/gate.py`, row P4+.

## Численная проверка (21.12, d ≥ 3)
* Script: `scratch/clean_dqi/chart_dmu_d3.py`. It uses `chart_dmu.py` unchanged. Random data over GF(2^12).
* The open regime is d ≥ 3, where Lemma D does not apply. There the dangerous case is a late block: the live nodes
  carry fewer points than the block degree e (n_live < e), so Lemma C does not apply either.

| test | consumed | live | pairs | stationary | trace-ok |
| --- | --- | --- | ---: | ---: | --- |
| D3-early (Lemma C regime) | (d, μ), d ∈ {3, 4, 5, 6, 8}, μ ∈ {2, 3} | 4 × (2, 2) | 40 | 0 | all for μ = 2, none for μ = 3 |
| D3-late (n_live < e) | the same 10 (d, μ), e = 3..12 | one node: (1,2), (1,4), (2,2), (3,2) | 780 | 0 | all for μ = 2, none for μ = 3 |
| D3-run, seeds 1–10 | full runs: 3×2 (6); 0^4 + 3×3 (3) + 4×2 (2); 6×2 (2) + 3×2 (3); 8×2 + 5×2 (2) + 2×2 (3) | all others | 2,390 | 0 | — |

* Total: 3,210 pairs with d ≥ 3, of which 0 are stationary.
* The trace condition behaves as Lemma B predicts: it holds exactly for square consumption (μ even) and never for
  odd μ.
* The late-block regime is not covered by any lemma, and it has no counterexample either.
* No counterexample, so item 2 stays closed. The hypothetical T ≈ 268k is not reopened.
