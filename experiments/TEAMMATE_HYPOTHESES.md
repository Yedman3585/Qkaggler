# Independent teammate hypotheses

Use the public milestone seed and the official local verifier. Do not replace
the committed baseline or report a factorisation-only metric as a score.

## 1. Exact-word loader optimisation

Goal: lower ANGLE Toffolis while preserving every decoded 7-bit word exactly.

- Start from `reference/milestone_32_86114/work/final/dfthcsos/`.
- Treat the 15 verified `.kmb` circuits as the truth table contract.
- Analyse their table padding, address grouping, measurement uncomputation and
  ancilla reuse; compare static/mean Toffoli counts circuit by circuit.
- Any loader variant must be checked against the official verifier before a
  score claim. Do not re-encode the angle table merely to satisfy a loader's
  signed-gauge assumption.

Deliverable: one reproducible builder, a word-equivalence test, and an
official-verifier JSON result.

## 2. Gauge and weight refit with a fixed 7-bit table

Goal: reduce lambda_eff without increasing ANGLE cost.

- Begin with `9x127x45`, `9x126x45`, and `9x125x44` checkpoints from the
  recorded nightly run.
- Quantise and refine each at 7 bits, then alternate weight refit and any
  allowable column/gauge transforms.
- Preserve a meaningful error margin before the final refit; the milestone
  table itself is within micro-Hartree of the 20 mHa constraints.

Deliverable: a Pareto table of error_1, error_2, Lambda, E_gap, lambda_eff,
T, Q and official score for every passing candidate.

## 3. Cross-track audit: invsqrt and DQI

Goal: find an improvement that is independent of chemistry.

- Use the milestone `invsqrt.kmb` and `dqi.kmb` as immutable verifier-passing
  baselines.
- Identify circuit subroutines responsible for the most Toffolis and propose a
  single local transformation at a time.
- Verify every candidate with its official task verifier and several salts.

Deliverable: a short falsifiable hypothesis, builder/rewrite code, and the
verifier outputs. A failed hypothesis is valuable if its measured resource
trade-off is recorded.
