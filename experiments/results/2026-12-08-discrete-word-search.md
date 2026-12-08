# 2026-12-08 — Discrete 7-bit word search

This experiment starts from the validated C44 b7 factorisation and changes
the two-body Givens words directly.  Each accepted word move is followed by a
weight refit; the candidate is then passed through the normal one-body refine,
weight refit, and official local verifier.

## Results

| Stage | Moves | `error_1` (mHa) | `error_2` (mHa) | `lambda_eff` | Verifier |
| --- | ---: | ---: | ---: | ---: | --- |
| C44 seed | — | 13.37 | 21.3467 | 48.35 | REJECT (`error_2`) |
| Sweep 1, `±1/±2` | 1,094 | 13.0832 | 21.1718 | 48.3644 | REJECT (`error_2`) |
| Sweep 2, `±1/±2` | 1,030 | 13.1581 | 21.1208 | 48.3754 | REJECT (`error_2`) |
| Escape sweep, `±3/±4` | 396 | 12.9172 | 21.1118 | 48.3726 | REJECT (`error_2`) |

The discrete search is technically valid and gives a real cumulative
improvement of `0.2349 mHa` in `error_2` (about 1.1%), while keeping
`error_1` below the 20 mHa gate.  The remaining gap is `1.1118 mHa`, and the
large-step sweep has nearly plateaued.

No official competition score is assigned to these candidates: the verifier
rejects them before circuit scoring because `error_2 > 20 mHa`.  Therefore the
small changes in `lambda_eff` are not score improvements and should not be
reported as a higher overall score.

## Decision

Do not repeat single-word coordinate sweeps with the same move sets.  The next
DFTHC experiment must use a joint two-word move, a different factorisation, or
a new loader family.  Run directories are `runs/discrete-words-20261208-002500`,
`runs/discrete-words-20261208-040000`, and
`runs/discrete-words-20261208-060000`.
