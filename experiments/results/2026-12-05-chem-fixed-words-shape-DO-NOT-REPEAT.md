# DO NOT REPEAT — the public b7 words do not allow a cheaper shape (не повторять, уже проверено)

**Verdict:** with the public 33.40 words and loaders kept, neither fewer copies C nor a regrouping
into groups of at most 63 rows reaches 20 mHa, even in an optimistic fit.  A cheaper chemistry
shape needs a new factorization, new words and new loaders.

Input: public 33.40 chemistry `submission.npz` (`4f814bfe`, 9x127x46, b7).  Tool:

```bash
python tools/chem_fixed_word_refit.py verifiers submission.npz 9x127 44,40,36,32 300
python tools/chem_fixed_word_refit.py verifiers submission.npz 18x63 46,63 300
```

Only the weights `w` were refit (L-BFGS on `error_2`; `error_1`, `E_gap`, `lambda_eff` and sign
structure ignored), so the true minimum is at least as large as these numbers.

| Shape | Rank-truncated start | After refit (300 iterations) | Overall score if feasible |
| --- | ---: | ---: | ---: |
| 9x127x46 (control) | 20.000 | 19.870 | 33.40 |
| 9x127x44 | 28.932 | 21.928 | 33.54 |
| 9x127x40 | 52.421 | 30.049 | 33.82 |
| 9x127x36 | 93.141 | 40.662 | 34.11 |
| 9x127x32 | 162.015 | 59.048 | 34.40 |
| 18x63x46, first 1,134 rows regrouped | 6,093.8 | 1,081.7 | 33.81 |
| 18x63x63, first 1,134 rows regrouped | 6,093.8 | 1,081.8 | |

The fits had not fully converged at 300 iterations, but none is close.  Even at the present
C=46 the unconstrained optimum is only 0.13 mHa below the threshold: the words were made for
exactly this grouping and number of copies.  The per-group spectrum of `sum_c w w^T` has no gap
below rank 46.  Groups of 63 fail because the public `X^(rho c)` use all 127 vectors of a group.

## What remains open: new factorizations with groups of at most 63 rows

A group size `B <= 63` narrows the inner-prep QROAM word (`b2 = ceil(log2 B) + 11`), so the
verifier's formula gives `Q = 390` instead of 405 at the same Toffolis.  Formula only, loaders
assumed to cost the public 5.42 Toffolis per table row (both passes), lambda_eff unchanged
(see [lambda floor](2026-12-05-chem-lambda-floor-DO-NOT-REPEAT.md)):

| Shape (b7) | T | Q | Overall if feasible |
| --- | ---: | ---: | ---: |
| 9x127x46 (public) | 13,108 | 405 | 33.40 |
| 20x60x30 | 12,473 | 390 | 34.39 |
| 19x60x28 | 11,843 | 390 | 34.99 |
| 18x60x30 | 11,554 | 390 | 35.28 |
| 16x63x32 | 11,049 | 388 | 35.87 |

### First training attempt: groups of 60 lose accuracy much faster than groups of 127

`bash tools/start_b60_training.sh 20 30 --kappa 5e-5` (local GTX 1650, float32): the starter
kit's 65x60x60 baseline, copies cut to 30, then groups dropped in stages of about 12% with 3,000
fade + 4,000 fit steps each.  Continuous `error_2` at the end of each stage (before any rounding):

| Groups (x60x30) | 65 | 57 | 50 | 44 | 38 |
| --- | ---: | ---: | ---: | ---: | ---: |
| error_2 (mHa) | 15.20 | 17.23 | 19.68 | 23.47 | 31.01 |

Stopped at 38 groups.  At 44x60x30 there are already 1,320 matrices `X^(rho c)` at 23.5 mHa,
while the public 9x127x46 reaches 20 mHa after b7 rounding with 414.  Groups of 60 vectors are
much less expressive per X than groups of 127, so the 15 qubits that `B <= 63` saves are not worth
the extra rows and copies.  Longer stage fits would lower these numbers somewhat, but not by the
factor needed for 16-20 groups.  Not repeated; a cheaper chemistry shape has to stay near B=127.
