# 10 December: baseline audit and the gap to 34

## Baseline

| Track | File | Cost (local official verifier) | Reference / cost |
| --- | --- | ---: | ---: |
| invsqrt | `19ac00a3` | 60,127.79 (Q 36, 1,433.25 Toffolis + 33 rotations at 28.59 T) | 34.54 |
| DQI | `d856de9b` | about 305.03e9 on the public board (307.62e9 at the default salt, 2 failed shots) | 80.12 |
| chemistry | `acbd480e` (new public, 3,220 a pass) | 244,111,063.57 (lambda_eff 46.862336, T 12,862, Q 405) | 13.75 |

Overall 33.63202 (public board), up from our 33.62524 by the chemistry alone.  The set is packed as
`submissions/submission_public_33.63202.zip` with a CREDITS file; not submitted.

Machine: 16 threads, 11 GB RAM in WSL, GTX 1650 (4 GB).  The score is a cost of circuits, not of run time.  Verifiers
take minutes (chemistry about 3 minutes), so compute is not the bottleneck; only new circuits move the score.

## Where the cost sits

* chemistry: lambda_eff is 0.16% above its proven floor (46.786); T = loaders 6,440 + formula 6,422; Q = 83 + 35 + 287,
  all formula except the loaders.  The loaders are at their counting bounds in the public architecture.
* DQI: R = 1.1913 is the statistical floor at 0 failures; Q = 840 syndrome + 60 ancillas, saturated; T = 316k.
* invsqrt: C = 1,433.25 Toffolis + 236.6 rotation equivalents.  Static Toffolis by 1,000-op segment: forward about 606,
  END about 180, main-divider reverse 134 + 451 conditional, late reverse about 390.

## What 34 needs (from 33.63168, the computed value of this set)

One track must fall 3.2%.  For invsqrt: C <= 1,616.5 at 36 qubits, <= 1,662.7 at 35, <= 1,711.6 at 34.

| invsqrt change | Overall |
| --- | ---: |
| phase error -> 0 for every x (margin = tol(max x)) | 33.738 (+0.106, the ceiling of the accuracy lever) |
| ... and the deepest 1 / 2 rotations dropped | 33.774 / 33.787 |
| 35 qubits at +0 / +15 / +30 Toffolis | 33.949 / 33.848 / 33.748 |
| 34 qubits at +0 / +15 / +30 Toffolis | 34.279 / 34.177 / 34.076 |

The accuracy lever is capped because the minimum margin (3.19e-12 turns) is already 9.5% of tol(max x).  So 34 from
invsqrt needs a qubit fewer together with the accuracy fix, or two qubits fewer.

## Medal lines

carsonrodrigues/kaggle-medal-line-tracker: gold (rank 19 of 4,518) 33.88 on 10 December, rising about 0.016 a day
since 5 December; rank 10 34.14; leader 35.66.  34.0 would be gold today but probably not on 20 January.
