# DO NOT REPEAT: smaller groups B at R=9, C=45 lose too much accuracy (не повторять, уже проверено)

**Verdict:** dropping vectors from the public 9x127x45 groups costs far more accuracy than the shape saves.

| Experiment | B=127 (control) | B=111 |
| --- | ---: | ---: |
| Continuous refit (U and w free) | 13.67 mHa | 23.41 mHa |
| Weight-only refit on the fixed public words | 20.0 mHa | 241 mHa |

The control already lands at 20.0 mHa after rounding to b7.  So a new shape needs a continuous fit of about 13.5 mHa
before rounding.  B <= 111 misses that by a wide margin.

## Why it looked worth testing

In the verifier's cost model (`scoreinfra/costs_prepare.py`), the inner state preparation costs about
`R*C*ceil((B+1)/16) + 16*b2` Toffolis.  With B=127 that is 8 blocks.  Dropping to 7 blocks (B <= 111) saves R*C = 405,
6 blocks (B <= 95) saves 810, and 5 blocks (B <= 79) saves 1,215.  Each dropped vector also removes one loader row.
Q stays 405 for every 64 < B <= 127.

Earlier experiments only tried B=60.  That is below the structural minimum of 76 (an I (x) I leaf needs 76 vectors),
which explained its failure.  The range 76 < B < 127 had never been measured.

Formula prices with loaders modelled as caches (proportional to rows) plus products (fixed), assuming accuracy holds:

| Shape | Formula T | Public loaders (3,224) | ThemBones-quality (3,468) | Our tensor QROM (4,143) |
| --- | ---: | ---: | ---: | ---: |
| 9x127x45 | 6,422 | 33.63 | 33.21 | 32.16 |
| 9x111x45 | 5,985 | 34.35 | 33.92 | 32.71 |
| 9x95x45 | 5,548 | 35.15 | 34.69 | 33.29 |
| 9x79x45 | 5,111 | 36.06 | 35.57 | 33.95 |

(Script: scratchpad `chem/shapecost2.py`, which calls the verifier's `SpinFreeData_V1`.)

## Measurements (9 December)

### 1. Fixed public words, refit w only

Tool: `tools/chem_drop_vectors_refit.py`.  It keeps the b7 words, drops each group's d vectors with the smallest
weight norm `||w_b||`, and runs 400 L-BFGS iterations on error_2.

| B | dropped per group | error_2 before refit | error_2 after refit |
| ---: | ---: | ---: | ---: |
| 127 | 0 | 20.000 | 19.79 (5 iterations) |
| 119 | 8 | 342.8 | 112.7 |
| 111 | 16 | 795.6 | 240.7 |
| 103 | 24 | 1,330.5 | 397.3 |
| 95 | 32 | 1,942.6 | 585.1 |

The 16 weakest vectors per group carry only 0.3-1.1% of the squared weight, yet removing them costs hundreds of mHa.

### 2. Continuous refit, U and w free

Tool: `bash tools/start_public_b_training.sh PUBLIC.npz "111 95 127 103"`.  It uses the new `middle.py --bases B` option:
sort each group by `||w_b||`, fade the weakest over 3,000 steps, then run 20,000 Adam steps with lr 3e-4 -> 1e-6 on
the GTX 1650.  The start is the public `738527f3` table.

| Shape | error_2 at 10k steps | error_2 at 20k steps | D(w) |
| --- | ---: | ---: | ---: |
| 9x127x45 (control) | 13.93 | **13.67** | 4.7 |
| 9x111x45 | 24.77 | **23.41** | 18.1 |
| 9x95x45 | | **39.72** | 28.7 |
| 9x103x45 | stopped by Claude Code (low system memory) | | |

The fits were still falling slowly.  Even so, B=111 would need about 40% less error, and the
copies experiments show that adding terms (more C or R) to buy that back costs more than the 405 Toffolis saved.
D(w) also rises from 4.7 to 18-29, which pushes lambda_eff up (+0.09% per unit of D).

## What would reopen it

The only untested variant is a gentler reduction: drop 2-4 vectors at a time with refits in between, then fit much
longer than 20k steps.  For B=111 to pay with ThemBones-quality loaders, it would have to reach about 13.5 mHa
continuous; the measured 23.4 makes that unlikely.  A new chemistry table also needs a loader compiler as good as
the public one (see [loader calibration](2026-12-05-chem-loader-calibration.md)).
