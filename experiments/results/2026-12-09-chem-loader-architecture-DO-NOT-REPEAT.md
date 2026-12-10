# 9 December: ThemBones loaders on the public table, and how the public 3,224 loaders are built (не повторять)

Public family: `submission_public_33.62524.zip` (table `738527f3`, 15 loaders, 3,224 Toffolis a pass).

## ThemBones' compiler loses

ThemBones' code was reviewed before running.  The loader core (`chem_loaders_compile.py`, `chem_loaders_core.py`)
makes no network, subprocess or dynamic-code calls; other tools in their folder do use `subprocess`/`exec`, and
those were not run.  It was run with `python -I` from a copy, with `core.BROT = 7`.

| Compiler | Toffolis a pass |
| --- | ---: |
| ThemBones `price_table`, effort 2, public words | 3,619 (11 s) |
| ThemBones port chain (their record, their own table) | 3,468 |
| public loaders | **3,224** |

This repeats the 2026-12-05 calibration (3,621 on the 33.40 words).  Their port chain needs their own table
dumps and multi-core shell drivers, and was 3,468 on their own table, so it was not run.

## The public family has no local redundancy

`tools/analyze_loader.py` on the 3,224 family: live 0, history 0.  Caches 1,543 + products 1,681.

## Two architectures

### 24-output loaders (k2-k4, k6, k8-k10, k12-k14): at the counting bound

These use a hybrid with lb = 4 and 82 caches, all alive at once.  In k2 the caches are 6 low, 44 pure high and
32 mixed; there are 123 products.  The circuits cost 205 (24 generic outputs) or 199-200 (23 generic outputs,
by `tools/chem_loader_rank.py`).  The spread is structural (one more coded relation in the table), not search
quality.  The counting bound is about 203.

### 30-output loaders (k0, k1, k5, k7, k11): tensor scheme with a streamed high cache

These use lb = 3: low = q0..q2, high = q3..q10 with 153 values.  Every Toffoli is one of two kinds:

* a pure cache: low, or high with full 8-bit support (143 high caches stream through 82 slots, erased by HMR);
* a product `(alpha(low) + beta(high)) * (gamma(low) + delta(high))`, where both factors are separable
  (checked on all factors of k0, k1, k5, k11).

| Loader | Low caches | High caches | Products | Total |
| --- | ---: | ---: | ---: | ---: |
| k0 | 4 | 143 | 98 | 245 |
| k1, k5, k7 | 1 | 143 | 96 | 240 |
| k11 (maoxin123) | 1 | 143 | 94 | 238 |

* 143 high caches are forced: the high mode of the mixed target has rank 151.
* The k1-type loaders need one low cache instead of four because the incoming words carry free low functions
  (`bit6 xor bit5`).  k0 starts from zero and has none.
* Counting bound for the products: 7 x 152 x 30 tensor, rank-2 pieces plus a 30-bit mask: 31,920 / 348 = 92
  (93 with the subspace count).  So the realistic room is k0 98 -> 94-96 and k1/k5/k7 96 -> 94.  That is about
  -8 to -10 a pass, +0.015 overall.
* In k0 the bit-6 word wires (q17, q24, q31; q38 and q45 have one CCX each) sit idle for the whole circuit:
  3-5 free cache slots the public schedule does not use.
* The public circuits mix cache contents with ancilla-to-ancilla CX before HMR.  So the alive high span is not
  "features with lifetimes": 137 of 196 product high parts need a cache that is already erased, in the cache
  basis.  A solver that reproduces this has to search the alive-span sequence, not just a cache order.

## Coded LSB classes are exactly the batch chains

For every pair of columns we tested whether `LSB(c1) xor LSB(c2)` has the form `p(low) xor q(high)`.  There are
95 coded pairs, and the classes are exactly {5,10,15,20}+i, {25,30}+i, {35,40,45,50}+i and {55,60,65,70}+i
(i < 5), with columns 0-4 alone.  No hidden relation exists that a reordering of tree edges could expose.
Coding the four head boundaries (k1, k5, k7, k11) would save about 35 each.  It needs forced LSBs in whole
batches, that is a new discrete descent, which we cannot run (2026-12-08: our roundings land at 100+ mHa).

## Own compiler, step 1: the product core of the 30-output loaders

Notation: U (dim 151) = column space of the mixed target in F^30 x F^7 (210); a product is a piece c (x) L, L a
2-dim plane of low functions; P pieces with span W containing U.  Dual: D = W^perp inside U^perp (dim 59), and
P >= (210 - dim D) / 2.  95 products need dim D = 20; the public 96 have dim D = 18.

* **The public D is spanned by plane-killers.**  A plane-killer is an element of U^perp (a 30 x 7 matrix) whose
  right kernel is a plane.  U^perp has them on 1,107 of 2,667 planes (997 of dim 1, 109 of dim 2, 1 of dim 3).
  The public D of k1, k5 and k7 (dim 18) is spanned by 13-14 of them, all on pairs of 7 "hub" low functions
  (k1 hubs 35, 82, 121, 11, 83, 12, 109; hub degrees 6,6,6,5,5,4,4).  k11 (94 products) instead has planted rank-2
  elements (killers on 461 planes).
* **The right test is matroid parity, not span.**  For a D, the allowed pieces are c (x) L with c orthogonal to
  D L.  `A(D) = D^perp` (the allowed pieces span everything) is necessary but far from sufficient.  The exact test
  is Lovasz's randomized rank: nu = rank(sum t_i (a_i b_i^T + b_i a_i^T)) / 2 over GF(2^16), the largest number of
  allowed pieces with independent vectors (`lovasz.c`).  It gives nu = 96 on the public D of k1 and k7 (check).
* **Search results (scratch `tens/`).**
  * Beam over plane-killers from zero (`beam.c`): reaches dim D = 19 with A(D) = D^perp, but sum of s(L) = 264 at
    d = 18 against 393 (k1), 441 (k5) and 504 (k7) for the public D.
  * Public D + 2 plane-killers: k7 reaches A(D) = D^perp at d = 20, but nu = 66-68 (need 95).  k1 and k5 do not
    reach A(D) = D^perp at d = 20.
  * Tabu swap search on the 20 elements with nu as the objective (`swap.c`): k7 nu 68 -> 87 at best (165 steps,
    then no move).
  * Synthetic hub model (random killers on hub pairs, no U): reproduces the public k1 exactly (nu = 96 at d = 18,
    885 pieces).  At d = 20 a hill-climb over hub-pair multiplicities tops out at nu = 78.  Adding every pair of
    killers to the two best d = 18 configurations gives at most 75 and 65.
* **Verdict: the hub plane-killer family stops at 96.**  95 needs an at-least-tight packing at d = 20 (in the hub
  model about 80 single-hub and 15 hub-hub pieces, with no slack).  No search came within 8.  A 95 core needs a
  structure nobody has (k11's 94 uses planted rank-2 elements, which are not available on a fixed table).
* **Qubits of the loaders do not matter.**  Q_total = 40 + 43 (state-prep persistent) + 35 (words) + max(90, 287,
  82): the inner state prep's 287 temporary qubits dominate (9 x 127 x 45 and 9 x 143 x 42 alike).  The other
  6,422 Toffolis of T are the formula costs of the shape (335 + 4,137 + 1,950).
* **Counting.**  Pieces carry about 41.4 bits (c and the plane); for P = 95 the piece sets have about 425 bits of
  margin over the 151 x 20 conditions, for P = 94 about 89 bits.  So 95 should exist; the problem is finding it.

The public loaders also reuse the dead words, but every dead word of batches 1-14 is already used by the
24-output loaders (goodpjw's planting).  Moving one would mean rebuilding a 24-output loader at the same cost,
which we cannot do.  So step 1 works on the fixed table.

## Value

-1 Toffoli a pass = +0.0017 overall.  That alone lifts a submission strictly above the ~615 teams tied on
the public set: Kaggle breaks ties by submission time, and the identical files tie on the private board too.
