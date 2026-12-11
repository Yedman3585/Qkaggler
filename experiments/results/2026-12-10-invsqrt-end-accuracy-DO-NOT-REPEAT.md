# 10 December: invsqrt END accuracy fix as an edit of `19ac00a3` — closed (не повторять)

Question: can the END of `19ac00a3` be edited so that the phase error shrinks, the rotation margin grows and the 33
rotations get cheaper?  Ceiling of the lever: +0.106 overall if the error were 0 for every x (margin <= tol(max x)).
**Verdict: no.**  The error is made upstream, in the word that the main divider hands to END, and cannot be corrected
cheaply from the wires that are alive in END.

Data: WSL `~/ds/inv` (`inv.kmx` = `19ac00a3`, `invsim` dump `inv.dump`, `ref.bin`, END-start snapshot `endsn.npz`
op 9,110, per-x errors `errs.npz`).  Scripts: session scratch `end/` (`errstruct.py`, `hist.py`, `wordmap.py`,
`worderr.py`, `sysnoise.py`, `rotroute.py`, `corrent.py`, `sides.py`, `lpclass.py`).

## How END works (exact, all 3,133,452 x)

* At op 9,110 the word is W = 2^24 + sum_p W_p 2^p with W_0..W_23 on q31, q0-q14, q26, q23, q30, q35, q34, q22, q27, q21,
  plus a half bit q25.  It approximates Y* = 2^35 / sqrt(n), n = x 4^k.
* The 33 rotations have angles about -2^-j turns, j = 4..36, LP-tuned.  For class k, rotation j carries NOT W_(35-k-j)
  for j = 12-k..35-k and NOT q25 at j = 36-k; the positions j < 11-k are constant.  So END routes the word exactly; the
  phase is 2^(k-35) (W + q25/2) up to the tuned constants.
* For k >= 1 the positions below the half bit carry other word digits (k = 1: j36 = NOT W2; k = 3: j34-j36 = NOT W2,
  W1, W0; ...).  This junk adds up to about 0.45 LSB at k >= 3.  It does not bind: see below.

## Where the error comes from

| k = 0 | mean | std | range (LSB = 2^-35 turns) |
| --- | ---: | ---: | --- |
| word error W - Y* at END start | -0.527 | 0.422 | [-2.67, +1.42] |
| final phase error | -0.007 | 0.353 | [-1.80, +1.84] |

* Correlation of the two is 0.82 (k = 0).  END adds q25/2 and the tuned constants, nothing else.
* The word error is noise-like: subtracting its mean over the top 12 bits of n leaves std 0.405 of 0.414.
* The needed integer correction c = round(Y* - W - q25/2) takes values -1..2 with entropy 0.92 bits.  Given the
  garbage wires (s3-s5, q24, q25, q29) it is still 0.87 bits; given W0..W9 and the garbage, 0.80.  It is not a small
  function of the END wires.  The family-C generator (`syed_portfolio/thembones/invsqrt/src_dq18c/invsqrt_fc_gen.py`)
  shows why: the word is MAIN's non-restoring quotient with narrowed tail rows, and the remainder that would fix it is
  erased by measurement in the forward pass.
* The binding margin is two-sided inside k = 0: the minimum room is 0.1095 LSB above and below (74 and 92 x within 0.2
  LSB).
* Max-min LP over the angles + a free constant, exact on every x (`lpclass.py`, cutting planes), in k = 0 LSB units:

  | inputs | current min room | LP optimum alone |
  | --- | ---: | ---: |
  | k = 0 (25 free angles) | 0.1095 | **0.1095** (already optimal) |
  | k = 1 / 2 / 3 | 0.1095 | 0.393 / 0.899 / 2.34 |
  | k = 4 / 5 / 6 / 7 | 0.382 / 0.1095 / 0.1095 / 35.9 | 5.94 / 15.3 / 34.3 / 70.6 |
  | all classes jointly | 0.1095 | 0.1095 |

  The k = 0 class alone sets the margin; the other classes bind only through the shared angles and have 3.6x-300x room
  on their own.  So no constant shift, angle refit or removal of the k >= 1 junk can raise the minimum.  In particular
  the "END q*2^cls overflow" term of danielvking's public audit (60% of the phase-error variance) is the k >= 1 junk:
  removing it gains exactly 0.

## What an accuracy gain would cost

All tolerances are 1-2 LSB of the class (k = 0: 1.157-2).  A real gain needs |error| <= 0.5 LSB, i.e. an exactly
rounded word: about +0.08 overall at best (+0.13 with the deepest rotation dropped).  That needs a wider remainder in
MAIN's tail rows or a Newton step (about 1,000 Toffolis), i.e. qubits or Toffolis worth far more than the gain.  The
family-C designers traded this accuracy for qubits, and at 1 qubit = +0.317 that trade is right.
