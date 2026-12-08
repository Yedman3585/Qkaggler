# DFTHC experiment ledger

Shared factual record of what has actually been run locally.  This prevents
the team from repeating negative experiments and keeps a clear boundary
between a factorisation-only metric and an official circuit-verifier result.

Status vocabulary:

- **Passed:** the official local verifier accepted the artifact.
- **Rejected:** the artifact was built but violated a verifier constraint.
- **Stopped:** a programming or infrastructure failure; it says nothing about
  the hypothesis.
- **Pending:** an experiment has been prepared or is running, but has no
  result yet.

## Current incumbent and promotion rule

| Item | Value |
| --- | ---: |
| Public milestone score/cost | 253,286,627 |
| Improvement over starter | 13.25x |
| `lambda_eff` | 46.923700 |
| Total Toffoli | 13,328 |
| Qubits | 405 |
| ANGLE circuits | 15 (`J=5`, b7) |
| `error_1` / `error_2` | 19.995851 / 19.999800 mHa |

The byte-exact public 33.40 chemistry component was subsequently imported and
accepted by the local official verifier at **249,036,082.33492** (`T=13,108`,
`Q=405`, `lambda_eff=46.910581858`, `error_2=19.999999962` mHa).  Its 15
ANGLE loaders use **3,304 static CCX per pass**.  It is the present loader
research baseline; the older 253.29M milestone remains a useful historical
control only.

The milestone is almost exactly on both 20 mHa limits.  A new loader is
promoted to an expensive 64-shot verification only after a 1-shot official
screen costs less than **249,036,083** using the same factorisation and word
table.

## Completed experiments

| Area and hypothesis | Status | Measured result | Team decision |
| --- | --- | --- | --- |
| Continuous rank/width shrink: 9x127x45, 9x126x45, 9x125x44 and related candidates | **Passed only as continuous factorisations** | Continuous `error_2` reached roughly 13–16 mHa, creating apparent margin before finite-bit encoding. | Useful seeds only; no score claim until finite-bit words and circuits pass. |
| Generic progressive 7-bit/8-bit quantisation of shrink candidates | **Rejected** | `9x127x45` rose to 50.11 mHa at b7 and 28.91 mHa at b8 after quantise/refine/refit. | Do not rerun this exact generic path. It destroys the error budget. |
| 9-bit validation of 9x127x45 | **Passed** | `error_2=19.092` mHa, but reference loader cost was 809.38M, Q=756, T=22,728. | Valid chemistry, not competitive circuits. |
| 9-bit validation of 9x126x45 | **Passed** | `error_2=19.494` mHa, reference loader cost 804.79M, Q=756, T=22,600. | Valid chemistry, not competitive circuits. |
| 9-bit compact Tensor loader on 9x126x45 | **Passed** | 546.26M, Q=702, T=16,520; better than reference loader but still far above incumbent. | Keep Tensor as a reference mechanism only, not a 35x candidate in this configuration. |
| 9-bit compact Four loader on 9x126x45 | **Passed** | 753.53M, Q=684, T=23,388. | Dominated by Tensor; do not repeat this configuration. |
| Reed--Muller coded b8 quantisation from 9x143x42 | **Rejected** | Coded run plateaued near `error_2=22.27` mHa. | Do not repeat this seed/coding schedule. |
| Uncoded RM control from 9x143x42 | **Rejected** | Rounding ended near `error_2=20.860` mHa.  The earlier runner crash was repaired, but the candidate was already outside the target. | Do not spend a night repeating it. |
| Exact signed-gauge conversion of milestone b7 words | **Passed** | Minimum absolute decoded-vector overlap `0.9999999999999997`; physical metrics changed by at most floating-point noise. | Reusable, safe prerequisite for loaders that require signed gauge. |
| b7 Tensor QROM on the exact milestone words | **Passed** | 280.99M, Q=405, T=14,786; 10.94% worse than incumbent. | Generic default Tensor is not an improvement. |
| b7 Four QROM on the exact milestone words | **Passed** | 438.50M, Q=391, T=23,900. | Generic default Four is dominated; no repetition. |
| Exact-word loader parameter sweep: Tensor J=4/5/6, lowbits=3/4, two seeds; Four J=2/3/4 | **Passed / rejected as recorded** | Best: Tensor J=5, lowbits=4, seed=101 at 280.96M (T=14,784, Q=405), still 10.93% worse. Tensor lowbits=3 variants exceeded 128 circuit qubits; every Four variant was dominated. | Close this grid; do not sweep nearby J, lowbits, or seeds. |
| Loader-family resource profile: milestone vs b7 Tensor | **Passed** | Static ANGLE Toffoli: 3,414 vs 4,143 (+729). Every Tensor circuit is worse by 37–57 static Toffoli. | The gap is family-wide, not a 2–4 circuit hotspot. Do not hand-tune isolated Tensor batches. |
| Public 33.40 `HMR` cleanup-CCX scan | **Passed / no candidate** | All 2,438 reachable forward/reverse states across 15 circuits, with eight HMR histories and a clean register-contract check: zero removable cleanup-CCX. | Do not spend a night on local `CCX -> HMR + CZ` edits of this family. |
| Public 33.40 row-layout search | **Rejected** | Physics-preserving joint permutations of `(U,W,angle_words)`: original signed table has ANF proxy 3,250; strength-dealt and all 16 random layouts are 3,600. | The public address order is highly structured. Do not do blind row shuffles. |
| Shared-product topology, safe portfolio | **Rejected** | Eight exact-table compiler topologies: best static total 4,141 CCX, Q=126; target is 3,304. Lowbits=3 reached Q=189; lowbits=5 reached 6,870 CCX. | Close these eight settings. The remaining `max` lane uses only disjoint margin-0/group/order/seed combinations. |
| Discrete 7-bit word search on C44: two `±1/±2` sweeps plus one `±3/±4` escape sweep | **Rejected** | `error_2` improved from 21.3467 to 21.1118 mHa after 2,520 accepted moves; final `error_1=12.9172` mHa, `lambda_eff=48.3726`, but `error_2` remained 1.1118 mHa above the gate. | Genuine but insufficient chemistry gain. Stop single-word coordinate sweeps; move to joint-word or new-loader/factorisation work. |

Detailed records: [b7 signed-gauge comparison](results/2026-12-01-milestone-b7-gauge-qrom.md),
[9-bit compact comparison](results/2026-12-01-qrom-compact-9bit.md),
[RM experiment](results/2026-12-01-rm-safe.md), and
[exact-word loader sweep](results/2026-12-01-exact-word-loader-sweep.md), and
[loader profile](results/2026-12-01-loader-profile.md).
The discrete word-search record is in
[2026-12-08-discrete-word-search.md](results/2026-12-08-discrete-word-search.md).

An external public portfolio review is recorded in
[public-frontier-private-salt.md](2026-12-01-public-frontier-private-salt.md).
Its 13,108-Toffoli chemistry family is a high-priority **import-and-verify**
baseline, not a locally accepted replacement yet.

## Directions explicitly deprioritized

These are not impossible in principle, but the present evidence makes them a
poor use of an overnight workstation:

1. Re-running the same generic b7/b8 quantise → refine → refit route for the
   `9x127x45` / `9x126x45` / `9x125x44` shrink seeds.
2. Re-running default b7 Tensor or Four QROM on the milestone table.
3. Extending the completed Tensor `J=4/5/6`, lowbits `3/4`, or Four `J=2/3/4`
   parameter grid with nearby values or decomposition seeds.
4. Tweaking one or two Tensor circuits in isolation; its deficit occurs in all
   15 batches.
5. Re-running the recorded RM-safe configurations from the 9x143x42 seed.
6. Selecting candidates by internal `D` penalty or continuous `error_2` alone.
   Neither is a Kaggle score.

## High-value untried work

Ordered by expected information value rather than ease of implementation:

1. **Port a stronger public banked/depth-aware loader as a complete family.**
   The milestone reference intentionally uses mixed qubit counts (120/128)
   and reaction depths (9–82); Tensor uses 126 qubits and depth 11 everywhere.
   A whole-family port is the route most likely to reduce the systematic
   Toffoli gap.  Screen it first against the immutable milestone words.
2. **Reverse-engineer the existing milestone loader contract.**  Compare its
   KMB instruction patterns, table padding, measurement uncomputation, ancilla
   reuse, and batch grouping against an exact candidate.  The deliverable is a
   documented primitive and a word-equivalence test, not a guessed rewrite.
3. **Word-preserving optimisation.**  Explore only transformations that retain
   the decoded table exactly (or prove vector equality up to global signs) and
   use the official verifier after every candidate.  This can combine with a
   new loader without consuming the tiny chemistry error margin.
4. **Quantisation-aware factorisation training.**  Start a new factorisation
   with finite-bit rounding in the objective rather than shrinking continuously
   and hoping generic b7 rounding survives.  This is a separate, higher-risk
   chemistry track and must retain deliberate margin below 20 mHa before refit.
5. **Independent invsqrt/DQI audit.**  Profile immutable passing circuits,
   isolate one reversible subroutine at a time, and verify several salts.  Do
   not mix these changes with DFTHC experiments; they provide portfolio value.

## Reporting requirements for every new attempt

Record the source NPZ/hash, exact command, word-equivalence proof (when
applicable), official `error_1`, `error_2`, `lambda_eff`, Toffoli, qubits,
score, and a one-line decision: promote, retain as a control, or stop.
