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

The milestone is almost exactly on both 20 mHa limits.  A new loader is
promoted to an expensive 64-shot verification only after a 1-shot official
screen costs less than **253,286,627** using the same factorisation and word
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
| Loader-family resource profile: milestone vs b7 Tensor | **Passed** | Static ANGLE Toffoli: 3,414 vs 4,143 (+729). Every Tensor circuit is worse by 37–57 static Toffoli. | The gap is family-wide, not a 2–4 circuit hotspot. Do not hand-tune isolated Tensor batches. |
| Linearly redundant AND in the milestone loader (exact truth tables, 1,219 addresses) | **Passed** (analysis; circuits unchanged) | 0 of 3,414 CCX equal an XOR of live wires or of earlier ANDs; words match exactly. | **DO NOT REPEAT.** No CSE / CCX-to-CX savings; see the [record](results/2026-12-01-milestone-and-redundancy-DO-NOT-REPEAT.md). |

Detailed records: [b7 signed-gauge comparison](results/2026-12-01-milestone-b7-gauge-qrom.md),
[9-bit compact comparison](results/2026-12-01-qrom-compact-9bit.md),
[RM experiment](results/2026-12-01-rm-safe.md), and
[loader profile](results/2026-12-01-loader-profile.md).

## Directions explicitly deprioritized

These are not impossible in principle, but the present evidence makes them a
poor use of an overnight workstation:

1. Re-running the same generic b7/b8 quantise → refine → refit route for the
   `9x127x45` / `9x126x45` / `9x125x44` shrink seeds.
2. Re-running default b7 Tensor or Four QROM on the milestone table.
3. Tweaking one or two Tensor circuits in isolation; its deficit occurs in all
   15 batches.
4. Re-running the recorded RM-safe configurations from the 9x143x42 seed.
5. Selecting candidates by internal `D` penalty or continuous `error_2` alone.
   Neither is a Kaggle score.

## Pending / currently running

### TAKEN — Altynkhan + Claude (claimed 2026-12-01): do not duplicate

Занято, не брать в работу.  These are outside DFTHC; they are listed here
because this ledger is the file both of us read.

| ID | Hypothesis | What is being tried | Status |
| --- | --- | --- | --- |
| A | invsqrt: retune rotation angles | Linear program over the existing `Z_POW` angles to widen the worst phase margin (cheaper rotations), and drop rotations if the fit allows. | **Closed, no gain** — [record](results/2026-12-01-invsqrt-retune-DO-NOT-REPEAT.md) |
| B | DQI: spend the failure budget | Measure the milestone circuit's failures, Toffolis and qubits, then look for decoder work needed only in rare cases. | In progress: [baseline and profile](results/2026-12-01-dqi-baseline-and-profile.md) done; cuts need the generator source |

Already checked and closed (see `results/*DO-NOT-REPEAT.md`): linearly
redundant ANDs in the milestone chemistry loader and in milestone invsqrt, and
retuning the invsqrt rotation angles.

### Exact-word loader sweep

Command:

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File ".\tools\start_nightly_loader_sweep.ps1"
```

The sweep first proves signed-gauge equivalence, then builds and 1-shot-screens
nine independent loader-only variants on the unchanged milestone word table:

- Tensor: `J=4,5,6`; low-address partition sizes 3 or 4; two decomposition
  seeds for the `J=5, lowbits=4` control;
- Four/banked: `J=2,3,4`.

It retains errors per candidate and promotes only a screen winner below the
milestone cost to 64 shots.  The first attempted run stopped before candidates
started because `fourqrom` was not on Python's module path.  That launcher
defect is fixed in commit `fb1cc45`; it is **not** evidence against any loader
hypothesis.  Final output will be under
`runs/loader-sweep-full-<timestamp>/candidates/results.json`.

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
