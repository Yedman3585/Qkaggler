# Next experiment lanes

## Current team plan

The current post-public-frontier plan is
[2026-12-05-post-frontier-plan.md](2026-12-05-post-frontier-plan.md).  It
supersedes the old machine-lane suggestions below: the public `dfthcsos` and
`invsqrt` components have now passed local official verification, while exact
DQI remains blocked by WSL memory.  The older text is retained as historical
context for the completed shrink/RM/QROM experiments.

The public 32.86114 milestone submission is the immutable baseline. Its
`dfthcsos` chemistry component was reproduced with the official verifier:

- score: `253286626.95667428`
- lambda_eff: `46.92370039806187`
- resources: `13328` Toffolis, `405` qubits
- 7-bit words, batch size 5, 15 ANGLE circuits

## Current unattended run

The current high-value unattended screen is the independent invsqrt branch
census. From the inner repository root, use:

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File ".\tools\start_nightly_invsqrt_branch_census.ps1" -Inputs 4096 -Repeats 16 -MaxBranches 64 -FullVerify
```

It checks whether other independent measurement-uncompute branches of the
verified public 36-qubit circuit contain directly removable work.  Each branch
is tested whole and with only its conditional Toffoli-like gates removed. No
circuit is emitted unless `x`, scratch, and sampled phase all agree; official
verification runs only for an emitted candidate. For a completed run with
sample candidates, resume the hash-seeded screens without repeating the census:

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File ".\tools\screen_invsqrt_branch_candidates.ps1" -RunName nightly-20261205-branch-census -FullVerify
```

For the next finer-grained hypothesis, test individual conditional Toffoli
gates and cheap phase replacements:

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File ".\tools\start_nightly_invsqrt_toffoli_ablation.ps1" -Inputs 4096 -Repeats 16 -MaxBranches 16 -MaxGates 64 -FullVerify
```

The `nightly-20261127-013727` GPU shrink run generated the following continuous
factorisations. `error_2` is before 7-bit quantisation and is **not** a
submission score.

| Candidate | error_2 (mHa) | Error headroom (mHa) | Lane |
| --- | ---: | ---: | --- |
| 9x127x45 | 13.204 | 6.796 | precision |
| 9x127x44 | 13.523 | 6.477 | precision |
| 9x126x45 | 13.600 | 6.400 | compact |
| 9x125x44 | 14.258 | 5.742 | compact |
| 9x123x43 | 15.778 | 4.222 | compact |

## Public frontier import

The public 33.40 portfolio is documented in
[2026-12-01-public-frontier-private-salt.md](2026-12-01-public-frontier-private-salt.md).
Its imported DFTHC and invsqrt components have passed their local official
verifiers; DQI has not, because the exact default-salt run exhausted WSL
memory.  Its DFTHC loader family is the research baseline, not the generic
Tensor/Four family.

## Machine A: strict validation

Run `../tools/start_nightly_validate.ps1 -Brot 8`. It promotes the two safest
candidates, `9x127x45` and `9x126x45`, through:

1. 8-bit quantisation with GPU refits;
2. word/weight refinement;
3. a one-shot official-verifier screen.

The initial 7-bit generic quantisation run failed at 50.1 mHa on `9x127x45`.
Use 8 bits as the first screen, then 9 bits if it still misses the 20 mHa
threshold. The screen is intentionally inexpensive. A survivor still needs the default
64-shot official verifier before it can replace the baseline.

## Machine B: diversity search

Run `../tools/start_nightly_diversity.ps1`. It explores trajectories not
covered by the first run:

- copy-first shrink with a lower D penalty;
- basis-first shrink with a higher D penalty.

Each stage writes an NPZ checkpoint. Neither launcher writes to `submission/`.

## Promotion rule

Promote a candidate only when all of these are recorded: 7-bit `error_1` and
`error_2` below 20 mHa, strict Lambda/E_gap acceptance, circuit width at most
128, and a lower official `lambda_eff * T * Q` than the milestone baseline.
