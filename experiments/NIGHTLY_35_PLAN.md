# Nightly campaign toward 35x

The current 9-bit shrink survivors pass the chemistry error threshold but lose
to the milestone submission on circuit cost.  The next runs therefore separate
the circuit-design question from the factorisation question.  Do not upload a
Kaggle submission from any run below unless its full local verifier result is
better than the current tracked submission.

## Lane A — RM safe/control (primary overnight GPU)

Run from the inner repository root:

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File ".\tools\start_nightly_rm.ps1" -Mode safe
```

It starts from the committed `submission/dfthcsos/submission.npz` factorisation
(`9x143x42`) and runs both the recommended bit-0 RM code and an uncoded
control.  Both use 8-bit quantisation and a 64-shot local verifier.  This is
the primary run because it tests whether coding reduces ANGLE-circuit cost
without adding the 9-bit qubit penalty.

Promotion gate: `result.json` exists, both errors are at most 20 mHa, and
`score < 253286626.95667428` (the locally reproduced milestone chemistry cost).
With the currently fixed invsqrt and DQI tracks, the stronger 35x research
gate is approximately `score < 210600000`; it requires a 16.9% chemistry-cost
reduction from the 32.91x milestone.  A result between the two gates is useful
progress, but is not itself a 35x submission.

## Lane B — RM aggressive (teammate GPU)

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File ".\tools\start_nightly_rm.ps1" -Mode aggressive
```

This tests bit 0 plus bit 1 RM coding with its required open gauge.  It is a
different hypothesis, not a duplicate of Lane A.  It is allowed to fail; its
output identifies whether the second coded bit is compatible with the 20 mHa
constraint.

## Lane C — QROM builder comparison (any teammate machine)

Copy the generated `refit.npz` to the teammate by an out-of-Git channel, then:

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File ".\tools\start_qrom_compare.ps1" -InputFactorization "C:\path\to\refit.npz"
```

The default input on the originating machine is the saved `9x126x45` 9-bit
survivor.  `tensor` and `four` get a 1-shot screen; only a result already below
the milestone chemistry cost is promoted automatically to 64 shots.

## Team handoff

Each runner sends only these files back to the shared channel/repo issue:

1. `run.txt` and the last 100 log lines;
2. every `result.json`, `screen.json`, or `full.json`;
3. if a candidate beats the gate, the factorisation NPZ and generated
   submission directory as a separately shared archive, plus its SHA-256.

Keep generated `runs/` artifacts out of Git.  Commit source changes and this
evidence summary, not multi-megabyte outputs.
