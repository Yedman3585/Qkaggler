# DO NOT REPEAT — already checked (не повторять, уже проверено)

## Milestone ANGLE loader has no linearly redundant AND

**Verdict:** common-subexpression and "replace a CCX by CX gates" rewrites save
nothing on the milestone chemistry loader.  Do not spend time searching it for
peephole savings of this kind.

Input: `reference/milestone_32_86114/work/final/dfthcsos/`

- `submission.npz` SHA-256:
  `e259454d6957c5a5f46c8753c125724de9fc458e09b9a6922efa002b01cfc9c4`
- verifier `submission_sha256`:
  `1fcd21ba7c381cdcff58f8ef51823ca0fd3ae1c1f464726a1bb32476669a5cf1`

Command (inner repository root, CPU only, about a minute):

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File ".\tools\start_loader_analysis.ps1"
```

| Check | Result |
| --- | ---: |
| Official verifier (1 shot per address) | passed |
| Score / Toffoli / qubits | 253,286,627 / 13,328 / 405 |
| Loaded words vs `angle_words` | exact (0 mismatches) |
| Static CCX in 15 circuits | 3,414 |
| CCX targeting a word qubit / a work qubit | 1,946 / 1,468 |
| CCX using a word qubit as control | 28 |
| AND equal to an XOR of other live wires and a constant | **0** |
| AND equal to an XOR of address bits and earlier ANDs | **0** |

Each wire was evaluated as a truth table over the 1,219 valid addresses,
starting from the word-register contents of the forward pass.  Positive control:
a duplicated CCX injected into `ANGLE_0` was detected (live and history while
the first copy was still on its wire; history only when appended at the end).

### What this does not exclude

- a different algebraic decomposition of the table (other products, not just
  reuse of the existing ones);
- non-linear identities between ANDs;
- sharing work across circuits, or a different batch size or word gauge;
- any other loader family.

### Size of the remaining gap

The 35x research gate (`score < 210,600,000`) needs about 2,251 fewer Toffolis
at unchanged `lambda_eff` and qubits.  Each ANGLE circuit runs forward and
reverse, so a loader-only route needs about 1,126 of the 3,414 static CCX
(one third) to disappear.

## Local setup note

`kickmix.so` loads outside Kaggle: it imported under WSL Ubuntu with Python
3.13.18 and failed under 3.12 (`undefined symbol: PyObject_ClearManagedDict`).
One 1-shot chemistry verification of the milestone took about 35 s on CPU.
A local stub `optimizer/kickmix.py` (git-ignored), if present, shadows the real
module and has to be moved away.

## Do not run as-is

`optimizer/refit_weights.py` on the milestone `submission.npz` (read from the
code, not run): the file has no `brot` key, so the script assumes 10 bits
instead of 7, and its output regenerates the one-body word rows, which the
existing circuits would no longer load.
