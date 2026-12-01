# DO NOT REPEAT — already checked (не повторять, уже проверено)

## A. Retuning the milestone invsqrt rotation angles gains nothing

**Verdict:** the milestone angles are already optimal for its gates.  No angle
choice widens the worst phase margin, and no single rotation can be removed by
refitting the others.

Input: public milestone `invsqrt.kmb`, SHA-256
`d2148a7cd7a4d0a004eca1e7b18f9fd1282df4ed3be4a9aa970842f9119fa307`.

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File ".\tools\start_invsqrt_retune.ps1"
```

Method: the tracked phase is linear in the angles, so the widest slack
`min_x(tol(x) - |error(x)|)` is a linear program.  It was solved over all
3,133,452 inputs by constraint generation, with all 33 non-Clifford, non-T
rotations free.

| Quantity | Value |
| --- | ---: |
| Worst slack before and after | 1.9833e-12 turns (unchanged) |
| Tightest tolerance (largest x) | 3.367e-11 turns |
| Inputs within 0.1% of the worst slack | 34 (22 positive error, 12 negative) |
| Rotations removable one at a time (to nearest Clifford) | 0 of 33 |
| Estimated score before / after | 60,955.5 / 60,955.5 |

34 active inputs for 33 angles plus the slack is the signature of an LP vertex:
the authors had evidently already run a minimax fit.

Positive control: random angle perturbations of 2e-13, 1e-12 and 5e-12 turns
drove the slack down (to negative for the last two), and the program restored
1.9833e-12 each time.

Self-tests: the unchanged circuit is within tolerance on every input, worst
error/tol 0.9994717987 at x=252, equal to the official partial verifier.  The
rewritten candidate passed the official verifier on a partial screen
(`--max-x 262144 --shots-per-x 1`); a full run was not needed.

### What this does not exclude

Changing the arithmetic or where the rotations are applied, replacing two or
more rotations at once, a rotation by T instead of Clifford, or adding a
rotation to gain margin.
