# DO NOT REPEAT — already checked (не повторять, уже проверено)

## Milestone invsqrt circuit has no free Toffoli rewrite of the tested kinds

**Verdict:** no CCX that merely erases its own AND, and no executed
Toffoli-like gate whose AND already sits in an XOR of live wires.

Input: public milestone `invsqrt.kmb`, SHA-256
`d2148a7cd7a4d0a004eca1e7b18f9fd1282df4ed3be4a9aa970842f9119fa307`
(matches `data/MANIFEST.sha256`).

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File ".\tools\start_invsqrt_analysis.ps1"
```

Self-tests passed: the interpreter reproduced the phase within the verifier's
tolerance on all 16,885 sampled inputs, and an injected duplicate CCX was
detected.

### Cost breakdown (sample estimate)

| Part | Value | Share of C |
| --- | ---: | ---: |
| Mean executed Toffolis | 1,406.34 | 85.4% |
| 33 rotations + 8.5 T, as Toffoli equivalents | 241.13 | 14.6% |
| C | 1,647.47 | |
| Q | 37 | |
| Score Q*C | 60,956 | |

A partial official run (`--max-x 262144 --shots-per-x 1`, passed) gave
60,955.80.  The full all-input verification was **not** run here.

All 37 wires are non-zero during 17.2% of instructions (36 during 20.8%).  One
qubit fewer is worth 2.7% of the score, about 44 Toffoli equivalents.

### Redundancy, flagged on the sample and confirmed on all 3,133,452 inputs

Static gates: 1,470 CCX, 42 CSWAP, 41 CCZ.

| Kind | Confirmed | Meaning |
| --- | ---: | --- |
| erase | 0 | CCX replaceable by HMR + CZ |
| live | 2 | both CCZ that never execute (weight 0.0): no score gain |
| history | 599 | AND is an XOR of input bits and earlier ANDs, no longer on a wire |

`history` is not a saving by itself: reusing those values needs extra wires or a
different schedule, and each extra qubit costs about 44 Toffoli equivalents.
The confirmation uses one draw of the measurement outcomes per input.

### What this does not exclude

Other arithmetic, other lookup decompositions, fewer or cheaper rotations,
non-linear identities between ANDs, or a lower-qubit schedule.

### Size of the gap for 35x from this track alone

Score must fall 16.9%, to about 50,650.  At Q=37 that is about 278 fewer
Toffoli equivalents (C 1,647 to 1,369).
