# Next experiment lanes

The public 32.86114 milestone submission is the immutable baseline. Its
`dfthcsos` chemistry component was reproduced with the official verifier:

- score: `253286626.95667428`
- lambda_eff: `46.92370039806187`
- resources: `13328` Toffolis, `405` qubits
- 7-bit words, batch size 5, 15 ANGLE circuits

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
It has **not** been locally reproduced yet.  Its DFTHC loader family is a
better import target than extending the completed generic Tensor/Four sweep.
Follow the documented immutable-archive import and official-verifier procedure
before treating any external artifact as a baseline.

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
