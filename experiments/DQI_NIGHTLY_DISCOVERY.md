# DQI nightly discovery

This run is a structural search for a new decoder. It does not repeat the
closed GF-rank search or the 900-qubit width gate.

The launcher traces the recovered frontier decoder at several independent
seeds and records:

- continued-fraction window/timeline state;
- mean Toffoli counts at stage boundaries;
- deferred HMR-bit use in the extractor;
- affine candidates in the converter.

This is evidence for the next decoder construction, not a score claim. A
candidate is promoted only after a reversible schedule is built, checked by
dqisim, and accepted by the official verifier.

## Required inputs

The small inputs are committed under tools/dqi_decode/data. Only the frontier
operation stream is external:

<scratch>/4b57.ops

The launcher reads tables.bin and 4b57.kmx.ranges.json from the repository.
The teammate decoder tools are also present under tools/dqi_decode/.

Run from the inner repository root in Windows PowerShell:

    powershell.exe -NoProfile -ExecutionPolicy Bypass -File ".\tools\start_nightly_dqi_discovery.ps1" -ScratchRoot "C:\Users\Yedman\dqiw" -Hours 6

The explicit Windows path is intentional. In WSL or cmd.exe, an argument such
as "$env:USERPROFILE\dqiw" is not expanded by PowerShell before the script
receives it.

Use -PlanOnly first to validate paths. Generated traces stay in runs/ and
must not be committed.

## Promotion gate

The current DQI baseline is about 316k mean Toffolis at Q=900. A structural
idea is worth compiling only if its model can beat roughly 306k. The 35x
budget is about 280.5k at Q=900. Full verification is reserved for candidates
that pass this screen and preserve the exact phase contract.
