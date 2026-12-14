# DQI toy gate

This is the first exact clean-slate gate. It builds small Reed–Solomon DQI
circuits from our own reference code, changes the synchronized EEA iteration
budget, and runs the official verifier with matching toy parameters.

It is not a full-scale score experiment. A shorter iteration schedule is only
promoted if it preserves value and phase exactly. The same harness is the
place to add the next real variants: in-place product reuse, delayed cleanup,
and converter division schedules.

Run:

    powershell.exe -NoProfile -ExecutionPolicy Bypass -File ".\tools\start_dqi_toy_gate.ps1"

Full-field gate:

    powershell.exe -NoProfile -ExecutionPolicy Bypass -File ".\tools\start_dqi_toy_gate.ps1" -Full -Shorten "2" -NoVerify

The full-field build uses the competition shape `(m,n,b)=(4095,70,12)` and
is a real GF(2^12) circuit. The first full build emitted an approximately
882 MB KMB. The subsequent low-shot official verifier was killed by the WSL
memory limit (about 6.5 GB resident), so that run has no PASS/FAIL or score.
It must be verified on a higher-memory runner or with a streaming verifier;
the OOM must not be interpreted as a semantic rejection.

The completed full-size salt sweep is documented in
`experiments/results/2026-12-14-dqi-gf12-eea-salt-sweep.md`. The best verified
schedule is `shorten=3`; `shorten=7` fails all three salts.
