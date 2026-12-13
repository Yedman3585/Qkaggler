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
