# Clean-slate DQI run

The clean-slate launcher does not depend on the Tony Li circuit, the 33.6
submission, or the 4b57 trace. It enumerates explicit architectural budgets
for a new in-place Reed–Solomon decoder:

- extractor savings;
- converter/division savings;
- forward/return reuse;
- scan savings;
- workspace-qubit savings and recomputation penalties.

The output is a proxy budget, not an official score. It answers the first
research question: which combinations could mathematically reach 34x or 35x
before we spend time implementing a reversible circuit?

Run:

    powershell.exe -NoProfile -ExecutionPolicy Bypass -File ".\tools\start_nightly_dqi_clean.ps1" -Hours 6

The exhaustive grid is deterministic and normally finishes quickly; the
hours value is recorded as the intended research budget and does not add
artificial waiting. Generated reports remain under runs/ and are not committed.
