# 13 December: clean-slate DQI toy EEA gate

The first own decoder hypothesis is to reduce the synchronized EEA iteration
budget. This is not a patch of a submitted circuit: each toy KMB is emitted
from the repository reference code and checked by the repository DQI verifier
with matching toy parameters.

| field | m | n | iterations | static Toffoli | Q | verifier |
|---:|---:|---:|---:|---:|---:|:---:|
| GF(2^4) | 15 | 6 | 30 | 33,258 | 140 | PASS |
| GF(2^4) | 15 | 6 | 28 | 31,062 | 140 | PASS |
| GF(2^4) | 15 | 6 | 26 | 28,866 | 140 | PASS |
| GF(2^5) | 31 | 7 | 33 | 51,611 | 171 | PASS |
| GF(2^5) | 31 | 7 | 31 | 48,369 | 170 | PASS |
| GF(2^5) | 31 | 7 | 29 | 45,325 | 170 | PASS |
| GF(2^6) | 63 | 8 | 36 | 73,919 | 205 | PASS |
| GF(2^6) | 63 | 8 | 34 | 70,083 | 205 | PASS |
| GF(2^6) | 63 | 8 | 32 | 66,247 | 205 | PASS |

The reduction is a real toy-level signal, not a score claim. The toy values
use n=degree+2, so they do not prove that the full n=70, degree=12 decoder
has the same slack. The next gate is to build the full reference family with
n_iters reduced by 2 and 4, then run a low-shot exact verifier before
considering any product-reuse or workspace changes.

Launcher:

    powershell.exe -NoProfile -ExecutionPolicy Bypass -File ".\tools\start_dqi_toy_gate.ps1" -Degrees "4,5,6" -Shorten "0,2,4"

## Full GF(2^12) attempt

The full gate was started with `(m,n,b)=(4095,70,12)` and two synchronized EEA
iterations removed. It emitted
`runs/dqi-toy-20261213-181851/toy-gf12-minus2.kmb` (about 882 MB). The official
low-shot verifier was then OOM-killed by WSL at roughly 6.5 GB resident memory.
Therefore this is **built, not verified**: there is no valid PASS, FAIL, or
score to promote. Re-run the verifier on a higher-memory machine, or first add
a streaming/memory-bounded verifier.
