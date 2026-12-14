# DQI GF(2^12) synchronized EEA sweep

This is the first full-size clean-slate DQI sweep. The reference decoder was
built for `(m,n,b)=(4095,70,12)` and the synchronized EEA iteration budget was
reduced. Every candidate below was checked with the official verifier at
102,400 shots for the default salt, `s1`, and `s2`.

| removed iterations | default score | s1 score | s2 score | quick screen |
|---:|---:|---:|---:|:---:|
| 1 | 24,356,584,996,100 | 24,356,588,244,489 | 24,356,589,005,373 | PASS |
| 2 | 24,273,701,740,796 | 24,273,701,126,236 | 24,273,703,862,492 | PASS |
| **3** | **24,190,820,841,306** | **24,190,822,494,766** | **24,190,815,222,470** | **PASS** |
| 4 | 25,040,828,636,607 | 25,297,113,928,642 | 24,871,895,375,529 | PASS |
| 5 | 24,726,927,116,219 | 24,844,062,351,347 | 24,535,218,459,108 | PASS |
| 6 | 25,486,318,723,265 | 25,024,519,642,852 | 25,218,279,165,913 | PASS |
| 7 | — | — | — | FAIL on all salts |

The best candidate is therefore `shorten=3` (219 iterations). Relative to
`shorten=2`, it lowers the official default DQI cost by 0.3414%; relative to
`shorten=1`, the cumulative improvement is 0.6806%. Removing four or more
iterations still preserves correctness in this sample, but the verifier's
repetition penalty increases enough to make the total score worse. Removing
seven iterations is not semantically valid and no larger removal is planned.

This is a schedule-only result. It does not approach the competitive
`Q≈900, T≈316k` DQI frontier; the next useful DQI work must reduce workspace
qubits or reuse products rather than remove more EEA iterations.
