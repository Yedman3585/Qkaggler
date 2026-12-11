# 10 December: gate check for a 35-qubit invsqrt generator — no-go (не повторять)

Question (user: "начинай проверку 35 кубитов"): can a new family-C generator reach 35 qubits for at most +15 Toffolis
over `19ac00a3` (C 1,670.2)?  +15 gives about 33.84, +31 about 33.73, break-even +48.
**Verdict: no-go.**  The only step of this kind ever made cost +31.4.  The next one has no cheaper mechanism: no garbage
wire is cheap to rebuild, and k2 has no parking site.

Data: WSL `~/ds/inv` (36Q, `19ac00a3`) and `~/ds/inv37` (37Q, `fb9f8e5a`, extracted from maoxin123's public notebook
"qcc-33-314-37-qubit-invsqrt-at-60-639", sha256 checked).  `invsim` on `fb9f8e5a`: Toffoli 1,401.873, C 1,638.915,
score 60,639.84 at 37 qubits, all x exact.  Scripts (session scratch `end/`): `opprof.py` (executed Toffolis and live
wires per op), `profcmp.py`, `regions.py`, `kflags.py`, `roles.py`, `cmpothers.py`, `constset2.py`, `getblob.py`,
`kmb2kmx.py`.

## What the 37 -> 36 step changed

| | 37Q `fb9f8e5a` | 36Q `19ac00a3` | change |
| --- | ---: | ---: | ---: |
| forward (to the k3 extraction `CCX q32 q33 q20`) | ops 0-6,998, 607.0 Toffolis | ops 0-9,110, 613.0 | +6.0 |
| END (to the last rotation and unroute) | 99.25 | 96.5 | -2.75 |
| reverse | 695.6 (MBU stretch ~177 at mean width 36.5) | 723.75 (MBU stretch ~170 at mean width 35.0) | +28.1 |
| live wires at END start | 34 | 33 | -1 |

* **The k code is identical in both.**  q28 = [k>=4], q32/q33 = k0/k1 for k < 8 and 1 for k >= 8, q26 = [k>=8] until it is
  parked; the END encoding is q28 = k2, q32 = k0, q33 = k1, with k3 re-extracted into q20.  k3 is parked in both circuits.
  So the step did not touch the flags.
* **END-start roles** (`roles.py`, exact on all x):
  * 36Q: 24 word bits W0-W23, root bits Q0-Q2 (q15-q17), k code (q28, q32, q33), and 3 others: q24 (main-division
    remainder bit), q25 (half bit), q29 (k3 parking site).
  * 37Q: the same 24 + 3 + 3, plus 4 others (q14, q22, q23, q31).
  * None of the 37Q garbage wires matches a 36Q one (agreement <= 0.59).  The two words differ by +-1 on 24% of x, with
    the same error statistics (k=0 mean -0.527, std 0.43 / 0.42).  So 36Q redesigned the main divider's tail, so that it
    leaves one fewer garbage wire, and paid for it mostly in the reverse pass.
* The step cost +31.4 Toffolis, after +21 for 39 -> 37.  The cheapest garbage went first.

## Why 36 -> 35 has no cheap mechanism

A 35-qubit build has to cut the base width from 35 to 34 over the whole of ops 6,000-24,000 (forward main divider, END,
MBU reverse).  It also has to cut the END peak (36 = 33 + explicit k3 + loads q18/q19) to 35.

1. **Another garbage drop.**  The candidates left are q24, Q0-Q2 and the half bit q25, which is needed for accuracy.
   The 8 December checks found q24 and Q0 determined by the other wires, but not quadratically.  So rebuilding them costs
   more than the step that already cost +31.4.  Expected price >= +31, i.e. about 33.73.
2. **Parking k2 like k3.**  The k3 trick covers 63 inputs (x < 64).  k2 covers the 4,032 inputs with k = 4..7 (61,392
   inputs have n = 0 mod 256).
   * The 8 December injection scan found no parking site in `19ac00a3`.
   * Today's constancy scan (`constset2.py`, snapshots every 500 ops) found no wire constant on {n = 0 mod 256} anywhere
     between ops 2,000 and 32,500.  Such wires exist only in the raw n register at the very start and end.
   * Parking in n's zero low bits provably collides: for k = 4, n' = n + 2^j is a legal k = 0 input with the same k0 and k1.
   * END also reads k2 explicitly in about 30 loads (`CCX q28 qW q19`).
   So this needs new arithmetic, with a free bit deliberately designed in for 61k inputs, plus a new END.  That is open
   research, not a 1-2 day estimate.
3. **Value.**  34 from invsqrt alone needs 35 qubits at -7 Toffolis or 34 qubits at <= +42.  Both are far below the
   historical price.  The gold line (33.88 on 10 December, rising) also needs 35 qubits at about +10.

Closed together with the END accuracy note (`2026-12-10-invsqrt-end-accuracy-DO-NOT-REPEAT.md`): the invsqrt track has
no lever left that we can price below its gain.
