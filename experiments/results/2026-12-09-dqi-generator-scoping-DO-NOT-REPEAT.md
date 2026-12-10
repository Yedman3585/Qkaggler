# 9 December: DQI as the first lever toward 34 — scoping of Tony Li's generator (не повторять)

Goal: about 3.4% of DQI cost (about 10.7k Toffolis per shot, or about 8 qubits), which is the whole step to 34.
Verdict: **no lever within reach.**  The frontier decoder is saturated in width everywhere.  Its Toffoli parts sit near
their bounds (see the 2026-12-08 cost map in `2026-12-08-frontier-recheck-and-chem-rounding-DO-NOT-REPEAT.md`).  The
only buildable source (Syed D70) is 13% behind the frontier.

## Tony Li's dataset rebuilds `4b572141` exactly

WSL `~/dl/tonygen/x/dqi`: `stages.json` lists the order of native KMX stages (xz) and three generated stages
(`selector.py`, `arithmetic.py`).  Scratch `dqi/assemble.py` assembles them in that order (kickmix is not needed for the
kmx) and records the op range of each stage.  The resulting `dqisim` ops file is byte-identical to
`~/ds/dqi_4b57.ops`.  dqisim result: 1,024 shots, 0 errors, mean 316,135 Toffolis.

| Stage | Static Toffoli | Notes |
| --- | ---: | --- |
| `gen:lambda_selector` (19.8M BIT ops) | 0 | classical: 4,024 residual maps, odd-even sort, mode lambda |
| `quantum_decoder_to_field_1` | 90,766 | |
| 4 x D16 field sites + `field_1_to_field_2` | ~3,800 | arithmetic.py rank-one products |
| `field_2_to_root_1330_phase` | 77,036 | contains the 4,023 x 11 scan |
| `root_1330_phase_to_field_3` | 23,844 | |
| `field_3_to_field_4` | 14,068 | |
| `decoder_return` | 109,515 | |

* Only the selector and the rank-one product lowering are generated code.  Every decoder stage is recovered native
  KMX, and the upstream optimizer is not included.  So a change to the arithmetic means editing recovered KMX.
* The selector is Syed's "adaptive64" gauge generalized.  The masks are zeroed at 70 interpolation positions.  The
  residuals are normalized by g(a), and the most frequent value (lambda, with zero favoured by one) is cancelled at
  every position where it occurs, using the root-1330 phase.  A gauge zeroes positions; each zero saves 11 Toffolis
  of scan.

## Width: 900 is the budget of every subroutine (d856de9b, `live_d856.count`)

Scratch `dqi/livehist.py` and `dqi/livewin.py`:

| Live qubits >= | Share of ops | Static Toffoli inside |
| ---: | ---: | ---: |
| 900 | 3.5% (4,693 segments) | 38,246 |
| 890 | 9.7% | 98,487 |
| 880 | 15.7% | 140,965 |
| 876 | 21.8% | 204,743 |
| 852 | 34.1% | 290,382 |

In 1M-op windows the decoder phase (ops 82M-132M) reaches 900 in 48 of 50 windows.  The forward algebra, the scan,
the return and the converter all touch the ceiling.  A cap of 890 would mean re-optimizing code that holds 98k
Toffolis; a cap of 880, code that holds 141k.  The lineage's own trade was +11.8k Toffolis for +10 qubits (milestone
890 Q / 327,946 -> 900 Q / 316,112, 1.4% better), so the marginal price at the frontier is already about the
break-even of 702 Toffolis per qubit.  Width is not a lever without a new algorithm.

## Gauge: the scan cannot be shortened much

With 840 bits of gauge (degree <= 70 polynomials in trace-dual form), the best gauge is the RS codeword closest to
the mask word.  Counting gives up to about 145 zeroed positions against 70 + mode (about 75) now.  At 11 Toffolis
per zero that is about 770 Toffolis, 0.24% of DQI, +0.027 overall at most.  It is beyond the Johnson radius
(GS reaches agreement sqrt(4095 * 70) = 535 only), so it is not findable in polynomial time.  Not worth it.

## Algorithm notes (for any future new decoder)

* The pipeline: 70 syndromes -> 35 pairs P_i in GF(2^24) -> CRT synthesis of (N, D) with quadratic moduli
  (r+2 evaluation products per node, rank-42 GF(2^12) products) -> a converter/finish, which gives a polynomial whose
  value at a root is the error value times a classical factor, so the scan's parity bit is linear -> the scan
  (12-bit zero test + parity = 10 CCX + 1 CCZ per position).
* Cost split (2026-12-08): key part about 87k forward and 105k return; converter about 40k each way; scan 44k.
* Textbook Berlekamp-Massey (70 iterations x about 72 products x 42) is about 212k Toffolis forward alone, so it is far
  behind.  A per-root Forney division cannot replace the converter: the scan cannot skip non-roots, and a division at
  each of 4,023 positions costs about 200 Toffolis.
* The D70 source (`syed_portfolio/files/dqi_generator`, Apache-2.0) builds 357k at 890 Q.  Its improvements are about 1k
  Toffolis each (the Design 60 converter: -1,393).

## Scratch tools (session scratchpad `dqi/`)

`assemble.py` (stage assembly + op ranges), `dqitrace.cpp` (state snapshots at chosen ops, per-shot Toffoli
counts, truth dump), `profile.py`, `livehist.py`, `livewin.py`.
